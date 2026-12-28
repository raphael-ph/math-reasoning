"""Gemma-3-1B policy + linear Value Head wrapper for step-by-step MCTS (`Gemma-3-1B-Malba`).

Generates one natural-language reasoning step per MCTS edge using `<step>...</step>` and
`<answer>...</answer>` tags (prefilling `<step>` and stopping at `</step>` / `</answer>`),
computes length-normalized log-prob priors `pi(a | s)`, and predicts state value `V_theta(s) in (0, 1)`
from the last hidden state via a linear Value Head (AlphaProof / AlphaZero style).
"""
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_GEMMA_MODEL_ID = "google/gemma-3-1b-it"

_SYSTEM_INSTRUCTION = (
    "Solve the math problem step by step in clear natural language. "
    "Wrap each reasoning step in <step>...</step> tags. "
    "When you reach the final numeric answer, write <answer>NUMBER</answer>."
)

_ONE_SHOT_MESSAGES = [
    {
        "role": "user",
        "content": (
            f"{_SYSTEM_INSTRUCTION}\n\n"
            "Problem: Benjamin collects 6 dozen eggs a day. Carla collects 3 times as many "
            "as Benjamin, and Trisha collects 4 dozen less than Benjamin. How many dozen eggs "
            "do all three collect in a day?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<step>Benjamin collects 6 dozen eggs, so Carla collects 3 * 6 = 18 dozen eggs.</step>\n"
            "<step>Trisha collects 6 - 4 = 2 dozen eggs.</step>\n"
            "<step>Together they collect 6 + 18 + 2 = 26 dozen eggs.</step>\n"
            "<answer>26</answer>"
        ),
    },
]

class StepExpansion(BaseModel):
    steps: List[str] = Field(default_factory=list)
    priors: List[float] = Field(default_factory=list)
    terminals: List[bool] = Field(default_factory=list)
    value_estimate: Optional[float] = None
    rollout_tokens: int = 0


def build_step_prompt(tokenizer, path_steps: List[str]) -> str:
    """Builds Gemma's chat prompt prefilled right into the assistant turn with previous steps
    followed by `<step>` so the model generates exactly the next reasoning step."""
    assert len(path_steps) >= 1, "path_steps must contain at least the root problem statement"
    problem = path_steps[0]
    prior_steps = path_steps[1:]

    messages = list(_ONE_SHOT_MESSAGES) + [
        {"role": "user", "content": f"{_SYSTEM_INSTRUCTION}\n\nProblem: {problem}"}
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        base = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        base = (
            f"User: {messages[0]['content']}\nAssistant:\n{messages[1]['content']}\n\n"
            f"User: {messages[2]['content']}\nAssistant:\n"
        )

    if prior_steps:
        # Leave depth >= 1 unprefilled after newline to avoid splitting `<step>`/`<answer>` BPE tokens.
        prefix = "\n".join(prior_steps) + "\n"
    else:
        prefix = "<step>"
    return base + prefix


_TERMINAL_MARKERS = ("<answer>", "</answer>", "answer:")


def is_terminal_step(step_text: str, hit_eos: bool) -> bool:
    if hit_eos:
        return True
    lower = step_text.lower()
    return any(marker in lower for marker in _TERMINAL_MARKERS)


def merge_duplicate_candidates(
    steps: List[str],
    log_probs: List[float],
    terminals: List[bool],
) -> Tuple[List[str], List[float], List[bool]]:
    """Converts length-normalized log-probs into normalized priors via softmax, and merges
    identical candidate steps by summing their priors (AlphaProof tactic deduplication)."""
    if not steps:
        return [], [], []

    max_lp = max(log_probs)
    raw_probs = [math.exp(lp - max_lp) for lp in log_probs]
    prob_sum = sum(raw_probs) or 1.0
    probs = [p / prob_sum for p in raw_probs]

    merged_probs: Dict[str, float] = {}
    merged_term: Dict[str, bool] = {}
    order: List[str] = []
    for step, prob, term in zip(steps, probs, terminals):
        key = step.strip()
        if not key:
            continue
        if key not in merged_probs:
            order.append(key)
            merged_probs[key] = prob
            merged_term[key] = term
        else:
            merged_probs[key] += prob
            merged_term[key] = merged_term[key] or term

    if not order:
        return [], [], []

    total = sum(merged_probs[k] for k in order) or 1.0
    out_steps = order
    out_priors = [merged_probs[k] / total for k in order]
    out_terms = [merged_term[k] for k in order]
    return out_steps, out_priors, out_terms


class GemmaPolicyValue(nn.Module):
    """Full-parameter `google/gemma-3-1b-it` policy + linear Value Head `V_theta(s) in (0, 1)`."""

    def __init__(
        self,
        model_id: str = DEFAULT_GEMMA_MODEL_ID,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.model_id = model_id
        self.device_str = device
        self.dtype = dtype

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.backbone = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()
        self.backbone.to(device)

        hidden_size = getattr(self.backbone.config, "hidden_size", None)
        if hidden_size is None and hasattr(self.backbone.config, "text_config"):
            hidden_size = self.backbone.config.text_config.hidden_size
        self.hidden_size = int(hidden_size)

        # Linear Value Head initialized to 0 so cold-start sigmoid(0) == 0.5.
        self.value_head = nn.Linear(self.hidden_size, 1, dtype=torch.float32).to(device)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def predict_value(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Predicts scalar win probability `V_theta(s) in (0, 1)` from the last non-pad hidden state.

        Backbone features are detached (`torch.no_grad`) so scalar Value Head BCE updates
        never distort Gemma's token log-probabilities or destabilize GRPO KL.
        """
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            last_hidden = outputs.hidden_states[-1]  # (B, T, H)
            # Index the last non-pad token per sequence (works for both left and right padding).
            if self.tokenizer.padding_side == "left":
                pooled = last_hidden[:, -1, :]
            else:
                last_idx = attention_mask.sum(dim=-1).clamp(min=1) - 1
                pooled = last_hidden[torch.arange(last_hidden.size(0), device=last_hidden.device), last_idx]
        logits = self.value_head(pooled.detach().float()).squeeze(-1)
        return torch.sigmoid(logits)

    @torch.no_grad()
    def expand_steps_batch(
        self,
        paths_batch: List[List[str]],
        num_candidates: int = 4,
        max_step_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        use_value_head: bool = False,
    ) -> List[StepExpansion]:
        """Batched GPU expansion: expands `B` MCTS leaves simultaneously in ONE `generate()` call
        (`B * K` sequences in parallel) and ONE `predict_value()` forward pass."""
        if not paths_batch:
            return []

        self.eval()
        self.tokenizer.padding_side = "left"
        prompts = [build_step_prompt(self.tokenizer, path_steps) for path_steps in paths_batch]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device_str)
        prompt_len = int(inputs["input_ids"].shape[1])

        value_ests: List[Optional[float]] = [None] * len(paths_batch)
        if use_value_head:
            val_tensor = self.predict_value(inputs["input_ids"], inputs["attention_mask"])
            value_ests = [float(v.item()) for v in val_tensor]

        gen_out = self.backbone.generate(
            **inputs,
            max_new_tokens=max_step_tokens,
            num_return_sequences=num_candidates,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else None,
            top_p=top_p if temperature > 0.0 else None,
            stop_strings=["</step>", "</answer>"],
            tokenizer=self.tokenizer,
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )

        # Compute per-token transition log-probs one decode step at a time instead of stacking all
        # `(T, B*K, 262k)` logits into a single ~2 GiB `log_softmax` tensor (125x less peak VRAM,
        # mathematically identical to `compute_transition_scores(..., normalize_logits=True)`).
        gen_tokens = gen_out.sequences[:, prompt_len:]
        n_gen_steps = len(gen_out.scores)
        trans_scores = torch.zeros(
            (gen_tokens.shape[0], n_gen_steps), dtype=torch.float32, device=gen_tokens.device
        )
        for t, step_logits in enumerate(gen_out.scores):
            step_lp = F.log_softmax(step_logits.float(), dim=-1)
            trans_scores[:, t] = step_lp.gather(1, gen_tokens[:, t : t + 1]).squeeze(1)
            del step_lp
        gen_out.scores = None
        eos_ids = set(
            self.tokenizer.eos_token_id
            if isinstance(self.tokenizer.eos_token_id, list)
            else [self.tokenizer.eos_token_id]
        )
        pad_id = self.tokenizer.pad_token_id

        results: List[StepExpansion] = []
        for b in range(len(paths_batch)):
            raw_steps: List[str] = []
            raw_lps: List[float] = []
            raw_terms: List[bool] = []
            leaf_rollout_tokens = 0

            row_start = b * num_candidates
            for offset in range(num_candidates):
                idx = row_start + offset
                gen_ids = gen_out.sequences[idx, prompt_len:].tolist()
                trimmed_ids: List[int] = []
                hit_eos = False
                for tid in gen_ids:
                    if tid in eos_ids:
                        hit_eos = True
                        break
                    if tid == pad_id:
                        break
                    trimmed_ids.append(tid)

                n_toks = len(trimmed_ids)
                leaf_rollout_tokens += n_toks
                if n_toks == 0:
                    continue

                decoded = self.tokenizer.decode(trimmed_ids, skip_special_tokens=True).strip()
                prefilled_step = len(paths_batch[b]) == 1
                if prefilled_step:
                    full_step = f"<step>{decoded}"
                    if "</step>" not in full_step.lower() and "</answer>" not in full_step.lower():
                        full_step = f"{full_step}</step>"
                else:
                    full_step = decoded

                lp_slice = trans_scores[idx, :n_toks]
                finite_mask = torch.isfinite(lp_slice)
                avg_lp = float(lp_slice[finite_mask].mean().item()) if finite_mask.any() else -5.0

                raw_steps.append(full_step)
                raw_lps.append(avg_lp)
                raw_terms.append(is_terminal_step(full_step, hit_eos))

            steps, priors, terminals = merge_duplicate_candidates(raw_steps, raw_lps, raw_terms)
            results.append(
                StepExpansion(
                    steps=steps,
                    priors=priors,
                    terminals=terminals,
                    value_estimate=value_ests[b],
                    rollout_tokens=leaf_rollout_tokens,
                )
            )

        return results

    @torch.no_grad()
    def expand_step(
        self,
        path_steps: List[str],
        num_candidates: int = 4,
        max_step_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        use_value_head: bool = False,
    ) -> StepExpansion:
        """Single-leaf convenience wrapper around `expand_steps_batch`."""
        return self.expand_steps_batch(
            [path_steps],
            num_candidates=num_candidates,
            max_step_tokens=max_step_tokens,
            temperature=temperature,
            top_p=top_p,
            use_value_head=use_value_head,
        )[0]

    def save_checkpoint(self, save_dir: Path) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        torch.save(self.value_head.state_dict(), save_dir / "value_head.pt")

    def load_value_head(self, save_dir: Path) -> None:
        vh_path = save_dir / "value_head.pt"
        if vh_path.exists():
            self.value_head.load_state_dict(torch.load(vh_path, map_location=self.device_str, weights_only=True))
