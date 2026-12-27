"""Malba-RL-v5 + SymPy leaf verifier for Stage 2 MCTS (`Gemma-3-1B-Malba`).

Takes a completed natural-language reasoning trajectory from `malba_mcts.MctsTree`,
strips `<step>`/`</step>` and `<answer>...</answer>` tags (plus any `Final Answer:` or
`####` tail so Malba sees pure informal CoT matching our `STRIP_ANSWER=1` validation),
runs fused `malba-RL-v5` (`4.5 ms` TTFT, `285 tok/s`) with `SympyRewardFn` (AST +
metamorphic input-perturbation), and returns a scalar MCTS leaf reward `z in [0, 1]`.

Scoring modes:
  - Training mode (`expected_answer` provided):
      * 1.0  -> Gemma's claimed answer matches `expected_answer` AND Malba+SymPy faithfully
                computes `expected_answer` (double-verified reasoning + answer).
      * 0.25 -> Gemma's claimed answer matches `expected_answer`, but Malba+SymPy failed or
                disagreed (partial credit; prefers formally verifiable reasoning).
      * 0.0  -> Gemma's claimed answer is wrong or missing.
  - Test-time mode (`expected_answer is None`, e.g. ENEM / FUVEST / UNICAMP):
      * 1.0  -> Malba+SymPy faithfully computes a number matching Gemma's claimed answer.
      * 0.0  -> disagreement, missing answer, or failed/unfaithful SymPy execution.
"""
import json
import math
import re
from pathlib import Path
from typing import Callable, List, Optional

import torch
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from ..models.transformer import Transformer
from ..preprocessing.prepare_gemma_dataset import extract_last_boxed, parse_numeric_latex
from ..rewards.sympy_execution import (
    ABS_TOL,
    REL_TOL,
    SympyRewardFn,
    _parse_last_number,
    is_computed_answer,
    is_input_dependent,
    run_sympy_completion,
)

DEFAULT_MALBA_CHECKPOINT = Path("models/grpo/formalizer_v6/best_model.pt")
TOKENIZER_PATH = Path("data/vocab/tokenizer_vocab.json")
VOCAB_METADATA_PATH = Path("data/corpus/metadata.json")
EOS_TOKEN = "<|endoftext|>"
N_EMBEDDINGS, N_HEADS, N_LAYER = 912, 12, 12

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", flags=re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(r"(?:Final\s+)?Answer\s*:\s*([^\n]+)", flags=re.IGNORECASE)
_HASH_ANSWER_RE = re.compile(r"####\s*([^\n]+)")
_STEP_TAG_RE = re.compile(r"</?step>", flags=re.IGNORECASE)
_TRAILING_ANS_RE = re.compile(
    r"(?:<answer>.*?</answer>|(?:Final\s+)?Answer\s*:.*|####.*|The\s+answer\s+is\s*:.*)$",
    flags=re.DOTALL | re.IGNORECASE,
)


def extract_claimed_answer(solution_text: str) -> Optional[float]:
    """Parses Gemma's claimed numeric final answer from `<answer>...</answer>`,
    `Final Answer: ...`, `\\boxed{...}`, or `#### ...`."""
    if not solution_text:
        return None

    for pattern in (_ANSWER_TAG_RE, _FINAL_ANSWER_RE, _HASH_ANSWER_RE):
        matches = pattern.findall(solution_text)
        if matches:
            val = parse_numeric_latex(matches[-1])
            if val is not None:
                return val

    boxed = extract_last_boxed(solution_text)
    if boxed is not None:
        return parse_numeric_latex(boxed)

    return None


def strip_reasoning_tags(solution_text: str) -> str:
    """Removes `<step>`/`</step>` wrappers and trailing answer tags so Malba sees clean CoT prose."""
    text = _STEP_TAG_RE.sub("", solution_text or "")
    text = _TRAILING_ANS_RE.sub("", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def _numbers_match(a: Optional[float], b: Optional[float]) -> bool:
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _majority_faithful_prediction(predictions: List[float]) -> Optional[float]:
    """Returns the consensus numeric prediction across `k` faithful SymPy runs (within tolerance)."""
    if not predictions:
        return None
    # Bucket close floats together so e.g. 13.0 and 13.0000001 vote together.
    buckets: List[List[float]] = []
    for val in predictions:
        placed = False
        for bucket in buckets:
            if _numbers_match(val, bucket[0]):
                bucket.append(val)
                placed = True
                break
        if not placed:
            buckets.append([val])
    best_bucket = max(buckets, key=len)
    return sum(best_bucket) / len(best_bucket)


class VerificationResult(BaseModel):
    reward: float
    claimed_answer: Optional[float] = None
    malba_prediction: Optional[float] = None
    expected_answer: Optional[float] = None
    gemma_correct: Optional[bool] = None
    malba_faithful: bool = False
    malba_agrees: bool = False
    sympy_codes: List[str] = Field(default_factory=list)


def score_verification(
    solution_text: str,
    sympy_codes: List[str],
    expected_answer: Optional[float] = None,
    reward_fn: Optional[SympyRewardFn] = None,
    partial_credit: float = 0.25,
) -> VerificationResult:
    """Pure scoring logic decoupled from GPU generation for easy unit testing.

    Evaluates EVERY candidate SymPy completion for execution, AST computation, and
    metamorphic input-dependence first, then takes the majority consensus across all
    faithful predictions so a single outlier cannot override a faithful majority.
    """
    _ = reward_fn  # kept for backwards compatibility
    claimed = extract_claimed_answer(solution_text)

    faithful_preds: List[float] = []
    for code in sympy_codes:
        exec_res = run_sympy_completion(code)
        if not exec_res.ran:
            continue
        if not is_computed_answer(code):
            continue
        pred = _parse_last_number(exec_res.stdout)
        if pred is None:
            continue
        if is_input_dependent(code, pred):
            faithful_preds.append(float(pred))

    malba_pred = _majority_faithful_prediction(faithful_preds)
    malba_faithful = len(faithful_preds) > 0

    if expected_answer is not None:
        gemma_ok = _numbers_match(claimed, expected_answer)
        # True pass@k during training: if ANY faithful, answer-stripped SymPy formalization
        # out of k samples computes `expected_answer`, the reasoning is symbolically verified.
        matched_preds = [p for p in faithful_preds if _numbers_match(p, expected_answer)]
        malba_ok = len(matched_preds) > 0
        reported_pred = matched_preds[0] if malba_ok else malba_pred
        if gemma_ok and malba_ok:
            reward = 1.0
        elif gemma_ok:
            reward = partial_credit
        else:
            reward = 0.0
        return VerificationResult(
            reward=reward,
            claimed_answer=claimed,
            malba_prediction=reported_pred,
            expected_answer=expected_answer,
            gemma_correct=gemma_ok,
            malba_faithful=malba_faithful,
            malba_agrees=malba_ok,
            sympy_codes=sympy_codes,
        )

    # Test-time neuro-symbolic agreement mode (no ground truth available)
    agrees = malba_faithful and _numbers_match(malba_pred, claimed)
    return VerificationResult(
        reward=1.0 if agrees else 0.0,
        claimed_answer=claimed,
        malba_prediction=malba_pred,
        expected_answer=None,
        gemma_correct=None,
        malba_faithful=malba_faithful,
        malba_agrees=agrees,
        sympy_codes=sympy_codes,
    )


class MalbaVerifier:
    """Loads fused `Malba-RL-v5` (`4.5 ms` TTFT) to verify MCTS terminal trajectories."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_MALBA_CHECKPOINT,
        device: str = "cuda",
        max_new_tokens: int = 768,
        num_samples: int = 8,
        partial_credit: float = 0.25,
        generate_fn: Optional[Callable[[str, int], List[str]]] = None,
    ):
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.num_samples = num_samples
        self.partial_credit = partial_credit
        self.reward_fn = SympyRewardFn()
        self._custom_generate_fn = generate_fn

        if generate_fn is None:
            vocab_cfg = json.loads(VOCAB_METADATA_PATH.read_bytes())
            self.vocab_size = vocab_cfg["vocab_size"]
            self.context_size = vocab_cfg["context_size"]
            self.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
            self.eos_token_id = self.tokenizer.token_to_id(EOS_TOKEN)

            model = Transformer(
                vocab_size=self.vocab_size,
                emb_dim=N_EMBEDDINGS,
                context_size=self.context_size,
                n_heads=N_HEADS,
                n_layers=N_LAYER,
            )
            state = torch.load(checkpoint_path, map_location=device, weights_only=False)
            sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
            model.load_state_dict(sd)
            model.to(device)
            model.eval()
            model.fuse_attention()
            self.model = model
        else:
            self.model = None

    @torch.no_grad()
    def _generate_sympy(self, clean_cot: str, num_samples: int) -> List[str]:
        if self._custom_generate_fn is not None:
            return self._custom_generate_fn(clean_cot, num_samples)

        prompt_text = f"<|bos|> <|user|> {clean_cot} <|assistant|>"
        ids = self.tokenizer.encode(prompt_text).ids
        min_gen = min(self.max_new_tokens, self.context_size // 2)
        max_prompt = self.context_size - min_gen
        if len(ids) > max_prompt:
            ids = ids[-max_prompt:]
        prompt_len = len(ids)
        allowed_new = min(self.max_new_tokens, self.context_size - prompt_len)

        prompt_ids = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0).repeat(num_samples, 1)
        temp = 0.0 if num_samples == 1 else 0.7
        top_p = None if num_samples == 1 else 0.9
        device_type = self.device.split(":")[0]

        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            sequences, _ = self.model.generate(
                prompt_ids,
                allowed_new,
                top_p=top_p,
                temperature=temp,
                eos_token_id=self.eos_token_id,
            )

        codes: List[str] = []
        for idx in range(num_samples):
            gen_part = sequences[idx, prompt_len:]
            is_eos = gen_part == self.eos_token_id
            end_idx = int(is_eos.float().argmax().item()) if is_eos.any() else int(gen_part.shape[0])
            codes.append(self.tokenizer.decode(gen_part[:end_idx].tolist()))
        return codes

    def verify_solution(
        self,
        solution_text: str,
        expected_answer: Optional[float] = None,
        num_samples: Optional[int] = None,
    ) -> VerificationResult:
        k = num_samples if num_samples is not None else self.num_samples
        clean_cot = strip_reasoning_tags(solution_text)
        sympy_codes = self._generate_sympy(clean_cot, k)
        return score_verification(
            solution_text=solution_text,
            sympy_codes=sympy_codes,
            expected_answer=expected_answer,
            reward_fn=self.reward_fn,
            partial_credit=self.partial_credit,
        )
