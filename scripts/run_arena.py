"""Formalization Arena: evaluates local Formalizer checkpoints and open-weight HF models
on the exact same reserved holdout using SympyRewardFn (AST + metamorphic perturbation),
logging quality, GSM8K/MATH splits, pass@1 / pass@k, TTFT, tokens/sec, and FLOPs to MLflow.

Usage:
    # Run the full arena (pass@1 greedy on all 2,000 holdout rows)
    python -m scripts.run_arena

    # Quick smoke test on 10 rows with a subset of models
    python -m scripts.run_arena --models grpo_v5 gemma_3_270m qwen25_coder_0.5b --limit 10

    # Pass@8 evaluation on 250 holdout rows
    python -m scripts.run_arena --num-samples 8 --limit 250

    # Strip `#### / The answer is:` tail (MCTS deployment test)
    python -m scripts.run_arena --models grpo_v5 gemma_3_1b --strip-answer --limit 250
"""
import argparse
import gc
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

from scripts.run_benchmark import (
    DEFAULT_MAX_NEW_TOKENS,
    GenerationResult,
    HoldoutRow,
    evaluate_generator,
    load_holdout,
    resolve_sampling_params,
    run_benchmark,
    sync_device,
)
from src.utils.logger import get_logger

_logger = get_logger("run_arena")

ARENA_EXPERIMENT_NAME = "Formalization_Arena"
ARENA_SUMMARY_PATH = Path("output/arena_summary.json")

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = (
    "You are a mathematical formalizer. Given an informal math solution, translate its "
    "reasoning into a self-contained Python script using `sympy as sp` that computes the "
    "final numeric answer symbolically from the problem's inputs and prints ONLY the final "
    "numeric result via `print(...)`. Do not hardcode the final answer; compute it from the "
    "problem's variables/equations. Output ONLY Python code with no explanation."
)

# 2-shot demonstrations: one multi-step symbolic substitution, one sp.Eq + sp.solve.
_FEW_SHOT_MESSAGES = [
    {
        "role": "user",
        "content": (
            "If each energy drink has 120 mg of caffeine and Brandy drinks 4 of them, then "
            "Brandy consumes 120 * 4 = 480 mg of caffeine.\n"
            "The maximum safe amount is 500 mg, so Brandy can consume 500 - 480 = 20 mg more.\n"
            "#### 20\nThe answer is: 20"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "import sympy as sp\n\n"
            "caffeine_per_drink_val = 120\n"
            "num_drinks_val = 4\n"
            "max_caffeine_val = 500\n\n"
            "caffeine_per_drink, num_drinks, max_caffeine = sp.symbols("
            "'caffeine_per_drink num_drinks max_caffeine')\n"
            "remaining = max_caffeine - caffeine_per_drink * num_drinks\n"
            "answer = remaining.subs({\n"
            "    caffeine_per_drink: caffeine_per_drink_val,\n"
            "    num_drinks: num_drinks_val,\n"
            "    max_caffeine: max_caffeine_val,\n"
            "})\n"
            "print(answer)"
        ),
    },
    {
        "role": "user",
        "content": (
            "We are given that 2x - 5 = 11.\n"
            "Adding 5 to both sides gives 2x = 16, so x = 8.\n"
            "#### 8\nThe answer is: 8"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "import sympy as sp\n\n"
            "x = sp.symbols('x')\n"
            "equation = sp.Eq(2 * x - 5, 11)\n"
            "solution = sp.solve(equation, x)\n"
            "answer = solution[0]\n"
            "print(answer)"
        ),
    },
]


@dataclass(frozen=True)
class ArenaModelSpec:
    name: str
    backend: str  # "local" or "hf"
    target: str   # local checkpoint path or Hugging Face repo ID (or PEFT adapter ID if base_model is set)
    prompt_style: str = "chat"  # "chat" (2-shot chat template) or "sympy_mistral" (raw Question/Answer)
    base_model: Optional[str] = None    # set when `target` is a PEFT/LoRA adapter
    tokenizer_id: Optional[str] = None  # optional separate tokenizer repo (e.g. tfshaman/SymPy-Mistral-tokenizer)


ARENA_MODELS: Dict[str, ArenaModelSpec] = {
    # --- Local 178M Formalizer ablation ladder ---
    "sft_v3": ArenaModelSpec("sft_v3", "local", "models/sft/formalizer_v3/final_model.pt"),
    "grpo_v4": ArenaModelSpec("grpo_v4", "local", "models/grpo/formalizer_v4/best_model.pt"),
    "grpo_v5": ArenaModelSpec("grpo_v5", "local", "models/grpo/formalizer_v5/best_model.pt"),
    # --- Open-weight HF baselines (small -> 7B) ---
    "gemma_3_270m": ArenaModelSpec("gemma_3_270m", "hf", "google/gemma-3-270m-it", "chat"),
    "qwen25_coder_0.5b": ArenaModelSpec("qwen25_coder_0.5b", "hf", "Qwen/Qwen2.5-Coder-0.5B-Instruct", "chat"),
    "gemma_3_1b": ArenaModelSpec("gemma_3_1b", "hf", "google/gemma-3-1b-it", "chat"),
    "qwen25_math_1.5b": ArenaModelSpec("qwen25_math_1.5b", "hf", "Qwen/Qwen2.5-Math-1.5B-Instruct", "chat"),
    "qwen25_coder_7b": ArenaModelSpec("qwen25_coder_7b", "hf", "Qwen/Qwen2.5-Coder-7B-Instruct", "chat"),
    "sympy_mistral": ArenaModelSpec(
        "sympy_mistral",
        "hf",
        "tfshaman/SymPy-Mistral",
        "sympy_mistral",
        base_model="meta-math/MetaMath-Mistral-7B",
        tokenizer_id="tfshaman/SymPy-Mistral-tokenizer",
    ),
}


def extract_python_code(text: str) -> str:
    """Strips markdown ```python ... ``` fences if present; otherwise returns raw text."""
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def format_hf_prompt(tokenizer, prompt_input: str, prompt_style: str) -> str:
    if prompt_style == "sympy_mistral":
        # Native prompt format from tfshaman/SymPy-Mistral's Hugging Face model card.
        return f"Question {prompt_input}\n\nAnswer: "

    messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + _FEW_SHOT_MESSAGES + [
        {"role": "user", "content": prompt_input}
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Some chat templates (e.g. older Gemma variants) disallow a separate system role;
            # fold the system instruction into the first user turn instead.
            folded = list(_FEW_SHOT_MESSAGES)
            folded[0] = {
                "role": "user",
                "content": f"{_SYSTEM_PROMPT}\n\n{folded[0]['content']}",
            }
            folded.append({"role": "user", "content": prompt_input})
            return tokenizer.apply_chat_template(folded, tokenize=False, add_generation_prompt=True)

    # Fallback plain-text few-shot format if a tokenizer ships without a chat_template.
    parts = [_SYSTEM_PROMPT]
    for m in _FEW_SHOT_MESSAGES:
        tag = "Solution" if m["role"] == "user" else "SymPy Code"
        parts.append(f"{tag}:\n{m['content']}")
    parts.append(f"Solution:\n{prompt_input}\nSymPy Code:\n")
    return "\n\n".join(parts)


class _TimingStreamer(BaseStreamer):
    """Lightweight HF streamer that records CUDA-synchronized Time To First Token (TTFT)."""

    def __init__(self, device: str):
        self.device = device
        self.calls = 0
        self.first_token_time: Optional[float] = None

    def put(self, value) -> None:
        self.calls += 1
        # HF generate() calls put(input_ids) once for the prompt, then put(next_tokens) per step.
        if self.calls == 2 and self.first_token_time is None:
            sync_device(self.device)
            self.first_token_time = time.perf_counter()

    def end(self) -> None:
        pass


def run_hf_model(
    spec: ArenaModelSpec,
    rows: List[HoldoutRow],
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float],
    strip_answer: bool,
    device: str,
    experiment_name: str,
    load_in_4bit: bool = False,
) -> Dict[str, float]:
    _logger.info(f"Loading HF model {spec.target} (4bit={load_in_4bit})...")
    tok_repo = spec.tokenizer_id or spec.base_model or spec.target
    tok_kwargs = {"use_fast": False} if spec.tokenizer_id else {}
    tokenizer = AutoTokenizer.from_pretrained(tok_repo, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, object] = {"dtype": torch.bfloat16}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        load_kwargs["device_map"] = "auto"

    model_repo = spec.base_model or spec.target
    model = AutoModelForCausalLM.from_pretrained(model_repo, **load_kwargs)
    if spec.base_model is not None:
        # PEFT / LoRA adapter (e.g. tfshaman/SymPy-Mistral on meta-math/MetaMath-Mistral-7B).
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError(
                f"{spec.target} is a PEFT LoRA adapter — install `peft` (e.g. `uv pip install peft`)."
            ) from exc
        if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(model, spec.target)

    if not load_in_4bit:
        model = model.to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    input_device = next(model.parameters()).device

    try:
        # Warmup pass so CUDA kernel compilation / allocator init doesn't distort prompt #0 TTFT.
        if rows:
            warm_text = format_hf_prompt(tokenizer, rows[0].prompt_input, spec.prompt_style)
            warm_inputs = tokenizer(warm_text, return_tensors="pt").to(input_device)
            with torch.no_grad():
                model.generate(**warm_inputs, max_new_tokens=2, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            sync_device(device)

        def _gen(prompt_input: str) -> GenerationResult:
            formatted = format_hf_prompt(tokenizer, prompt_input, spec.prompt_style)
            inputs = tokenizer(formatted, return_tensors="pt").to(input_device)
            prompt_len = int(inputs["input_ids"].shape[1])

            streamer = _TimingStreamer(device=device)
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "num_return_sequences": num_samples,
                "pad_token_id": tokenizer.pad_token_id,
                "use_cache": True,
                "streamer": streamer,
            }
            if temperature == 0.0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                if top_p is not None:
                    gen_kwargs["top_p"] = top_p

            sync_device(device)
            t_start = time.perf_counter()
            with torch.no_grad():
                sequences = model.generate(**inputs, **gen_kwargs)
            sync_device(device)
            t_end = time.perf_counter()

            total_sec = max(t_end - t_start, 1e-9)
            ttft_sec = max(
                (streamer.first_token_time - t_start) if streamer.first_token_time is not None else total_sec,
                1e-9,
            )

            completions: List[str] = []
            gen_token_counts: List[int] = []
            eos_ids = set(
                tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, list) else [tokenizer.eos_token_id]
            )
            pad_id = tokenizer.pad_token_id

            for sample_idx in range(num_samples):
                gen_ids = sequences[sample_idx, prompt_len:].tolist()
                # Trim trailing pad/EOS tokens so gen_token_counts reflects true generated length.
                trimmed = []
                for tid in gen_ids:
                    if tid in eos_ids or tid == pad_id:
                        break
                    trimmed.append(tid)
                completions.append(tokenizer.decode(trimmed, skip_special_tokens=True))
                gen_token_counts.append(len(trimmed))

            return GenerationResult(
                completions=completions,
                gen_token_counts=gen_token_counts,
                ttft_sec=ttft_sec,
                total_sec=total_sec,
            )

        metrics, _ = evaluate_generator(
            rows=rows,
            generate_fn=_gen,
            run_name=spec.name,
            num_params=num_params,
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            experiment_name=experiment_name,
            extra_params={
                "backend": "hf",
                "hf_repo_id": spec.target,
                "prompt_style": spec.prompt_style,
                "load_in_4bit": load_in_4bit,
                "strip_answer": strip_answer,
            },
            postprocess_fn=extract_python_code,
        )
        return metrics
    finally:
        del model
        del tokenizer
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _format_leaderboard(results: Dict[str, Dict[str, float]], num_samples: int) -> str:
    pass_k_hdr = f" | {'pass@' + str(num_samples):>7}" if num_samples > 1 else ""
    header = (
        f"{'Model':<18} | {'Params':>7} | {'Exec':>6} | {'Pass@1':>6}{pass_k_hdr} | "
        f"{'GSM8K':>6} | {'MATH':>6} | {'TTFT':>7} | {'Tok/s':>6} | {'DecT/s':>6} | {'GFLOPs':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    sorted_items = sorted(results.items(), key=lambda kv: kv[1].get("pass_at_1", 0.0), reverse=True)
    for name, m in sorted_items:
        params_m = m.get("num_params", 0.0) / 1e6
        params_str = f"{params_m / 1000:.2f}B" if params_m >= 1000 else f"{params_m:.0f}M"
        pass_k_col = f" | {m.get(f'pass_at_{num_samples}', 0.0) * 100:6.1f}%" if num_samples > 1 else ""
        lines.append(
            f"{name:<18} | {params_str:>7} | {m.get('execute_rate', 0.0) * 100:5.1f}% | "
            f"{m.get('pass_at_1', 0.0) * 100:5.1f}%{pass_k_col} | "
            f"{m.get('gsm8k_pass_at_1', 0.0) * 100:5.1f}% | {m.get('math_pass_at_1', 0.0) * 100:5.1f}% | "
            f"{m.get('ttft_ms', 0.0):5.1f}ms | {m.get('tokens_per_sec', 0.0):6.1f} | "
            f"{m.get('decode_tokens_per_sec', 0.0):6.1f} | {m.get('approx_gflops_per_completion', 0.0):7.1f}"
        )
    return "\n".join(lines)


def run_arena(
    model_names: List[str],
    limit: Optional[int] = None,
    num_samples: int = 1,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    strip_answer: bool = False,
    device: str = "cuda",
    experiment_name: str = ARENA_EXPERIMENT_NAME,
    load_in_4bit: bool = False,
) -> Dict[str, Dict[str, float]]:
    resolved_temp, resolved_top_p = resolve_sampling_params(num_samples, temperature, top_p)
    rows = load_holdout(limit=limit, strip_answer=strip_answer)

    results: Dict[str, Dict[str, float]] = {}
    for name in model_names:
        if name not in ARENA_MODELS:
            raise ValueError(f"Unknown model {name!r}. Available: {list(ARENA_MODELS.keys())}")
        spec = ARENA_MODELS[name]
        try:
            if spec.backend == "local":
                ckpt = Path(spec.target)
                if not ckpt.exists():
                    _logger.warning(f"Skipping {name}: checkpoint not found at {ckpt}")
                    continue
                results[name] = run_benchmark(
                    checkpoint_path=ckpt,
                    limit=limit,
                    max_new_tokens=max_new_tokens,
                    top_p=resolved_top_p,
                    temperature=resolved_temp,
                    num_samples=num_samples,
                    strip_answer=strip_answer,
                    device=device,
                    experiment_name=experiment_name,
                    run_name=spec.name,
                )
            else:
                results[name] = run_hf_model(
                    spec=spec,
                    rows=rows,
                    num_samples=num_samples,
                    max_new_tokens=max_new_tokens,
                    temperature=resolved_temp,
                    top_p=resolved_top_p,
                    strip_answer=strip_answer,
                    device=device,
                    experiment_name=experiment_name,
                    load_in_4bit=load_in_4bit,
                )
        except Exception as exc:
            _logger.error(f"Model {name} ({spec.target}) failed: {type(exc).__name__}: {exc}")
            continue

    if results:
        leaderboard = _format_leaderboard(results, num_samples=num_samples)
        _logger.info("\n=== Formalization Arena Leaderboard ===\n" + leaderboard)
        ARENA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        ARENA_SUMMARY_PATH.write_text(json.dumps(results, indent=2))
        _logger.info(f"Saved consolidated summary to {ARENA_SUMMARY_PATH}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Formalization Arena across local and HF models")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ARENA_MODELS.keys()),
        help=f"Models to evaluate. Choices: {list(ARENA_MODELS.keys())}",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N holdout rows")
    parser.add_argument("--num-samples", type=int, default=1, help="Completions per prompt (1=pass@1, 8=pass@8)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=None, help="Default: 0.0 for k=1, 0.7 for k>1")
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--strip-answer", action="store_true", help="Strip #### / The answer is: tail from prompts")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load HF models in 4-bit NF4 quantization")
    parser.add_argument("--experiment", type=str, default=ARENA_EXPERIMENT_NAME)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_arena(
        model_names=args.models,
        limit=args.limit,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        strip_answer=args.strip_answer,
        device=args.device,
        experiment_name=args.experiment,
        load_in_4bit=args.load_in_4bit,
    )
