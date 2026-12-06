"""Evaluates a Formalizer checkpoint against the reserved benchmark holdout.

Works against any checkpoint (SFT or GRPO) — architecture is the same, only the
weights differ. Runs greedy decoding by default (num_samples=1, temperature=0.0)
for reproducible pass@1, or batched sampling (--num-samples 8) for pass@k.

Also exposes the shared holdout loader, SympyRewardFn scorer, stratified GSM8K/MATH
aggregator, timing/FLOPs accounting, and MLflow logger reused by scripts/run_arena.py
so every model in the Formalization Arena is evaluated identically.

Usage:
    python -m scripts.run_benchmark --checkpoint models/grpo/formalizer_v5/best_model.pt
    python -m scripts.run_benchmark --checkpoint models/grpo/formalizer_v5/best_model.pt --num-samples 8 --limit 250
"""
import argparse
import glob
import json
import re
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import mlflow
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch
from tokenizers import Tokenizer

from src.models.transformer import Transformer
from src.rewards.sympy_execution import SympyRewardFn
from src.utils.logger import get_logger

_logger = get_logger("run_benchmark")

TOKENIZER_PATH = "data/vocab/tokenizer_vocab.json"
VOCAB_METADATA_PATH = "data/corpus/metadata.json"
CORPUS_PATH = "data/posttraining/metamath_sympy"
HOLDOUT_INDICES_PATH = Path("data/posttraining/metamath_sympy/benchmark/holdout_indices.npy")

EOS_TOKEN = "<|endoftext|>"
# Same rationale as GRPO's rollout budget (scripts/train_grpo.py): measured against the
# actual corpus, completion lengths are median 346 / p95 647 / max 1094 tokens.
DEFAULT_MAX_NEW_TOKENS = 768
N_EMBEDDINGS, N_HEADS, N_LAYER = 912, 12, 12  # matches every other script in this repo

_ANSWER_TAIL_RE = re.compile(r"\n(?:####.*|The answer is:.*)$", flags=re.DOTALL)


@dataclass
class HoldoutRow:
    row_id: int
    raw_answer: str
    prompt_input: str
    code_output: float
    is_math_style: bool


@dataclass
class GenerationResult:
    completions: List[str]
    gen_token_counts: List[int]
    ttft_sec: float
    total_sec: float


def sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def is_math_style_prompt(answer_text: str) -> bool:
    """In metamath_sympy_v1, GSM8K-derived solutions end with `#### <ans>` whereas
    MATH-derived solutions use LaTeX `\\boxed{...}` without `####`.
    """
    return "####" not in answer_text


def strip_answer_tail(answer_text: str) -> str:
    """Removes the `#### <ans>\\nThe answer is: <ans>` suffix for MCTS-style evaluation."""
    return _ANSWER_TAIL_RE.sub("", answer_text).rstrip()


def load_holdout(
    limit: Optional[int] = None,
    strip_answer: bool = False,
    holdout_indices_path: Path = HOLDOUT_INDICES_PATH,
    corpus_path: str = CORPUS_PATH,
) -> List[HoldoutRow]:
    if not holdout_indices_path.exists():
        raise FileNotFoundError(
            f"{holdout_indices_path} not found — run `python -m src.preprocessing.split_dataset` first."
        )

    file_list = glob.glob(f"{corpus_path}/*.parquet", recursive=True)
    table = ds.dataset(file_list, format="parquet").to_table()
    idx = np.load(holdout_indices_path)
    if limit is not None:
        idx = idx[:limit]
    table = pc.take(table, idx)

    rows: List[HoldoutRow] = []
    for i in range(table.num_rows):
        raw_answer = table["answer"][i].as_py()
        code_output = float(table["code_output"][i].as_py())
        prompt_input = strip_answer_tail(raw_answer) if strip_answer else raw_answer
        rows.append(
            HoldoutRow(
                row_id=int(idx[i]),
                raw_answer=raw_answer,
                prompt_input=prompt_input,
                code_output=code_output,
                is_math_style=is_math_style_prompt(raw_answer),
            )
        )
    return rows


def load_model(checkpoint_path: Path, vocab_size: int, context_size: int, device: str) -> Transformer:
    model = Transformer(
        vocab_size=vocab_size,
        emb_dim=N_EMBEDDINGS,
        context_size=context_size,
        n_heads=N_HEADS,
        n_layers=N_LAYER,
    )
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    model.fuse_attention()
    return model


@torch.no_grad()
def generate_completions(
    model: Transformer,
    tokenizer: Tokenizer,
    eos_token_id: int,
    prompt_text: str,
    max_new_tokens: int,
    context_size: int,
    device: str,
    top_p: Optional[float],
    temperature: float,
    num_samples: int = 1,
) -> GenerationResult:
    """Generates `num_samples` completions in one batched KV-cached pass with TTFT & TPS timing."""
    ids = tokenizer.encode(prompt_text).ids
    # Reserve at least half the context (or max_new_tokens if smaller) for generation
    # instead of hard-capping prompts at context_size - max_new_tokens (256), then give
    # generation whatever context remains up to max_new_tokens.
    min_gen_tokens = min(max_new_tokens, context_size // 2)
    max_prompt_len = context_size - min_gen_tokens
    if len(ids) > max_prompt_len:
        ids = ids[-max_prompt_len:]
    prompt_len = len(ids)
    allowed_new_tokens = min(max_new_tokens, context_size - prompt_len)

    prompt_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).repeat(num_samples, 1)
    device_type = device.split(":")[0]

    first_token_time: List[Optional[float]] = [None]

    def _on_first_token() -> None:
        sync_device(device)
        first_token_time[0] = time.perf_counter()

    sync_device(device)
    t_start = time.perf_counter()
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        sequences, _ = model.generate(
            prompt_ids,
            allowed_new_tokens,
            top_p=top_p,
            temperature=temperature,
            eos_token_id=eos_token_id,
            on_first_token=_on_first_token,
        )
    sync_device(device)
    t_end = time.perf_counter()

    total_sec = max(t_end - t_start, 1e-9)
    ttft_sec = max((first_token_time[0] - t_start) if first_token_time[0] is not None else total_sec, 1e-9)

    completions: List[str] = []
    gen_token_counts: List[int] = []
    for sample_idx in range(num_samples):
        gen_part = sequences[sample_idx, prompt_len:]
        is_eos = gen_part == eos_token_id
        first_eos_idx = int(is_eos.float().argmax().item()) if is_eos.any() else int(gen_part.shape[0])
        completion_ids = gen_part[:first_eos_idx].tolist()
        completions.append(tokenizer.decode(completion_ids))
        gen_token_counts.append(len(completion_ids))

    return GenerationResult(
        completions=completions,
        gen_token_counts=gen_token_counts,
        ttft_sec=ttft_sec,
        total_sec=total_sec,
    )


def compute_metrics(
    df: pd.DataFrame,
    prompt_timings: List[Dict[str, float]],
    num_params: int,
    num_samples: int,
) -> Dict[str, float]:
    """Aggregates overall + GSM8K/MATH stratified quality metrics and speed/FLOPs stats."""
    def _slice_metrics(sub: pd.DataFrame, prefix: str = "") -> Dict[str, float]:
        if sub.empty:
            return {}
        out = {
            f"{prefix}execute_rate": float(sub["executes"].mean()),
            f"{prefix}computed_rate": float(sub["computed"].mean()),
            f"{prefix}accuracy": float(sub["correct"].mean()),
            f"{prefix}pass_at_1": float(sub["correct"].mean()),
            f"{prefix}mean_reward": float(sub["reward"].mean()),
        }
        faithful_vals = sub["faithful"].dropna()
        out[f"{prefix}faithful_rate"] = float(faithful_vals.mean()) if len(faithful_vals) > 0 else 0.0
        if num_samples > 1:
            per_prompt_pass = sub.groupby("row")["correct"].any()
            out[f"{prefix}pass_at_{num_samples}"] = float(per_prompt_pass.mean())
        return out

    metrics: Dict[str, float] = {}
    metrics.update(_slice_metrics(df, prefix=""))
    metrics.update(_slice_metrics(df[~df["is_math_style"]], prefix="gsm8k_"))
    metrics.update(_slice_metrics(df[df["is_math_style"]], prefix="math_"))

    total_tokens = sum(t["total_gen_tokens"] for t in prompt_timings)
    total_sec = sum(t["total_sec"] for t in prompt_timings)
    total_decode_tokens = sum(max(t["total_gen_tokens"] - num_samples, 0) for t in prompt_timings)
    total_decode_sec = sum(max(t["total_sec"] - t["ttft_sec"], 0.0) for t in prompt_timings)

    avg_gen_tokens = float(df["gen_tokens"].mean()) if len(df) > 0 else 0.0
    ttft_ms = float(np.mean([t["ttft_sec"] * 1000.0 for t in prompt_timings])) if prompt_timings else 0.0
    ms_per_prompt = float(np.mean([t["total_sec"] * 1000.0 for t in prompt_timings])) if prompt_timings else 0.0
    tokens_per_sec = total_tokens / max(total_sec, 1e-9)
    decode_tokens_per_sec = total_decode_tokens / max(total_decode_sec, 1e-9) if total_decode_sec > 0 else 0.0
    # Dense transformer inference FLOPs approximation: ~2 * N_params per generated token.
    approx_gflops_per_completion = (2.0 * num_params * avg_gen_tokens) / 1e9

    metrics.update({
        "num_params": float(num_params),
        "avg_gen_tokens": avg_gen_tokens,
        "ttft_ms": ttft_ms,
        "ms_per_prompt": ms_per_prompt,
        "tokens_per_sec": float(tokens_per_sec),
        "decode_tokens_per_sec": float(decode_tokens_per_sec),
        "approx_gflops_per_completion": float(approx_gflops_per_completion),
    })
    return metrics


def evaluate_generator(
    rows: List[HoldoutRow],
    generate_fn: Callable[[str], GenerationResult],
    run_name: str,
    num_params: int,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float],
    experiment_name: str = "Formalizer_Benchmark",
    extra_params: Optional[Dict[str, object]] = None,
    postprocess_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Runs any model generator over `rows`, scores with SympyRewardFn, and logs to MLflow."""
    reward_fn = SympyRewardFn()
    records = []
    prompt_timings: List[Dict[str, float]] = []

    n_math = sum(1 for r in rows if r.is_math_style)
    _logger.info(
        f"Evaluating {run_name} ({num_params / 1e6:.1f}M params) on {len(rows):,} holdout rows "
        f"(GSM8K: {len(rows) - n_math}, MATH: {n_math}, k={num_samples})"
    )

    t_loop_start = time.perf_counter()
    log_every = 5 if len(rows) <= 50 else 25

    for i, row in enumerate(rows):
        gen = generate_fn(row.prompt_input)
        prompt_timings.append({
            "ttft_sec": gen.ttft_sec,
            "total_sec": gen.total_sec,
            "total_gen_tokens": sum(gen.gen_token_counts),
        })

        for sample_idx, (raw_completion, tok_count) in enumerate(zip(gen.completions, gen.gen_token_counts)):
            code = postprocess_fn(raw_completion) if postprocess_fn is not None else raw_completion
            reward_fn(row.prompt_input, code, {"code_output": row.code_output})
            records.append({
                "row": row.row_id,
                "sample": sample_idx,
                "is_math_style": row.is_math_style,
                "prompt": row.prompt_input,
                "gen_tokens": tok_count,
                "ttft_ms": gen.ttft_sec * 1000.0,
                "prompt_ms": gen.total_sec * 1000.0,
                **reward_fn.last_diagnostics,
            })

        done = i + 1
        if done % log_every == 0 or done == len(rows):
            elapsed = time.perf_counter() - t_loop_start
            eta = (elapsed / done) * (len(rows) - done)
            running_acc = sum(1 for r in records if r["correct"]) / len(records) * 100.0
            running_exec = sum(1 for r in records if r["executes"]) / len(records) * 100.0
            _logger.info(
                f"  [{run_name}] {done}/{len(rows)} ({done / len(rows) * 100:4.1f}%) | "
                f"Exec: {running_exec:5.1f}% | Pass@1: {running_acc:5.1f}% | "
                f"Elapsed: {timedelta(seconds=int(elapsed))} | ETA: {timedelta(seconds=int(eta))}"
            )

    df = pd.DataFrame(records)
    metrics = compute_metrics(df, prompt_timings, num_params=num_params, num_samples=num_samples)

    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        params = {
            "model_name": run_name,
            "n_rows": len(rows),
            "n_gsm8k": len(rows) - n_math,
            "n_math": n_math,
            "num_samples": num_samples,
            "max_new_tokens": max_new_tokens,
            "top_p": top_p,
            "temperature": temperature,
        }
        if extra_params:
            params.update(extra_params)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_table(data=df, artifact_file="benchmark_results.json")

    pass_k_str = f" pass@{num_samples}={metrics[f'pass_at_{num_samples}']:.4f}" if num_samples > 1 else ""
    _logger.info(
        f"[{run_name}] exec={metrics['execute_rate']:.4f} pass@1={metrics['pass_at_1']:.4f}{pass_k_str} "
        f"gsm8k={metrics.get('gsm8k_pass_at_1', 0.0):.4f} math={metrics.get('math_pass_at_1', 0.0):.4f} "
        f"ttft={metrics['ttft_ms']:.1f}ms tps={metrics['tokens_per_sec']:.1f} "
        f"decode_tps={metrics['decode_tokens_per_sec']:.1f} gflops={metrics['approx_gflops_per_completion']:.1f}"
    )
    return metrics, df


def resolve_sampling_params(
    num_samples: int,
    temperature: Optional[float],
    top_p: Optional[float],
) -> Tuple[float, Optional[float]]:
    if num_samples == 1:
        return (0.0 if temperature is None else temperature), top_p
    resolved_temp = 0.7 if temperature is None else temperature
    resolved_top_p = 0.9 if top_p is None else top_p
    return resolved_temp, resolved_top_p


def run_benchmark(
    checkpoint_path: Path,
    limit: Optional[int] = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    top_p: Optional[float] = None,
    temperature: Optional[float] = None,
    num_samples: int = 1,
    strip_answer: bool = False,
    device: str = "cuda",
    experiment_name: str = "Formalizer_Benchmark",
    run_name: Optional[str] = None,
) -> dict:
    resolved_temp, resolved_top_p = resolve_sampling_params(num_samples, temperature, top_p)
    rows = load_holdout(limit=limit, strip_answer=strip_answer)

    vocab_config = json.loads(Path(VOCAB_METADATA_PATH).read_bytes())
    vocab_size = vocab_config["vocab_size"]
    context_size = vocab_config["context_size"]

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)
    model = load_model(checkpoint_path, vocab_size, context_size, device)
    num_params = sum(p.numel() for p in model.parameters())

    # Warmup pass (1 token) so CUDA kernel JIT / allocator init doesn't skew prompt #0 TTFT.
    if rows:
        _ = generate_completions(
            model,
            tokenizer,
            eos_token_id,
            f"<|bos|> <|user|> {rows[0].prompt_input} <|assistant|>",
            max_new_tokens=2,
            context_size=context_size,
            device=device,
            top_p=None,
            temperature=0.0,
            num_samples=1,
        )

    def _gen(prompt_input: str) -> GenerationResult:
        prompt_text = f"<|bos|> <|user|> {prompt_input} <|assistant|>"
        return generate_completions(
            model=model,
            tokenizer=tokenizer,
            eos_token_id=eos_token_id,
            prompt_text=prompt_text,
            max_new_tokens=max_new_tokens,
            context_size=context_size,
            device=device,
            top_p=resolved_top_p,
            temperature=resolved_temp,
            num_samples=num_samples,
        )

    metrics, _ = evaluate_generator(
        rows=rows,
        generate_fn=_gen,
        run_name=run_name or checkpoint_path.stem,
        num_params=num_params,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=resolved_temp,
        top_p=resolved_top_p,
        experiment_name=experiment_name,
        extra_params={
            "backend": "local_transformer",
            "checkpoint_path": str(checkpoint_path),
            "strip_answer": strip_answer,
        },
    )
    del model
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a Formalizer checkpoint against the benchmark holdout")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N holdout rows")
    parser.add_argument("--num-samples", type=int, default=1, help="Completions per prompt (1=greedy pass@1, 8=pass@8)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None, help="Default: 0.0 for k=1, 0.7 for k>1")
    parser.add_argument("--strip-answer", action="store_true", help="Strip #### / The answer is: tail from prompts")
    parser.add_argument("--experiment", type=str, default="Formalizer_Benchmark")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_benchmark(
        checkpoint_path=Path(args.checkpoint),
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        top_p=args.top_p,
        temperature=args.temperature,
        num_samples=args.num_samples,
        strip_answer=args.strip_answer,
        device=args.device,
        experiment_name=args.experiment,
        run_name=args.run_name,
    )
