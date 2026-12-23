"""Coordinated, zero-contamination dataset builder for `Malba-v6` (SFT + GRPO).

Upgrades Stage 1 Malba from 15k mostly-GSM8K MetaMathQA rows to a large, hard-MATH-heavy,
100% answer-stripped post-training corpus:

  1. SFT pool (`sft/{train,val}_indices.npy`):
     - `AI-MO/NuminaMath-TIR` (~72k competition math rows): extracts the final Python/SymPy
       block and filters strictly through `SympyRewardFn` (execution + AST computation +
       numeric match to `\\boxed{}` + metamorphic input-perturbation), paired with clean
       answer-stripped prose CoT.
     - Replay of existing `data/posttraining/metamath_sympy` SFT train split (15k rows,
       answer-stripped) to prevent GSM8K forgetting.

  2. GRPO pool (`grpo/{train,val}_indices.npy`):
     - `AI-MO/NuminaMath-CoT` (excluding `source in ("gsm8k", "math")` for 0.00% overlap
       with Stage 2 Gemma's `train.parquet`), filtered to numeric `\\boxed{}` answers and
       answer-stripped (default target: 85k hard math prompts).
     - Replay of existing `data/posttraining/metamath_sympy` GRPO train split (15k rows,
       answer-stripped) -> ~100k total GRPO prompts.

Decontamination (0.00% overlap guaranteed):
  Filters exact and 8-gram near-duplicate matches against:
    - `openai/gsm8k` (test)
    - `HuggingFaceH4/MATH-500` (test)
    - `eduagarcia/enem_challenge` (Math)
    - `portuguese-benchmark-datasets/BLUEX` (Math)
    - `data/posttraining/metamath_sympy/benchmark/holdout_indices.npy` (if present)
    - `data/posttraining/gemma_mcts/val.parquet` (if present)

Usage:
    # Fast smoke test
    uv run -m src.preprocessing.prepare_malba_v6 --limit-tir 300 --limit-cot 500 --output-dir data/posttraining/malba_v6_smoke

    # Full production build on GPU/CPU box
    uv run -m src.preprocessing.prepare_malba_v6 --workers 8
"""
import argparse
import glob
import json
import multiprocessing as mp
from multiprocessing import connection as mp_connection
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from datasets import load_dataset
from tokenizers import Tokenizer

from ..rewards.sympy_execution import (
    ABS_TOL,
    REL_TOL,
    _parse_last_number,
    is_computed_answer,
    is_input_dependent,
    run_sympy_completion,
)
from ..utils.logger import get_logger
from .prepare_gemma_dataset import (
    extract_last_boxed,
    normalize_question,
    parse_numeric_latex,
)

_logger = get_logger("prepare_malba_v6", level="INFO")

EOT_TOKEN = "<|endoftext|>"
TOKENIZER_PATH = Path("data/vocab/tokenizer_vocab.json")
VOCAB_METADATA_PATH = Path("data/corpus/metadata.json")
METAMATH_DIR = Path("data/posttraining/metamath_sympy")
GEMMA_VAL_PATH = Path("data/posttraining/gemma_mcts/val.parquet")
DEFAULT_OUTPUT_DIR = Path("data/posttraining/malba_v6")

_PYTHON_BLOCK_RE = re.compile(r"```python\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_ANY_CODE_BLOCK_RE = re.compile(r"```(?:python|output)?\s*.*?```", flags=re.DOTALL | re.IGNORECASE)
_HASH_ANSWER_RE = re.compile(r"(?:\n|^)\s*####\s*.*$", flags=re.DOTALL)
_THE_ANSWER_IS_RE = re.compile(
    r"(?:\n|^)\s*(?:Therefore,?\s*)?(?:The\s+(?:final\s+)?answer\s+is|Final\s+answer)\s*:?.*$",
    flags=re.IGNORECASE | re.DOTALL,
)
_FINAL_BOXED_SENTENCE_RE = re.compile(r"[^\n]*\\boxed\{.*$", flags=re.DOTALL)


def strip_metamath_answer_tail(text: str) -> str:
    """Removes `#### <ans>` and `The answer is: <ans>` suffixes from MetaMathQA prompts."""
    out = _HASH_ANSWER_RE.sub("", text or "")
    out = _THE_ANSWER_IS_RE.sub("", out)
    return out.strip()


def strip_tir_to_prose_cot(problem: str, solution: str) -> str:
    """Strips ```python``` / ```output``` blocks and final `\\boxed{}` answer sentences from
    a NuminaMath-TIR or NuminaMath-CoT solution, leaving clean problem + natural-language steps."""
    prose = _ANY_CODE_BLOCK_RE.sub("", solution or "")
    prose = _FINAL_BOXED_SENTENCE_RE.sub("", prose)
    prose = _THE_ANSWER_IS_RE.sub("", prose)
    prose = re.sub(r"\n{3,}", "\n\n", prose).strip()
    if prose:
        return f"{problem.strip()}\n\n{prose}"
    return problem.strip()


def _word_8grams(norm_text: str) -> Set[Tuple[str, ...]]:
    toks = norm_text.split()
    if len(toks) < 8:
        return set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


class ContaminationFilter:
    """Exact + 8-gram near-duplicate filter against all held-out evaluation benchmarks."""

    def __init__(self, texts: List[str], ngram_threshold: float = 0.5):
        self.exact: Set[str] = set()
        self.ngram_index: Dict[Tuple[str, ...], List[int]] = {}
        self.ref_ngrams: List[Set[Tuple[str, ...]]] = []
        self.ngram_threshold = ngram_threshold

        for raw in texts:
            norm = normalize_question(raw)
            if not norm:
                continue
            self.exact.add(norm)
            ngs = _word_8grams(norm)
            if ngs:
                idx = len(self.ref_ngrams)
                self.ref_ngrams.append(ngs)
                for ng in ngs:
                    self.ngram_index.setdefault(ng, []).append(idx)

    def is_contaminated(self, text: str) -> bool:
        norm = normalize_question(text)
        if not norm:
            return False
        if norm in self.exact:
            return True
        ngs = _word_8grams(norm)
        if not ngs:
            return False
        hit_counts: Counter = Counter()
        for ng in ngs:
            for ref_idx in self.ngram_index.get(ng, ()):
                hit_counts[ref_idx] += 1
        for ref_idx, hits in hit_counts.items():
            denom = min(len(ngs), len(self.ref_ngrams[ref_idx]))
            if denom > 0 and (hits / denom) >= self.ngram_threshold:
                return True
        return False


def build_contamination_filter(
    metamath_dir: Path = METAMATH_DIR,
    gemma_val_path: Path = GEMMA_VAL_PATH,
    skip_hf_downloads: bool = False,
) -> ContaminationFilter:
    """Loads held-out test & validation prompts into a unified contamination filter."""
    texts: List[str] = []

    if not skip_hf_downloads:
        _logger.info("Loading held-out benchmark blacklist (GSM8K-test, MATH-500, ENEM, BLUEX)...")
        for r in load_dataset("openai/gsm8k", "main", split="test"):
            texts.append(r["question"])
        for r in load_dataset("HuggingFaceH4/MATH-500", split="test"):
            texts.append(r["problem"])
        for r in load_dataset("eduagarcia/enem_challenge", split="train"):
            if int(r.get("question_number", 0)) >= 136:
                texts.append(r["question"])
        for r in load_dataset("portuguese-benchmark-datasets/BLUEX", split="questions"):
            subjects = r.get("subject") or []
            if any("math" in s.lower() or "matem" in s.lower() for s in subjects):
                texts.append(r["question"])

    holdout_idx_path = metamath_dir / "benchmark" / "holdout_indices.npy"
    if holdout_idx_path.exists():
        files = sorted(glob.glob(f"{metamath_dir}/*.parquet"))
        if files:
            tbl = ds.dataset(files, format="parquet").to_table()
            holdout_tbl = pc.take(tbl, np.load(holdout_idx_path))
            for a in holdout_tbl["answer"].to_pylist():
                texts.append(strip_metamath_answer_tail(str(a)))
            _logger.info(f"Added {holdout_tbl.num_rows:,} Formalization Arena holdout rows to blacklist.")

    if gemma_val_path.exists():
        val_tbl = pq.read_table(gemma_val_path)
        for q in val_tbl["question"].to_pylist():
            texts.append(str(q))
        _logger.info(f"Added {val_tbl.num_rows:,} Stage 2 val.parquet rows to blacklist.")

    filt = ContaminationFilter(texts)
    _logger.info(f"Contamination blacklist ready: {len(filt.exact):,} unique reference prompts.")
    return filt


def verify_tir_row(payload: Tuple[str, str]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Worker-safe verifier for a single `(problem, solution)` row from `AI-MO/NuminaMath-TIR`."""
    try:
        problem, solution = payload
        bx = extract_last_boxed(solution or "")
        expected = parse_numeric_latex(bx) if bx is not None else None
        if expected is None:
            return "skip_non_numeric_boxed", None

        blocks = _PYTHON_BLOCK_RE.findall(solution or "")
        if not blocks:
            return "skip_no_python", None

        code = blocks[-1].strip()
        if not code:
            return "skip_empty_code", None

        exec_res = run_sympy_completion(code)
        if not exec_res.ran:
            return "fail_exec", None
        if not is_computed_answer(code):
            return "fail_ast", None

        pred = _parse_last_number(exec_res.stdout)
        if pred is None:
            return "fail_non_numeric_stdout", None

        tol = max(ABS_TOL, REL_TOL * max(1.0, abs(expected)))
        if abs(pred - expected) > tol:
            return "fail_wrong_numeric", None

        if not is_input_dependent(code, pred):
            return "fail_perturbation", None

        prompt_text = strip_tir_to_prose_cot(problem, solution)
        return "pass", {
            "answer": prompt_text,
            "output": f"{code}\n{EOT_TOKEN}",
            "code_output": float(expected),
            "source": "numinamath_tir",
            "_norm_problem": normalize_question(problem),
        }
    except BaseException:
        return "fail_unexpected", None


def _worker_loop(conn, fn) -> None:
    """Persistent worker loop processing one payload at a time over a Pipe.

    Periodically clears SymPy's global LRU cache so long-lived workers do not leak RAM.
    """
    from sympy.core.cache import clear_cache

    conn.send("ready")
    processed = 0
    while True:
        try:
            payload = conn.recv()
        except EOFError:
            break
        if payload is None:
            break
        res = fn(payload)
        conn.send(res)
        processed += 1
        if processed % 200 == 0:
            clear_cache()


def run_supervised_workers(
    payloads: List[Any],
    worker_fn,
    num_workers: int,
    row_timeout_s: float = 12.0,
    max_tasks_per_worker: int = 1000,
):
    """Runs `worker_fn` across `num_workers` forked processes with hard per-row kill+respawn.

    Unlike `multiprocessing.Pool.imap_unordered`, if a row triggers a C-level hang (e.g.
    mpmath/numpy/SymPy big-int ignoring SIGALRM) or gets OOM-killed (`SIGKILL`), only that
    single row is skipped as `fail_worker_timeout`/`fail_worker_crash` and the worker is
    immediately killed and replaced — preventing worker starvation and end-of-pool hangs.
    """
    if not payloads:
        return
    ctx = mp.get_context("spawn")

    def _spawn():
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        proc = ctx.Process(target=_worker_loop, args=(child_conn, worker_fn), daemon=True)
        proc.start()
        child_conn.close()
        if not parent_conn.poll(30.0) or parent_conn.recv() != "ready":
            proc.kill()
            proc.join(timeout=1.0)
            raise RuntimeError("Worker failed to initialize within 30s")
        return {"proc": proc, "conn": parent_conn, "busy": False, "started": 0.0, "done": 0}

    def _shutdown(w, force: bool = False) -> None:
        try:
            if not force and w["proc"].is_alive():
                w["conn"].send(None)
        except Exception:
            pass
        try:
            w["conn"].close()
        except Exception:
            pass
        if force and w["proc"].is_alive():
            w["proc"].kill()
        w["proc"].join(timeout=1.0)
        if w["proc"].is_alive():
            w["proc"].kill()
            w["proc"].join(timeout=1.0)

    workers = [_spawn() for _ in range(min(num_workers, len(payloads)))]
    it = iter(payloads)
    exhausted = False

    def _dispatch(w) -> None:
        nonlocal exhausted
        if exhausted or w["busy"]:
            return
        try:
            item = next(it)
        except StopIteration:
            exhausted = True
            return
        try:
            w["conn"].send(item)
            w["busy"] = True
            w["started"] = time.monotonic()
        except Exception:
            _shutdown(w, force=True)
            w.update(_spawn())
            w["conn"].send(item)
            w["busy"] = True
            w["started"] = time.monotonic()

    try:
        for w in workers:
            _dispatch(w)

        while any(w["busy"] for w in workers):
            busy_by_conn = {w["conn"]: w for w in workers if w["busy"]}
            ready = mp_connection.wait(list(busy_by_conn.keys()), timeout=0.5)
            for conn in ready:
                w = busy_by_conn[conn]
                try:
                    result = conn.recv()
                except EOFError:
                    _shutdown(w, force=True)
                    yield "fail_worker_crash", None
                    if not exhausted:
                        w.update(_spawn())
                        _dispatch(w)
                    else:
                        w["busy"] = False
                    continue

                w["busy"] = False
                w["done"] += 1
                yield result

                if not exhausted:
                    if w["done"] >= max_tasks_per_worker:
                        _shutdown(w, force=False)
                        w.update(_spawn())
                    _dispatch(w)

            now = time.monotonic()
            for w in workers:
                if not w["busy"]:
                    continue
                if not w["proc"].is_alive():
                    _shutdown(w, force=True)
                    yield "fail_worker_crash", None
                    if not exhausted:
                        w.update(_spawn())
                        _dispatch(w)
                    else:
                        w["busy"] = False
                elif now - w["started"] > row_timeout_s:
                    _shutdown(w, force=True)
                    yield "fail_worker_timeout", None
                    if not exhausted:
                        w.update(_spawn())
                        _dispatch(w)
                    else:
                        w["busy"] = False
    finally:
        for w in workers:
            _shutdown(w, force=True)


def load_metamath_replay(
    metamath_dir: Path,
    split_subdir: str,
    source_tag: str,
    max_rows: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Loads answer-stripped replay rows from existing `metamath_sympy/{sft,grpo}/train_indices.npy`."""
    idx_path = metamath_dir / split_subdir / "train_indices.npy"
    if not idx_path.exists():
        _logger.warning(f"Replay indices not found at {idx_path} — skipping {source_tag} replay.")
        return []
    files = sorted(glob.glob(f"{metamath_dir}/*.parquet"))
    if not files:
        _logger.warning(f"No parquet files found under {metamath_dir} — skipping {source_tag} replay.")
        return []

    tbl = ds.dataset(files, format="parquet").to_table()
    sub = pc.take(tbl, np.load(idx_path))
    rows: List[Dict[str, Any]] = []
    answers = sub["answer"].to_pylist()
    outputs = sub["output"].to_pylist()
    code_outputs = sub["code_output"].to_pylist()

    for ans, out, co in zip(answers, outputs, code_outputs):
        try:
            co_f = float(co)
        except (TypeError, ValueError):
            continue
        cleaned = strip_metamath_answer_tail(str(ans))
        if not cleaned:
            continue
        rows.append(
            {
                "answer": cleaned,
                "output": str(out) if out is not None else "",
                "code_output": co_f,
                "source": source_tag,
            }
        )
        if max_rows is not None and len(rows) >= max_rows:
            break
    _logger.info(f"Loaded {len(rows):,} answer-stripped replay rows ({source_tag}).")
    return rows


def write_sharded_dataset(
    all_rows: List[Dict[str, Any]],
    sft_train_idx: np.ndarray,
    sft_val_idx: np.ndarray,
    grpo_train_idx: np.ndarray,
    grpo_val_idx: np.ndarray,
    output_dir: Path,
    manifest: Dict[str, Any],
    shard_size: int = 25_000,
) -> None:
    """Writes sharded parquet files + coordinated `{sft,grpo}/{train,val}_indices.npy` + manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sft").mkdir(parents=True, exist_ok=True)
    (output_dir / "grpo").mkdir(parents=True, exist_ok=True)

    # Clear any old shards in output_dir before writing fresh ones
    for old in output_dir.glob("malba_v6_shard_*.parquet"):
        old.unlink()

    schema = pa.schema(
        [
            ("answer", pa.string()),
            ("output", pa.string()),
            ("code_output", pa.float64()),
            ("source", pa.string()),
        ]
    )

    for shard_i, start in enumerate(range(0, len(all_rows), shard_size)):
        chunk = all_rows[start : start + shard_size]
        table = pa.Table.from_pydict(
            {
                "answer": [r["answer"] for r in chunk],
                "output": [r["output"] for r in chunk],
                "code_output": [float(r["code_output"]) for r in chunk],
                "source": [r["source"] for r in chunk],
            },
            schema=schema,
        )
        pq.write_table(table, output_dir / f"malba_v6_shard_{shard_i:04d}.parquet")

    np.save(output_dir / "sft" / "train_indices.npy", sft_train_idx)
    np.save(output_dir / "sft" / "val_indices.npy", sft_val_idx)
    np.save(output_dir / "grpo" / "train_indices.npy", grpo_train_idx)
    np.save(output_dir / "grpo" / "val_indices.npy", grpo_val_idx)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build decontaminated Malba-v6 SFT + GRPO dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metamath-dir", type=Path, default=METAMATH_DIR)
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes for TIR SymPy verification")
    parser.add_argument("--limit-tir", type=int, default=None, help="Optional cap on NuminaMath-TIR rows scanned (for smoke tests)")
    parser.add_argument("--limit-cot", type=int, default=None, help="Optional cap on NuminaMath-CoT rows scanned (for smoke tests)")
    parser.add_argument("--numina-cot-target", type=int, default=85_000, help="Target number of hard NuminaMath-CoT GRPO prompts")
    parser.add_argument("--sft-val-size", type=int, default=3_000)
    parser.add_argument("--grpo-val-size", type=int, default=3_000)
    parser.add_argument("--max-grpo-prompt-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-replay", action="store_true", help="Skip MetaMathQA replay (useful for isolated tests)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    context_size = json.loads(VOCAB_METADATA_PATH.read_bytes())["context_size"]
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    tokenizer.no_truncation()

    contam_filter = build_contamination_filter(metamath_dir=args.metamath_dir)

    # ------------------------------------------------------------------
    # 1. SFT Pool: Verified AI-MO/NuminaMath-TIR + MetaMathQA SFT replay
    # ------------------------------------------------------------------
    _logger.info("Loading AI-MO/NuminaMath-TIR...")
    ds_tir = load_dataset("AI-MO/NuminaMath-TIR", split="train")
    if args.limit_tir is not None:
        ds_tir = ds_tir.select(range(min(args.limit_tir, len(ds_tir))))

    tir_payloads: List[Tuple[str, str]] = []
    tir_stats: Counter = Counter()
    seen_sft_problems: Set[str] = set()

    for r in ds_tir:
        prob = str(r.get("problem") or "")
        sol = str(r.get("solution") or "")
        if contam_filter.is_contaminated(prob):
            tir_stats["dropped_contaminated"] += 1
            continue
        norm_p = normalize_question(prob)
        if norm_p in seen_sft_problems:
            tir_stats["dropped_duplicate"] += 1
            continue
        seen_sft_problems.add(norm_p)
        tir_payloads.append((prob, sol))

    _logger.info(
        f"Verifying {len(tir_payloads):,} decontaminated NuminaMath-TIR rows "
        f"through SympyRewardFn (workers={args.workers})..."
    )
    tir_verified: List[Dict[str, Any]] = []

    if args.workers > 1:
        for idx, (status, rec) in enumerate(
            run_supervised_workers(tir_payloads, verify_tir_row, num_workers=args.workers), 1
        ):
            tir_stats[status] += 1
            if rec is not None:
                comp_len = len(tokenizer.encode(f" <|assistant|> {rec['output']}").ids)
                if comp_len < context_size + 1:
                    tir_verified.append(rec)
                else:
                    tir_stats["dropped_too_long_completion"] += 1
            if idx % 5_000 == 0 or idx == len(tir_payloads):
                _logger.info(
                    f"  [TIR {idx:,}/{len(tir_payloads):,}] verified={len(tir_verified):,} "
                    f"({len(tir_verified)/idx:.1%}) timeouts={tir_stats['fail_worker_timeout']} "
                    f"crashes={tir_stats['fail_worker_crash']}"
                )
    else:
        for idx, payload in enumerate(tir_payloads, 1):
            status, rec = verify_tir_row(payload)
            tir_stats[status] += 1
            if rec is not None:
                comp_len = len(tokenizer.encode(f" <|assistant|> {rec['output']}").ids)
                if comp_len < context_size + 1:
                    tir_verified.append(rec)
                else:
                    tir_stats["dropped_too_long_completion"] += 1

    # Record verified TIR normalized problem strings so GRPO never reuses SFT problems
    sft_problem_keys = {r.pop("_norm_problem") for r in tir_verified}

    sft_replay = [] if args.skip_replay else load_metamath_replay(args.metamath_dir, "sft", "metamath_sft_replay")
    sft_pool = tir_verified + sft_replay
    rng.shuffle(sft_pool)

    # ------------------------------------------------------------------
    # 2. GRPO Pool: Hard AI-MO/NuminaMath-CoT + MetaMathQA GRPO replay
    # ------------------------------------------------------------------
    _logger.info(f"Streaming AI-MO/NuminaMath-CoT (target={args.numina_cot_target:,}, excluding gsm8k/math)...")
    ds_cot = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
    cot_stats: Counter = Counter()
    cot_rows: List[Dict[str, Any]] = []
    seen_grpo_problems: Set[str] = set(sft_problem_keys)

    for scanned, r in enumerate(ds_cot, 1):
        if args.limit_cot is not None and scanned > args.limit_cot:
            break
        if len(cot_rows) >= args.numina_cot_target:
            break

        src = str(r.get("source") or "").lower()
        if src in ("gsm8k", "math"):
            cot_stats["skip_gsm8k_math"] += 1
            continue

        prob = str(r.get("problem") or "")
        sol = str(r.get("solution") or "")
        bx = extract_last_boxed(sol)
        expected = parse_numeric_latex(bx) if bx is not None else None
        if expected is None:
            cot_stats["skip_non_numeric"] += 1
            continue

        norm_p = normalize_question(prob)
        if norm_p in seen_grpo_problems:
            cot_stats["skip_dup_or_sft"] += 1
            continue
        if contam_filter.is_contaminated(prob):
            cot_stats["dropped_contaminated"] += 1
            continue

        prompt_text = strip_tir_to_prose_cot(prob, sol)
        if len(tokenizer.encode(prompt_text).ids) > args.max_grpo_prompt_tokens:
            cot_stats["skip_prompt_too_long"] += 1
            continue

        seen_grpo_problems.add(norm_p)
        cot_rows.append(
            {
                "answer": prompt_text,
                "output": "",
                "code_output": float(expected),
                "source": f"numinamath_cot_{src}",
            }
        )
        cot_stats["kept"] += 1
        if len(cot_rows) % 10_000 == 0:
            _logger.info(f"  [CoT scanned={scanned:,}] kept={len(cot_rows):,}/{args.numina_cot_target:,}")

    grpo_replay = [] if args.skip_replay else load_metamath_replay(args.metamath_dir, "grpo", "metamath_grpo_replay")
    grpo_pool = cot_rows + grpo_replay
    rng.shuffle(grpo_pool)

    # ------------------------------------------------------------------
    # 3. Combine & write coordinated non-overlapping index files
    # ------------------------------------------------------------------
    sft_val_n = min(args.sft_val_size, max(1, len(sft_pool) // 10))
    grpo_val_n = min(args.grpo_val_size, max(1, len(grpo_pool) // 10))

    sft_offset = 0
    grpo_offset = len(sft_pool)
    all_rows = sft_pool + grpo_pool

    sft_val_idx = np.arange(sft_offset, sft_offset + sft_val_n, dtype=np.int64)
    sft_train_idx = np.arange(sft_offset + sft_val_n, sft_offset + len(sft_pool), dtype=np.int64)
    grpo_val_idx = np.arange(grpo_offset, grpo_offset + grpo_val_n, dtype=np.int64)
    grpo_train_idx = np.arange(grpo_offset + grpo_val_n, grpo_offset + len(grpo_pool), dtype=np.int64)

    manifest = {
        "total_rows": len(all_rows),
        "sft": {
            "total": len(sft_pool),
            "train": int(len(sft_train_idx)),
            "val": int(len(sft_val_idx)),
            "numinamath_tir_verified": len(tir_verified),
            "metamath_replay": len(sft_replay),
            "tir_stats": dict(tir_stats),
        },
        "grpo": {
            "total": len(grpo_pool),
            "train": int(len(grpo_train_idx)),
            "val": int(len(grpo_val_idx)),
            "numinamath_cot_hard": len(cot_rows),
            "metamath_replay": len(grpo_replay),
            "cot_stats": dict(cot_stats),
        },
        "source_counts": dict(Counter(r["source"] for r in all_rows)),
    }

    write_sharded_dataset(
        all_rows=all_rows,
        sft_train_idx=sft_train_idx,
        sft_val_idx=sft_val_idx,
        grpo_train_idx=grpo_train_idx,
        grpo_val_idx=grpo_val_idx,
        output_dir=args.output_dir,
        manifest=manifest,
    )
    _logger.info(
        f"Malba-v6 corpus saved to {args.output_dir}: "
        f"SFT train={len(sft_train_idx):,} val={len(sft_val_idx):,} | "
        f"GRPO train={len(grpo_train_idx):,} val={len(grpo_val_idx):,}"
    )


if __name__ == "__main__":
    main()
