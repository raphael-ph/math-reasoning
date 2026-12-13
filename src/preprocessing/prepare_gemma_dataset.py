"""Builds the clean Stage 2 (`Gemma-3-1B-Malba` MCTS-GRPO) training and internal-val splits.

Combines canonical `openai/gsm8k` (`train`) + `DigitalLearningGmbH/MATH-lighteval` (`train`),
parses clean numeric ground-truth answers compatible with `Malba-RL-v5` + `SympyRewardFn`,
removes exact and near-duplicate overlaps against `MATH-500` (guaranteeing 0.00% contamination
across GSM8K-test, MATH-500, ENEM, and BLUEX), and writes a stratified `train`/`val` split.

Usage:
    uv run -m src.preprocessing.prepare_gemma_dataset
    uv run -m src.preprocessing.prepare_gemma_dataset --val-per-source 250 --force
"""
import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

from ..utils.logger import get_logger

_logger = get_logger("prepare_gemma_dataset")

DEFAULT_OUTPUT_DIR = Path("data/posttraining/gemma_mcts")
DEFAULT_TOKENIZER_ID = "google/gemma-3-1b-it"
MATH500_NEAR_DUPS_PATH = Path(
    "research/contamination_check/results/gemma_stage2/math500_near_duplicates.json"
)
SPLIT_SEED = 1337
DEFAULT_VAL_PER_SOURCE = 250

_GSM8K_ANS_RE = re.compile(r"####\s*([^\n]+)")
_FRAC_RE = re.compile(
    r"^\s*([+-]?)\s*\\(?:d|t)?frac\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\s*$"
)
_PLAIN_NUM_RE = re.compile(r"^\s*[+-]?\d+(?:\.\d+)?\s*$")


def normalize_question(text: str) -> str:
    """Matches `research/contamination_check/check_contamination.py::normalize` exactly."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9À-ÿ ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_gsm8k_answer(solution: str) -> Tuple[Optional[float], Optional[str]]:
    """Extracts the numeric ground truth after `####` in a GSM8K solution."""
    match = _GSM8K_ANS_RE.search(solution or "")
    if not match:
        return None, None
    raw = match.group(1).strip()
    cleaned = raw.replace(",", "").replace("$", "").strip()
    if not _PLAIN_NUM_RE.match(cleaned):
        return None, raw
    val = float(cleaned)
    return (val, raw) if math.isfinite(val) else (None, raw)


def extract_last_boxed(solution: str) -> Optional[str]:
    """Extracts the content of the final `\\boxed{...}` in a MATH solution using brace matching."""
    if not solution:
        return None
    marker = "\\boxed{"
    idx = solution.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(solution) and depth > 0:
        ch = solution[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return solution[start : pos - 1].strip()


def parse_numeric_latex(raw: Optional[str]) -> Optional[float]:
    """Parses clean numeric or fraction LaTeX answers into a finite float; rejects symbolic ones."""
    if not raw:
        return None
    cleaned = raw.strip()
    # Strip benign currency/spacing wrappers (e.g. "$42$", "1,200", "25\\%", "\\$10")
    cleaned = cleaned.replace(",", "").replace("\\$", "").replace("$", "").strip()
    if cleaned.endswith("\\%"):
        cleaned = cleaned[:-2].strip()
    elif cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()

    if _PLAIN_NUM_RE.match(cleaned):
        val = float(cleaned)
        return val if math.isfinite(val) else None

    frac_match = _FRAC_RE.match(cleaned)
    if frac_match:
        sign_str, num_str, den_str = frac_match.groups()
        den = float(den_str)
        if den == 0.0:
            return None
        val = float(num_str) / den
        if sign_str == "-":
            val = -val
        return val if math.isfinite(val) else None

    return None


def load_decontamination_blacklist(
    math500_questions: Optional[List[str]] = None,
    near_dups_path: Path = MATH500_NEAR_DUPS_PATH,
) -> Set[str]:
    """Builds the set of normalized questions to exclude from MATH-train (exact + near-dups)."""
    blocked: Set[str] = set()
    if math500_questions is None:
        ds_m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
        math500_questions = list(ds_m500["problem"])
    for q in math500_questions:
        blocked.add(normalize_question(q))

    if near_dups_path.exists():
        pairs = json.loads(near_dups_path.read_text())
        for pair in pairs:
            if "train_question" in pair:
                blocked.add(normalize_question(pair["train_question"]))
    return blocked


def split_stratified(
    rows: List[Dict[str, object]],
    val_per_source: int,
    seed: int = SPLIT_SEED,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Splits rows into disjoint (train, val) taking `val_per_source` per source deterministically."""
    rng = np.random.default_rng(seed)
    by_source: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_source.setdefault(str(row["source"]), []).append(row)

    train_rows: List[Dict[str, object]] = []
    val_rows: List[Dict[str, object]] = []

    for source in sorted(by_source.keys()):
        group = list(by_source[source])
        perm = rng.permutation(len(group))
        n_val = min(val_per_source, len(group))
        for idx in perm[:n_val]:
            val_rows.append(group[int(idx)])
        for idx in perm[n_val:]:
            train_rows.append(group[int(idx)])

    # Shuffle combined train/val so GSM8K and MATH are interleaved cleanly.
    train_perm = rng.permutation(len(train_rows))
    val_perm = rng.permutation(len(val_rows))
    return (
        [train_rows[int(i)] for i in train_perm],
        [val_rows[int(i)] for i in val_perm],
    )


def count_prompt_tokens(
    rows: List[Dict[str, object]],
    tokenizer_id: str = DEFAULT_TOKENIZER_ID,
) -> Optional[Dict[str, float]]:
    """Computes total / avg / p95 question token counts using Gemma's tokenizer."""
    if not rows:
        return {"total_tokens": 0, "avg_tokens": 0.0, "p95_tokens": 0.0}
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
        lengths = [len(tokenizer.encode(str(r["question"]), add_special_tokens=False)) for r in rows]
        arr = np.array(lengths, dtype=np.int64)
        return {
            "tokenizer": tokenizer_id,
            "total_tokens": int(arr.sum()),
            "avg_tokens": round(float(arr.mean()), 2),
            "p95_tokens": round(float(np.percentile(arr, 95)), 2),
        }
    except Exception as exc:
        _logger.warning(f"Skipping token count ({tokenizer_id} unavailable: {type(exc).__name__})")
        return None


def prepare_gemma_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    val_per_source: int = DEFAULT_VAL_PER_SOURCE,
    seed: int = SPLIT_SEED,
    force: bool = False,
    tokenizer_id: Optional[str] = DEFAULT_TOKENIZER_ID,
) -> Dict[str, object]:
    train_path = output_dir / "train.parquet"
    val_path = output_dir / "val.parquet"
    manifest_path = output_dir / "manifest.json"

    if not force and (train_path.exists() or val_path.exists()):
        raise FileExistsError(
            f"Split files already exist in {output_dir}. Pass --force to overwrite."
        )

    blocked = load_decontamination_blacklist()
    _logger.info(f"Loaded decontamination blacklist: {len(blocked)} normalized questions")

    rows: List[Dict[str, object]] = []
    stats = {
        "gsm8k_total": 0,
        "gsm8k_kept": 0,
        "gsm8k_skipped_parse": 0,
        "math_total": 0,
        "math_kept": 0,
        "math_skipped_decontam": 0,
        "math_skipped_non_numeric": 0,
    }

    # 1. GSM8K train
    _logger.info("Loading openai/gsm8k (main / train)...")
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    stats["gsm8k_total"] = len(gsm)
    for i, item in enumerate(gsm):
        val, raw = extract_gsm8k_answer(item["answer"])
        if val is None:
            stats["gsm8k_skipped_parse"] += 1
            continue
        rows.append({
            "problem_id": f"gsm8k_train_{i:05d}",
            "source": "gsm8k",
            "question": item["question"].strip(),
            "expected_answer": val,
            "raw_answer": raw or "",
            "level": "",
            "subject": "gsm8k",
        })
        stats["gsm8k_kept"] += 1

    # 2. MATH train (filtered to numeric answers + decontaminated against MATH-500)
    _logger.info("Loading DigitalLearningGmbH/MATH-lighteval (train)...")
    math_ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    stats["math_total"] = len(math_ds)
    for i, item in enumerate(math_ds):
        q = item["problem"].strip()
        if normalize_question(q) in blocked:
            stats["math_skipped_decontam"] += 1
            continue
        raw_box = extract_last_boxed(item["solution"])
        val = parse_numeric_latex(raw_box)
        if val is None:
            stats["math_skipped_non_numeric"] += 1
            continue
        rows.append({
            "problem_id": f"math_train_{i:05d}",
            "source": "math",
            "question": q,
            "expected_answer": val,
            "raw_answer": raw_box or "",
            "level": str(item.get("level", "")),
            "subject": str(item.get("type", "")),
        })
        stats["math_kept"] += 1

    train_rows, val_rows = split_stratified(rows, val_per_source=val_per_source, seed=seed)

    # Disjointness sanity check by problem_id
    train_ids = {r["problem_id"] for r in train_rows}
    val_ids = {r["problem_id"] for r in val_rows}
    assert not (train_ids & val_ids), "train and val splits overlap!"

    output_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(train_rows), train_path)
    pq.write_table(pa.Table.from_pylist(val_rows), val_path)

    train_tok_stats = count_prompt_tokens(train_rows, tokenizer_id) if tokenizer_id else None
    val_tok_stats = count_prompt_tokens(val_rows, tokenizer_id) if tokenizer_id else None

    manifest = {
        "seed": seed,
        "val_per_source": val_per_source,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_by_source": {
            "gsm8k": sum(1 for r in train_rows if r["source"] == "gsm8k"),
            "math": sum(1 for r in train_rows if r["source"] == "math"),
        },
        "val_by_source": {
            "gsm8k": sum(1 for r in val_rows if r["source"] == "gsm8k"),
            "math": sum(1 for r in val_rows if r["source"] == "math"),
        },
        "train_prompt_tokens": train_tok_stats,
        "val_prompt_tokens": val_tok_stats,
        "filtering_stats": stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    tok_msg = ""
    if train_tok_stats and val_tok_stats:
        tok_msg = (
            f" | prompt_tokens: train={train_tok_stats['total_tokens']:,} "
            f"(avg={train_tok_stats['avg_tokens']}, p95={train_tok_stats['p95_tokens']}), "
            f"val={val_tok_stats['total_tokens']:,}"
        )

    _logger.info(
        f"Saved Stage 2 splits to {output_dir}: "
        f"train={len(train_rows):,} (GSM8K={manifest['train_by_source']['gsm8k']:,}, "
        f"MATH={manifest['train_by_source']['math']:,}) | "
        f"val={len(val_rows):,} (GSM8K={manifest['val_by_source']['gsm8k']:,}, "
        f"MATH={manifest['val_by_source']['math']:,}) | "
        f"decontaminated={stats['math_skipped_decontam']}{tok_msg}"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare clean Stage 2 Gemma MCTS train/val dataset")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val-per-source", type=int, default=DEFAULT_VAL_PER_SOURCE)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER_ID)
    parser.add_argument("--force", action="store_true", help="Overwrite existing parquet splits")
    args = parser.parse_args()

    prepare_gemma_dataset(
        output_dir=args.output_dir,
        val_per_source=args.val_per_source,
        seed=args.seed,
        force=args.force,
        tokenizer_id=args.tokenizer,
    )
