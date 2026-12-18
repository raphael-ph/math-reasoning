"""Unified Math-only benchmark loaders and blind answer graders for Stage 2 evaluation.

Strictly held-out benchmarks (0.00% overlap with Stage 2 `train.parquet` / `val.parquet`):
  - `gsm8k`:   `openai/gsm8k` (`main`, `test`, 1,319 numeric problems)
  - `math500`: `HuggingFaceH4/MATH-500` (`test`, 500 competition math problems)
  - `enem`:    `eduagarcia/enem_challenge` (Math-only `question_number >= 136`, recent years)
  - `fuvest`:  `portuguese-benchmark-datasets/BLUEX` (USP/FUVEST Math-only, text-only)
  - `unicamp`: `portuguese-benchmark-datasets/BLUEX` (UNICAMP Math-only, text-only)
"""
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp
from datasets import load_dataset
from pydantic import BaseModel, Field

from src.mcts.malba_verifier import (
    _numbers_match,
    extract_claimed_answer,
    score_verification,
)
from src.preprocessing.prepare_gemma_dataset import (
    extract_gsm8k_answer,
    extract_last_boxed,
    parse_numeric_latex,
)


class BenchmarkProblem(BaseModel):
    id: str
    benchmark: str
    question: str
    answer_type: str  # "numeric" | "symbolic" | "mc"
    expected_answer: str
    expected_numeric: Optional[float] = None
    choices: Dict[str, str] = Field(default_factory=dict)  # {"A": "...", "B": "..."} for MC
    year: Optional[int] = None


def _parse_choice_list(raw_choices: Any) -> Dict[str, str]:
    """Normalizes ENEM (`{'label': [...], 'text': [...]}`) and BLUEX (`['a) ...', ...]`) choices."""
    if isinstance(raw_choices, dict):
        labels = raw_choices.get("label") or []
        texts = raw_choices.get("text") or []
        return {str(l).strip().upper(): str(t).strip() for l, t in zip(labels, texts)}

    out: Dict[str, str] = {}
    if isinstance(raw_choices, list):
        letters = "ABCDE"
        for idx, item in enumerate(raw_choices):
            s = str(item).strip()
            m = re.match(r"^\(?([A-Ea-e])\)?[\)\.\-:]\s*(.*)$", s, flags=re.DOTALL)
            if m:
                out[m.group(1).upper()] = m.group(2).strip()
            elif idx < len(letters):
                out[letters[idx]] = s
    return out


def format_mc_question(question: str, choices: Dict[str, str]) -> str:
    """Formats a Portuguese multiple-choice math question with its labeled alternatives."""
    lines = [question.strip(), "", "Alternativas:"]
    for letter in sorted(choices.keys()):
        lines.append(f"{letter}) {choices[letter]}")
    return "\n".join(lines)


def _bluex_is_math(row: Dict[str, Any]) -> bool:
    subjects = row.get("subject") or []
    return any(
        "math" in s.lower() or "matemática" in s.lower() or "matematica" in s.lower()
        for s in subjects
    )


def _extract_year_from_id(item_id: str) -> Optional[int]:
    m = re.search(r"(20\d{2})", str(item_id))
    return int(m.group(1)) if m else None


def load_benchmark(
    name: str,
    limit: Optional[int] = None,
    enem_min_year: int = 2022,
    bluex_min_year: int = 2022,
) -> List[BenchmarkProblem]:
    """Loads a strictly Math-only held-out benchmark split."""
    key = name.lower().strip()
    problems: List[BenchmarkProblem] = []

    if key == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds):
            num, ans_str = extract_gsm8k_answer(row["answer"])
            problems.append(
                BenchmarkProblem(
                    id=f"gsm8k_{idx}",
                    benchmark="gsm8k",
                    question=row["question"].strip(),
                    answer_type="numeric",
                    expected_answer=str(ans_str if ans_str is not None else "").strip(),
                    expected_numeric=num,
                )
            )

    elif key == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for idx, row in enumerate(ds):
            ans_str = str(row.get("answer") or "").strip()
            if not ans_str:
                ans_str = extract_last_boxed(str(row.get("solution") or "")) or ""
            num = parse_numeric_latex(ans_str)
            problems.append(
                BenchmarkProblem(
                    id=str(row.get("unique_id") or f"math500_{idx}"),
                    benchmark="math500",
                    question=row["problem"].strip(),
                    answer_type="numeric" if num is not None else "symbolic",
                    expected_answer=ans_str,
                    expected_numeric=num,
                )
            )

    elif key == "enem":
        ds = load_dataset("eduagarcia/enem_challenge", split="train")
        for row in ds:
            if row.get("nullified"):
                continue
            qnum = int(row.get("question_number", 0))
            year = int(row.get("exam_year", 0))
            # ENEM Mathematics & Technologies is always questions 136..180.
            if qnum < 136 or year < enem_min_year:
                continue
            choices = _parse_choice_list(row.get("choices"))
            ans_key = str(row.get("answerKey") or "").strip().upper()
            if not choices or ans_key not in choices:
                continue
            problems.append(
                BenchmarkProblem(
                    id=f"enem_{row['id']}",
                    benchmark="enem",
                    question=format_mc_question(row["question"], choices),
                    answer_type="mc",
                    expected_answer=ans_key,
                    choices=choices,
                    year=year,
                )
            )

    elif key in ("fuvest", "unicamp"):
        prefix = "USP_" if key == "fuvest" else "UNICAMP_"
        ds = load_dataset("portuguese-benchmark-datasets/BLUEX", split="questions")
        for row in ds:
            rid = str(row.get("id") or "")
            if not rid.startswith(prefix):
                continue
            if not _bluex_is_math(row):
                continue
            if row.get("has_associated_images"):
                continue
            year = _extract_year_from_id(rid)
            if year is not None and year < bluex_min_year:
                continue
            choices = _parse_choice_list(row.get("alternatives"))
            ans_key = str(row.get("answer") or "").strip().upper()
            if not choices or ans_key not in choices:
                continue
            problems.append(
                BenchmarkProblem(
                    id=rid,
                    benchmark=key,
                    question=format_mc_question(row["question"], choices),
                    answer_type="mc",
                    expected_answer=ans_key,
                    choices=choices,
                    year=year,
                )
            )
    else:
        raise ValueError(f"Unknown benchmark '{name}'. Choose from: gsm8k, math500, enem, fuvest, unicamp")

    if limit is not None and limit > 0:
        problems = problems[:limit]
    return problems


# ---------------------------------------------------------------------------
# Answer extraction & grading
# ---------------------------------------------------------------------------

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", flags=re.IGNORECASE | re.DOTALL)
_MC_LETTER_RE = re.compile(r"\b([A-E])\b", flags=re.IGNORECASE)
_MC_FINAL_PATTERNS = [
    re.compile(r"(?:alternativa|letra|resposta|answer)\s*(?:correta\s*)?(?:é|:|is)?\s*\(?([A-E])\)?\b", flags=re.IGNORECASE),
    re.compile(r"\\boxed\{\s*\(?([A-E])\)?\s*\}", flags=re.IGNORECASE),
]


def extract_answer_text(response: str) -> Optional[str]:
    """Extracts the final answer payload from `<answer>...</answer>`, `\\boxed{...}`, or `#### ...`."""
    matches = _ANSWER_TAG_RE.findall(response)
    if matches:
        return matches[-1].strip()
    boxed = extract_last_boxed(response)
    if boxed:
        return boxed.strip()
    if "####" in response:
        return response.split("####")[-1].strip().splitlines()[0].strip()
    return None


def extract_mc_letter(response: str, valid_letters: Optional[List[str]] = None) -> Optional[str]:
    """Extracts a multiple-choice letter (`A`–`E`) from a model completion."""
    allowed = set(valid_letters or ["A", "B", "C", "D", "E"])

    # 1. Explicit <answer>...</answer> tag
    ans_tag = _ANSWER_TAG_RE.findall(response)
    if ans_tag:
        inner = ans_tag[-1].strip().upper()
        if inner in allowed:
            return inner
        m = _MC_LETTER_RE.search(inner)
        if m and m.group(1).upper() in allowed:
            return m.group(1).upper()

    # 2. Explicit final-answer phrases or \boxed{B}
    for pat in _MC_FINAL_PATTERNS:
        found = pat.findall(response)
        if found:
            cand = found[-1].strip().upper()
            if cand in allowed:
                return cand

    # 3. Last standalone letter A-E in the final 2 lines
    tail = "\n".join(response.strip().splitlines()[-2:])
    found = _MC_LETTER_RE.findall(tail)
    for cand in reversed(found):
        if cand.upper() in allowed:
            return cand.upper()
    return None


def _normalize_latex_expr(expr: str) -> str:
    s = expr.strip().strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**").replace(",", "")
    return s


def grade_prediction(problem: BenchmarkProblem, response: str) -> Tuple[bool, Optional[str]]:
    """Grades a raw model response against `problem.expected_answer`.

    Returns `(is_correct, extracted_prediction)`.
    """
    if problem.answer_type == "mc":
        pred = extract_mc_letter(response, list(problem.choices.keys()))
        return (pred == problem.expected_answer), pred

    raw_ans = extract_answer_text(response)
    pred_num = parse_numeric_latex(raw_ans) if raw_ans is not None else extract_claimed_answer(response)

    if problem.expected_numeric is not None and pred_num is not None:
        return _numbers_match(pred_num, problem.expected_numeric), (raw_ans or str(pred_num))

    if raw_ans is None:
        return False, None

    # Symbolic / string fallback for non-numeric MATH-500 answers (e.g., 3\sqrt{2}, \pi/4)
    if raw_ans.strip().lower() == problem.expected_answer.strip().lower():
        return True, raw_ans
    try:
        e_pred = sp.simplify(sp.sympify(_normalize_latex_expr(raw_ans)))
        e_gold = sp.simplify(sp.sympify(_normalize_latex_expr(problem.expected_answer)))
        if sp.simplify(e_pred - e_gold) == 0:
            return True, raw_ans
    except Exception:
        pass
    return False, raw_ans


def extract_numbers_from_choice(choice_text: str) -> List[float]:
    """Extracts numeric values from a multiple-choice option string (handles PT-BR decimal commas)."""
    # Convert Brazilian decimal commas like `12,5` -> `12.5` (without breaking lists like `1, 2`)
    cleaned = re.sub(r"(\d),(\d)", r"\1.\2", choice_text)
    nums: List[float] = []
    for tok in re.findall(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", cleaned):
        if "/" in tok:
            num_s, den_s = tok.split("/", 1)
            den = float(den_s)
            if den != 0.0:
                nums.append(float(num_s) / den)
            continue
        val = parse_numeric_latex(tok)
        if val is not None:
            nums.append(val)
    return nums


def select_blind_mcts_answer(
    problem: BenchmarkProblem,
    tree: Any,
    verified_leaf_ids: Optional[List[int]] = None,
) -> Tuple[Optional[str], bool, Optional[str]]:
    """Blindly selects the best answer from a finished MCTS tree (NO `expected_answer` used!).

    Strategy:
      1. If any terminal leaf was symbolically verified by Malba + SymPy (`q > 0`),
         pick the answer with the highest verified vote count (tie-break: highest `q`, then visits).
      2. Otherwise, fall back to majority vote across all terminal leaves' extracted answers
         (so Malba false negatives never degrade below MCTS majority voting).

    Returns `(selected_prediction, was_malba_verified, selected_solution_text)`.
    """
    verified_votes: Counter = Counter()
    all_votes: Counter = Counter()
    best_solution_for_pred: Dict[str, Tuple[float, int, str]] = {}

    leaf_ids = verified_leaf_ids if verified_leaf_ids is not None else list(range(len(tree)))
    for nid in leaf_ids:
        node = tree.node(nid)
        if not node.is_terminal:
            continue
        sol_text = tree.get_solution_text(nid, "\n")
        if problem.answer_type == "mc":
            pred = extract_mc_letter(sol_text, list(problem.choices.keys()))
        else:
            raw = extract_answer_text(sol_text)
            if raw is not None:
                num = parse_numeric_latex(raw)
                pred = f"{num:.6g}" if num is not None else raw.strip()
            else:
                num = extract_claimed_answer(sol_text)
                pred = f"{num:.6g}" if num is not None else None
        if pred is None:
            continue

        q = float(node.q_value) if node.q_value is not None else 0.0
        vis = int(node.visits)
        all_votes[pred] += max(1, vis)
        if q > 0.0:
            verified_votes[pred] += max(1, vis)

        prev = best_solution_for_pred.get(pred)
        if prev is None or (q, vis) > (prev[0], prev[1]):
            best_solution_for_pred[pred] = (q, vis, sol_text)

    if verified_votes:
        winner = verified_votes.most_common(1)[0][0]
        return winner, True, best_solution_for_pred[winner][2]
    if all_votes:
        winner = all_votes.most_common(1)[0][0]
        return winner, False, best_solution_for_pred[winner][2]
    return None, False, None
