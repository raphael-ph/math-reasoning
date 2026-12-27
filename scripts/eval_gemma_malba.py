"""Blind Stage 2 Benchmark Evaluation Suite (`Gemma-3-1B-Malba` vs. Baselines).

Evaluates strictly held-out Math-only benchmarks with ZERO ground-truth leakage during search:
  - `gsm8k`:   GSM8K test (1,319 numeric problems)
  - `math500`: MATH-500 test (500 competition math problems)
  - `enem`:    ENEM Math-only (recent years, default >= 2022)
  - `fuvest`:  USP/FUVEST Math-only via BLUEX (text-only, recent years, default >= 2022)
  - `unicamp`: UNICAMP Math-only via BLUEX (text-only, recent years, default >= 2022)

Supported arms (`--arms`):
  - `gemma_base_cot`:   Base `google/gemma-3-1b-it` (greedy CoT)
  - `gemma_base_mcts`:  Base `google/gemma-3-1b-it` + Rust MCTS + `Malba-RL-v5` (blind)
  - `gemma_rl_cot`:     Fine-tuned `--checkpoint` (greedy CoT)
  - `gemma_rl_mcts`:    Fine-tuned `--checkpoint` + Rust MCTS + `Malba-RL-v5` (blind)
  - `qwen25_math_1.5b`: `Qwen/Qwen2.5-Math-1.5B-Instruct` (greedy CoT)
  - `qwen25_1.5b`:      `Qwen/Qwen2.5-1.5B-Instruct` (greedy CoT)
  - `deepseek_r1_1.5b`: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (greedy CoT)
  - `qwen25_0.5b`:      `Qwen/Qwen2.5-0.5B-Instruct` (greedy CoT)

Incremental resume: every problem is appended to `<output-dir>/<arm>/<benchmark>.jsonl`.
Re-running skips already-completed problem IDs automatically.

Examples:
    # Fast smoke test (5 problems/benchmark)
    uv run --no-sync -m scripts.eval_gemma_malba --arms gemma_base_cot gemma_base_mcts --benchmarks enem fuvest unicamp --limit 5 --no-mlflow

    # Full Brazilian exams ablation (4 core arms)
    uv run --no-sync -m scripts.eval_gemma_malba --arms gemma_base_cot gemma_rl_cot gemma_base_mcts gemma_rl_mcts --benchmarks enem fuvest unicamp
"""
import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.eval.benchmarks import (
    BenchmarkProblem,
    extract_mc_letter,
    extract_numbers_from_choice,
    grade_prediction,
    load_benchmark,
    select_blind_mcts_answer,
)
from src.mcts.gemma_solver import DEFAULT_GEMMA_MODEL_ID, GemmaPolicyValue, build_step_prompt
from src.mcts.malba_verifier import (
    DEFAULT_MALBA_CHECKPOINT,
    MalbaVerifier,
    VerificationResult,
    _numbers_match,
    score_verification,
    strip_reasoning_tags,
)
from src.mcts.search import SearchConfig, run_mcts_search
from src.utils.logger import get_logger

_logger = get_logger("eval_gemma_malba", level="INFO")

BASELINE_HF_MODELS: Dict[str, str] = {
    "qwen25_math_1.5b": "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "qwen25_1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "deepseek_r1_1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "qwen25_0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
}

ALL_ARMS = [
    "gemma_base_cot",
    "gemma_rl_cot",
    "gemma_base_mcts",
    "gemma_rl_mcts",
    *BASELINE_HF_MODELS.keys(),
]
ALL_BENCHMARKS = ["gsm8k", "math500", "enem", "fuvest", "unicamp"]

_COT_NUMERIC_SYSTEM = (
    "Solve the math problem step by step in clear natural language. "
    "Put your final numeric or symbolic answer inside <answer>...</answer> tags."
)
_MC_PROMPT_INSTRUCTIONS: Dict[str, str] = {
    "en": (
        "Solve this Portuguese math problem step by step in English. "
        "Show all equations and intermediate calculations clearly in English, and at the end write ONLY "
        "the letter of the correct choice inside <answer>LETTER</answer> tags (e.g., <answer>B</answer>)."
    ),
    "pt": (
        "Resolva a questão de matemática passo a passo com clareza. "
        "Ao final, escreva apenas a letra da alternativa correta dentro das tags "
        "<answer>LETRA</answer> (por exemplo, <answer>B</answer>)."
    ),
}


class BlindMCVerifier:
    """Blind test-time Malba + SymPy verifier for multiple-choice questions (`expected_answer=None`).

    Runs `Malba-RL-v5` on Gemma's reasoning steps and checks whether the faithfully computed
    SymPy value appears among the numeric values of Gemma's chosen alternative (`A`–`E`).
    Never sees ground truth.
    """

    def __init__(self, base_verifier: MalbaVerifier, choices: Dict[str, str]):
        self.base_verifier = base_verifier
        self.choices = choices

    def verify_solution(
        self,
        solution_text: str,
        expected_answer: Optional[float] = None,
        num_samples: Optional[int] = None,
    ) -> VerificationResult:
        _ = expected_answer  # strictly blind at test time
        letter = extract_mc_letter(solution_text, list(self.choices.keys()))
        if letter is None or letter not in self.choices:
            return VerificationResult(reward=0.0)

        choice_nums = extract_numbers_from_choice(self.choices[letter])
        if not choice_nums:
            return VerificationResult(reward=0.0)

        k = num_samples or self.base_verifier.num_samples
        clean_cot = strip_reasoning_tags(solution_text)
        sympy_codes = self.base_verifier._generate_sympy(clean_cot, num_samples=k)
        # Reuse Malba's exact execution + AST + input-jitter consensus pipeline.
        res = score_verification(solution_text, sympy_codes, expected_answer=None)
        agrees = res.malba_faithful and any(
            _numbers_match(res.malba_prediction, c_val) for c_val in choice_nums
        )
        return VerificationResult(
            reward=1.0 if agrees else 0.0,
            malba_prediction=res.malba_prediction,
            malba_faithful=res.malba_faithful,
            malba_agrees=agrees,
            sympy_codes=sympy_codes,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blind Stage 2 Benchmark Evaluation Suite.")
    parser.add_argument("--arms", nargs="+", default=["gemma_base_cot", "gemma_rl_cot", "gemma_base_mcts", "gemma_rl_mcts"], choices=ALL_ARMS)
    parser.add_argument("--benchmarks", nargs="+", default=ALL_BENCHMARKS, choices=ALL_BENCHMARKS)
    parser.add_argument("--model-id", type=str, default=DEFAULT_GEMMA_MODEL_ID)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/gemma_malba_mcts/gemma_malba_v8/best_model"))
    parser.add_argument("--malba-checkpoint", type=Path, default=DEFAULT_MALBA_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=Path("results/eval_stage2"))
    parser.add_argument("--limit", type=int, default=None, help="Optional max problems per benchmark")
    parser.add_argument("--enem-min-year", type=int, default=2022, help="Minimum ENEM year (default 2022 = 2022-2023)")
    parser.add_argument("--bluex-min-year", type=int, default=2022, help="Minimum FUVEST/UNICAMP year (default 2022 = 2022-2025)")

    # Generation & MCTS inference settings
    parser.add_argument("--max-cot-tokens", type=int, default=768)
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--malba-samples", type=int, default=8)
    parser.add_argument(
        "--mc-prompt-lang",
        type=str,
        choices=["en", "pt"],
        default="en",
        help="Reasoning language for Portuguese MC exams (ENEM/FUVEST/UNICAMP): 'en' (MGSM English-CoT, default) or 'pt'.",
    )

    parser.add_argument("--experiment-name", type=str, default="Stage2_Benchmark_Arena")
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args()


def _load_completed_ids(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        done[rec["id"]] = rec
    return done


def _append_record(jsonl_path: Path, rec: Dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@torch.no_grad()
def run_hf_cot(
    model: Any,
    tokenizer: Any,
    problem: BenchmarkProblem,
    device: str,
    max_new_tokens: int,
    use_gemma_step_prompt: bool = False,
    mc_prompt_lang: str = "en",
) -> Tuple[str, int]:
    """Runs single-pass greedy CoT on a problem and returns `(response_text, n_gen_tokens)`."""
    if use_gemma_step_prompt and problem.answer_type != "mc":
        prompt = build_step_prompt(tokenizer, [problem.question])
    else:
        sys_msg = _MC_PROMPT_INSTRUCTIONS[mc_prompt_lang] if problem.answer_type == "mc" else _COT_NUMERIC_SYSTEM
        messages = [{"role": "user", "content": f"{sys_msg}\n\n{problem.question}"}]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"User: {messages[0]['content']}\nAssistant:\n"

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        "use_cache": True,
    }
    if use_gemma_step_prompt and problem.answer_type != "mc":
        gen_kwargs["stop_strings"] = ["</answer>"]
        gen_kwargs["tokenizer"] = tokenizer

    out = model.generate(**inputs, **gen_kwargs)
    gen_ids = out[0, prompt_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if use_gemma_step_prompt and problem.answer_type != "mc":
        text = f"<step>{text}"
    return text, int(gen_ids.shape[0])


def run_blind_mcts(
    solver: GemmaPolicyValue,
    malba: MalbaVerifier,
    problem: BenchmarkProblem,
    search_cfg: SearchConfig,
    mc_prompt_lang: str = "en",
) -> Tuple[Optional[str], bool, Optional[str], int, int]:
    """Runs 100% blind Rust MCTS + Malba (`expected_answer=None`)."""
    question_prompt = problem.question
    if problem.answer_type == "mc":
        question_prompt = f"{problem.question}\n\n{_MC_PROMPT_INSTRUCTIONS[mc_prompt_lang]}"
        verifier: Any = BlindMCVerifier(malba, problem.choices)
    else:
        verifier = malba

    res = run_mcts_search(
        question=question_prompt,
        solver=solver,
        verifier=verifier,
        expected_answer=None,  # STRICTLY BLIND!
        config=search_cfg,
    )
    pred, was_verified, sol_text = select_blind_mcts_answer(problem, res.tree)
    return pred, was_verified, sol_text, int(res.rollout_tokens), int(res.n_expansions)


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_arm(
    arm: str,
    benchmarks_map: Dict[str, List[BenchmarkProblem]],
    args: argparse.Namespace,
    device: str,
    dtype: torch.dtype,
    malba_verifier: Optional[MalbaVerifier],
) -> Dict[str, Dict[str, float]]:
    """Evaluates one arm across all selected benchmarks with incremental JSONL resume."""
    is_mcts = arm in ("gemma_base_mcts", "gemma_rl_mcts")
    is_gemma = arm.startswith("gemma_")

    # Check if every benchmark for this arm is already 100% done before loading weights!
    pending_any = False
    for bname, probs in benchmarks_map.items():
        done = _load_completed_ids(args.output_dir / arm / f"{bname}.jsonl")
        if any(p.id not in done for p in probs):
            pending_any = True
            break

    solver: Optional[GemmaPolicyValue] = None
    hf_model: Any = None
    hf_tok: Any = None

    if pending_any:
        if is_gemma:
            src = str(args.checkpoint) if "rl" in arm else args.model_id
            _logger.info(f"[{arm}] Loading GemmaPolicyValue from {src}...")
            solver = GemmaPolicyValue(
                model_id=src,
                device=device,
                dtype=dtype,
                gradient_checkpointing=False,
            )
            solver.eval()
        else:
            repo_id = BASELINE_HF_MODELS[arm]
            _logger.info(f"[{arm}] Loading baseline HF model {repo_id}...")
            hf_tok = AutoTokenizer.from_pretrained(repo_id)
            if hf_tok.pad_token_id is None:
                hf_tok.pad_token = hf_tok.eos_token
            hf_model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype).to(device)
            hf_model.eval()

    search_cfg = SearchConfig(
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        num_candidates=args.num_candidates,
        max_depth=args.max_depth,
        malba_samples=args.malba_samples,
        use_value_head=False,
    )

    summary: Dict[str, Dict[str, float]] = {}

    for bname, probs in benchmarks_map.items():
        jsonl_path = args.output_dir / arm / f"{bname}.jsonl"
        done_map = _load_completed_ids(jsonl_path)
        t0 = time.time()

        for idx, prob in enumerate(probs):
            if prob.id in done_map:
                continue

            t_prob = time.time()
            if is_mcts:
                assert solver is not None and malba_verifier is not None
                pred, malba_ver, sol_text, n_tok, n_exp = run_blind_mcts(
                    solver,
                    malba_verifier,
                    prob,
                    search_cfg,
                    mc_prompt_lang=args.mc_prompt_lang,
                )
                # Grade the blindly selected solution (or extracted prediction directly)
                if sol_text is not None:
                    is_ok, ext_pred = grade_prediction(prob, sol_text)
                else:
                    is_ok, ext_pred = False, pred
                rec = {
                    "id": prob.id,
                    "benchmark": bname,
                    "arm": arm,
                    "year": prob.year,
                    "expected": prob.expected_answer,
                    "predicted": ext_pred if ext_pred is not None else pred,
                    "correct": bool(is_ok),
                    "malba_verified": bool(malba_ver),
                    "tokens": n_tok,
                    "expansions": n_exp,
                    "elapsed_s": round(time.time() - t_prob, 2),
                }
            else:
                model_obj = solver.backbone if is_gemma else hf_model
                tok_obj = solver.tokenizer if is_gemma else hf_tok
                # DeepSeek-R1-Distill uses <think>...</think> and benefits from slightly more tokens
                max_toks = max(args.max_cot_tokens, 1536) if "deepseek_r1" in arm else args.max_cot_tokens
                resp, n_tok = run_hf_cot(
                    model_obj,
                    tok_obj,
                    prob,
                    device=device,
                    max_new_tokens=max_toks,
                    use_gemma_step_prompt=is_gemma,
                    mc_prompt_lang=args.mc_prompt_lang,
                )
                is_ok, ext_pred = grade_prediction(prob, resp)
                rec = {
                    "id": prob.id,
                    "benchmark": bname,
                    "arm": arm,
                    "year": prob.year,
                    "expected": prob.expected_answer,
                    "predicted": ext_pred,
                    "correct": bool(is_ok),
                    "malba_verified": False,
                    "tokens": n_tok,
                    "elapsed_s": round(time.time() - t_prob, 2),
                }

            _append_record(jsonl_path, rec)
            done_map[prob.id] = rec

            if (idx + 1) % 10 == 0 or (idx + 1) == len(probs):
                acc_so_far = sum(1 for p in probs if p.id in done_map and done_map[p.id]["correct"])
                seen = sum(1 for p in probs if p.id in done_map)
                _logger.info(
                    f"[{arm} | {bname}] {seen}/{len(probs)} acc={acc_so_far/seen:.2%} "
                    f"({acc_so_far}/{seen}) elapsed={time.time() - t0:.0f}s"
                )

        recs = [done_map[p.id] for p in probs if p.id in done_map]
        n = len(recs)
        acc = sum(1 for r in recs if r["correct"]) / n if n else 0.0
        ver_rate = sum(1 for r in recs if r.get("malba_verified")) / n if n else 0.0
        avg_tok = sum(r.get("tokens", 0) for r in recs) / n if n else 0.0
        summary[bname] = {"n": float(n), "accuracy": acc, "malba_verified_rate": ver_rate, "avg_tokens": avg_tok}

    del solver, hf_model, hf_tok
    _free_cuda()
    return summary


def print_markdown_table(all_results: Dict[str, Dict[str, Dict[str, float]]], benchmarks: List[str]) -> str:
    header = "| Arm | " + " | ".join(b.upper() for b in benchmarks) + " | Macro Avg |"
    sep = "| :--- | " + " | ".join(":---:" for _ in benchmarks) + " | :---: |"
    rows = [header, sep]
    for arm, bmap in all_results.items():
        accs = []
        cells = []
        for b in benchmarks:
            if b in bmap and bmap[b]["n"] > 0:
                a = bmap[b]["accuracy"]
                accs.append(a)
                cells.append(f"{a:.1%} ({int(round(a * bmap[b]['n']))}/{int(bmap[b]['n'])})")
            else:
                cells.append("—")
        macro = f"{sum(accs)/len(accs):.1%}" if accs else "—"
        rows.append(f"| `{arm}` | " + " | ".join(cells) + f" | **{macro}** |")
    table = "\n".join(rows)
    print("\n" + table + "\n")
    return table


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    _logger.info(f"Starting Blind Stage 2 Benchmark Suite on device={device} dtype={dtype}")

    benchmarks_map: Dict[str, List[BenchmarkProblem]] = {}
    for bname in args.benchmarks:
        probs = load_benchmark(
            bname,
            limit=args.limit,
            enem_min_year=args.enem_min_year,
            bluex_min_year=args.bluex_min_year,
        )
        benchmarks_map[bname] = probs
        _logger.info(f"Loaded benchmark `{bname}`: {len(probs)} strictly Math-only problems")

    needs_malba = any(a in ("gemma_base_mcts", "gemma_rl_mcts") for a in args.arms)
    malba_verifier: Optional[MalbaVerifier] = None
    if needs_malba:
        _logger.info(f"Loading frozen Malba from {args.malba_checkpoint} (k={args.malba_samples})...")
        malba_verifier = MalbaVerifier(
            checkpoint_path=args.malba_checkpoint,
            device=device,
            num_samples=args.malba_samples,
            partial_credit=0.0,
        )

    if not args.no_mlflow:
        mlflow.set_tracking_uri("sqlite:///mlruns.db")
        mlflow.set_experiment(args.experiment_name)

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arm in args.arms:
        res = evaluate_arm(arm, benchmarks_map, args, device, dtype, malba_verifier)
        all_results[arm] = res

        if not args.no_mlflow:
            with mlflow.start_run(run_name=arm):
                mlflow.log_params(
                    {
                        "arm": arm,
                        "checkpoint": str(args.checkpoint) if "rl" in arm else "",
                        "malba_checkpoint": str(args.malba_checkpoint) if "mcts" in arm else "",
                        "mc_prompt_lang": args.mc_prompt_lang,
                        "enem_min_year": args.enem_min_year,
                        "bluex_min_year": args.bluex_min_year,
                        "limit": str(args.limit),
                        "num_batches": args.num_batches,
                        "max_depth": args.max_depth,
                        "malba_samples": args.malba_samples,
                    }
                )
                flat_metrics: Dict[str, float] = {}
                accs: List[float] = []
                for bname, stats in res.items():
                    flat_metrics[f"{bname}_accuracy"] = stats["accuracy"]
                    flat_metrics[f"{bname}_malba_verified_rate"] = stats["malba_verified_rate"]
                    flat_metrics[f"{bname}_avg_tokens"] = stats["avg_tokens"]
                    accs.append(stats["accuracy"])
                if accs:
                    flat_metrics["macro_accuracy"] = sum(accs) / len(accs)
                mlflow.log_metrics(flat_metrics)

    table = print_markdown_table(all_results, args.benchmarks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "leaderboard.md").write_text(table + "\n", encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    _logger.info(f"Saved leaderboard to {args.output_dir / 'leaderboard.md'}")


if __name__ == "__main__":
    main()
