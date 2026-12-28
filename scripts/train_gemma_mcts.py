"""CLI entry point for Stage 2 MCTS-GRPO + Value Head training (`Gemma-3-1B-Malba`).

Pairs full-parameter `google/gemma-3-1b-it` (bf16 + Adafactor + gradient checkpointing)
with our native Rust `malba_mcts` virtual-loss MCTS engine and fused `Malba-RL-v5` + SymPy
symbolic verifier.

Examples:
    # Full training run (logs to MLflow sqlite:///mlruns.db)
    uv run -m scripts.train_gemma_mcts

    # Quick 2-step GPU smoke test (no MLflow)
    uv run -m scripts.train_gemma_mcts --max-steps 2 --problems-per-step 2 --eval-max-problems 4 --no-mlflow
"""
import argparse
from pathlib import Path

import mlflow
import torch
from transformers import AutoModelForCausalLM

from src.mcts.gemma_solver import DEFAULT_GEMMA_MODEL_ID, GemmaPolicyValue
from src.mcts.malba_verifier import DEFAULT_MALBA_CHECKPOINT, MalbaVerifier
from src.mcts.search import SearchConfig
from src.trainer.mcts_grpo import MCTSGRPOConfig, MCTSGRPOTrainer, load_parquet_rows
from src.utils.logger import get_logger

_logger = get_logger("train_gemma_mcts", level="INFO")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 MCTS-GRPO + Value Head full fine-tuning for Gemma-3-1B-Malba."
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_GEMMA_MODEL_ID)
    parser.add_argument("--malba-checkpoint", type=Path, default=DEFAULT_MALBA_CHECKPOINT)
    parser.add_argument(
        "--train-parquet", type=Path, default=Path("data/posttraining/gemma_mcts/train.parquet")
    )
    parser.add_argument(
        "--val-parquet", type=Path, default=Path("data/posttraining/gemma_mcts/val.parquet")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("models/gemma_malba_mcts"))
    parser.add_argument("--experiment-name", type=str, default="Gemma_Malba_MCTS_GRPO")
    parser.add_argument("--run-name", type=str, default=None)

    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--problems-per-step", type=int, default=4)
    parser.add_argument(
        "--target-groups",
        type=int,
        default=32,
        help="DAPO-style dynamic batching: accumulate this many non-zero-variance MCTS problems per optimizer step (0 disables and uses fixed --problems-per-step).",
    )
    parser.add_argument("--num-inner-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--value-lr", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.9, help="First-moment momentum for Adafactor (0.0 disables).")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--no-cosine-lr", action="store_true", help="Disable cosine LR decay (use constant --lr).")
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--value-loss-coef", type=float, default=0.0)
    parser.add_argument("--value-head-warmup-steps", type=int, default=1_000_000)
    parser.add_argument("--logprob-chunk-size", type=int, default=256)
    parser.add_argument(
        "--dr-grpo",
        action="store_true",
        help="Disable std division in GRPO advantages (Dr. GRPO mean-centering); default uses vanilla GRPO / std.",
    )

    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--malba-samples", type=int, default=8)
    parser.add_argument(
        "--partial-credit",
        type=float,
        default=0.0,
        help="Reward for right final answer when Malba fails verification (0.0 = strict binary symbolic reward).",
    )
    parser.add_argument(
        "--grpo-mode",
        type=str,
        choices=["full_path", "step_level"],
        default="full_path",
        help="GRPO group extraction: 'full_path' trains on all unique verified root-to-leaf MCTS paths; 'step_level' uses visited sibling steps.",
    )

    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--eval-max-problems", type=int, default=64)
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--resume-from", type=Path, default=None, help="Checkpoint dir to resume policy weights from (ref_backbone stays base --model-id)")
    parser.add_argument("--start-step", type=int, default=0, help="Step index to resume from (e.g. 50 when resuming from step_50)")
    parser.add_argument("--mlflow-run-id", type=str, default=None, help="Existing MLflow run ID to append metrics to seamlessly")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    _logger.info(f"Starting Gemma-3-1B-Malba MCTS-GRPO on device={device} dtype={dtype}")

    if not args.train_parquet.exists():
        raise FileNotFoundError(
            f"{args.train_parquet} not found — run `make prepare-gemma-dataset` first."
        )
    if not args.malba_checkpoint.exists():
        raise FileNotFoundError(
            f"Malba checkpoint not found at {args.malba_checkpoint}."
        )

    train_rows = load_parquet_rows(args.train_parquet)
    val_rows = load_parquet_rows(args.val_parquet) if args.val_parquet.exists() else []
    _logger.info(f"Loaded Stage 2 dataset: train={len(train_rows):,} val={len(val_rows):,}")

    # 1. Policy + Value Head (full-parameter bf16 with gradient checkpointing)
    policy_source = str(args.resume_from) if args.resume_from else args.model_id
    _logger.info(f"Loading policy model: {policy_source}")
    policy = GemmaPolicyValue(
        model_id=policy_source,
        device=device,
        dtype=dtype,
        gradient_checkpointing=(device == "cuda"),
    )
    if args.resume_from:
        policy.load_value_head(args.resume_from)

    # 2. Frozen reference backbone for KL anchor
    _logger.info(f"Loading frozen reference backbone: {args.model_id}")
    ref_backbone = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype).to(device)
    ref_backbone.eval()

    # 3. Frozen fused Malba + SymPy symbolic verifier
    _logger.info(f"Loading Malba verifier from {args.malba_checkpoint} (pass@{args.malba_samples})")
    verifier = MalbaVerifier(
        checkpoint_path=args.malba_checkpoint,
        device=device,
        num_samples=args.malba_samples,
        partial_credit=args.partial_credit,
    )

    output_dir = args.output_dir / args.run_name if args.run_name else args.output_dir
    _logger.info(f"Checkpoints & MCTS trees will be saved under: {output_dir}")

    config = MCTSGRPOConfig(
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        output_dir=output_dir,
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        max_steps=args.max_steps,
        problems_per_step=args.problems_per_step,
        target_groups=args.target_groups,
        num_inner_epochs=args.num_inner_epochs,
        lr=args.lr,
        value_lr=args.value_lr,
        beta1=args.beta1 if args.beta1 > 0.0 else None,
        warmup_steps=args.warmup_steps,
        use_cosine_lr=not args.no_cosine_lr,
        kl_coef=args.kl_coef,
        clip_epsilon=args.clip_epsilon,
        value_loss_coef=args.value_loss_coef,
        value_head_warmup_steps=args.value_head_warmup_steps,
        logprob_chunk_size=args.logprob_chunk_size,
        normalize_advantage_std=not args.dr_grpo,
        eval_interval=args.eval_interval,
        eval_max_problems=args.eval_max_problems,
        save_interval=args.save_interval,
        seed=args.seed,
        search=SearchConfig(
            num_batches=args.num_batches,
            batch_size=args.batch_size,
            num_candidates=args.num_candidates,
            max_depth=args.max_depth,
            malba_samples=args.malba_samples,
            grpo_mode=args.grpo_mode,
        ),
    )

    if not args.no_mlflow:
        mlflow.set_tracking_uri("sqlite:///mlruns.db")

    trainer = MCTSGRPOTrainer(
        policy=policy,
        ref_backbone=ref_backbone,
        verifier=verifier,
        config=config,
        train_rows=train_rows,
        val_rows=val_rows,
    )
    trainer.train(
        use_mlflow=not args.no_mlflow,
        start_step=args.start_step,
        mlflow_run_id=args.mlflow_run_id,
    )


if __name__ == "__main__":
    main()
