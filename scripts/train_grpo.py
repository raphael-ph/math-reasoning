"""This is the script to run GRPO post-training for the Formalizer Model.

Starts from an SFT checkpoint (the model already knows the <|user|>/<|assistant|>
prompt format and how to emit sympy code — GRPO is what pushes it towards actually
running and getting the right answer). Both the trained policy and the frozen
reference model (used for the KL penalty) are initialized from the same checkpoint.
"""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from src.models.transformer import Transformer
from src.rewards.sympy_execution import SympyRewardFn
from src.trainer.grpo import GRPOConfig, GRPOPromptDataset, GRPOTrainer
from src.utils.logger import get_logger

# --- CONFIGURATION AND GLOBAL VARIABLES ---
# Paths
TOKENIZER_PATH = "data/vocab/tokenizer_vocab.json"
VOCAB_METADATA_PATH = "data/corpus/metadata.json"
CORPUS_PATH = "data/posttraining/metamath_sympy"
FINAL_MODEL_PATH = "models/grpo/formalizer_v5/final_model.pt"
# Not best_model.pt: SFT was deliberately trained to overfit (see TODO.md / scripts/train_sft.py,
# 12k steps "to force overfit", following the InstructGPT paper's finding that the
# lowest-val-loss checkpoint underperforms a later, overfit one for downstream RL).
# best_model.pt tracks lowest val loss and would likely pick an early, pre-overfit
# checkpoint here — final_model.pt is the actual last-step model this project wants.
DEFAULT_SFT_MODEL_PATH = "models/sft/formalizer_v3/final_model.pt"

# ---------------- Global Vars --------------------
with open(VOCAB_METADATA_PATH, "rb") as file:
    f = file.read()
    vocab_config = json.loads(f)

VOCAB_SIZE = vocab_config["vocab_size"]
CONTEXT_SIZE = vocab_config["context_size"]
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
logger = get_logger("grpo_trainer")
# -------------------------------------------------

config = GRPOConfig(
    vocab_size=VOCAB_SIZE,
    context_size=CONTEXT_SIZE,
    n_embeddings=912,
    n_heads=12,
    n_layer=12,
    # 15k prompts in grpo_train at effective batch_size=8 -> 1,875 steps is 1 full epoch.
    # 2,000 steps covers ~1.07 epochs; feasible now with KVCache + per-sequence EOS early stop.
    max_iters=2_000,
    # 5 * batch_size(8) = 40 val prompts (320 completions) per eval
    eval_iters=5,
    eval_interval=100,
    checkpoint_interval=250,
    # Effective batch of 8 prompts (64 completions) per optimizer step, accumulated over
    # 4 micro-batches of 2 prompts so peak VRAM stays identical to batch_size=2 on 16GB.
    batch_size=8,
    micro_batch_size=2,
    # Raised from 1e-6 (which yielded mean_kl=0.0075 after 1k steps on this ~120M model,
    # barely moving off SFT) to 3e-6 with a slightly looser KL penalty (0.02).
    learning_rate=3e-6,
    warmup_steps=50,
    device="cuda",
    final_model_path=FINAL_MODEL_PATH,
    # GRPO-specific
    group_size=8,
    # 2 inner epochs per rollout batch: doubles gradient updates per rollout (same peak VRAM)
    # and activates PPO ratio clipping on the second pass.
    num_inner_epochs=2,
    kl_coef=0.02,
    # Measured directly against the scraped corpus (metamath_sympy_shard_0000.parquet):
    # completion token lengths are median=346, p95=647, max=1094 — a 256-token budget
    # would truncate 78% of completions before they ever reach print()/EOS, making
    # nearly every reward 0 for running out of tokens rather than for being wrong.
    # 768 leaves only ~1.8% truncated; GRPOTrainer dynamically caps prompts at 512 and
    # gives generation min(768, context_size - prompt_len).
    max_new_tokens=768,
    top_p=0.9,
    temperature=0.8,
    # separate experiment so v5 (controlled ablation: identical to v4 except with
    # AST + metamorphic input-perturbation anti-reward-hacking in SympyRewardFn)
    # doesn't overwrite or mix with v4 ("Formalizer_GRPO_v4")
    experiment_name="Formalizer_GRPO_v5",
)

def load_sft_model(checkpoint_path: Path, cfg: GRPOConfig) -> Transformer:
    """Builds a fresh Transformer and loads SFT weights — used twice, once for the
    trained policy and once for the frozen reference model, so each gets its own
    independent copy of the weights rather than sharing tensors."""
    model = Transformer(
        vocab_size=cfg.vocab_size,
        emb_dim=cfg.n_embeddings,
        context_size=cfg.context_size,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layer,
    )

    state = torch.load(checkpoint_path, map_location=cfg.device, weights_only=False)
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state_dict)

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sft-model",
        type=str,
        default=DEFAULT_SFT_MODEL_PATH,
        help="Path to the SFT checkpoint both the policy and reference model start from",
    )
    parser.add_argument("--corpus-path", type=str, default=CORPUS_PATH)
    parser.add_argument("--final-model-path", type=str, default=FINAL_MODEL_PATH)
    parser.add_argument("--experiment-name", type=str, default=config.experiment_name)
    parser.add_argument("--max-iters", type=int, default=config.max_iters)
    parser.add_argument("--lr", type=float, default=config.learning_rate)
    parser.add_argument("--kl-coef", type=float, default=config.kl_coef)
    args = parser.parse_args()

    run_config = config.model_copy(
        update={
            "final_model_path": args.final_model_path,
            "experiment_name": args.experiment_name,
            "max_iters": args.max_iters,
            "learning_rate": args.lr,
            "kl_coef": args.kl_coef,
        }
    )

    train_ds = GRPOPromptDataset(corpus_path=Path(args.corpus_path), split="train")
    val_ds = GRPOPromptDataset(corpus_path=Path(args.corpus_path), split="val")

    sft_model_path = Path(args.sft_model)
    logger.info(
        f"Loading policy + reference model from {sft_model_path} "
        f"(corpus={args.corpus_path}, exp={run_config.experiment_name}, max_iters={run_config.max_iters})"
    )
    policy_model = load_sft_model(sft_model_path, run_config)
    ref_model = load_sft_model(sft_model_path, run_config)

    total = sum(p.numel() for p in policy_model.parameters())
    logger.info(f"Total parameters: {total/1e6:.1f}M")

    reward_fn = SympyRewardFn()

    trainer = GRPOTrainer(
        model=policy_model,
        ref_model=ref_model,
        reward_fn=reward_fn,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        val_dataset=val_ds,
        config=run_config,
    )

    trainer.train()
