"""Stage 2 MCTS-GRPO + Value Head Trainer (`Gemma-3-1B-Malba`).

Reuses our Stage 1 `src/trainer/grpo_math.py` (`group_advantages`, chunked fp32
`sequence_logprobs`, clipped surrogate + Schulman k3 KL `grpo_loss`) on variable-size
sibling groups exported by the native Rust `malba_mcts.MctsTree`, jointly trained with
an AlphaProof/AlphaZero-style Value Head (`F.binary_cross_entropy(V_theta(s), Q_mcts)`).

Full-parameter fine-tuning via `Adafactor` (Shazeer & Stern, ICML 2018) with
gradient checkpointing so `Gemma-3-1B` (bf16) + frozen `ref_backbone` (bf16) + fused
`Malba-RL-v5` (350 MB) fit comfortably on a single 16 GB GPU.
"""
import math
import random
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlflow
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch.optim.lr_scheduler import LambdaLR
from transformers.optimization import Adafactor

from . import grpo_math
from ..mcts.gemma_solver import GemmaPolicyValue, build_step_prompt
from ..mcts.malba_verifier import _numbers_match, extract_claimed_answer
from ..mcts.search import LeafVerifier, SearchConfig, run_mcts_search
from ..mcts.visualize import (
    SerializedTree,
    save_tree_json,
    serialize_search_result,
    tree_to_mermaid,
)
from ..utils.logger import get_logger

_logger = get_logger("mcts_grpo", level="INFO")


class MCTSGRPOConfig(BaseModel):
    experiment_name: str = Field(default="Gemma_Malba_MCTS_GRPO")
    run_name: Optional[str] = Field(default=None)
    output_dir: Path = Field(default=Path("models/gemma_malba_mcts"))
    train_parquet: Path = Field(default=Path("data/posttraining/gemma_mcts/train.parquet"))
    val_parquet: Path = Field(default=Path("data/posttraining/gemma_mcts/val.parquet"))

    max_steps: int = Field(default=500, ge=1)
    problems_per_step: int = Field(default=4, ge=1)
    # DAPO-style dynamic batching: when > 0, keep rolling out MCTS trees and streaming
    # per-problem `.backward()` until `target_groups` non-zero-variance groups accumulate
    # before calling `optimizer.step()`. Zero extra VRAM, dramatically lower gradient noise.
    target_groups: int = Field(default=0, ge=0)
    num_inner_epochs: int = Field(default=1, ge=1)

    lr: float = Field(default=1e-6, gt=0.0)
    value_lr: float = Field(default=1e-4, gt=0.0)
    beta1: Optional[float] = Field(default=0.9)
    warmup_steps: int = Field(default=0, ge=0)
    use_cosine_lr: bool = Field(default=False)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    clip_epsilon: float = Field(default=0.2, gt=0.0)
    kl_coef: float = Field(default=0.02, ge=0.0)
    value_loss_coef: float = Field(default=0.0, ge=0.0)
    advantage_eps: float = Field(default=1e-4, gt=0.0)
    # With strict binary symbolic rewards (partial_credit=0.0), vanilla GRPO std normalization
    # preserves full +/-1.0 reward-to-KL strength without amplifying unverified shortcuts;
    # set False (--dr-grpo) to reproduce the v6 Dr. GRPO mean-centered ablation.
    normalize_advantage_std: bool = Field(default=True)

    # Critic-free symbolic MCTS-GRPO by default (value_head disabled); set e.g. 50 +
    # value_loss_coef=0.5 to reproduce the Value Head ablation.
    value_head_warmup_steps: int = Field(default=1_000_000, ge=0)

    # Chunk size for fp32 log_softmax over Gemma's 262k vocab (256 * 262k * 4B ~= 268 MB).
    logprob_chunk_size: int = Field(default=256, ge=1)
    max_seq_len: int = Field(default=1024, ge=64)

    eval_interval: int = Field(default=50, ge=1)
    eval_max_problems: int = Field(default=64, ge=1)
    save_interval: int = Field(default=50, ge=1)
    log_trees_per_eval: int = Field(default=3, ge=0)
    seed: int = Field(default=42)

    search: SearchConfig = Field(default_factory=SearchConfig)


def _strip_leading_step_tag(step_text: str) -> str:
    """`build_step_prompt` ends with `<step>`, while stored candidate steps also start with
    `<step>` (from `GemmaPolicyValue.expand_step`). Strip the duplicate prefix before concat."""
    s = step_text.lstrip()
    if s.lower().startswith("<step>"):
        return s[len("<step>"):]
    return step_text


def tokenize_grpo_group(
    tokenizer: Any,
    prefix_steps: List[str],
    candidate_steps: List[str],
    max_seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Tokenizes a variable-size MCTS sibling group `(prefix, [step_1, ..., step_K])`.

    Returns:
        input_ids:       (K, T) padded token ids
        attention_mask:  (K, T) 1 for real tokens, 0 for right-padding
        completion_mask: (K, T - 1) bool, True only at shifted completion-token positions
        n_comp_tokens:   int total number of completion tokens across the K candidates
    """
    prompt = build_step_prompt(tokenizer, prefix_steps)
    prompt_ids: List[int] = tokenizer.encode(prompt, add_special_tokens=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    seqs: List[List[int]] = []
    prompt_lens: List[int] = []
    n_comp_tokens = 0

    prefilled_step = len(prefix_steps) == 1
    for step in candidate_steps:
        comp_text = _strip_leading_step_tag(step) if prefilled_step else step
        comp_ids: List[int] = tokenizer.encode(comp_text, add_special_tokens=False)
        if not comp_ids:
            eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else pad_id
            comp_ids = [eos_id]

        # Truncate prompt from the left if prompt + comp exceeds max_seq_len, keeping
        # the full candidate step intact whenever possible.
        avail_prompt = max(1, max_seq_len - len(comp_ids))
        p_ids = prompt_ids[-avail_prompt:]
        c_ids = comp_ids[: max(1, max_seq_len - len(p_ids))]

        seqs.append(p_ids + c_ids)
        prompt_lens.append(len(p_ids))
        n_comp_tokens += len(c_ids)

    max_len = max(len(s) for s in seqs)
    k = len(seqs)

    input_ids = torch.full((k, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((k, max_len), dtype=torch.long, device=device)
    completion_mask = torch.zeros((k, max_len - 1), dtype=torch.bool, device=device)

    for i, (seq, p_len) in enumerate(zip(seqs, prompt_lens)):
        seq_len = len(seq)
        input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, :seq_len] = 1
        # Target token at position `t` (in `input_ids[:, 1:]`) is predicted by index `t - 1`.
        # First completion token is at index `p_len` -> shifted index `p_len - 1`.
        if seq_len > p_len:
            completion_mask[i, p_len - 1 : seq_len - 1] = True

    return input_ids, attention_mask, completion_mask, n_comp_tokens


def compute_policy_logprobs(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Computes shifted per-token fp32 log-probs using `grpo_math.sequence_logprobs`."""
    outputs = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    shift_logits = outputs.logits[:, :-1, :]
    shift_targets = input_ids[:, 1:]
    return grpo_math.sequence_logprobs(shift_logits, shift_targets, chunk_size=chunk_size)


def load_parquet_rows(path: Path) -> List[Dict[str, Any]]:
    """Loads `train.parquet` / `val.parquet` rows prepared by `prepare_gemma_dataset.py`."""
    table = pq.read_table(path)
    return table.to_pylist()


class MCTSGRPOTrainer:
    """Full-parameter MCTS-GRPO + Value Head trainer for `Gemma-3-1B-Malba`."""

    def __init__(
        self,
        policy: GemmaPolicyValue,
        ref_backbone: nn.Module,
        verifier: LeafVerifier,
        config: MCTSGRPOConfig,
        train_rows: List[Dict[str, Any]],
        val_rows: Optional[List[Dict[str, Any]]] = None,
    ):
        self.policy = policy
        self.ref_backbone = ref_backbone
        self.verifier = verifier
        self.config = config
        self.train_rows = train_rows
        self.val_rows = val_rows or []

        self.device = next(policy.parameters()).device
        self.ref_backbone.eval()
        for p in self.ref_backbone.parameters():
            p.requires_grad_(False)

        # Adafactor (Shazeer & Stern, ICML 2018): fp32 factorized second moment +
        # optional bf16 first-moment momentum (`beta1=0.9`), full-parameter updates on 16 GB VRAM.
        self.optimizer = Adafactor(
            [
                {"params": list(self.policy.backbone.parameters()), "lr": config.lr},
                {"params": list(self.policy.value_head.parameters()), "lr": config.value_lr},
            ],
            beta1=config.beta1,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )

        def _lr_lambda(step: int) -> float:
            if not config.use_cosine_lr:
                return 1.0
            if config.warmup_steps > 0 and step < config.warmup_steps:
                return float(step + 1) / float(config.warmup_steps)
            denom = max(1, config.max_steps - config.warmup_steps)
            progress = min(1.0, float(step - config.warmup_steps) / float(denom))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

        self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda=_lr_lambda)

        self.total_rollout_tokens: int = 0
        self.total_trained_tokens: int = 0
        self.best_val_verified_rate: float = -1.0
        self.best_val_cot_accuracy: float = -1.0

    def _prepare_group_batch(
        self, grpo_groups: List[Any]
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Tokenizes each MCTS sibling group and snapshots `old_logprobs` & `ref_logprobs`."""
        prepared: List[Dict[str, Any]] = []
        total_comp_tokens = 0

        self.policy.backbone.eval()
        self.ref_backbone.eval()

        with torch.no_grad():
            for group in grpo_groups:
                input_ids, attention_mask, comp_mask, n_tok = tokenize_grpo_group(
                    self.policy.tokenizer,
                    list(group.prefix_steps),
                    list(group.candidate_steps),
                    max_seq_len=self.config.max_seq_len,
                    device=self.device,
                )
                q_vals = torch.tensor(
                    list(group.q_values), dtype=torch.float32, device=self.device
                )
                advantages = grpo_math.group_advantages(
                    q_vals.unsqueeze(0),
                    eps=self.config.advantage_eps,
                    normalize_std=self.config.normalize_advantage_std,
                ).squeeze(0)

                k_seq = int(input_ids.shape[0])
                old_lp = torch.cat(
                    [
                        compute_policy_logprobs(
                            self.policy.backbone,
                            input_ids[s : s + 1],
                            attention_mask[s : s + 1],
                            chunk_size=self.config.logprob_chunk_size,
                        )
                        for s in range(k_seq)
                    ],
                    dim=0,
                )
                ref_lp = torch.cat(
                    [
                        compute_policy_logprobs(
                            self.ref_backbone,
                            input_ids[s : s + 1],
                            attention_mask[s : s + 1],
                            chunk_size=self.config.logprob_chunk_size,
                        )
                        for s in range(k_seq)
                    ],
                    dim=0,
                )

                prepared.append(
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "comp_mask": comp_mask,
                        "advantages": advantages,
                        "old_logprobs": old_lp,
                        "ref_logprobs": ref_lp,
                        "n_tokens": n_tok,
                    }
                )
                total_comp_tokens += n_tok

        return prepared, total_comp_tokens

    def train_step(
        self, step_idx: int, batch_rows: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, float], List[SerializedTree]]:
        """Runs MCTS rollouts on `batch_rows`, then updates policy (GRPO) + Value Head (BCE)."""
        use_vh = step_idx >= self.config.value_head_warmup_steps
        search_cfg = self.config.search.model_copy(update={"use_value_head": use_vh})

        all_groups: List[Any] = []
        all_value_targets: List[Any] = []
        serialized_trees: List[SerializedTree] = []

        step_rollout_tokens = 0
        step_expansions = 0
        step_verifications = 0
        step_verified_correct = 0
        best_q_vals: List[float] = []

        # 1. MCTS Rollouts (eval mode, no grad)
        self.policy.eval()
        for i, row in enumerate(batch_rows):
            question = row["question"]
            expected = row.get("expected_answer", row.get("numeric_answer"))
            res = run_mcts_search(
                question=question,
                solver=self.policy,
                verifier=self.verifier,
                expected_answer=expected,
                config=search_cfg,
            )
            step_rollout_tokens += res.rollout_tokens
            step_expansions += res.n_expansions
            step_verifications += res.n_terminal_verifications
            step_verified_correct += res.n_verified_correct
            if res.best_trajectory is not None:
                best_q_vals.append(float(res.best_trajectory.q_value))

            all_groups.extend(res.grpo_groups)
            all_value_targets.extend(res.value_targets)
            serialized_trees.append(
                serialize_search_result(
                    res,
                    question=question,
                    expected_answer=expected,
                    problem_id=str(row.get("id", f"step{step_idx}_p{i}")),
                )
            )

        self.total_rollout_tokens += step_rollout_tokens

        metrics: Dict[str, float] = {
            "use_value_head": float(use_vh),
            "n_grpo_groups": float(len(all_groups)),
            "n_value_targets": float(len(all_value_targets)),
            "n_expansions": float(step_expansions),
            "verified_rate": (
                step_verified_correct / step_verifications if step_verifications > 0 else 0.0
            ),
            "best_q_mean": (
                sum(best_q_vals) / len(best_q_vals) if best_q_vals else 0.0
            ),
            "step_rollout_tokens": float(step_rollout_tokens),
            "total_rollout_tokens": float(self.total_rollout_tokens),
        }

        if not all_groups and not all_value_targets:
            metrics.update(
                {
                    "loss_grpo": 0.0,
                    "loss_value": 0.0,
                    "mean_kl": 0.0,
                    "clip_fraction": 0.0,
                    "mean_ratio": 1.0,
                    "grad_norm": 0.0,
                    "step_trained_tokens": 0.0,
                    "total_trained_tokens": float(self.total_trained_tokens),
                }
            )
            return metrics, serialized_trees

        # 2. Snapshot old & ref log-probs once before inner-epoch updates
        prepared_groups, comp_tokens_per_epoch = self._prepare_group_batch(all_groups)

        # 3. Inner-epoch policy (GRPO) + Value Head (BCE) gradient updates
        loss_grpo_acc = 0.0
        loss_val_acc = 0.0
        kl_acc = 0.0
        clip_acc = 0.0
        ratio_acc = 0.0
        grad_norm_last = 0.0
        step_trained_tokens = 0

        for _ in range(self.config.num_inner_epochs):
            self.policy.train()
            self.optimizer.zero_grad(set_to_none=True)

            # 3a. Per-sequence micro-batched GRPO gradient accumulation over sibling groups.
            # Because `grpo_loss` averages per sequence (`-seq_values.mean()`), accumulating
            # `loss_s / (n_g * k_seq)` one sibling at a time yields mathematically identical
            # gradients while releasing `outputs.logits` and `LogSoftmaxBackward` saved
            # tensors after every sequence (~4x lower peak VRAM).
            if prepared_groups:
                n_g = len(prepared_groups)
                epoch_grpo_loss = 0.0
                epoch_kl = 0.0
                epoch_clip = 0.0
                epoch_ratio = 0.0

                for g in prepared_groups:
                    k_seq = int(g["input_ids"].shape[0])
                    weight = 1.0 / (n_g * k_seq)
                    for s in range(k_seq):
                        new_lp = compute_policy_logprobs(
                            self.policy.backbone,
                            g["input_ids"][s : s + 1],
                            g["attention_mask"][s : s + 1],
                            chunk_size=self.config.logprob_chunk_size,
                        )
                        loss_s, m_s = grpo_math.grpo_loss(
                            old_logprobs=g["old_logprobs"][s : s + 1],
                            new_logprobs=new_lp,
                            ref_logprobs=g["ref_logprobs"][s : s + 1],
                            advantages=g["advantages"][s : s + 1],
                            mask=g["comp_mask"][s : s + 1],
                            clip_epsilon=self.config.clip_epsilon,
                            kl_coef=self.config.kl_coef,
                        )
                        (loss_s * weight).backward()
                        epoch_grpo_loss += float(loss_s.item()) * weight
                        epoch_kl += m_s["mean_kl"] * weight
                        epoch_clip += m_s["clip_fraction"] * weight
                        epoch_ratio += m_s["mean_ratio"] * weight
                        del new_lp, loss_s

                loss_grpo_acc += epoch_grpo_loss
                kl_acc += epoch_kl
                clip_acc += epoch_clip
                ratio_acc += epoch_ratio
                step_trained_tokens += comp_tokens_per_epoch

            # 3b. Micro-batched Value Head BCE loss against MCTS backed-up Q values
            if all_value_targets and self.config.value_loss_coef > 0.0:
                n_v = len(all_value_targets)
                epoch_val_loss = 0.0

                for vt in all_value_targets:
                    prompt = build_step_prompt(self.policy.tokenizer, list(vt.path_steps))
                    enc = self.policy.tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=self.config.max_seq_len,
                    ).to(self.device)
                    v_pred = self.policy.predict_value(
                        enc["input_ids"], enc["attention_mask"]
                    ).clamp(1e-6, 1.0 - 1e-6)
                    v_target = torch.tensor(
                        [float(vt.q_value)], dtype=torch.float32, device=self.device
                    ).clamp(0.0, 1.0)
                    loss_v = F.binary_cross_entropy(v_pred, v_target)
                    (self.config.value_loss_coef * loss_v / n_v).backward()
                    epoch_val_loss += float(loss_v.item()) / n_v
                    step_trained_tokens += int(enc["input_ids"].shape[1])

                loss_val_acc += epoch_val_loss

            grad_norm_last = float(
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.config.max_grad_norm
                ).item()
            )
            self.optimizer.step()

        self.lr_scheduler.step()
        self.total_trained_tokens += step_trained_tokens
        epochs = float(self.config.num_inner_epochs)

        metrics.update(
            {
                "loss_grpo": loss_grpo_acc / epochs if prepared_groups else 0.0,
                "loss_value": loss_val_acc / epochs if all_value_targets else 0.0,
                "mean_kl": kl_acc / epochs if prepared_groups else 0.0,
                "clip_fraction": clip_acc / epochs if prepared_groups else 0.0,
                "mean_ratio": ratio_acc / epochs if prepared_groups else 1.0,
                "grad_norm": grad_norm_last,
                "step_trained_tokens": float(step_trained_tokens),
                "total_trained_tokens": float(self.total_trained_tokens),
            }
        )
        return metrics, serialized_trees

    def train_step_dynamic(
        self, step_idx: int, next_row_fn: Callable[[], Dict[str, Any]]
    ) -> Tuple[Dict[str, float], List[SerializedTree]]:
        """DAPO-style dynamic-sampling MCTS-GRPO step with streaming per-problem `.backward()`.

        Rolls out MCTS trees one problem at a time until `config.target_groups` non-zero-variance
        GRPO groups are collected, immediately accumulating micro-batched gradients after each
        valid tree so peak VRAM stays identical to 1 problem regardless of `target_groups`.
        """
        target = self.config.target_groups
        max_attempts = max(target * 5, 160)
        use_vh = step_idx >= self.config.value_head_warmup_steps
        search_cfg = self.config.search.model_copy(update={"use_value_head": use_vh})

        self.optimizer.zero_grad(set_to_none=True)

        valid_groups = 0
        n_problems_tried = 0
        step_rollout_tokens = 0
        step_expansions = 0
        step_verifications = 0
        step_verified_correct = 0
        best_q_vals: List[float] = []
        serialized_trees: List[SerializedTree] = []

        loss_grpo_acc = 0.0
        kl_acc = 0.0
        clip_acc = 0.0
        ratio_acc = 0.0
        step_trained_tokens = 0

        while valid_groups < target and n_problems_tried < max_attempts:
            row = next_row_fn()
            n_problems_tried += 1
            question = row["question"]
            expected = row.get("expected_answer", row.get("numeric_answer"))

            self.policy.eval()
            res = run_mcts_search(
                question=question,
                solver=self.policy,
                verifier=self.verifier,
                expected_answer=expected,
                config=search_cfg,
            )
            step_rollout_tokens += res.rollout_tokens
            step_expansions += res.n_expansions
            step_verifications += res.n_terminal_verifications
            step_verified_correct += res.n_verified_correct
            if res.best_trajectory is not None:
                best_q_vals.append(float(res.best_trajectory.q_value))

            if len(serialized_trees) < 4:
                serialized_trees.append(
                    serialize_search_result(
                        res,
                        question=question,
                        expected_answer=expected,
                        problem_id=str(row.get("id", f"step{step_idx}_p{n_problems_tried}")),
                    )
                )

            if not res.grpo_groups:
                continue

            remaining = target - valid_groups
            groups_to_use = res.grpo_groups[:remaining]
            prepared, comp_tokens = self._prepare_group_batch(groups_to_use)
            self.policy.train()

            for g in prepared:
                k_seq = int(g["input_ids"].shape[0])
                weight = 1.0 / (target * k_seq)
                for s in range(k_seq):
                    new_lp = compute_policy_logprobs(
                        self.policy.backbone,
                        g["input_ids"][s : s + 1],
                        g["attention_mask"][s : s + 1],
                        chunk_size=self.config.logprob_chunk_size,
                    )
                    loss_s, m_s = grpo_math.grpo_loss(
                        old_logprobs=g["old_logprobs"][s : s + 1],
                        new_logprobs=new_lp,
                        ref_logprobs=g["ref_logprobs"][s : s + 1],
                        advantages=g["advantages"][s : s + 1],
                        mask=g["comp_mask"][s : s + 1],
                        clip_epsilon=self.config.clip_epsilon,
                        kl_coef=self.config.kl_coef,
                    )
                    (loss_s * weight).backward()
                    loss_grpo_acc += float(loss_s.item()) * weight
                    kl_acc += m_s["mean_kl"] * weight
                    clip_acc += m_s["clip_fraction"] * weight
                    ratio_acc += m_s["mean_ratio"] * weight
                    del new_lp, loss_s
                del g

            valid_groups += len(prepared)
            step_trained_tokens += comp_tokens
            if valid_groups % 4 == 0 or valid_groups >= target:
                ver_so_far = step_verified_correct / step_verifications if step_verifications else 0.0
                _logger.info(
                    f"  [step {step_idx + 1}/{self.config.max_steps}] "
                    f"accumulated {valid_groups}/{target} valid groups "
                    f"({n_problems_tried} trees, ver={ver_so_far:.1%}, tok={step_trained_tokens:,})"
                )

        self.total_rollout_tokens += step_rollout_tokens
        self.total_trained_tokens += step_trained_tokens

        grad_norm_val = 0.0
        if valid_groups > 0:
            # If max_attempts hit before reaching `target`, rescale grads so mean over valid_groups is exact.
            if valid_groups < target:
                scale = float(target) / float(valid_groups)
                for p in self.policy.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale)
                loss_grpo_acc *= scale
                kl_acc *= scale
                clip_acc *= scale
                ratio_acc *= scale

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.config.max_grad_norm
            )
            grad_norm_val = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)

        metrics: Dict[str, float] = {
            "use_value_head": float(use_vh),
            "n_grpo_groups": float(valid_groups),
            "n_problems_tried": float(n_problems_tried),
            "n_value_targets": 0.0,
            "n_expansions": float(step_expansions),
            "verified_rate": (
                step_verified_correct / step_verifications if step_verifications > 0 else 0.0
            ),
            "best_q_mean": (
                sum(best_q_vals) / len(best_q_vals) if best_q_vals else 0.0
            ),
            "step_rollout_tokens": float(step_rollout_tokens),
            "total_rollout_tokens": float(self.total_rollout_tokens),
            "loss_grpo": loss_grpo_acc,
            "loss_value": 0.0,
            "mean_kl": kl_acc,
            "clip_fraction": clip_acc,
            "mean_ratio": ratio_acc if valid_groups > 0 else 1.0,
            "grad_norm": grad_norm_val,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "step_trained_tokens": float(step_trained_tokens),
            "total_trained_tokens": float(self.total_trained_tokens),
        }
        return metrics, serialized_trees

    @torch.no_grad()
    def _evaluate_greedy_cot(
        self, rows: List[Dict[str, Any]], max_new_tokens: int = 512
    ) -> Tuple[float, float]:
        """Single-pass greedy CoT accuracy (NO search) to track search-to-policy distillation."""
        if not rows or not hasattr(self.policy, "backbone") or not hasattr(self.policy, "tokenizer"):
            return 0.0, 0.0
        tok = self.policy.tokenizer
        backbone = self.policy.backbone
        if not hasattr(backbone, "generate"):
            return 0.0, 0.0

        n_correct = 0
        total_tokens = 0
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        for row in rows:
            expected = row.get("expected_answer", row.get("numeric_answer"))
            prompt = build_step_prompt(tok, [row["question"]])
            inputs = tok(prompt, return_tensors="pt").to(self.device)
            prompt_len = int(inputs["input_ids"].shape[1])
            out = backbone.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
                stop_strings=["</answer>"],
                tokenizer=tok,
            )
            gen_ids = out[0, prompt_len:]
            total_tokens += int(gen_ids.shape[0])
            text = f"<step>{tok.decode(gen_ids, skip_special_tokens=True).strip()}"
            claimed = extract_claimed_answer(text)
            if _numbers_match(claimed, expected):
                n_correct += 1
        return n_correct / len(rows), total_tokens / len(rows)

    @torch.no_grad()
    def evaluate(
        self, step_idx: int
    ) -> Tuple[Dict[str, float], List[SerializedTree]]:
        """Internal validation on `val.parquet` (GSM8K + MATH only; never ENEM/FUVEST/UNICAMP)."""
        if not self.val_rows:
            return {}, []

        use_vh = step_idx >= self.config.value_head_warmup_steps
        eval_cfg = self.config.search.model_copy(update={"use_value_head": use_vh})
        rows = self.val_rows[: self.config.eval_max_problems]

        self.policy.eval()
        n_verified = 0
        n_partial = 0
        best_q_vals: List[float] = []
        val_rollout_tokens = 0
        sample_trees: List[SerializedTree] = []

        for i, row in enumerate(rows):
            expected = row.get("expected_answer", row.get("numeric_answer"))
            res = run_mcts_search(
                question=row["question"],
                solver=self.policy,
                verifier=self.verifier,
                expected_answer=expected,
                config=eval_cfg,
            )
            val_rollout_tokens += res.rollout_tokens
            if res.best_trajectory is not None:
                q = float(res.best_trajectory.q_value)
                best_q_vals.append(q)
                if q >= 1.0:
                    n_verified += 1
                elif q > 0.0 or any(v.gemma_correct for v in res.verifications):
                    n_partial += 1

            if len(sample_trees) < self.config.log_trees_per_eval:
                sample_trees.append(
                    serialize_search_result(
                        res,
                        question=row["question"],
                        expected_answer=expected,
                        problem_id=str(row.get("id", f"val_{i}")),
                    )
                )

        n_total = len(rows)
        val_cot_acc, val_cot_tok = self._evaluate_greedy_cot(rows)
        val_metrics = {
            "val_verified_rate": n_verified / n_total if n_total else 0.0,
            "val_raw_accuracy": (n_verified + n_partial) / n_total if n_total else 0.0,
            "val_unverified_correct_rate": n_partial / n_total if n_total else 0.0,
            "val_best_q_mean": sum(best_q_vals) / len(best_q_vals) if best_q_vals else 0.0,
            "val_rollout_tokens": float(val_rollout_tokens),
            "val_cot_accuracy": val_cot_acc,
            "val_cot_avg_tokens": val_cot_tok,
        }
        return val_metrics, sample_trees

    def _save_tree_artifacts(
        self, trees: List[SerializedTree], step_idx: int, use_mlflow: bool
    ) -> None:
        if not trees:
            return
        tree_dir = self.config.output_dir / "trees" / f"step_{step_idx}"
        tree_dir.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(trees):
            json_path = tree_dir / f"tree_{i}.json"
            mmd_path = tree_dir / f"tree_{i}.mmd"
            save_tree_json(t, json_path)
            mmd_path.write_text(tree_to_mermaid(t), encoding="utf-8")
            if use_mlflow:
                mlflow.log_artifact(str(json_path), artifact_path=f"mcts_trees/step_{step_idx}")
                mlflow.log_artifact(str(mmd_path), artifact_path=f"mcts_trees/step_{step_idx}")

    def train(
        self,
        use_mlflow: bool = True,
        start_step: int = 0,
        mlflow_run_id: Optional[str] = None,
    ) -> None:
        """Main Stage 2 MCTS-GRPO training loop with MLflow tracking & Elapsed/ETA logging."""
        rng = random.Random(self.config.seed)
        indices = list(range(len(self.train_rows)))
        rng.shuffle(indices)
        cursor = 0
        # Fast-forward deterministic batch cursor when resuming from a checkpoint.
        for _ in range(start_step * self.config.problems_per_step):
            if cursor >= len(indices):
                rng.shuffle(indices)
                cursor = 0
            cursor += 1

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        start_time = time.time()

        if use_mlflow:
            mlflow.set_experiment(self.config.experiment_name)
            if mlflow_run_id:
                ctx = mlflow.start_run(run_id=mlflow_run_id)
            else:
                ctx = mlflow.start_run(run_name=self.config.run_name)
        else:
            from contextlib import nullcontext
            ctx = nullcontext()

        with ctx:
            if use_mlflow and not mlflow_run_id:
                mlflow.log_params(
                    {
                        "max_steps": self.config.max_steps,
                        "problems_per_step": self.config.problems_per_step,
                        "target_groups": self.config.target_groups,
                        "num_inner_epochs": self.config.num_inner_epochs,
                        "lr": self.config.lr,
                        "value_lr": self.config.value_lr,
                        "beta1": self.config.beta1,
                        "warmup_steps": self.config.warmup_steps,
                        "use_cosine_lr": self.config.use_cosine_lr,
                        "clip_epsilon": self.config.clip_epsilon,
                        "kl_coef": self.config.kl_coef,
                        "normalize_advantage_std": self.config.normalize_advantage_std,
                        "partial_credit": getattr(self.verifier, "partial_credit", None),
                        "grpo_mode": self.config.search.grpo_mode,
                        "value_loss_coef": self.config.value_loss_coef,
                        "value_head_warmup_steps": self.config.value_head_warmup_steps,
                        "num_batches": self.config.search.num_batches,
                        "batch_size": self.config.search.batch_size,
                        "num_candidates": self.config.search.num_candidates,
                        "train_rows": len(self.train_rows),
                        "val_rows": len(self.val_rows),
                    }
                )

            def _next_row() -> Dict[str, Any]:
                nonlocal cursor
                if cursor >= len(indices):
                    rng.shuffle(indices)
                    cursor = 0
                row = self.train_rows[indices[cursor]]
                cursor += 1
                return row

            steps_to_run = self.config.max_steps - start_step
            for step in range(start_step, self.config.max_steps):
                if self.config.target_groups > 0:
                    metrics, _ = self.train_step_dynamic(step, _next_row)
                else:
                    batch_rows = [_next_row() for _ in range(self.config.problems_per_step)]
                    metrics, _ = self.train_step(step, batch_rows)

                elapsed = time.time() - start_time
                done = step + 1
                completed_now = done - start_step
                eta = (elapsed / completed_now) * (steps_to_run - completed_now)
                _logger.info(
                    f"[step {done}/{self.config.max_steps}] "
                    f"grpo={metrics['loss_grpo']:.4f} val_h={metrics['loss_value']:.4f} "
                    f"kl={metrics['mean_kl']:.4f} ratio={metrics['mean_ratio']:.3f} "
                    f"n_grp={int(metrics['n_grpo_groups'])} gnorm={metrics['grad_norm']:.3f} "
                    f"ver={metrics['verified_rate']:.2%} best_q={metrics['best_q_mean']:.3f} "
                    f"roll_tok={int(metrics['total_rollout_tokens']):,} "
                    f"train_tok={int(metrics['total_trained_tokens']):,} "
                    f"elapsed={timedelta(seconds=int(elapsed))} eta={timedelta(seconds=int(eta))}"
                )

                if use_mlflow:
                    mlflow.log_metrics(metrics, step=step)

                if done % self.config.eval_interval == 0 or done == self.config.max_steps:
                    val_metrics, sample_trees = self.evaluate(step)
                    if val_metrics:
                        _logger.info(
                            f"  [eval step {done}] "
                            f"val_cot_acc={val_metrics['val_cot_accuracy']:.2%} "
                            f"val_raw_acc={val_metrics['val_raw_accuracy']:.2%} "
                            f"val_verified_rate={val_metrics['val_verified_rate']:.2%} "
                            f"val_unverified_ok={val_metrics['val_unverified_correct_rate']:.2%} "
                            f"val_best_q_mean={val_metrics['val_best_q_mean']:.3f}"
                        )
                        if use_mlflow:
                            mlflow.log_metrics(val_metrics, step=step)
                        self._save_tree_artifacts(sample_trees, step_idx=done, use_mlflow=use_mlflow)

                        if val_metrics["val_verified_rate"] > self.best_val_verified_rate:
                            self.best_val_verified_rate = val_metrics["val_verified_rate"]
                            self.policy.save_checkpoint(self.config.output_dir / "best_model")
                            _logger.info(
                                f"  [ckpt] new best val_verified_rate="
                                f"{self.best_val_verified_rate:.2%} -> best_model/"
                            )
                        if val_metrics["val_cot_accuracy"] > self.best_val_cot_accuracy:
                            self.best_val_cot_accuracy = val_metrics["val_cot_accuracy"]
                            self.policy.save_checkpoint(self.config.output_dir / "best_cot_model")
                            _logger.info(
                                f"  [ckpt] new best val_cot_accuracy="
                                f"{self.best_val_cot_accuracy:.2%} -> best_cot_model/"
                            )

                if done % self.config.save_interval == 0:
                    self.policy.save_checkpoint(self.config.output_dir / f"step_{done}")
