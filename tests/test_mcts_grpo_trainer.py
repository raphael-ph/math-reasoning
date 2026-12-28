"""CPU unit tests for Stage 2 `MCTSGRPOTrainer` using a tiny dummy CausalLM + real Rust `malba_mcts`."""
import copy
from types import SimpleNamespace
from typing import List, Optional

import torch
import torch.nn as nn

from src.mcts.gemma_solver import StepExpansion
from src.mcts.malba_verifier import VerificationResult
from src.mcts.search import SearchConfig
from src.mcts.visualize import load_tree_json
from src.trainer.mcts_grpo import (
    MCTSGRPOConfig,
    MCTSGRPOTrainer,
    tokenize_grpo_group,
)


class _TinyCharTokenizer:
    """Deterministic byte-level tokenizer for fast CPU tests (no HF download needed)."""

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "left"
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [min(127, max(2, ord(ch) % 126 + 2)) for ch in text]

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 512,
    ):
        ids = self.encode(text)[-max_length:]
        t = torch.tensor([ids], dtype=torch.long)
        mask = torch.ones_like(t)
        return SimpleNamespace(
            data={"input_ids": t, "attention_mask": mask},
            to=lambda device: {"input_ids": t.to(device), "attention_mask": mask.to(device)},
        )


class _TinyCausalLM(nn.Module):
    """Minimal HF-compatible CausalLM (`logits` + `hidden_states`) for CPU gradient tests."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ):
        h = torch.tanh(self.proj(self.embed(input_ids)))
        logits = self.lm_head(h)
        return SimpleNamespace(
            logits=logits,
            hidden_states=(h,) if output_hidden_states else None,
        )


class _TinyPolicyValue(nn.Module):
    """Matches `GemmaPolicyValue` interface used by `MCTSGRPOTrainer` + `run_mcts_search`."""

    def __init__(self):
        super().__init__()
        self.tokenizer = _TinyCharTokenizer()
        self.backbone = _TinyCausalLM()
        self.value_head = nn.Linear(16, 1)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def predict_value(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        pooled = out.hidden_states[-1][:, -1, :]
        return torch.sigmoid(self.value_head(pooled.float()).squeeze(-1))

    def expand_step(
        self,
        path_steps: List[str],
        num_candidates: int = 2,
        max_step_tokens: int = 32,
        temperature: float = 0.8,
        top_p: float = 0.95,
        use_value_head: bool = False,
    ) -> StepExpansion:
        # Produce 2 contrasting siblings at depth 0 (1 right, 1 wrong) so MCTS exports
        # a non-zero-variance GrpoGroup and visited ValueTargets.
        if len(path_steps) == 1:
            return StepExpansion(
                steps=["<step>Compute 2 + 3 = 5. <answer>5</answer>", "<step>Guess <answer>99</answer>"],
                priors=[0.5, 0.5],
                terminals=[True, True],
                value_estimate=0.5 if use_value_head else None,
                rollout_tokens=14,
            )
        return StepExpansion(
            steps=["<step><answer>5</answer>"],
            priors=[1.0],
            terminals=[True],
            value_estimate=0.5 if use_value_head else None,
            rollout_tokens=6,
        )

    def save_checkpoint(self, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), output_dir / "tiny_ckpt.pt")


class _ExactVerifier:
    def verify_solution(
        self,
        solution_text: str,
        expected_answer: Optional[float] = None,
        num_samples: Optional[int] = None,
    ) -> VerificationResult:
        ok = "5" in solution_text
        return VerificationResult(
            reward=1.0 if ok else 0.0,
            gemma_answer=5.0 if ok else 99.0,
            malba_prediction=5.0 if ok else 99.0,
            expected_answer=expected_answer,
            gemma_correct=ok,
            malba_faithful=ok,
            malba_agrees=ok,
            sympy_codes=["answer = 5" if ok else "answer = 99"],
        )


def test_tokenize_grpo_group_masks_only_completion():
    tok = _TinyCharTokenizer()
    input_ids, attn_mask, comp_mask, n_tok = tokenize_grpo_group(
        tok,
        prefix_steps=["What is 2 + 3?"],
        candidate_steps=["<step>2 + 3 = 5</step>", "<step>99</step>"],
        max_seq_len=512,
        device=torch.device("cpu"),
    )
    assert input_ids.shape[0] == 2
    assert comp_mask.shape == (2, input_ids.shape[1] - 1)
    # Exact completion token count matches True entries in comp_mask
    assert int(comp_mask.sum().item()) == n_tok
    # Prompt tokens (at the start) must be False in comp_mask
    assert not bool(comp_mask[0, 0].item())
    assert not bool(comp_mask[1, 0].item())


def test_mcts_grpo_trainer_step_gradients_ratios_and_artifacts(tmp_path):
    torch.manual_seed(0)
    policy = _TinyPolicyValue()
    ref_backbone = copy.deepcopy(policy.backbone)
    verifier = _ExactVerifier()

    rows = [
        {"id": "p0", "question": "What is 2 + 3?", "expected_answer": 5.0},
        {"id": "p1", "question": "Find 2 + 3.", "expected_answer": 5.0},
    ]

    cfg = MCTSGRPOConfig(
        output_dir=tmp_path / "out",
        max_steps=2,
        problems_per_step=1,
        num_inner_epochs=1,
        lr=1e-2,
        value_lr=1e-2,
        value_loss_coef=0.5,
        value_head_warmup_steps=1,
        logprob_chunk_size=16,
        search=SearchConfig(
            num_batches=4,
            batch_size=2,
            num_candidates=2,
            min_visits_grpo=1,
            min_q_std_grpo=0.05,
            min_visits_value=1,
        ),
    )

    trainer = MCTSGRPOTrainer(
        policy=policy,
        ref_backbone=ref_backbone,
        verifier=verifier,
        config=cfg,
        train_rows=rows,
        val_rows=rows,
    )

    before_backbone = {k: v.detach().clone() for k, v in policy.backbone.state_dict().items()}
    before_vh = {k: v.detach().clone() for k, v in policy.value_head.state_dict().items()}
    before_ref = {k: v.detach().clone() for k, v in ref_backbone.state_dict().items()}

    # Step 0 (cold start: use_value_head == False)
    m0, trees0 = trainer.train_step(0, [rows[0]])
    assert m0["use_value_head"] == 0.0
    assert m0["n_grpo_groups"] >= 1.0
    assert m0["n_value_targets"] >= 1.0
    assert abs(m0["mean_ratio"] - 1.0) < 1e-5
    assert abs(m0["mean_kl"]) < 1e-5
    assert m0["total_rollout_tokens"] > 0
    assert m0["total_trained_tokens"] > 0
    assert len(trees0) == 1

    # Both policy backbone and Value Head must have updated; ref_backbone must stay frozen.
    backbone_changed = any(
        not torch.equal(before_backbone[k], v) for k, v in policy.backbone.state_dict().items()
    )
    vh_changed = any(
        not torch.equal(before_vh[k], v) for k, v in policy.value_head.state_dict().items()
    )
    ref_unchanged = all(
        torch.equal(before_ref[k], v) for k, v in ref_backbone.state_dict().items()
    )
    assert backbone_changed
    assert vh_changed
    assert ref_unchanged

    # Step 1 (past warmup: use_value_head == True)
    m1, _ = trainer.train_step(1, [rows[1]])
    assert m1["use_value_head"] == 1.0
    assert m1["total_rollout_tokens"] > m0["total_rollout_tokens"]

    # Evaluate + tree artifact saving
    val_metrics, val_trees = trainer.evaluate(step_idx=1)
    assert val_metrics["val_verified_rate"] == 1.0
    assert val_metrics["val_raw_accuracy"] == 1.0
    assert val_metrics["val_unverified_correct_rate"] == 0.0
    assert len(val_trees) == 2

    trainer._save_tree_artifacts(val_trees, step_idx=1, use_mlflow=False)
    json_path = cfg.output_dir / "trees" / "step_1" / "tree_0.json"
    mmd_path = cfg.output_dir / "trees" / "step_1" / "tree_0.mmd"
    assert json_path.exists()
    assert mmd_path.exists()
    assert load_tree_json(json_path).question == "What is 2 + 3?"
    assert mmd_path.read_text(encoding="utf-8").startswith("flowchart TD")


def test_dr_grpo_advantages_preserve_partial_credit_scale():
    """Dr. GRPO (`normalize_std=False`) must keep `1.0` verified proofs 4x stronger than
    `0.25` unverified partial-credit shortcuts (whereas vanilla GRPO scales them identically)."""
    from src.trainer.grpo_math import group_advantages

    verified_group = torch.tensor([[0.0, 1.0, 0.0]])
    shortcut_group = torch.tensor([[0.0, 0.25, 0.0]])

    # Vanilla GRPO erases the 4x scale difference
    v_ver = group_advantages(verified_group, normalize_std=True)
    v_cut = group_advantages(shortcut_group, normalize_std=True)
    assert torch.allclose(v_ver, v_cut, atol=1e-3)

    # Dr. GRPO preserves the exact 4x ratio
    d_ver = group_advantages(verified_group, normalize_std=False)
    d_cut = group_advantages(shortcut_group, normalize_std=False)
    assert torch.allclose(d_ver, 4.0 * d_cut, atol=1e-6)
    assert float(d_ver[0, 1]) > 0.6
    assert float(d_cut[0, 1]) < 0.2


def test_per_sequence_grpo_accumulation_matches_batched_gradients():
    """Per-sequence `K=1` gradient accumulation must produce identical parameter gradients
    to a single batched `(K, T)` GRPO backward pass."""
    from src.trainer import grpo_math
    from src.trainer.mcts_grpo import compute_policy_logprobs

    torch.manual_seed(7)
    backbone_batched = _TinyCausalLM(vocab_size=64, hidden_size=16)
    backbone_accum = _TinyCausalLM(vocab_size=64, hidden_size=16)
    backbone_accum.load_state_dict(backbone_batched.state_dict())

    input_ids = torch.randint(1, 60, (4, 12))
    attention_mask = torch.ones_like(input_ids)
    comp_mask = torch.zeros((4, 11), dtype=torch.bool)
    comp_mask[:, 5:] = True
    advantages = torch.tensor([-0.25, 0.75, -0.25, -0.25])

    with torch.no_grad():
        old_lp = compute_policy_logprobs(backbone_batched, input_ids, attention_mask, chunk_size=8)
        ref_lp = old_lp - 0.05

    # Batched reference backward
    new_lp_b = compute_policy_logprobs(backbone_batched, input_ids, attention_mask, chunk_size=8)
    loss_b, _ = grpo_math.grpo_loss(
        old_logprobs=old_lp,
        new_logprobs=new_lp_b,
        ref_logprobs=ref_lp,
        advantages=advantages,
        mask=comp_mask,
        clip_epsilon=0.2,
        kl_coef=0.04,
    )
    loss_b.backward()

    # Per-sequence micro-batched backward
    k_seq = input_ids.shape[0]
    loss_a_total = 0.0
    for s in range(k_seq):
        new_lp_s = compute_policy_logprobs(
            backbone_accum,
            input_ids[s : s + 1],
            attention_mask[s : s + 1],
            chunk_size=8,
        )
        loss_s, _ = grpo_math.grpo_loss(
            old_logprobs=old_lp[s : s + 1],
            new_logprobs=new_lp_s,
            ref_logprobs=ref_lp[s : s + 1],
            advantages=advantages[s : s + 1],
            mask=comp_mask[s : s + 1],
            clip_epsilon=0.2,
            kl_coef=0.04,
        )
        (loss_s / k_seq).backward()
        loss_a_total += float(loss_s.item()) / k_seq

    assert abs(float(loss_b.item()) - loss_a_total) < 1e-6
    for (name, p_b), (_, p_a) in zip(
        backbone_batched.named_parameters(), backbone_accum.named_parameters()
    ):
        assert p_b.grad is not None and p_a.grad is not None, f"Missing grad on {name}"
        assert torch.allclose(p_b.grad, p_a.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch on {name}"


def test_dynamic_target_groups_streaming_and_cosine_lr(tmp_path):
    """DAPO-style `train_step_dynamic` must accumulate `target_groups` non-zero-variance
    problems via streaming backward, update weights with momentum, and step cosine LR."""
    torch.manual_seed(11)
    policy = _TinyPolicyValue()
    ref_backbone = copy.deepcopy(policy.backbone)

    rows = [
        {"id": f"p{i}", "question": f"What is 2 + 3? (#{i})", "expected_answer": 5.0}
        for i in range(6)
    ]
    cfg = MCTSGRPOConfig(
        output_dir=tmp_path / "dyn_run",
        max_steps=4,
        target_groups=2,
        lr=1e-3,
        beta1=0.9,
        warmup_steps=2,
        use_cosine_lr=True,
        value_loss_coef=0.0,
        logprob_chunk_size=16,
        search=SearchConfig(
            num_batches=4,
            batch_size=2,
            num_candidates=2,
            max_depth=4,
            grpo_mode="full_path",
        ),
    )
    trainer = MCTSGRPOTrainer(
        policy=policy,
        ref_backbone=ref_backbone,
        verifier=_ExactVerifier(),
        config=cfg,
        train_rows=rows,
    )

    idx = {"i": 0}

    def _next_row():
        r = rows[idx["i"] % len(rows)]
        idx["i"] += 1
        return r

    lr_before = trainer.optimizer.param_groups[0]["lr"]
    before_w = {k: v.detach().clone() for k, v in policy.backbone.state_dict().items()}
    m0, _ = trainer.train_step_dynamic(0, _next_row)
    lr_after = trainer.optimizer.param_groups[0]["lr"]

    assert m0["n_grpo_groups"] == 2.0
    assert m0["n_problems_tried"] >= 2.0
    assert m0["total_trained_tokens"] > 0
    assert abs(m0["mean_ratio"] - 1.0) < 1e-5
    assert lr_after > lr_before  # warmup ramped step 0 -> step 1
    assert any(not torch.equal(before_w[k], v) for k, v in policy.backbone.state_dict().items())
