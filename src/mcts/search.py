"""Batched Virtual-Loss MCTS search driver combining Rust `malba_mcts`, `GemmaPolicyValue`,
and `MalbaVerifier` (`Malba-RL-v5` + SymPy).
"""
import math
from typing import Any, List, Literal, Optional, Protocol, Set

import malba_mcts
from pydantic import BaseModel, ConfigDict, Field

from .gemma_solver import StepExpansion
from .malba_verifier import VerificationResult


class StepSolver(Protocol):
    """Minimal protocol satisfied by `GemmaPolicyValue` (and lightweight mocks in unit tests)."""

    def expand_step(
        self,
        path_steps: List[str],
        num_candidates: int = 4,
        max_step_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        use_value_head: bool = False,
    ) -> StepExpansion: ...


class LeafVerifier(Protocol):
    """Minimal protocol satisfied by `MalbaVerifier` (and mocks in unit tests)."""

    def verify_solution(
        self,
        solution_text: str,
        expected_answer: Optional[float] = None,
        num_samples: Optional[int] = None,
    ) -> VerificationResult: ...


class SearchConfig(BaseModel):
    num_batches: int = 8          # number of `select_batch` rounds per problem
    batch_size: int = 4           # leaves selected per batch via virtual loss
    num_candidates: int = 4       # K candidate next steps sampled per expansion
    max_step_tokens: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    max_depth: int = 8
    c_init: float = 1.25
    virtual_loss: int = 1
    use_value_head: bool = False  # False in cold-start Round 0; True once Value Head is trained
    min_visits_grpo: int = 2
    min_q_std_grpo: float = 0.05
    min_visits_value: int = 2
    malba_samples: Optional[int] = None
    grpo_mode: Literal["full_path", "step_level"] = "full_path"


class TrajectoryGroup(BaseModel):
    """Full root-to-leaf MCTS trajectory group (duck-type compatible with Rust `PyGrpoGroup`)."""

    parent_id: int = 0
    prefix_steps: List[str]
    candidate_steps: List[str]
    q_values: List[float]
    visits: List[int] = Field(default_factory=list)


def export_terminal_trajectory_groups(
    tree: Any,
    question: str,
    verified_leaf_ids: Set[int],
    min_q_std: float = 0.05,
) -> List[TrajectoryGroup]:
    """Exports one GRPO group containing ALL unique verified terminal root-to-leaf paths.

    Deduplicates by `leaf_id` so re-visited leaves aren't double-counted while preserving
    100% of distinct completed trajectories (both `<answer>` leaves and depth-cap cutoffs).
    Drops trees whose terminal leaves have zero reward variance (`std(Q) < min_q_std`).
    """
    candidate_steps: List[str] = []
    q_values: List[float] = []
    visits: List[int] = []

    for leaf_id in sorted(verified_leaf_ids):
        path_steps = list(tree.get_path_steps(leaf_id))
        if len(path_steps) < 2:
            continue
        full_solution = "\n".join(path_steps[1:])
        node = tree.node(leaf_id)
        candidate_steps.append(full_solution)
        q_values.append(float(node.q_value) if node.q_value is not None else 0.0)
        visits.append(int(node.visits))

    if len(candidate_steps) < 2:
        return []

    mean = sum(q_values) / len(q_values)
    std = math.sqrt(sum((q - mean) ** 2 for q in q_values) / len(q_values))
    if std < min_q_std:
        return []

    return [
        TrajectoryGroup(
            parent_id=0,
            prefix_steps=[question],
            candidate_steps=candidate_steps,
            q_values=q_values,
            visits=visits,
        )
    ]


class SearchResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tree: Any
    best_trajectory: Optional[Any] = None
    grpo_groups: List[Any] = Field(default_factory=list)
    value_targets: List[Any] = Field(default_factory=list)
    rollout_tokens: int = 0
    n_expansions: int = 0
    n_terminal_verifications: int = 0
    n_verified_correct: int = 0
    verifications: List[VerificationResult] = Field(default_factory=list)


def run_mcts_search(
    question: str,
    solver: StepSolver,
    verifier: LeafVerifier,
    expected_answer: Optional[float] = None,
    config: Optional[SearchConfig] = None,
) -> SearchResult:
    """Runs batched virtual-loss MCTS on a single math problem and exports GRPO + Value Head data."""
    cfg = config or SearchConfig()
    mcts_cfg = malba_mcts.MctsConfig(
        c_init=cfg.c_init,
        virtual_loss=cfg.virtual_loss,
        max_depth=cfg.max_depth,
    )
    tree = malba_mcts.MctsTree(question, mcts_cfg)

    rollout_tokens = 0
    n_expansions = 0
    n_terminal_verifications = 0
    n_verified_correct = 0
    verifications: List[VerificationResult] = []
    verified_leaf_ids: Set[int] = set()

    for _ in range(cfg.num_batches):
        leaves = tree.select_batch(cfg.batch_size)
        if not leaves:
            break

        terminal_leaves: List[int] = []
        expand_leaves: List[int] = []
        for leaf_id in leaves:
            if tree.node(leaf_id).is_terminal:
                terminal_leaves.append(leaf_id)
            else:
                expand_leaves.append(leaf_id)

        # 1. Verify any selected terminal leaves with Malba + SymPy.
        for leaf_id in terminal_leaves:
            sol_text = tree.get_solution_text(leaf_id, "\n")
            ver = verifier.verify_solution(
                sol_text,
                expected_answer=expected_answer,
                num_samples=cfg.malba_samples,
            )
            verifications.append(ver)
            verified_leaf_ids.add(leaf_id)
            n_terminal_verifications += 1
            if ver.reward >= 1.0:
                n_verified_correct += 1
            tree.backpropagate(leaf_id, ver.reward)

        # 2. Expand ALL non-terminal leaves from this virtual-loss batch in ONE GPU call.
        if expand_leaves:
            paths_batch = [tree.get_path_steps(lid) for lid in expand_leaves]
            if hasattr(solver, "expand_steps_batch"):
                expansions = solver.expand_steps_batch(
                    paths_batch=paths_batch,
                    num_candidates=cfg.num_candidates,
                    max_step_tokens=cfg.max_step_tokens,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    use_value_head=cfg.use_value_head,
                )
            else:
                expansions = [
                    solver.expand_step(
                        path_steps=p,
                        num_candidates=cfg.num_candidates,
                        max_step_tokens=cfg.max_step_tokens,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        use_value_head=cfg.use_value_head,
                    )
                    for p in paths_batch
                ]

            for leaf_id, exp in zip(expand_leaves, expansions):
                rollout_tokens += exp.rollout_tokens

                if not exp.steps:
                    # Empty generation fallback -> treat as failed branch so search moves on.
                    tree.backpropagate(leaf_id, 0.0)
                    continue

                child_ids = tree.expand(
                    leaf_id,
                    exp.steps,
                    exp.priors,
                    exp.terminals,
                    value_estimate=exp.value_estimate,
                )
                n_expansions += 1

                if cfg.use_value_head and exp.value_estimate is not None:
                    # AlphaZero / AlphaProof style: backprop Value Head prediction for intermediate node.
                    tree.backpropagate(leaf_id, exp.value_estimate)
                else:
                    # Cold-start Round 0 (no trained Value Head yet): clear virtual loss on parent.
                    tree.revert_virtual_loss(leaf_id)

                # Always verify any newly spawned terminal children immediately with Malba + SymPy
                # (4.5 ms) so real symbolic rewards flow up the tree in BOTH cold-start and Value Head modes.
                for cid in child_ids:
                    if tree.node(cid).is_terminal:
                        sol_text = tree.get_solution_text(cid, "\n")
                        ver = verifier.verify_solution(
                            sol_text,
                            expected_answer=expected_answer,
                            num_samples=cfg.malba_samples,
                        )
                        verifications.append(ver)
                        verified_leaf_ids.add(cid)
                        n_terminal_verifications += 1
                        if ver.reward >= 1.0:
                            n_verified_correct += 1
                        tree.backpropagate(cid, ver.reward)

    if cfg.grpo_mode == "full_path":
        grpo_groups: List[Any] = export_terminal_trajectory_groups(
            tree=tree,
            question=question,
            verified_leaf_ids=verified_leaf_ids,
            min_q_std=cfg.min_q_std_grpo,
        )
    else:
        grpo_groups = tree.export_grpo_groups(cfg.min_visits_grpo, cfg.min_q_std_grpo)

    return SearchResult(
        tree=tree,
        best_trajectory=tree.best_terminal_path(),
        grpo_groups=grpo_groups,
        value_targets=tree.export_value_targets(cfg.min_visits_value),
        rollout_tokens=rollout_tokens,
        n_expansions=n_expansions,
        n_terminal_verifications=n_terminal_verifications,
        n_verified_correct=n_verified_correct,
        verifications=verifications,
    )
