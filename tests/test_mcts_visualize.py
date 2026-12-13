"""Unit tests for MCTS tree serialization and Mermaid visualization."""
from typing import List, Optional

from src.mcts.gemma_solver import StepExpansion
from src.mcts.malba_verifier import VerificationResult
from src.mcts.search import SearchConfig, run_mcts_search
from src.mcts.visualize import (
    load_tree_json,
    save_tree_json,
    serialize_search_result,
    tree_to_mermaid,
)


class _TwoBranchSolver:
    def expand_step(
        self,
        path_steps: List[str],
        num_candidates: int = 4,
        max_step_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        use_value_head: bool = False,
    ) -> StepExpansion:
        if len(path_steps) == 1:
            return StepExpansion(
                steps=["Compute 2 + 3 = 5.", "Guess 99."],
                priors=[0.6, 0.4],
                terminals=[False, True],
                value_estimate=0.5 if use_value_head else None,
                rollout_tokens=10,
            )
        return StepExpansion(
            steps=["Final answer: 5"],
            priors=[1.0],
            terminals=[True],
            value_estimate=0.9 if use_value_head else None,
            rollout_tokens=6,
        )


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
            sympy_codes=["answer = 2 + 3" if ok else "answer = 99"],
        )


def test_serialize_roundtrip_and_mermaid(tmp_path):
    res = run_mcts_search(
        question="What is 2 + 3?",
        solver=_TwoBranchSolver(),
        verifier=_ExactVerifier(),
        expected_answer=5.0,
        config=SearchConfig(num_batches=3, batch_size=2, num_candidates=2),
    )

    dump = serialize_search_result(
        res,
        question="What is 2 + 3?",
        expected_answer=5.0,
        problem_id="gsm8k_test_0",
    )

    assert dump.problem_id == "gsm8k_test_0"
    assert dump.num_nodes == len(res.tree)
    assert len(dump.nodes) == dump.num_nodes
    assert dump.nodes[0].parent is None
    assert dump.best_path_ids[0] == 0
    assert dump.best_q_value == 1.0

    # JSON round-trip
    out_file = tmp_path / "tree.json"
    save_tree_json(dump, out_file)
    reloaded = load_tree_json(out_file)
    assert reloaded == dump

    # Mermaid output
    mermaid = tree_to_mermaid(reloaded)
    assert mermaid.startswith("flowchart TD")
    assert "ROOT: What is 2 + 3?" in mermaid
    assert "==>" in mermaid  # winning path highlighted with thick arrow
    assert "classDef bestPath" in mermaid
    assert "classDef terminalFail" in mermaid
