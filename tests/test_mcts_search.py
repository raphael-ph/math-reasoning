import unittest
from typing import List, Optional

from src.mcts.gemma_solver import (
    StepExpansion,
    build_step_prompt,
    is_terminal_step,
    merge_duplicate_candidates,
)
from src.mcts.malba_verifier import MalbaVerifier
from src.mcts.search import SearchConfig, run_mcts_search

_GOOD_SYMPY = "import sympy as sp\na = 6\nb = 3 * a\nc = a - 4\nprint(a + b + c)\n"
_BAD_SYMPY = "import sympy as sp\na = 6\nb = 3 + a\nprint(a + b)\n"


class _MockGemmaSolver:
    """Deterministic 2-level reasoning tree: good branch -> 26, bad branch -> 15."""

    def expand_step(
        self,
        path_steps: List[str],
        num_candidates: int = 4,
        max_step_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        use_value_head: bool = False,
    ) -> StepExpansion:
        depth = len(path_steps) - 1
        if depth == 0:
            return StepExpansion(
                steps=[
                    "<step>Carla collects 3 * 6 = 18 dozen eggs.</step>",
                    "<step>Carla collects 3 + 6 = 9 dozen eggs.</step>",
                ],
                priors=[0.55, 0.45],
                terminals=[False, False],
                value_estimate=0.5 if use_value_head else None,
                rollout_tokens=24,
            )
        # Depth 1 -> emit terminal step
        if "18" in path_steps[-1]:
            return StepExpansion(
                steps=["<step>Total is 6 + 18 + 2 = 26.</step>\n<answer>26</answer>"],
                priors=[1.0],
                terminals=[True],
                value_estimate=0.9 if use_value_head else None,
                rollout_tokens=16,
            )
        return StepExpansion(
            steps=["<step>Total is 6 + 9 = 15.</step>\n<answer>15</answer>"],
            priors=[1.0],
            terminals=[True],
            value_estimate=0.1 if use_value_head else None,
            rollout_tokens=16,
        )


class TestMctsSearch(unittest.TestCase):
    def test_build_step_prompt_and_duplicate_merging(self):
        p0 = build_step_prompt(None, ["What is 2+2?"])
        self.assertTrue(p0.endswith("<step>"))
        p1 = build_step_prompt(None, ["What is 2+2?", "<step>Add 2 and 2.</step>"])
        self.assertTrue(p1.endswith("<step>Add 2 and 2.</step>\n<"))
        self.assertFalse(p1.endswith("<step>"))

        steps, priors, terms = merge_duplicate_candidates(
            ["<step>A</step>", "<step>A</step>", "<step>B</step>"],
            [-1.0, -1.0, -1.0],
            [False, False, True],
        )
        self.assertEqual(steps, ["<step>A</step>", "<step>B</step>"])
        self.assertAlmostEqual(priors[0], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(priors[1], 1.0 / 3.0, places=5)
        self.assertEqual(terms, [False, True])
        self.assertTrue(is_terminal_step("<answer>26</answer>", False))

    def test_end_to_end_rust_mcts_search_exports_grpo_groups_and_clears_virtual_loss(self):
        solver = _MockGemmaSolver()
        verifier = MalbaVerifier(
            num_samples=1,
            generate_fn=lambda cot, k: [_GOOD_SYMPY if "18" in cot else _BAD_SYMPY] * k,
        )
        cfg = SearchConfig(
            num_batches=6,
            batch_size=2,
            num_candidates=2,
            max_depth=4,
            use_value_head=False,
            min_visits_grpo=1,
            min_q_std_grpo=0.1,
            min_visits_value=1,
        )
        res = run_mcts_search(
            question="Benjamin collects 6 dozen eggs...",
            solver=solver,
            verifier=verifier,
            expected_answer=26.0,
            config=cfg,
        )

        # Every node must have in_flight == 0 after search completes
        for nid in range(len(res.tree)):
            self.assertEqual(res.tree.node(nid).in_flight, 0)

        self.assertIsNotNone(res.best_trajectory)
        self.assertAlmostEqual(res.best_trajectory.q_value, 1.0)
        self.assertIn("26", res.best_trajectory.steps[-1])
        self.assertGreater(res.rollout_tokens, 0)
        self.assertGreater(res.n_verified_correct, 0)

        # Root (0) has both branches visited with Q=1.0 vs Q=0.0 -> exported as a GRPO group!
        self.assertEqual(len(res.grpo_groups), 1)
        self.assertEqual(res.grpo_groups[0].parent_id, 0)
        self.assertEqual(sorted(res.grpo_groups[0].q_values), [0.0, 1.0])
        self.assertTrue(len(res.value_targets) >= 3)

    def test_batched_gpu_expansion_groups_virtual_loss_leaves(self):
        """Verifies `run_mcts_search` sends multiple virtual-loss leaves in ONE `expand_steps_batch` call."""
        base_solver = _MockGemmaSolver()
        batch_sizes_seen: List[int] = []

        class _BatchedMockSolver:
            def expand_steps_batch(self, paths_batch, **kwargs):
                batch_sizes_seen.append(len(paths_batch))
                return [base_solver.expand_step(p, **kwargs) for p in paths_batch]

        verifier = MalbaVerifier(
            num_samples=1,
            generate_fn=lambda cot, k: [_GOOD_SYMPY if "18" in cot else _BAD_SYMPY] * k,
        )
        cfg = SearchConfig(
            num_batches=4,
            batch_size=2,
            num_candidates=2,
            max_depth=4,
            use_value_head=False,
        )
        res = run_mcts_search(
            question="Benjamin collects 6 dozen eggs...",
            solver=_BatchedMockSolver(),
            verifier=verifier,
            expected_answer=26.0,
            config=cfg,
        )
        # Batch 1 expands root (1 leaf); Batch 2 expands BOTH depth-1 children in ONE batched call (2 leaves)!
        self.assertIn(2, batch_sizes_seen)
        self.assertEqual(res.best_trajectory.q_value, 1.0)

    def test_value_head_mode_verifies_newly_spawned_terminals_immediately(self):
        """Regression test: `use_value_head=True` must still verify newly spawned `<answer>` leaves
        immediately with Malba+SymPy rather than leaving them at `visits=0`."""
        solver = _MockGemmaSolver()
        verifier = MalbaVerifier(
            num_samples=1,
            generate_fn=lambda cot, k: [_GOOD_SYMPY if "18" in cot else _BAD_SYMPY] * k,
        )
        cfg = SearchConfig(
            num_batches=2,  # Batch 1 expands root; Batch 2 expands depth-1 children -> spawns terminals
            batch_size=2,
            num_candidates=2,
            max_depth=4,
            use_value_head=True,
        )
        res = run_mcts_search(
            question="Benjamin collects 6 dozen eggs...",
            solver=solver,
            verifier=verifier,
            expected_answer=26.0,
            config=cfg,
        )
        # Even with only 2 batches, newly spawned terminals must already be verified (`visits >= 1`).
        self.assertGreater(res.n_terminal_verifications, 0)
        self.assertGreater(res.n_verified_correct, 0)
        self.assertIsNotNone(res.best_trajectory)
        self.assertAlmostEqual(res.best_trajectory.q_value, 1.0)


if __name__ == "__main__":
    unittest.main()
