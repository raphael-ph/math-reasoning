import unittest

import malba_mcts


class TestMalbaMctsBindings(unittest.TestCase):
    def test_full_batched_mcts_loop_and_grpo_export(self):
        cfg = malba_mcts.MctsConfig(c_init=1.25, virtual_loss=1, max_depth=4)
        tree = malba_mcts.MctsTree("What is 3 * 6 + 2?", cfg)
        self.assertEqual(len(tree), 1)

        # Iteration 1: only root exists -> select_batch returns [0]
        batch = tree.select_batch(4)
        self.assertEqual(batch, [0])
        self.assertEqual(tree.node(0).in_flight, 1)

        children = tree.expand(
            0,
            ["Step 1a: 3 * 6 = 18.", "Step 1b: 3 + 6 = 9."],
            [0.6, 0.4],
            [False, False],
            value_estimate=0.5,
        )
        self.assertEqual(children, [1, 2])
        tree.backpropagate(0, 0.5)
        self.assertEqual(tree.node(0).in_flight, 0)

        # Iteration 2: select_batch(2) fans out across both branches via virtual loss
        batch2 = tree.select_batch(2)
        self.assertEqual(batch2, [1, 2])
        self.assertEqual(tree.node(0).in_flight, 2)

        g_leaf = tree.expand(1, ["Step 2: 18 + 2 = 20."], [1.0], [True], value_estimate=0.9)[0]
        b_leaf = tree.expand(2, ["Step 2: 9 + 2 = 11."], [1.0], [True], value_estimate=0.2)[0]
        tree.revert_virtual_loss(1)
        tree.revert_virtual_loss(2)

        # Backpropagate Malba + SymPy verified leaf rewards
        tree.backpropagate(g_leaf, 1.0)
        tree.backpropagate(g_leaf, 1.0)
        tree.backpropagate(b_leaf, 0.0)
        tree.backpropagate(b_leaf, 0.0)

        self.assertEqual(
            tree.get_solution_text(g_leaf, "\n"),
            "Step 1a: 3 * 6 = 18.\nStep 2: 18 + 2 = 20.",
        )

        best = tree.best_terminal_path()
        self.assertIsNotNone(best)
        self.assertEqual(best.leaf_id, g_leaf)
        self.assertAlmostEqual(best.q_value, 1.0)

        groups = tree.export_grpo_groups(min_visits=2, min_q_std=0.1)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].parent_id, 0)
        self.assertEqual(groups[0].q_values, [1.0, 0.0])

        targets = tree.export_value_targets(min_visits=2)
        self.assertTrue(len(targets) >= 3)

    def test_validation_raises_clean_python_exceptions(self):
        tree = malba_mcts.MctsTree("Problem")
        with self.assertRaises(IndexError):
            tree.node(99)
        with self.assertRaises(ValueError):
            tree.expand(0, ["A"], [0.5, 0.5], [False])


if __name__ == "__main__":
    unittest.main()
