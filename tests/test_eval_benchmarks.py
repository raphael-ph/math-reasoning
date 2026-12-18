"""Fast CPU unit tests for Stage 2 blind benchmark graders and MCTS answer selection."""
import unittest

import malba_mcts

from src.eval.benchmarks import (
    BenchmarkProblem,
    extract_mc_letter,
    extract_numbers_from_choice,
    grade_prediction,
    select_blind_mcts_answer,
)


class TestEvalBenchmarks(unittest.TestCase):
    def test_numeric_and_symbolic_grading(self):
        p_num = BenchmarkProblem(
            id="gsm8k_0",
            benchmark="gsm8k",
            question="2 + 3?",
            answer_type="numeric",
            expected_answer="5",
            expected_numeric=5.0,
        )
        ok, pred = grade_prediction(p_num, "<step>2+3=5</step>\n<answer>5</answer>")
        self.assertTrue(ok)
        self.assertEqual(pred, "5")

        p_sym = BenchmarkProblem(
            id="math500_0",
            benchmark="math500",
            question="Simplify sqrt(18)",
            answer_type="symbolic",
            expected_answer=r"3\sqrt{2}",
        )
        ok_sym, _ = grade_prediction(p_sym, r"Therefore $\boxed{3\sqrt{2}}$.")
        self.assertTrue(ok_sym)
        ok_bad, _ = grade_prediction(p_sym, r"<answer>2\sqrt{3}</answer>")
        self.assertFalse(ok_bad)

    def test_mc_letter_extraction_and_grading(self):
        p_mc = BenchmarkProblem(
            id="enem_2023_180",
            benchmark="enem",
            question="Qual a alternativa?",
            answer_type="mc",
            expected_answer="C",
            choices={"A": "10", "B": "20", "C": "30", "D": "40", "E": "50"},
        )
        self.assertEqual(extract_mc_letter("<step>30</step>\n<answer>C</answer>"), "C")
        self.assertEqual(extract_mc_letter("Logo, a alternativa correta é (B)."), "B")
        self.assertEqual(extract_mc_letter(r"Resposta final: \boxed{D}"), "D")

        ok, pred = grade_prediction(p_mc, "<step>Calculo = 30</step><answer>c</answer>")
        self.assertTrue(ok)
        self.assertEqual(pred, "C")

    def test_ptbr_number_extraction_from_choices(self):
        nums = extract_numbers_from_choice("R$ 12,50 por unidade")
        self.assertEqual(nums, [12.5])
        nums2 = extract_numbers_from_choice("3/4 do total (0,75)")
        self.assertEqual(nums2, [0.75, 0.75])

    def test_select_blind_mcts_answer_prefers_verified_and_falls_back_to_majority(self):
        p_num = BenchmarkProblem(
            id="gsm8k_1",
            benchmark="gsm8k",
            question="What is 6 + 8?",
            answer_type="numeric",
            expected_answer="14",
            expected_numeric=14.0,
        )
        cfg = malba_mcts.MctsConfig(max_depth=4)
        tree = malba_mcts.MctsTree(p_num.question, cfg)
        cids = tree.expand(
            0,
            ["<step>6+8=14</step><answer>14</answer>", "<step>guess</step><answer>99</answer>"],
            [0.5, 0.5],
            [True, True],
        )
        # Case 1: unverified leaf has 3 visits (99), verified leaf has 1 visit (14) -> must pick 14!
        tree.backpropagate(cids[0], 1.0)
        tree.backpropagate(cids[1], 0.0)
        tree.backpropagate(cids[1], 0.0)
        tree.backpropagate(cids[1], 0.0)
        pred, was_ver, _ = select_blind_mcts_answer(p_num, tree)
        self.assertEqual(pred, "14")
        self.assertTrue(was_ver)

        # Case 2: NO verified leaves -> must fall back to majority-visited leaf (99)
        tree2 = malba_mcts.MctsTree(p_num.question, cfg)
        cids2 = tree2.expand(
            0,
            ["<step>a</step><answer>14</answer>", "<step>b</step><answer>99</answer>"],
            [0.5, 0.5],
            [True, True],
        )
        tree2.backpropagate(cids2[0], 0.0)
        tree2.backpropagate(cids2[1], 0.0)
        tree2.backpropagate(cids2[1], 0.0)
        pred2, was_ver2, _ = select_blind_mcts_answer(p_num, tree2)
        self.assertEqual(pred2, "99")
        self.assertFalse(was_ver2)


if __name__ == "__main__":
    unittest.main()
