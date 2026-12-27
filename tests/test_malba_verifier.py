import unittest

from src.mcts.malba_verifier import (
    MalbaVerifier,
    extract_claimed_answer,
    score_verification,
    strip_reasoning_tags,
)

_GOOD_SYMPY = """import sympy as sp
a = 6
b = 3 * a
c = a - 4
total = a + b + c
print(total)
"""

_WRONG_SYMPY = """import sympy as sp
a = 6
b = 3 * a
print(a + b)
"""

_HACKED_SYMPY = """import sympy as sp
answer = 26
print(answer)
"""


class TestMalbaVerifier(unittest.TestCase):
    def test_extract_claimed_answer_and_strip_tags(self):
        sol = (
            "<step>Benjamin collects 6 dozen eggs, Carla collects 3 * 6 = 18.</step>\n"
            "<step>Trisha collects 6 - 4 = 2. Total = 6 + 18 + 2 = 26.</step>\n"
            "<answer>26</answer>"
        )
        self.assertAlmostEqual(extract_claimed_answer(sol), 26.0)
        self.assertEqual(
            strip_reasoning_tags(sol),
            "Benjamin collects 6 dozen eggs, Carla collects 3 * 6 = 18.\n"
            "Trisha collects 6 - 4 = 2. Total = 6 + 18 + 2 = 26.",
        )
        self.assertAlmostEqual(extract_claimed_answer("Final Answer: \\frac{3}{4}"), 0.75)

    def test_training_mode_double_verified_gets_one(self):
        sol = "<step>Total = 6 + 18 + 2 = 26.</step>\n<answer>26</answer>"
        res = score_verification(sol, [_GOOD_SYMPY], expected_answer=26.0)
        self.assertAlmostEqual(res.reward, 1.0)
        self.assertTrue(res.gemma_correct)
        self.assertTrue(res.malba_faithful)
        self.assertTrue(res.malba_agrees)

    def test_training_mode_right_answer_but_unverified_or_hacked_gets_partial_credit(self):
        sol = "<step>Total = 26.</step>\n<answer>26</answer>"
        res_wrong = score_verification(sol, [_WRONG_SYMPY], expected_answer=26.0)
        self.assertAlmostEqual(res_wrong.reward, 0.25)
        self.assertFalse(res_wrong.malba_agrees)

        # Hardcoded Malba output must NOT grant 1.0 (blocked by AST check)
        res_hack = score_verification(sol, [_HACKED_SYMPY], expected_answer=26.0)
        self.assertAlmostEqual(res_hack.reward, 0.25)
        self.assertFalse(res_hack.malba_faithful)

    def test_training_mode_wrong_gemma_answer_gets_zero(self):
        sol = "<step>Total = 24.</step>\n<answer>24</answer>"
        res = score_verification(sol, [_GOOD_SYMPY], expected_answer=26.0)
        self.assertAlmostEqual(res.reward, 0.0)
        self.assertFalse(res.gemma_correct)

    def test_test_time_agreement_and_k3_majority_vote(self):
        sol = "<step>Total = 6 + 18 + 2 = 26.</step>\n<answer>26</answer>"
        verifier = MalbaVerifier(
            num_samples=3,
            generate_fn=lambda cot, k: [_WRONG_SYMPY, _GOOD_SYMPY, _GOOD_SYMPY][:k],
        )
        res = verifier.verify_solution(sol, expected_answer=None)
        self.assertAlmostEqual(res.reward, 1.0)
        self.assertTrue(res.malba_agrees)
        self.assertAlmostEqual(res.malba_prediction, 26.0)

        # If Gemma claims wrong number (24), test-time verification catches the disagreement!
        bad_sol = "<step>Total = 24.</step>\n<answer>24</answer>"
        res_bad = verifier.verify_solution(bad_sol, expected_answer=None)
        self.assertAlmostEqual(res_bad.reward, 0.0)
        self.assertFalse(res_bad.malba_agrees)

    def test_training_mode_pass_at_8_accepts_any_faithful_match(self):
        sol = "<step>Total = 6 + 18 + 2 = 26.</step>\n<answer>26</answer>"
        # 1 faithful match + 7 wrong/hacked runs: training mode uses true pass@8 -> reward 1.0
        samples = [_WRONG_SYMPY] * 6 + [_HACKED_SYMPY, _GOOD_SYMPY]
        res_train = score_verification(sol, samples, expected_answer=26.0, partial_credit=0.0)
        self.assertAlmostEqual(res_train.reward, 1.0)
        self.assertTrue(res_train.malba_agrees)
        self.assertAlmostEqual(res_train.malba_prediction, 26.0)

        # Hardcoded-only samples still fail pass@8 (reward 0.0 when partial_credit=0.0)
        res_hack = score_verification(sol, [_HACKED_SYMPY] * 8, expected_answer=26.0, partial_credit=0.0)
        self.assertAlmostEqual(res_hack.reward, 0.0)
        self.assertFalse(res_hack.malba_agrees)

        # Blind test-time mode (expected_answer=None) still requires majority consensus
        res_blind = score_verification(sol, samples, expected_answer=None)
        self.assertAlmostEqual(res_blind.reward, 0.0)
        self.assertFalse(res_blind.malba_agrees)


if __name__ == "__main__":
    unittest.main()
