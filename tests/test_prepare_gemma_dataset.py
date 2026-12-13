import unittest

from src.preprocessing.prepare_gemma_dataset import (
    extract_gsm8k_answer,
    extract_last_boxed,
    parse_numeric_latex,
    split_stratified,
)


class TestPrepareGemmaDataset(unittest.TestCase):
    def test_extract_gsm8k_answer(self):
        val, raw = extract_gsm8k_answer("Step 1: 600 * 2 = 1200.\n#### 1,200")
        self.assertAlmostEqual(val, 1200.0)
        self.assertEqual(raw, "1,200")

        val_neg, _ = extract_gsm8k_answer("#### -42.5")
        self.assertAlmostEqual(val_neg, -42.5)

        val_bad, _ = extract_gsm8k_answer("No marker here")
        self.assertIsNone(val_bad)

    def test_extract_last_boxed_handles_nested_braces(self):
        sol = "First we get \\boxed{1}, and finally \\boxed{\\frac{3}{4}}."
        self.assertEqual(extract_last_boxed(sol), "\\frac{3}{4}")
        self.assertIsNone(extract_last_boxed("No boxed answer"))

    def test_parse_numeric_latex_accepts_numbers_and_fractions_rejects_symbolic(self):
        self.assertAlmostEqual(parse_numeric_latex("42"), 42.0)
        self.assertAlmostEqual(parse_numeric_latex("-3.5"), -3.5)
        self.assertAlmostEqual(parse_numeric_latex("$1,250$"), 1250.0)
        self.assertAlmostEqual(parse_numeric_latex("25\\%"), 25.0)
        self.assertAlmostEqual(parse_numeric_latex("\\frac{3}{4}"), 0.75)
        self.assertAlmostEqual(parse_numeric_latex("-\\dfrac{5}{2}"), -2.5)

        # Non-numeric / symbolic answers must be rejected
        for sym in ("2x + 1", "(1, 2)", "3\\sqrt{2}", "\\frac{x}{2}", "1/0", "\\frac{1}{0}", ""):
            self.assertIsNone(parse_numeric_latex(sym), f"Should reject {sym!r}")

    def test_split_stratified_is_disjoint_and_balanced(self):
        rows = [
            {"problem_id": f"g_{i}", "source": "gsm8k"} for i in range(10)
        ] + [
            {"problem_id": f"m_{i}", "source": "math"} for i in range(10)
        ]
        train, val = split_stratified(rows, val_per_source=3, seed=1337)
        self.assertEqual(len(val), 6)
        self.assertEqual(len(train), 14)
        self.assertEqual(sum(1 for r in val if r["source"] == "gsm8k"), 3)
        self.assertEqual(sum(1 for r in val if r["source"] == "math"), 3)
        self.assertEqual({r["problem_id"] for r in train} & {r["problem_id"] for r in val}, set())


if __name__ == "__main__":
    unittest.main()
