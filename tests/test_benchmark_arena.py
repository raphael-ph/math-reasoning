import unittest

import pandas as pd
import torch

from scripts.run_arena import ARENA_MODELS, _TimingStreamer, extract_python_code
from scripts.run_benchmark import (
    compute_metrics,
    is_math_style_prompt,
    resolve_sampling_params,
    strip_answer_tail,
)
from src.models.transformer import Transformer


class TestBenchmarkAndArena(unittest.TestCase):
    def test_is_math_style_and_strip_answer_tail(self):
        gsm = "Step 1: 2 + 2 = 4.\n#### 4\nThe answer is: 4"
        math_p = "Solving $x^2 = 9$ gives $\\boxed{3}$.\nThe answer is: 3"

        self.assertFalse(is_math_style_prompt(gsm))
        self.assertTrue(is_math_style_prompt(math_p))
        self.assertEqual(strip_answer_tail(gsm), "Step 1: 2 + 2 = 4.")
        self.assertEqual(strip_answer_tail(math_p), "Solving $x^2 = 9$ gives $\\boxed{3}$.")

    def test_extract_python_code(self):
        fenced = "Here is the code:\n```python\nimport sympy as sp\nprint(1 + 2)\n```\nDone."
        self.assertEqual(extract_python_code(fenced), "import sympy as sp\nprint(1 + 2)")

        raw = "  import sympy as sp\nprint(3 * 4)  "
        self.assertEqual(extract_python_code(raw), "import sympy as sp\nprint(3 * 4)")

    def test_resolve_sampling_params(self):
        self.assertEqual(resolve_sampling_params(1, None, None), (0.0, None))
        self.assertEqual(resolve_sampling_params(8, None, None), (0.7, 0.9))
        self.assertEqual(resolve_sampling_params(8, 0.5, 0.95), (0.5, 0.95))

    def test_transformer_on_first_token_callback(self):
        torch.manual_seed(0)
        model = Transformer(vocab_size=32, emb_dim=16, context_size=32, n_heads=2, n_layers=1)
        model.eval()
        idx = torch.tensor([[1, 2, 3]], dtype=torch.long)

        calls = []
        out_cb, _ = model.generate(idx, max_new_tokens=5, temperature=0.0, on_first_token=lambda: calls.append(1))
        out_plain, _ = model.generate(idx, max_new_tokens=5, temperature=0.0)

        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(out_cb, out_plain))

    def test_timing_streamer_marks_second_call(self):
        streamer = _TimingStreamer(device="cpu")
        streamer.put(torch.tensor([[1, 2, 3]]))  # prompt prefill call
        self.assertIsNone(streamer.first_token_time)
        streamer.put(torch.tensor([[4]]))        # first generated token
        first_t = streamer.first_token_time
        self.assertIsNotNone(first_t)
        streamer.put(torch.tensor([[5]]))        # second generated token should not overwrite
        self.assertEqual(streamer.first_token_time, first_t)

    def test_compute_metrics_pass_at_k_and_timings(self):
        df = pd.DataFrame([
            # Prompt 1 (GSM8K): 1/2 correct -> pass@1=0.5, pass@2=1.0
            {"row": 1, "sample": 0, "is_math_style": False, "executes": True, "computed": True, "faithful": True, "correct": True, "reward": 2.0, "gen_tokens": 100},
            {"row": 1, "sample": 1, "is_math_style": False, "executes": True, "computed": True, "faithful": None, "correct": False, "reward": 1.0, "gen_tokens": 100},
            # Prompt 2 (MATH): 0/2 correct -> pass@1=0.0, pass@2=0.0
            {"row": 2, "sample": 0, "is_math_style": True, "executes": True, "computed": True, "faithful": None, "correct": False, "reward": 1.0, "gen_tokens": 50},
            {"row": 2, "sample": 1, "is_math_style": True, "executes": False, "computed": False, "faithful": None, "correct": False, "reward": 0.0, "gen_tokens": 50},
        ])
        timings = [
            {"ttft_sec": 0.05, "total_sec": 1.05, "total_gen_tokens": 200},
            {"ttft_sec": 0.05, "total_sec": 0.55, "total_gen_tokens": 100},
        ]
        m = compute_metrics(df, timings, num_params=100_000_000, num_samples=2)

        self.assertAlmostEqual(m["pass_at_1"], 0.25)
        self.assertAlmostEqual(m["pass_at_2"], 0.50)
        self.assertAlmostEqual(m["gsm8k_pass_at_1"], 0.50)
        self.assertAlmostEqual(m["gsm8k_pass_at_2"], 1.00)
        self.assertAlmostEqual(m["math_pass_at_1"], 0.00)
        self.assertAlmostEqual(m["math_pass_at_2"], 0.00)
        self.assertAlmostEqual(m["ttft_ms"], 50.0)
        self.assertAlmostEqual(m["tokens_per_sec"], 300.0 / 1.6)
        self.assertAlmostEqual(m["decode_tokens_per_sec"], (300.0 - 4.0) / 1.5)
        self.assertAlmostEqual(m["approx_gflops_per_completion"], 2.0 * 100e6 * 75.0 / 1e9)

    def test_arena_registry_contains_expected_models(self):
        for name in ("malba-instruct-v3", "malba-RL-v4", "malba-RL-v5", "gemma_3_270m", "gemma_3_1b", "qwen25_coder_7b"):
            self.assertIn(name, ARENA_MODELS)


if __name__ == "__main__":
    unittest.main()
