"""Fast CPU unit tests for `prepare_malba_v6.py` (stripping, decontamination, TIR verification, dataset loading)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from src.preprocessing.prepare_malba_v6 import (
    ContaminationFilter,
    run_supervised_workers,
    strip_metamath_answer_tail,
    strip_tir_to_prose_cot,
    verify_tir_row,
    write_sharded_dataset,
)
from src.trainer.grpo import GRPOPromptDataset
from src.trainer.sft import SFTFormalizerDataset


def _flaky_worker_for_test(item):
    import os
    import time

    if item == "hang":
        time.sleep(60)
    if item == "crash":
        os._exit(1)
    return "pass", {"val": item}


class TestPrepareMalbaV6(unittest.TestCase):
    def test_answer_stripping_removes_code_and_boxed_answers(self):
        sol = (
            "First, compute the binomial coefficient.\n"
            "```python\nfrom math import comb\nprint(comb(8, 6))\n```\n"
            "```output\n28\n```\n"
            "Therefore, the final answer is $\\boxed{28}$."
        )
        cleaned = strip_tir_to_prose_cot("Find C(8, 6).", sol)
        self.assertIn("Find C(8, 6).", cleaned)
        self.assertIn("First, compute the binomial coefficient.", cleaned)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("boxed", cleaned)
        self.assertNotIn("28", cleaned)

        mm = "Step 1: 2 + 3 = 5.\n#### 5\nThe answer is: 5"
        self.assertEqual(strip_metamath_answer_tail(mm), "Step 1: 2 + 3 = 5.")

    def test_contamination_filter_catches_exact_and_near_duplicates(self):
        ref = "A rectangular garden has length 22 feet and width 36 feet. Find its total area."
        filt = ContaminationFilter([ref])
        self.assertTrue(filt.is_contaminated(ref))
        self.assertTrue(
            filt.is_contaminated("A rectangular garden has length 22 feet and width 36 feet. What is its area?")
        )
        self.assertFalse(filt.is_contaminated("Find the sum of all prime numbers less than 100."))

    def test_verify_tir_row_accepts_faithful_and_rejects_hardcoded(self):
        good_sol = (
            "We compute C(8, 6).\n"
            "```python\nfrom math import comb\nn = 8\nk = 6\nans = comb(n, k)\nprint(ans)\n```\n"
            "The answer is $\\boxed{28}$."
        )
        status, rec = verify_tir_row(("Find C(8, 6).", good_sol))
        self.assertEqual(status, "pass")
        self.assertIsNotNone(rec)
        self.assertAlmostEqual(rec["code_output"], 28.0)
        self.assertTrue(rec["output"].endswith("<|endoftext|>"))

        hack_sol = (
            "Guess.\n```python\nprint(28)\n```\nThe answer is $\\boxed{28}$."
        )
        status_h, rec_h = verify_tir_row(("Find C(8, 6).", hack_sol))
        self.assertEqual(status_h, "fail_ast")
        self.assertIsNone(rec_h)

    def test_sharded_output_loads_in_sft_and_grpo_datasets(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {"<|pad|>": 0, "<|bos|>": 1, "<|user|>": 2, "<|assistant|>": 3, "<|endoftext|>": 4, "[UNK]": 5}
        for tok in ["Compute", "2+3", "4+5", "import", "sympy", "as", "sp", "a=2", "b=3", "print(a+b)", "a=4", "b=5"]:
            vocab[tok] = len(vocab)
        tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

        rows = [
            {"answer": "Compute 2+3", "output": "import sympy as sp\na=2\nb=3\nprint(a+b)\n<|endoftext|>", "code_output": 5.0, "source": "numinamath_tir"},
            {"answer": "Compute 4+5", "output": "import sympy as sp\na=4\nb=5\nprint(a+b)\n<|endoftext|>", "code_output": 9.0, "source": "numinamath_tir"},
            {"answer": "Find 6*7", "output": "", "code_output": 42.0, "source": "numinamath_cot_amc"},
            {"answer": "Find 8*9", "output": "", "code_output": 72.0, "source": "numinamath_cot_amc"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_sharded_dataset(
                all_rows=rows,
                sft_train_idx=np.array([0], dtype=np.int64),
                sft_val_idx=np.array([1], dtype=np.int64),
                grpo_train_idx=np.array([2], dtype=np.int64),
                grpo_val_idx=np.array([3], dtype=np.int64),
                output_dir=out_dir,
                manifest={"ok": True},
                shard_size=1,  # force 4 separate shards to verify sorted shard loading
            )
            sft_ds = SFTFormalizerDataset(out_dir, tokenizer=tokenizer, context_size=128, split="train")
            self.assertEqual(len(sft_ds), 1)
            x, y, _ = sft_ds[0]
            self.assertEqual(x.shape[0], 128)
            self.assertEqual(y.shape[0], 128)

            grpo_ds = GRPOPromptDataset(out_dir, split="train")
            self.assertEqual(len(grpo_ds), 1)
            prompt, meta = grpo_ds[0]
            self.assertEqual(prompt, "<|bos|> <|user|> Find 6*7 <|assistant|>")
            self.assertEqual(meta["code_output"], 42.0)

    def test_supervised_workers_recover_from_hang_and_crash(self):
        results = list(
            run_supervised_workers(
                ["ok1", "hang", "crash", "ok2", "ok3"],
                _flaky_worker_for_test,
                num_workers=2,
                row_timeout_s=0.6,
                max_tasks_per_worker=2,
            )
        )
        statuses = [s for s, _ in results]
        self.assertEqual(statuses.count("pass"), 3)
        self.assertEqual(statuses.count("fail_worker_timeout"), 1)
        self.assertEqual(statuses.count("fail_worker_crash"), 1)


if __name__ == "__main__":
    unittest.main()
