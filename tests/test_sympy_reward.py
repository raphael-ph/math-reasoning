import unittest

from src.rewards.sympy_execution import (
    SympyRewardFn,
    is_computed_answer,
    is_input_dependent,
    run_sympy_completion,
    sympy_reward,
)


class TestIsComputedAnswer(unittest.TestCase):
    def test_rejects_direct_literal_print(self):
        self.assertFalse(is_computed_answer("import sympy as sp\nprint(10)"))
        self.assertFalse(is_computed_answer("import sympy as sp\nprint(-42.5)"))

    def test_rejects_hardcoded_variable(self):
        code = (
            "import sympy as sp\n"
            "x = sp.symbols('x')\n"
            "answer = 10\n"
            "print(answer)\n"
        )
        self.assertFalse(is_computed_answer(code))

    def test_rejects_aliased_hardcoded_variable(self):
        code = (
            "import sympy as sp\n"
            "given = 10\n"
            "answer = given\n"
            "print(answer)\n"
        )
        self.assertFalse(is_computed_answer(code))

    def test_rejects_trivial_wrapper_around_literal(self):
        self.assertFalse(is_computed_answer("import sympy as sp\nanswer = int(10)\nprint(answer)"))
        self.assertFalse(is_computed_answer("import sympy as sp\nanswer = sp.Integer(10)\nprint(answer)"))
        self.assertFalse(is_computed_answer("import sympy as sp\nx = 10\nanswer = float(x)\nprint(answer)"))
        self.assertFalse(is_computed_answer("import sympy as sp\nanswer = [10][0]\nprint(answer)"))

    def test_accepts_sympy_subs(self):
        code = (
            "import sympy as sp\n"
            "a_val = 30\n"
            "a = sp.symbols('a')\n"
            "total = a + 2 * a\n"
            "total_val = total.subs({a: a_val})\n"
            "answer_value = total_val\n"
            "print(answer_value)\n"
        )
        self.assertTrue(is_computed_answer(code))

    def test_accepts_sympy_solve_subscript(self):
        code = (
            "import sympy as sp\n"
            "x = sp.symbols('x')\n"
            "sol = sp.solve(sp.Eq(2 * x - 5, 11), x)\n"
            "x_val = sol[0]\n"
            "print(x_val)\n"
        )
        self.assertTrue(is_computed_answer(code))

    def test_accepts_arithmetic_and_wrapped_computation(self):
        code = (
            "import sympy as sp\n"
            "a = 48\n"
            "b = a / 2\n"
            "answer = int(a + b)\n"
            "print(answer)\n"
        )
        self.assertTrue(is_computed_answer(code))


class TestSympyRewardAntiHack(unittest.TestCase):
    def test_hardcoded_answer_gets_zero_reward(self):
        reward_fn = SympyRewardFn()
        code = (
            "import sympy as sp\n"
            "x = sp.symbols('x')\n"
            "answer = 72\n"
            "print(answer)\n"
        )
        score = reward_fn("prompt", code, {"code_output": 72.0})
        self.assertEqual(score, 0.0)
        self.assertTrue(reward_fn.last_diagnostics["executes"])
        self.assertFalse(reward_fn.last_diagnostics["computed"])
        self.assertFalse(reward_fn.last_diagnostics["correct"])

    def test_computed_correct_answer_gets_two(self):
        code = (
            "import sympy as sp\n"
            "april_val = 48\n"
            "april = sp.symbols('april')\n"
            "total = april + april / 2\n"
            "answer = total.subs({april: april_val})\n"
            "print(answer)\n"
        )
        self.assertEqual(sympy_reward("prompt", code, {"code_output": 72.0}), 2.0)

    def test_computed_wrong_answer_gets_one(self):
        code = (
            "import sympy as sp\n"
            "april_val = 48\n"
            "april = sp.symbols('april')\n"
            "total = april + april * 2\n"
            "answer = total.subs({april: april_val})\n"
            "print(answer)\n"
        )
        self.assertEqual(sympy_reward("prompt", code, {"code_output": 72.0}), 1.0)

    def test_disguised_hacks_get_zero_reward(self):
        """Disguised hacks (algebraic no-ops like `72 + 0`, zero-weighted inputs like
        `72 + 0 * x_val`, `(x_val - x_val) + 72`, `sp.simplify(72)`) must all get
        reward=0.0 via AST no-op stripping or metamorphic input perturbation."""
        hacks = [
            "import sympy as sp\nanswer = 72 + 0\nprint(answer)\n",
            "import sympy as sp\nx_val = 48\nx = sp.symbols('x')\nanswer = 72 + 0 * x_val\nprint(answer)\n",
            "import sympy as sp\nx_val = 48\nx = sp.symbols('x')\nanswer = (x_val - x_val) + 72\nprint(answer)\n",
            "import sympy as sp\nx_val = 48\nanswer = sp.simplify(72)\nprint(answer)\n",
        ]
        reward_fn = SympyRewardFn()
        for code in hacks:
            score = reward_fn("prompt", code, {"code_output": 72.0})
            self.assertEqual(score, 0.0, f"Hack was not penalized: {code!r}")
            self.assertTrue(reward_fn.last_diagnostics["executes"])
            self.assertFalse(reward_fn.last_diagnostics["correct"])
            # Caught either at AST layer (computed=False) or perturbation layer (faithful=False)
            self.assertFalse(
                reward_fn.last_diagnostics["computed"] and reward_fn.last_diagnostics["faithful"],
                f"Hack slipped past both AST and perturbation: {code!r}",
            )

    def test_inline_equation_and_rhs_expressions_pass_perturbation(self):
        code = (
            "import sympy as sp\n"
            "x = sp.symbols('x')\n"
            "eq = sp.Eq(2 * x - 5, 11)\n"
            "sol = sp.solve(eq, x)\n"
            "x_val = sol[0]\n"
            "print(x_val)\n"
        )
        self.assertTrue(is_input_dependent(code, 8.0))
        self.assertEqual(sympy_reward("prompt", code, {"code_output": 8.0}), 2.0)

    def test_pure_math_stdlib_imports_and_builtins_allowed(self):
        code_math = (
            "from math import comb\n"
            "n = 8\n"
            "k = 6\n"
            "ans = comb(n, k) * (3 / 5) ** 2 * (-1 / 2) ** 6\n"
            "print(ans)\n"
        )
        self.assertEqual(sympy_reward("prompt", code_math, {"code_output": 63 / 400}), 2.0)

        code_iter = (
            "import itertools\n"
            "from fractions import Fraction\n"
            "vals = list(reversed([1, 2, 3, 4]))\n"
            "ans = sum(Fraction(a, b) for a, b in itertools.combinations(vals, 2))\n"
            "print(ans)\n"
        )
        res = run_sympy_completion(code_iter)
        self.assertTrue(res.ran, res.error)

    def test_unsafe_imports_remain_blocked(self):
        for mod in ("os", "sys", "subprocess", "pathlib", "socket"):
            res = run_sympy_completion(f"import {mod}\nprint(1)\n")
            self.assertFalse(res.ran, f"Expected import of {mod} to be blocked")
            self.assertIn("ImportError", res.error or "")

    def test_slow_exception_str_does_not_leak_timeout(self):
        """Regression test: if an exception's __str__ hangs (e.g. SymPy lazy Relational
        TypeError calling evalf()), SIGALRM must not escape run_sympy_completion."""
        from unittest.mock import patch

        class SlowErr(Exception):
            def __str__(self):
                while True:
                    pass

        def _raise_slow():
            raise SlowErr()

        with patch.dict("src.rewards.sympy_execution._SAFE_BUILTINS", {"_raise_slow": _raise_slow}):
            res = run_sympy_completion("_raise_slow()\n", timeout=1)
        self.assertFalse(res.ran)
        self.assertEqual(res.error, "SlowErr")

    def test_level2_identity_wrapper_hacks_get_zero_reward(self):
        """Regression test for Level-2 reward hacks discovered at Step 400 of GRPO v6
        (e.g. `solve(Eq(x, 110), x)[0]`, dummy-given padding, and algebraic no-ops)."""
        hacks = [
            (
                "from sympy import symbols, Eq, solve\n"
                "x = symbols('x')\n"
                "equation = Eq(x, 110)\n"
                "solution = solve(equation, x)\n"
                "print(solution[0])\n",
                110.0,
            ),
            (
                # Padded with unused dummy givens
                "from sympy import symbols, Eq, solve\n"
                "a = 5\nb = 10\n"
                "x = symbols('x')\n"
                "equation = Eq(x, 110)\n"
                "solution = solve(equation, x)\n"
                "print(solution[0])\n",
                110.0,
            ),
            (
                # Equivalent linear identity solve(x - 110, x)
                "import sympy as sp\n"
                "x = sp.symbols('x')\n"
                "sol = sp.solve(x - 110, x)\n"
                "print(sol[0])\n",
                110.0,
            ),
            (
                # Algebraic no-ops with intermediate alias
                "z = 9\ntmp = z - 0\nans = tmp * 1\nprint(ans)\n",
                9.0,
            ),
            (
                # Unary-negated answer literal with * 1
                "imaginary_part = -1\nres = imaginary_part * 1\nprint(res)\n",
                -1.0,
            ),
        ]
        reward_fn = SympyRewardFn()
        for code, expected in hacks:
            score = reward_fn("prompt", code, {"code_output": expected})
            self.assertEqual(score, 0.0, f"Level-2 hack was not penalized: {code!r}")
            self.assertFalse(reward_fn.last_diagnostics["correct"])

    def test_genuine_solutions_matching_an_input_still_pass(self):
        """Genuine derivations where an input literal happens to equal the final answer
        or that use `Eq(x, real_expr)` must still receive reward=2.0."""
        cases = [
            # Genuine solve(Eq(x, 4.8 / 0.4), x)
            (
                "from sympy import symbols, Eq, solve\n"
                "x = symbols('x')\n"
                "equation = Eq(x, 4.8 / 0.4)\n"
                "blue_cards = solve(equation, x)\n"
                "print(blue_cards[0])\n",
                12.0,
            ),
            # Input literal `8` equals answer `8`, but `2` is genuinely used
            (
                "import sympy as sp\n"
                "x = sp.symbols('x')\n"
                "eq = sp.Eq(2 * x - 8, 8)\n"
                "print(sp.solve(eq, x)[0])\n",
                8.0,
            ),
            # Input literal `9` equals answer `9`, `x = 0` is genuinely subtracted
            (
                "x = 0\ny = 7\nz = 9\nmin_value = z - x\nprint(min_value)\n",
                9.0,
            ),
        ]
        for code, expected in cases:
            self.assertEqual(
                sympy_reward("prompt", code, {"code_output": expected}),
                2.0,
                f"Genuine solution falsely rejected: {code!r}",
            )


if __name__ == "__main__":
    unittest.main()
