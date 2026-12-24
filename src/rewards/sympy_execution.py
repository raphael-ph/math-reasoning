# --- Sympy Execution Reward ---
# Executes a Formalizer completion (model-generated sympy code) once, in a restricted
# sandbox, and derives two reward signals from that single run:
#   - "executes": did the code run to completion with no exception/timeout
#   - "correct":  does its printed output numerically match the dataset row's
#                 ground-truth answer (metadata["code_output"])
# Good enough for scoring your own model's own GRPO rollouts on your own machine — this
# is not a general-purpose untrusted-code sandbox (no memory/CPU limits, only a
# wall-clock timeout and a builtins/import allowlist). Never point this at code from an
# adversarial or otherwise untrusted source.

import ast
import builtins
import contextlib
import copy
import io
import math
import signal
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import sympy

EXEC_TIMEOUT_SECONDS = 5
PERTURB_TIMEOUT_SECONDS = 2
REL_TOL = 1e-4
ABS_TOL = 1e-6

# Everything the executed code can reach through __builtins__. No file/network/process
# access, no eval/exec/compile, no globals()/getattr()-style introspection that could be
# used to climb back out to the real builtins. Exception names are included so a
# try/except in generated code doesn't NameError on e.g. ZeroDivisionError.
_ALLOWED_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "complex", "dict", "divmod", "enumerate", "float", "int",
    "isinstance", "len", "list", "max", "min", "pow", "print", "range", "reversed", "round",
    "set", "sorted", "str", "sum", "tuple", "type", "zip",
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "ZeroDivisionError", "ArithmeticError", "OverflowError", "StopIteration",
)

# Pure-math / pure-data stdlib modules (zero filesystem, network, process, or OS access)
# needed for competition-level combinatorics, number theory, and rational arithmetic.
_ALLOWED_IMPORT_ROOTS = frozenset({
    "sympy",
    "math",
    "cmath",
    "fractions",
    "decimal",
    "itertools",
    "functools",
    "collections",
})


def _restricted_import(name: str, *args, **kwargs):
    """Only pure-math modules in `_ALLOWED_IMPORT_ROOTS` (and their submodules) may be
    imported from sandboxed code, while still blocking `os`, `sys`, `subprocess`, etc."""
    if name.split(".")[0] not in _ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"import of '{name}' is not allowed in sandboxed execution")
    return builtins.__import__(name, *args, **kwargs)


_SAFE_BUILTINS: Dict[str, Any] = {name: getattr(builtins, name) for name in _ALLOWED_BUILTIN_NAMES}
_SAFE_BUILTINS["__import__"] = _restricted_import


class _Timeout(BaseException):
    pass


def _alarm_handler(_signum, _frame):
    raise _Timeout()


@dataclass
class ExecutionResult:
    ran: bool                # executed to completion within the timeout, no exception
    stdout: str               # captured stdout — whatever the code printed
    error: Optional[str]      # exception message, or "timeout" — set iff ran is False


def run_sympy_completion(code: str, timeout: int = EXEC_TIMEOUT_SECONDS) -> ExecutionResult:
    """Executes model-generated sympy code in a restricted namespace, capturing stdout.

    Uses SIGALRM for the wall-clock timeout, so this only works in the main thread on a
    Unix-like OS — true for GRPOTrainer's sequential rollout loop, not necessarily true
    if this is ever called from a worker thread/process.
    """
    # SFT's training format is "...{query} <|assistant|> {sympy}" (literal space before
    # the code) — the model correctly learned to emit that leading space/whitespace as
    # its first generated token(s), consistent with training. Python's parser rejects a
    # top-level statement starting with whitespace (IndentationError) even when the code
    # is otherwise perfectly valid, so strip it before exec — this is a decode/formatting
    # artifact to normalize away, not something to penalize the model for.
    code = code.strip()
    namespace: Dict[str, Any] = {"sp": sympy, "__builtins__": _SAFE_BUILTINS}
    buffer = io.StringIO()

    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout)
    try:
        with contextlib.redirect_stdout(buffer):
            exec(code, namespace)
        return ExecutionResult(ran=True, stdout=buffer.getvalue(), error=None)
    except _Timeout:
        return ExecutionResult(ran=False, stdout=buffer.getvalue(), error="timeout")
    except BaseException as e:
        # BaseException (not Exception): generated code raising SystemExit/KeyboardInterrupt
        # must still be scored as "didn't run", never propagate out of the reward function.
        # Guard `str(e)` with a 1s alarm: SymPy lazy exceptions (e.g. Relational TypeError)
        # call `sstr()` / `evalf()` inside `__str__`, which can hang or trigger SIGALRM.
        try:
            signal.alarm(1)
            err_msg = f"{type(e).__name__}: {e}"
        except BaseException:
            err_msg = type(e).__name__
        finally:
            signal.alarm(0)
        return ExecutionResult(ran=False, stdout=buffer.getvalue(), error=err_msg)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def _parse_last_number(stdout: str, timeout: int = PERTURB_TIMEOUT_SECONDS) -> Optional[float]:
    """Parses the last non-empty printed line as a number. Tries fast `float()` first, then
    falls back to `sympy.sympify(...).evalf()` under SIGALRM so huge unevaluated expressions
    (e.g. `10**10000000 / 3`) can never hang `mpmath`."""
    lines = [line.strip() for line in stdout.strip().splitlines() if line.strip()]
    if not lines or len(lines[-1]) > 500:
        return None
    last = lines[-1]
    try:
        val = float(last)
        return val if math.isfinite(val) else None
    except ValueError:
        pass

    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout)
    try:
        val = float(sympy.sympify(last).evalf())
        return val if math.isfinite(val) else None
    except BaseException:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


# Trivial wrapper calls that only cast/wrap a value without performing math — we trace
# through their arguments so `int(10)` or `sp.Integer(10)` can't bypass the literal check,
# while `int(expr.subs(...))` still passes.
_WRAPPER_CALL_NAMES = frozenset({
    "int", "float", "str", "round", "abs",
    "Integer", "Float", "Rational", "Number", "N", "sympify",
})


def _call_name(node: ast.Call) -> Optional[str]:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _collect_assignments(tree: ast.Module) -> Dict[str, ast.AST]:
    """Maps each top-level assigned variable name to its last assigned AST expression."""
    assigns: Dict[str, ast.AST] = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if isinstance(target, ast.Name):
            assigns[target.id] = stmt.value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(stmt.value, (ast.Tuple, ast.List)) and len(target.elts) == len(stmt.value.elts):
                for elt, val in zip(target.elts, stmt.value.elts):
                    if isinstance(elt, ast.Name):
                        assigns[elt.id] = val
            else:
                for elt in target.elts:
                    if isinstance(elt, ast.Name):
                        assigns[elt.id] = stmt.value
    return assigns


def _const_number(node: ast.AST) -> Optional[float]:
    """Extracts a float value from a numeric constant or unary-negated numeric constant."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        val = float(node.operand.value)
        return -val if isinstance(node.op, ast.USub) else val
    return None


def _is_zero_const(node: ast.AST) -> bool:
    v = _const_number(node)
    return v is not None and v == 0.0


def _is_one_const(node: ast.AST) -> bool:
    v = _const_number(node)
    return v is not None and v == 1.0


def _is_symbol_var(node: ast.AST, assigns: Dict[str, ast.AST]) -> bool:
    """True when `node` is a bare Name bound to `Symbol(...)` / `symbols(...)`."""
    if not isinstance(node, ast.Name) or node.id not in assigns:
        return False
    rhs = assigns[node.id]
    return isinstance(rhs, ast.Call) and _call_name(rhs) in ("Symbol", "symbols")


def _traces_to_operation(node: ast.AST, assigns: Dict[str, ast.AST], visited: set[str]) -> bool:
    """Returns True iff `node` is produced by at least one real computation/operation,
    rather than a numeric literal, an alias chain, an algebraic no-op (`x + 0`, `x * 1`),
    or a trivial identity solve (`solve(Eq(x, 110), x)`)."""
    if isinstance(node, ast.Constant):
        return False
    if isinstance(node, ast.UnaryOp):
        return _traces_to_operation(node.operand, assigns, visited)
    if isinstance(node, ast.Name):
        if node.id in visited or node.id not in assigns:
            return False
        visited.add(node.id)
        return _traces_to_operation(assigns[node.id], assigns, visited)
    if isinstance(node, ast.Subscript):
        return _traces_to_operation(node.value, assigns, visited)
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(_traces_to_operation(elt, assigns, set(visited)) for elt in node.elts)
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name in _WRAPPER_CALL_NAMES:
            return any(_traces_to_operation(arg, assigns, set(visited)) for arg in node.args)
        if name == "Eq" and len(node.args) == 2:
            lhs, rhs = node.args
            if _is_symbol_var(lhs, assigns):
                return _traces_to_operation(rhs, assigns, set(visited))
            if _is_symbol_var(rhs, assigns):
                return _traces_to_operation(lhs, assigns, set(visited))
            return True
        if name == "solve" and node.args:
            eq_arg = node.args[0]
            if isinstance(eq_arg, ast.Name) and eq_arg.id in assigns:
                eq_arg = assigns[eq_arg.id]
            if isinstance(eq_arg, ast.Call) and _call_name(eq_arg) == "Eq" and len(eq_arg.args) == 2:
                return _traces_to_operation(eq_arg, assigns, set(visited))
            if isinstance(eq_arg, ast.BinOp) and isinstance(eq_arg.op, (ast.Add, ast.Sub)):
                if _is_symbol_var(eq_arg.left, assigns):
                    return _traces_to_operation(eq_arg.right, assigns, set(visited))
                if _is_symbol_var(eq_arg.right, assigns):
                    return _traces_to_operation(eq_arg.left, assigns, set(visited))
            return True
        return True
    if isinstance(node, ast.BinOp):
        # Strip algebraic no-ops (`x + 0`, `x - 0`, `x * 1`, `x / 1`, `x ** 1`)
        if isinstance(node.op, ast.Add):
            if _is_zero_const(node.left):
                return _traces_to_operation(node.right, assigns, set(visited))
            if _is_zero_const(node.right):
                return _traces_to_operation(node.left, assigns, set(visited))
        elif isinstance(node.op, ast.Sub) and _is_zero_const(node.right):
            return _traces_to_operation(node.left, assigns, set(visited))
        elif isinstance(node.op, ast.Mult):
            if _is_one_const(node.left):
                return _traces_to_operation(node.right, assigns, set(visited))
            if _is_one_const(node.right):
                return _traces_to_operation(node.left, assigns, set(visited))
        elif isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Pow)) and _is_one_const(node.right):
            return _traces_to_operation(node.left, assigns, set(visited))
        return True
    if isinstance(node, (ast.BoolOp, ast.Compare, ast.IfExp, ast.ListComp, ast.GeneratorExp)):
        return True
    return False


def is_computed_answer(code: str) -> bool:
    """AST verifier: checks that the final `print(...)` outputs a value derived from at
    least one operation (e.g. arithmetic, `.subs()`, `sp.solve()`), not a hardcoded literal
    or a variable aliased to a literal (e.g. `answer = 10; print(answer)`).
    """
    try:
        tree = ast.parse(code.strip())
    except SyntaxError:
        return False

    last_print_arg: Optional[ast.AST] = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
            and node.args
        ):
            last_print_arg = node.args[0]

    if last_print_arg is None:
        return False

    assigns = _collect_assignments(tree)
    return _traces_to_operation(last_print_arg, assigns, visited=set())


# Distinct prime offsets for metamorphic input perturbation so linear combinations like
# (a - b) don't accidentally cancel out when multiple inputs are shifted together.
_PERTURB_DELTAS = (1, 3, 7, 13, 19, 29, 37, 47, 59, 71)


class _NumericPerturber(ast.NodeTransformer):
    """Shifts numeric literals in non-exponent, non-subscript-index AST positions.

    When `skip_value` is provided (set to the original predicted output), any numeric
    literal already equal to `skip_value` (including unary-negated literals like `-110`)
    is left untouched. That forces the *other* inputs in the program to causally produce
    the output, defeating identity-wrapper hacks such as `solve(Eq(x, 110), x)[0]` even
    when padded with dummy unused givens.
    """

    def __init__(self, skip_value: Optional[float] = None):
        self.count = 0
        self.skip_value = skip_value

    def _matches_skip(self, val: float) -> bool:
        return (
            self.skip_value is not None
            and math.isclose(val, self.skip_value, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        )

    def visit_BinOp(self, node: ast.BinOp):
        node.left = self.visit(node.left)
        # Don't perturb exponents (e.g. x**2 -> x**3 alters equation degree)
        if not isinstance(node.op, ast.Pow):
            node.right = self.visit(node.right)
        return node

    def visit_Subscript(self, node: ast.Subscript):
        # Perturb the container if applicable, never the index (e.g. solution[0])
        node.value = self.visit(node.value)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp):
        val = _const_number(node)
        if val is not None:
            if self._matches_skip(val):
                return node
            delta = _PERTURB_DELTAS[self.count % len(_PERTURB_DELTAS)]
            self.count += 1
            return ast.BinOp(
                left=node,
                op=ast.Add(),
                right=ast.Constant(value=delta),
            )
        return self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if self._matches_skip(float(node.value)):
                return node
            delta = _PERTURB_DELTAS[self.count % len(_PERTURB_DELTAS)]
            self.count += 1
            return ast.BinOp(
                left=node,
                op=ast.Add(),
                right=ast.Constant(value=delta),
            )
        return node


def is_input_dependent(code: str, orig_predicted: float) -> bool:
    """Metamorphic / interventional faithfulness check: perturbs numeric input literals
    in all statements except the final `print(...)` and the final assignment to the printed
    variable, then re-executes once.

    Catches disguised hardcoding that bypasses the AST check (e.g. `answer = 10 + 0`,
    `answer = 10 + 0 * x_val`, `answer = sp.simplify(10)`): a faithful formalization's
    output changes when its numeric inputs are perturbed, while a hardcoded answer stays
    invariant.
    """
    try:
        tree = ast.parse(code.strip())
    except SyntaxError:
        return False

    print_stmt_idx: Optional[int] = None
    printed_name: Optional[str] = None
    for idx, stmt in enumerate(tree.body):
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
                and node.args
            ):
                print_stmt_idx = idx
                printed_name = node.args[0].id if isinstance(node.args[0], ast.Name) else None

    printed_assign_idx: Optional[int] = None
    if printed_name is not None:
        for idx, stmt in enumerate(tree.body):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == printed_name
            ):
                printed_assign_idx = idx

    perturbed_tree = copy.deepcopy(tree)
    perturber = _NumericPerturber(skip_value=orig_predicted)
    for idx, stmt in enumerate(perturbed_tree.body):
        if idx == print_stmt_idx or idx == printed_assign_idx:
            continue
        perturbed_tree.body[idx] = perturber.visit(stmt)

    if perturber.count == 0:
        return False

    ast.fix_missing_locations(perturbed_tree)
    perturbed_code = ast.unparse(perturbed_tree)

    res = run_sympy_completion(perturbed_code, timeout=PERTURB_TIMEOUT_SECONDS)
    if not res.ran:
        # Perturbing inputs triggered a domain/runtime error (e.g. empty sp.solve()) —
        # still proves the computation depended on the perturbed inputs.
        return True

    new_pred = _parse_last_number(res.stdout)
    if new_pred is None:
        return True

    return not math.isclose(new_pred, orig_predicted, rel_tol=REL_TOL, abs_tol=ABS_TOL)


@dataclass
class ScoredCompletion:
    """Everything worth knowing about why a completion scored the way it did — the
    full diagnostic trail behind a single reward value."""
    completion_text: str
    executes: bool
    computed: bool
    faithful: Optional[bool]  # None if not checked (crashed/failed AST/wrong answer); True/False when verified
    correct: bool
    error: Optional[str]
    stdout: str
    predicted: Optional[float]
    expected: float
    reward: float


def _score_completion(completion_text: str, metadata: Dict[str, Any]) -> ScoredCompletion:
    """Executes the completion and scores it with anti-reward-hacking checks:
      - 0.0: doesn't run, prints a hardcoded literal/alias (`computed=False`), or matches
             the expected answer while remaining invariant to input perturbation (`faithful=False`)
      - 1.0: runs with a computed answer, but numerically wrong
      - 2.0: runs with a computed, input-dependent answer matching `metadata["code_output"]`
    """
    result = run_sympy_completion(completion_text)
    expected = float(metadata["code_output"])
    computed = is_computed_answer(completion_text) if result.ran else False

    predicted = None
    faithful: Optional[bool] = None
    correct = False
    if result.ran:
        predicted = _parse_last_number(result.stdout)
        if predicted is not None and computed:
            matches = math.isclose(predicted, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL)
            if matches:
                faithful = is_input_dependent(completion_text, predicted)
                correct = faithful

    if not result.ran or not computed or faithful is False:
        reward = 0.0
    else:
        reward = 1.0 + (1.0 if correct else 0.0)

    return ScoredCompletion(
        completion_text=completion_text,
        executes=result.ran,
        computed=computed,
        faithful=faithful,
        correct=correct,
        error=result.error,
        stdout=result.stdout,
        predicted=predicted,
        expected=expected,
        reward=reward,
    )


def sympy_reward(_prompt_text: str, completion_text: str, metadata: Dict[str, Any]) -> float:
    """Plain RewardFn: executes the completion once and returns the combined reward
    (0.0 / 1.0 / 2.0), with no diagnostics kept around. Use SympyRewardFn instead when
    the caller (e.g. GRPOTrainer) wants traceability into *why* a completion scored the
    way it did, without executing the code a second time to get that detail.
    """
    return _score_completion(completion_text, metadata).reward


class SympyRewardFn:
    """Stateful RewardFn — same callable signature/contract as sympy_reward (still
    conforms to RewardFn), but after each call `last_diagnostics` holds the full
    ScoredCompletion (as a dict) for that call: completion text, executes/correct
    flags, error, raw stdout, predicted vs. expected value. Callers that want full
    traceability (e.g. GRPOTrainer logging to MLflow) read this attribute immediately
    after calling — it's overwritten on the next call, so it's only valid for the
    single completion just scored, not a history.
    """
    def __init__(self):
        self.last_diagnostics: Optional[Dict[str, Any]] = None

    def __call__(self, _prompt_text: str, completion_text: str, metadata: Dict[str, Any]) -> float:
        scored = _score_completion(completion_text, metadata)
        self.last_diagnostics = asdict(scored)
        return scored.reward
