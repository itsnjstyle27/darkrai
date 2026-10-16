"""Expression templates over the numbers in a word problem.

A template is an arithmetic expression whose operands are placeholders for the
numbers in the problem text, in reading order (``n1``, ``n2``, ...), plus a
small set of named constants (``2`` for "half", ``100`` for percentages, ``60``
for minutes in an hour, ...). "Natalia sold 48 clips in April and half as many
in May. How many altogether?" has the template ``n1 + (n1 / 2)``.

The model only chooses a template; this module extracts the numbers, fills the
template, and evaluates it exactly, so the model never produces a number.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from backend.agent.text_rules import NUMBER_PATTERN, normalize
from backend.tools.calculator import CalculatorError, safe_arithmetic_eval

# Constants a template may use without them appearing in the text.
CONSTANTS = (0.5, 1.0, 2.0, 3.0, 4.0, 7.0, 10.0, 12.0, 24.0, 52.0, 60.0, 100.0, 365.0, 1000.0)
_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%", ast.Pow: "**", ast.FloorDiv: "//"}
_COMMUTATIVE = (ast.Add, ast.Mult)
_PLACEHOLDER = re.compile(r"\bn(\d+)\b")


def text_numbers(text: str) -> List[float]:
    """The numbers in a problem, in reading order, exactly as the runtime extracts them."""
    return [float(n) for n in re.findall(NUMBER_PATTERN, normalize(text))]


def masked_text(text: str) -> str:
    """The problem with each number replaced by its placeholder (what the model reads)."""
    counter = iter(range(1, 10_000))
    return re.sub(NUMBER_PATTERN, lambda _: f"n{next(counter)}", normalize(text))


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def _format_constant(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


class AlignmentError(ValueError):
    pass


def _replace_numbers(node: ast.expr, numbers: Sequence[float], used: set) -> ast.expr:
    """Replace numeric literals with placeholders aligned to the text numbers (or allowed constants)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        value = float(node.value)
        matches = [i for i, n in enumerate(numbers) if _close(n, value)]
        fresh = [i for i in matches if i not in used]
        if fresh or matches:
            index = (fresh or matches)[0]
            used.add(index)
            return ast.Name(id=f"n{index + 1}", ctx=ast.Load())
        percent = [i for i, n in enumerate(numbers) if _close(n, value * 100)]
        if percent:
            used.add(percent[0])
            return ast.BinOp(ast.Name(id=f"n{percent[0] + 1}", ctx=ast.Load()), ast.Div(), ast.Constant(100))
        if any(_close(value, c) for c in CONSTANTS):
            return ast.Constant(value)
        raise AlignmentError(f"{value:g} is neither in the text nor an allowed constant")
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return ast.BinOp(
            _replace_numbers(node.left, numbers, used), node.op, _replace_numbers(node.right, numbers, used)
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ast.UnaryOp(ast.USub(), _replace_numbers(node.operand, numbers, used))
    raise AlignmentError(f"unsupported syntax: {type(node).__name__}")


def _flatten(node: ast.expr, op: type) -> List[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, op):
        return _flatten(node.left, op) + _flatten(node.right, op)
    return [node]


def canonical(node: ast.expr) -> str:
    """One string per expression up to commutativity: ``n2 + n1`` and ``n1 + n2`` are the same template."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return _format_constant(float(node.value))  # type: ignore[arg-type]
    if isinstance(node, ast.UnaryOp):
        return f"-({canonical(node.operand)})"
    assert isinstance(node, ast.BinOp)
    symbol = _OPS[type(node.op)]

    def wrap(child: ast.expr) -> str:
        text = canonical(child)
        return f"({text})" if isinstance(child, (ast.BinOp, ast.UnaryOp)) else text

    if isinstance(node.op, _COMMUTATIVE):
        parts = sorted(wrap(child) for child in _flatten(node, type(node.op)))
        return f" {symbol} ".join(parts)
    return f"{wrap(node.left)} {symbol} {wrap(node.right)}"


def to_template(expression: str, numbers: Sequence[float]) -> str:
    """``"161 - 2"`` with text numbers [2, 161] -> ``"n2 - n1"``; raises AlignmentError when unalignable."""
    cleaned = expression.replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    try:
        tree = ast.parse(cleaned, mode="eval").body
    except SyntaxError as exc:
        raise AlignmentError(f"cannot parse {expression!r}") from exc
    return canonical(_replace_numbers(tree, numbers, set()))


def placeholders(template: str) -> List[int]:
    return sorted({int(i) for i in _PLACEHOLDER.findall(template)})


def fill(template: str, numbers: Sequence[float]) -> Optional[str]:
    """The concrete expression, or None when the template needs more numbers than the text has."""
    needed = placeholders(template)
    if needed and needed[-1] > len(numbers):
        return None
    return _PLACEHOLDER.sub(lambda m: _format_constant(numbers[int(m.group(1)) - 1]), template)


def evaluate(template: str, numbers: Sequence[float]) -> Optional[float]:
    expression = fill(template, numbers)
    if expression is None:
        return None
    try:
        value = float(safe_arithmetic_eval(expression))
    except (CalculatorError, ZeroDivisionError, OverflowError, ValueError):
        return None
    return value if math.isfinite(value) else None


def compose_steps(steps: Sequence[Tuple[str, float]], numbers: Sequence[float]) -> str:
    """Join calculator steps (``48/2=24``, ``48+24=72``) into one expression over the text numbers.

    A literal equal to an earlier step's result, and not itself in the text, refers to that step.
    """
    results: Dict[float, ast.expr] = {}
    final: Optional[ast.expr] = None

    def substitute(node: ast.expr) -> ast.expr:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = float(node.value)
            in_text = any(_close(value, n) for n in numbers)
            earlier = next((tree for result, tree in results.items() if _close(result, value)), None)
            if earlier is not None and not in_text:
                return earlier
            return node
        if isinstance(node, ast.BinOp):
            return ast.BinOp(substitute(node.left), node.op, substitute(node.right))
        if isinstance(node, ast.UnaryOp):
            return ast.UnaryOp(node.op, substitute(node.operand))
        return node

    for expression, result in steps:
        cleaned = expression.replace(",", "").replace("×", "*").replace("÷", "/").strip()
        try:
            tree = ast.parse(cleaned, mode="eval").body
        except SyntaxError as exc:
            raise AlignmentError(f"cannot parse step {expression!r}") from exc
        final = substitute(tree)
        results[float(result)] = final
    if final is None:
        raise AlignmentError("no steps")
    return ast.unparse(final)


def signature(template: str, slots: int = 12) -> Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]]:
    """What a template computes: its placeholders and its values on fixed random numbers.

    ``(n1 - n2) - n3`` and ``n1 - (n2 + n3)`` share a signature, so they can be one class.
    """
    import random

    rng = random.Random(1234)
    values = []
    for _ in range(5):
        numbers = [round(rng.uniform(2.0, 9.0), 3) for _ in range(slots)]
        value = evaluate(template, numbers)
        if value is None:
            return None
        values.append(round(value, 6))
    return tuple(placeholders(template)), tuple(values)


def unify(templates: Sequence[str]) -> Dict[str, str]:
    """Map every template to one representative of the templates that compute the same thing.

    The representative is the most frequent member (then the shortest), so labels stay readable.
    """
    from collections import Counter

    counts = Counter(templates)
    by_signature: Dict[object, List[str]] = {}
    mapping: Dict[str, str] = {}
    for template in counts:
        key = signature(template)
        if key is None:
            mapping[template] = template
            continue
        by_signature.setdefault(key, []).append(template)
    for members in by_signature.values():
        representative = sorted(members, key=lambda t: (-counts[t], len(t), t))[0]
        for member in members:
            mapping[member] = representative
    return mapping
