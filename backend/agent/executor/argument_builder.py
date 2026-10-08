"""Tool-argument construction for the runtime.

The planner produces natural-language tasks; tools need typed arguments. This
module is the deterministic, offline argument generator: a small arithmetic
phrase compiler for the calculator and a library of vetted program templates
for the Python tool. When neither can interpret a task it returns ``None``
args with a reason, and the runtime records a failed observation rather than
running a guessed input. An LLM-backed generator can be added in front of this
chain without changing the runtime contract.
"""

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.agent.text_rules import (
    NUMBER_PATTERN,
    REFERENCE_PATTERN,
    as_number_literal,
    longest_number_list,
    normalize,
)

NUM = r"\d+(?:\.\d+)?"
NUM_LIST = rf"{NUM}(?:\s*(?:,\s*and|,|\band\b|&|\bplus\b)\s*{NUM})+"


@dataclass
class ArgumentProposal:
    args: Optional[Dict[str, Any]]
    source: str
    note: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


# ── Calculator: natural-language arithmetic → expression ───────────────────


def _aggregate(match: re.Match) -> str:
    kind = match.group("kind")
    items = re.findall(NUM, match.group("items"))
    if len(items) < 2:
        return match.group(0)
    if kind in ("sum", "total"):
        return f" ({' + '.join(items)}) "
    if kind == "product":
        return f" ({' * '.join(items)}) "
    return f" (({' + '.join(items)}) / {len(items)}) "


def _rewrite_phrases(clause: str) -> str:
    s = clause
    s = re.sub(rf"({NUM})\s*(?:%|percent)\s+of\s+({NUM})", r" (\1 / 100 * \2) ", s)
    s = re.sub(
        rf"\b(?P<kind>sum|total|product|average|mean)\b[^0-9]{{0,40}}?(?P<items>{NUM_LIST})",
        _aggregate,
        s,
    )
    s = re.sub(rf"\bdifference\s+between\s+({NUM})\s+and\s+({NUM})", r" (\1 - \2) ", s)
    s = re.sub(rf"\b(?:quotient|ratio)\s+of\s+({NUM})\s+(?:and|to)\s+({NUM})", r" (\1 / \2) ", s)
    s = re.sub(rf"\bsquare\s+root\s+of\s+({NUM})", r" (\1 ** 0.5) ", s)
    s = re.sub(rf"({NUM})\s+squared\b", r" (\1 ** 2) ", s)
    s = re.sub(rf"({NUM})\s+cubed\b", r" (\1 ** 3) ", s)
    # Verb-first forms: "add A and B", "subtract A from B", "multiply A by B", "divide A by B".
    s = re.sub(rf"\badd\s+({NUM})\s+(?:and|to)\s+({NUM})", r" (\1 + \2) ", s)
    s = re.sub(rf"\bsubtract\s+({NUM})\s+from\s+({NUM})", r" (\2 - \1) ", s)
    s = re.sub(rf"\bmultiply\s+({NUM})\s+(?:by|and|with)\s+({NUM})", r" (\1 * \2) ", s)
    s = re.sub(rf"\bdivide\s+({NUM})\s+by\s+({NUM})", r" (\1 / \2) ", s)
    # Infix words.
    s = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " * ", s)
    s = re.sub(r"\bmultiplied\s+by\b|\btimes\b", " * ", s)
    s = re.sub(r"\bdivided\s+by\b|\bover\b", " / ", s)
    s = re.sub(r"\bplus\b", " + ", s)
    s = re.sub(r"\bminus\b|\bless\b", " - ", s)
    s = re.sub(r"\b(?:to\s+the\s+power\s+of|raised\s+to(?:\s+the\s+power\s+of)?)\b", " ** ", s)
    return s


def _continuation(clause: str) -> Optional[str]:
    """Translate a chained clause ("then add 35") into a trailing operation."""
    s = clause.strip()
    patterns = [
        (rf"^(?:add|plus)\s+({NUM})", "+ {0}"),
        (rf"^(?:subtract|minus|take\s+away|deduct)\s+({NUM})", "- {0}"),
        (rf"^multiply\b.*?\bby\s+({NUM})", "* {0}"),
        (rf"^divide\b.*?\bby\s+({NUM})", "/ {0}"),
        (rf"^raise\b.*?\bto\s+(?:the\s+power\s+of\s+)?({NUM})", "** {0}"),
        (r"^double\b", "* 2"),
        (r"^(?:halve|half)\b", "/ 2"),
        (r"^square\b", "** 2"),
        (r"^cube\b", "** 3"),
    ]
    for pattern, template in patterns:
        match = re.search(pattern, s)
        if match:
            return template.format(*match.groups())
    rewritten = _tokens_to_expression(_rewrite_phrases(s), allow_leading_operator=True)
    if rewritten and rewritten[0] in "+-*/":
        return rewritten
    return None


def _tokens_to_expression(text: str, allow_leading_operator: bool = False) -> Optional[str]:
    """Keep numbers, operators, and parentheses; reject runs of bare numbers."""
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)  # "round-trip" is not subtraction
    tokens = re.findall(rf"{NUM}|\*\*|[+\-*/()]", text)
    while True:  # drop "()" left behind by parenthetical prose
        joined = " ".join(tokens)
        cleaned = re.sub(r"\(\s*\)", "", joined).split()
        if cleaned == tokens:
            break
        tokens = cleaned
    if not tokens:
        return None
    previous_kind = None
    for token in tokens:
        kind = "num" if re.fullmatch(NUM, token) else token
        if kind == "num" and previous_kind in ("num", ")"):
            return None  # "5 70000" means the text lists values, not an expression
        previous_kind = kind
    expression = re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", " ".join(tokens)))
    if not allow_leading_operator:
        try:
            ast.parse(expression, mode="eval")
        except SyntaxError:
            return None
    return expression


def _has_operator(expression: str) -> bool:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return False
    return any(isinstance(node, ast.BinOp) for node in ast.walk(tree))


def build_calculator_expression(text: str, upstream_numbers: Optional[List[float]] = None) -> Optional[str]:
    s = normalize(text)
    clauses = re.split(r",?\s*(?:\band\s+)?\bthen\b|;\s*|\bafter\s+that\b", s)
    clauses = [clause for clause in clauses if clause.strip()]
    if not clauses:
        return None

    expression: Optional[str] = None
    if upstream_numbers and REFERENCE_PATTERN.search(text):
        # A dependent task such as "then add 35 to it" continues an upstream result.
        first_continuation = _continuation(clauses[0])
        if first_continuation:
            expression = f"{as_number_literal(upstream_numbers[-1])} {first_continuation}"
    if expression is None:
        expression = _tokens_to_expression(_rewrite_phrases(clauses[0]))
    if expression is None:
        return None

    for clause in clauses[1:]:
        continuation = _continuation(clause)
        if continuation is None:
            return None  # an uninterpretable step would make the result wrong
        expression = f"({expression}) {continuation}"

    try:
        ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    return expression if _has_operator(expression) else None


# ── Python: vetted templates for list/sequence analysis ────────────────────

_FENCED_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_LIST_OPERATIONS = [
    # (name, trigger regex, code template using `values`)
    ("median", r"\bmedian\b", "statistics.median(values)"),
    ("mean", r"\b(?:mean|average|avg)\b", "statistics.mean(values)"),
    ("stdev", r"\bstandard\s+deviation\b|\bstd(?:ev)?\b", "statistics.stdev(values)"),
    ("variance", r"\bvariance\b", "statistics.variance(values)"),
    ("range", r"\brange\b(?!\s*\()", "max(values) - min(values)"),
    ("primes", r"\bprimes?\b", "sorted(v for v in values if is_prime(v))"),
    ("even", r"\beven\b", "[v for v in values if v % 2 == 0]"),
    ("odd", r"\bodd\b", "[v for v in values if v % 2 == 1]"),
    ("unique", r"\b(?:unique|distinct|duplicates?|dedupe)\b", "sorted(set(values))"),
    ("count", r"\bhow\s+many\b|\bcount\b", "len(values)"),
    ("sum", r"\bsum\b|\btotal\b|\badd\s+up\b", "sum(values)"),
    ("max", r"\b(?:max(?:imum)?|largest|highest|biggest)\b(?!\s+\d)", "max(values)"),
    ("min", r"\b(?:min(?:imum)?|smallest|lowest)\b(?!\s+\d)", "min(values)"),
]


def _clean(values: List[float]) -> str:
    return "[" + ", ".join(as_number_literal(v) for v in values) + "]"


def _list_program(s: str, values: List[float]) -> Optional[str]:
    expressions: List[tuple] = []
    k_match = re.search(r"\b(top|largest|highest|bottom|smallest|lowest)\s+(\d+)\b", s)
    if k_match:
        k = int(k_match.group(2))
        descending = k_match.group(1) in ("top", "largest", "highest")
        expressions.append((k_match.start(), f"sorted(values, reverse={descending})[:{k}]"))
    threshold = re.search(
        rf"\b(above|over|greater\s+than|more\s+than|exceeding|below|under|less\s+than)\s+({NUMBER_PATTERN})", s
    )
    if threshold:
        op = (
            "<"
            if threshold.group(1) in ("below", "under", "less than") or threshold.group(1).startswith("less")
            else ">"
        )
        expressions.append((threshold.start(), f"[v for v in values if v {op} {threshold.group(2)}]"))
    sort_match = re.search(r"\bsort|\border\b|\brank", s)
    if sort_match and not k_match:
        descending = bool(re.search(r"descend|decreas|high(?:est)?\s+to\s+low|largest\s+first|reverse", s))
        expressions.append((sort_match.start(), f"sorted(values, reverse={descending})"))
    for _, pattern, template in _LIST_OPERATIONS:
        match = re.search(pattern, s)
        if match:
            expressions.append((match.start(), template))
    if not expressions:
        return None
    expressions.sort(key=lambda item: item[0])
    lines = [
        "import statistics",
        "def is_prime(n):",
        "    n = int(n)",
        "    return n == abs(n) and n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))",
        "def show(value):",
        "    if isinstance(value, float) and value.is_integer():",
        "        value = int(value)",
        "    if isinstance(value, list):",
        "        value = [int(v) if isinstance(v, float) and v.is_integer() else v for v in value]",
        "    return value",
        f"values = {_clean(values)}",
    ]
    for _, expression in expressions:
        lines.append(f"print(show({expression}))")
    return "\n".join(lines)


def build_python_code(text: str) -> Optional[str]:
    fenced = _FENCED_CODE.search(text)
    if fenced and fenced.group(1).strip():
        return fenced.group(1).strip()

    s = normalize(text)
    if "fibonacci" in s:
        count = re.search(r"(\d+)\s*(?:st|nd|rd|th)?\s*(?:term|number|element|value)s?\b", s) or re.search(
            r"\b(?:first|up\s+to)\s+(\d+)\b", s
        )
        if not count or not 1 <= int(count.group(1)) <= 500:
            return None
        lines = [
            f"n = {int(count.group(1))}",
            "terms = [0, 1][:n]",
            "while len(terms) < n:",
            "    terms.append(terms[-1] + terms[-2])",
            "print(terms)",
        ]
        if re.search(r"\bsum\b|\btotal\b", s):
            lines.append("print(sum(terms))")
        return "\n".join(lines)

    factorial = re.search(rf"\bfactorial\s+of\s+({NUM})|({NUM})\s*!", s)
    if factorial:
        n = int(float(factorial.group(1) or factorial.group(2)))
        if 0 <= n <= 500:
            return f"import math\nprint(math.factorial({n}))"
        return None

    values = longest_number_list(text)
    if values:
        return _list_program(s, values)

    prime_check = re.search(rf"\bis\s+({NUM})\s+(?:a\s+)?prime\b", s)
    if prime_check:
        n = int(float(prime_check.group(1)))
        return f"n = {n}\nprint(n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1)))"
    return None


# ── Public entry point ─────────────────────────────────────────────────────


def _upstream_numbers(upstream_outputs: List[Any]) -> List[float]:
    numbers: List[float] = []
    for output in upstream_outputs or []:
        if isinstance(output, dict) and isinstance(output.get("result"), (int, float)):
            numbers.append(float(output["result"]))
        elif isinstance(output, dict) and isinstance(output.get("stdout"), str):
            last_line = output["stdout"].strip().splitlines()[-1:] or [""]
            if re.fullmatch(NUMBER_PATTERN, last_line[0].strip()):
                numbers.append(float(last_line[0]))
    return numbers


class ToolArgumentBuilder:
    """Turns a task description into validated arguments for a chosen tool."""

    def build(self, tool_id: str, description: str, upstream_outputs: Optional[List[Any]] = None) -> ArgumentProposal:
        if tool_id == "calculator":
            expression = build_calculator_expression(description, _upstream_numbers(upstream_outputs or []))
            if expression is None:
                return ArgumentProposal(
                    None,
                    "rule_based",
                    "No complete arithmetic expression could be derived from the task text.",
                )
            return ArgumentProposal({"expression": expression}, "rule_based", details={"expression": expression})
        if tool_id == "python":
            code = build_python_code(description)
            if code is None:
                return ArgumentProposal(
                    None,
                    "template_library",
                    "No vetted Python template matches this task, and no code block was provided.",
                )
            source = "explicit_code_block" if _FENCED_CODE.search(description) else "template_library"
            return ArgumentProposal({"code": code}, source)
        return ArgumentProposal(None, "unsupported", f"No argument builder is registered for tool '{tool_id}'.")
