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
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.agent.executor.clarify import resolve_dataset
from backend.agent.text_rules import (
    NUMBER_PATTERN,
    REFERENCE_PATTERN,
    as_number_literal,
    longest_number_list,
    normalize,
)

NUM = r"\d+(?:\.\d+)?"
OPERAND = rf"{NUM}|\([^()]*\)"
NUM_LIST = rf"{NUM}(?:\s*(?:,\s*and|,|\band\b|&|\bplus\b)\s*{NUM})+"


@dataclass
class ArgumentProposal:
    args: Optional[Dict[str, Any]]
    source: str
    note: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    clarification: Optional[Any] = None  # a clarify.Clarification to ask when args is None


# ── Calculator: natural-language arithmetic → expression ───────────────────


def _aggregate(match: re.Match) -> str:
    kind = match.group("kind")
    items = re.findall(NUM, match.group("items"))
    if len(items) < 2:
        return match.group(0)
    if kind in ("sum", "total"):
        return f" ({' + '.join(items)}) "
    if kind in ("product", "multiplication"):
        return f" ({' * '.join(items)}) "
    return f" (({' + '.join(items)}) / {len(items)}) "


def _rewrite_phrases(clause: str) -> str:
    s = clause
    s = re.sub(rf"({NUM})\s*(?:%|percent)\s+of\s+({NUM})", r" (\1 / 100 * \2) ", s)
    s = re.sub(
        rf"\b(?P<kind>sum|total|product|multiplication|average|mean)\b[^0-9]{{0,40}}?(?P<items>{NUM_LIST})",
        _aggregate,
        s,
    )
    s = re.sub(rf"\bdifference\s+between\s+({NUM})\s+and\s+({NUM})", r" (\1 - \2) ", s)
    s = re.sub(rf"\b(?:quotient|ratio)\s+of\s+({NUM})\s+(?:and|to)\s+({NUM})", r" (\1 / \2) ", s)
    # "the remainder of 63/8", "the remainder when 63 is divided by 8", "63 mod 8".
    s = re.sub(
        rf"\bremainder\s+(?:of|when|after)\s+(?:dividing\s+)?({NUM})\s*(?:/|(?:is\s+)?divided\s+by|by)\s*({NUM})",
        r" (\1 % \2) ",
        s,
    )
    s = re.sub(rf"({NUM})\s+(?:mod|modulo)\s+({NUM})", r" (\1 % \2) ", s)
    s = re.sub(rf"\bsquare\s+root\s+of\s+({NUM})", r" (\1 ** 0.5) ", s)
    s = re.sub(rf"({NUM})\s+squared\b", r" (\1 ** 2) ", s)
    s = re.sub(rf"({NUM})\s+cubed\b", r" (\1 ** 3) ", s)
    # Verb-first forms: "add A and B", "subtract A from B", "multiply A by B", "divide A by B".
    # An operand may be a number or a group rewritten above ("add 5 to the product of 6 and 6").
    s = re.sub(rf"\badd\s+({OPERAND})\s+(?:and|to)\s+(?:the\s+)?({OPERAND})", r" (\1 + \2) ", s)
    s = re.sub(rf"\bsubtract\s+({OPERAND})\s+from\s+(?:the\s+)?({OPERAND})", r" (\2 - \1) ", s)
    s = re.sub(rf"\bmultiply\s+({OPERAND})\s+(?:by|and|with)\s+(?:the\s+)?({OPERAND})", r" (\1 * \2) ", s)
    s = re.sub(rf"\bdivide\s+({OPERAND})\s+by\s+(?:the\s+)?({OPERAND})", r" (\1 / \2) ", s)
    # Infix words.
    s = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " * ", s)
    s = re.sub(r"\bmultiplied\s+by\b|\btimes\b", " * ", s)
    s = re.sub(r"\bdivided\s+by\b|\bover\b", " / ", s)
    s = re.sub(r"\bplus\b", " + ", s)
    s = re.sub(r"\bminus\b|\bless\b", " - ", s)
    s = re.sub(r"\b(?:to\s+the\s+power\s+of|raised\s+to(?:\s+the\s+power\s+of)?)\b", " ** ", s)
    return s


# Words a follow-up step may hold besides its operation ("then add 35 to the result").
# Anything else is part of the request that the step would silently drop.
_STEP_FILLER_TEXT = """
it that this the a result answer value total number sum product difference quotient
to by from with of please again get
"""
_STEP_FILLER = frozenset(_STEP_FILLER_TEXT.split())


def _only_filler(text: str) -> bool:
    return all(token in _STEP_FILLER for token in re.findall(rf"[a-z]+|{NUM}|%", text))


def _continuation(clause: str) -> Optional[str]:
    """Translate a chained clause ("then add 35") into a trailing operation.

    The whole clause must be accounted for. Matching only its start once
    answered "then add 35 and 40" as + 35, "then subtract 10%" as - 10, and
    "then square root it" as a square, each verified as a success.
    """
    s = clause.strip()
    patterns = [
        (rf"^(?:add|plus)\s+(?P<n>{NUM})", "+ {n}"),
        (rf"^(?:subtract|minus|take\s+away|deduct)\s+(?P<n>{NUM})", "- {n}"),
        (rf"^multiply\b(?P<mid>.*?)\bby\s+(?P<n>{NUM})", "* {n}"),
        (rf"^divide\b(?P<mid>.*?)\bby\s+(?P<n>{NUM})", "/ {n}"),
        (rf"^raise\b(?P<mid>.*?)\bto\s+(?:the\s+power\s+of\s+)?(?P<n>{NUM})", "** {n}"),
        (r"^double\b", "* 2"),
        (r"^(?:halve|half)\b", "/ 2"),
        (r"^square\b", "** 2"),
        (r"^cube\b", "** 3"),
    ]
    for pattern, template in patterns:
        match = re.search(pattern, s)
        if match:
            if not _only_filler(f"{match.groupdict().get('mid') or ''} {s[match.end() :]}"):
                return None
            return template.format(**match.groupdict())
    phrased = _rewrite_phrases(s)
    if not _only_filler(re.sub(rf"{NUM}", " ", phrased)):
        return None  # words the operator rewrite did not consume ("times 3 and find the median")
    rewritten = _tokens_to_expression(phrased, allow_leading_operator=True)
    if rewritten and rewritten[0] in "+-*/":
        return rewritten
    return None


def _tokens_to_expression(text: str, allow_leading_operator: bool = False) -> Optional[str]:
    """Keep numbers, operators, and parentheses; reject runs of bare numbers."""
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)  # "round-trip" is not subtraction
    tokens = re.findall(rf"{NUM}|\*\*|[+\-*/%()]", text)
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


# Operations the expression compiler cannot express. Left in the text after rewriting,
# they mean the request would be silently answered as something else: "the remainder
# of 63/8" was once computed as 63 / 8 = 7.875 and verified.
UNEXPRESSED_OPERATION = re.compile(
    r"\b(?:remainders?|mod|modulo|modulus|divisible|round(?:ed)?\s+(?:to|off|up|down)|rounding|"
    r"gcd|lcm|greatest\s+common|least\s+common|highest\s+common|log|logarithm|sine|cosine|tangent|"
    r"absolute\s+value|factors?|multiples?|integer\s+part|quotient\s+and)\b"
)


def build_calculator_expression(text: str, upstream_numbers: Optional[List[float]] = None) -> Optional[str]:
    s = normalize(text)
    clauses = re.split(r",?\s*(?:\band\s+)?\bthen\b|;\s*|\bafter\s+that\b", s)
    clauses = [clause for clause in clauses if clause.strip()]
    if not clauses:
        return None
    if any(UNEXPRESSED_OPERATION.search(_rewrite_phrases(clause)) for clause in clauses):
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

# Filters narrow the list; aggregates then run on what is left, so
# "how many of these are even" counts the even values, not all of them.
_LIST_FILTERS = [
    ("primes", r"\bprimes?\b", "sorted(v for v in values if is_prime(v))"),
    ("even", r"\beven\b", "[v for v in values if v % 2 == 0]"),
    ("odd", r"\bodd\b", "[v for v in values if v % 2 == 1]"),
    ("unique", r"\b(?:unique|distinct|duplicates?|dedupe)\b", "sorted(set(values))"),
]
_LIST_AGGREGATES = [
    ("median", r"\bmedian\b", "statistics.median(values)"),
    ("mean", r"\b(?:mean|average|avg)\b", "statistics.mean(values)"),
    ("stdev", r"\bstandard\s+deviation\b|\bstd(?:ev)?\b", "statistics.{p}stdev(values)"),
    ("variance", r"\bvariance\b", "statistics.{p}variance(values)"),
    ("range", r"\brange\b(?!\s*\()", "max(values) - min(values)"),
    ("count", r"\bhow\s+many\b|\bcount\b", "len(values)"),
    ("sum", r"\bsum\b|\btotal\b|\badd\s+up\b", "sum(values)"),
    ("max", r"\b(?:max(?:imum)?|largest|highest|biggest)\b(?!\s+\d)", "max(values)"),
    ("min", r"\b(?:min(?:imum)?|smallest|lowest)\b(?!\s+\d)", "min(values)"),
]
_PROGRAM_HELPERS = [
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
]


def _clean(values: List[float]) -> str:
    return "[" + ", ".join(as_number_literal(v) for v in values) + "]"


def _split_steps(s: str) -> List[str]:
    """Split "X, then Y; after that Z" the same way the calculator compiler does."""
    return [clause for clause in re.split(r",?\s*(?:\band\s+)?\bthen\b|;\s*|\bafter\s+that\b", s) if clause.strip()]


# "What is the total revenue ... and how many days of leave ...": two questions in one
# task. A template answers at most one of them, so it declines instead.
_COMPOUND_QUESTION = re.compile(r"\band\s+(?:how|what|which|who|when|where|why)\b")
# "Divide the total revenue by the number of orders": arithmetic between aggregates,
# which a template (one aggregate) cannot express. An LLM planner words tasks this way.
_ARITHMETIC_INSTRUCTION = re.compile(r"\b(?:divide[ds]?|multipl(?:y|ied|ies)|subtract(?:s|ed)?|minus|plus)\b")


def _all_numbers_consumed(text: str, consumed: List[float]) -> bool:
    """True when every number in the text is accounted for by the program.

    A number the template did not use is a qualifier it silently dropped
    ("values greater than or equal to 20", "the first 5 readings"), so the
    template declines instead of answering a different question.
    """
    remaining = Counter(float(n) for n in re.findall(NUMBER_PATTERN, text))
    remaining.subtract(Counter(float(n) for n in consumed))
    return all(count <= 0 for count in remaining.values())


_BETWEEN = re.compile(
    rf"\b(?:between\s+({NUMBER_PATTERN})\s+and|from\s+({NUMBER_PATTERN})\s+to)\s+({NUMBER_PATTERN})\b"
)
_UP_TO = re.compile(r"\b(below|under|less\s+than|up\s+to)\s+(\d+)\b")
MAX_RANGE = 100_000


def _bounds(match: re.Match) -> tuple:
    low, high = float(match.group(1) or match.group(2)), float(match.group(3))
    return min(low, high), max(low, high)


def _integer_range(s: str, values: Optional[List[float]]) -> Optional[tuple]:
    """(numbers stated in the text, program source) when the task names a range.

    "primes between 10 and 30" would otherwise be read as the two-item list
    [10, 30]; "even numbers below 20" has no list at all.
    """
    between = _BETWEEN.search(s)
    if between and (values is None or sorted(values) == list(_bounds(between))):
        low, high = _bounds(between)
        if not (low.is_integer() and high.is_integer()):
            return None
        stated, start, stop = [low, high], int(low), int(high) + 1
    elif values is None and (bound := _UP_TO.search(s)):
        limit = int(bound.group(2))
        # "even numbers up to 10" means the counting numbers 1..10.
        stated, start, stop = [float(limit)], 1, limit + (1 if bound.group(1).startswith("up") else 0)
    else:
        return None
    if stop - start > MAX_RANGE:
        return None
    return stated, f"list(range({start}, {stop}))"


def _list_program(
    s: str, values: List[float], continuations: List[str], values_source: Optional[str] = None
) -> Optional[str]:
    filters: List[tuple] = []
    aggregates: List[tuple] = []  # (position, expression, returns_scalar)
    consumed = list(values)
    between = _BETWEEN.search(s)
    if between and values_source is None:
        low, high = _bounds(between)
        consumed += [low, high]
        filters.append(
            (between.start(), f"[v for v in values if {as_number_literal(low)} <= v <= {as_number_literal(high)}]")
        )
    k_match = re.search(r"\b(top|largest|highest|bottom|smallest|lowest)\s+(\d+)\b", s)
    if k_match:
        k = int(k_match.group(2))
        consumed.append(k)
        descending = k_match.group(1) in ("top", "largest", "highest")
        aggregates.append((k_match.start(), f"sorted(values, reverse={descending})[:{k}]", False))
    threshold = re.search(
        rf"\b(above|over|greater\s+than|more\s+than|exceeding|below|under|less\s+than)\s+({NUMBER_PATTERN})", s
    )
    if threshold and not (values_source and threshold.group(1) in ("below", "under", "less than")):
        consumed.append(float(threshold.group(2)))
        op = "<" if threshold.group(1) in ("below", "under") or threshold.group(1).startswith("less") else ">"
        filters.append((threshold.start(), f"[v for v in values if v {op} {threshold.group(2)}]"))
    sort_match = re.search(r"\bsort|\border\b|\brank", s)
    if sort_match and not k_match:
        descending = bool(re.search(r"descend|decreas|high(?:est)?\s+to\s+low|largest\s+first|reverse", s))
        aggregates.append((sort_match.start(), f"sorted(values, reverse={descending})", False))
    for _, pattern, template in _LIST_FILTERS:
        match = re.search(pattern, s)
        if match:
            filters.append((match.start(), template))
    population = "p" if re.search(r"\bpopulation\b", s) else ""
    for _, pattern, template in _LIST_AGGREGATES:
        match = re.search(pattern, s)
        if match and not (k_match and template in ("max(values)", "min(values)")):
            aggregates.append((match.start(), template.format(p=population), True))
    if not (filters or aggregates) or not _all_numbers_consumed(s, consumed):
        return None
    aggregates.sort(key=lambda item: item[0])
    return emit_list_program(
        values_source or _clean(values),
        [expression for _, expression in sorted(filters)],
        [(expression, scalar) for _, expression, scalar in aggregates],
        continuations,
    )


def emit_list_program(
    values_source: str, filters: List[str], aggregates: List[Tuple[str, bool]], continuations: List[str]
) -> Optional[str]:
    """Sandbox code: apply filters in order, then print each aggregate (or the filtered list).

    ``aggregates`` holds (expression over ``values``, returns a single number).
    """
    lines = [*_PROGRAM_HELPERS, f"values = {values_source}"]
    lines += [f"values = {expression}" for expression in filters]
    if continuations:
        # "the average of 40, 60 and 80, then multiply it by 3": the follow-up
        # applies to a single number, so exactly one scalar aggregate is required.
        if len(aggregates) != 1 or not aggregates[0][1]:
            return None
        steps = [_continuation(clause) for clause in continuations]
        if any(step is None for step in steps):
            return None
        lines.append(f"result = {aggregates[0][0]}")
        lines += [f"result = result {step}" for step in steps]
        lines.append("print(show(result))")
    elif aggregates:
        lines += [f"print(show({expression}))" for expression, _ in aggregates]
    else:
        lines.append("print(show(values))")
    return "\n".join(lines)


def fibonacci_program(n: int, with_sum: bool) -> Optional[str]:
    if not 1 <= n <= 500:
        return None
    lines = [
        f"n = {n}",
        "terms = [0, 1][:n]",
        "while len(terms) < n:",
        "    terms.append(terms[-1] + terms[-2])",
        "print(terms)",
    ]
    if with_sum:
        lines.append("print(sum(terms))")
    return "\n".join(lines)


def factorial_program(n: int) -> Optional[str]:
    return f"import math\nprint(math.factorial({n}))" if 0 <= n <= 500 else None


def prime_check_program(n: int) -> str:
    return f"n = {n}\nprint(n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1)))"


def build_python_code(text: str) -> Optional[str]:
    fenced = _FENCED_CODE.search(text)
    if fenced and fenced.group(1).strip():
        return fenced.group(1).strip()

    head, *continuations = _split_steps(normalize(text)) or [""]
    if _COMPOUND_QUESTION.search(head):
        return None
    values = longest_number_list(head)
    numbered_range = _integer_range(head, values)
    if numbered_range:
        stated, source = numbered_range
        return _list_program(head, stated, continuations, values_source=source)
    if values:
        return _list_program(head, values, continuations)
    if continuations:
        return None  # the sequence templates below produce one result and cannot chain

    s = head
    if "fibonacci" in s:
        count = re.search(r"(\d+)\s*(?:st|nd|rd|th)?\s*(?:term|number|element|value)s?\b", s) or re.search(
            r"\b(?:first|up\s+to)\s+(\d+)\b", s
        )
        if not count:
            return None
        return fibonacci_program(int(count.group(1)), with_sum=bool(re.search(r"\bsum\b|\btotal\b", s)))

    factorial = re.search(rf"\bfactorial\s+of\s+({NUM})|({NUM})\s*!", s)
    if factorial:
        return factorial_program(int(float(factorial.group(1) or factorial.group(2))))

    prime_check = re.search(rf"\bis\s+({NUM})\s+(?:a\s+)?prime\b|\b({NUM})\s+is\s+(?:a\s+)?prime\b", s)
    if prime_check:
        return prime_check_program(int(float(prime_check.group(1) or prime_check.group(2))))
    return None


# ── Python: analysis templates for uploaded CSV datasets ───────────────────

_DATASET_OPS = [
    ("sum", r"\b(?:total|sum|overall)\b"),
    ("mean", r"\b(?:average|mean|avg)\b"),
    ("median", r"\bmedian\b"),
    ("max", r"\b(?:max(?:imum)?|highest|largest|most|top)\b"),
    ("min", r"\b(?:min(?:imum)?|lowest|smallest|least)\b"),
    ("count", r"\b(?:how\s+many|count|number\s+of)\b"),
    ("unique", r"\b(?:unique|distinct|different)\b"),
]
_COUNT_PHRASE = r"\b(?:how\s+many|count|number\s+of)\b"
_COMPARATOR = re.compile(
    rf"\b(above|over|greater\s+than|more\s+than|exceeding|at\s+least|below|under|less\s+than|fewer\s+than|at\s+most)"
    rf"\s+({NUMBER_PATTERN})"
)
_COMPARATOR_OPS = {
    "above": ">",
    "over": ">",
    "exceeding": ">",
    "at least": ">=",
    "below": "<",
    "under": "<",
    "at most": "<=",
}
# "Which region generated the most revenue" totals each region; "highest CGPA"
# alone compares rows, and "highest average CGPA" compares group means.
_TOTAL_WORDS = r"\b(?:total|sum|overall|most|least|generated|sold|earned|made|spent)\b"
_MEAN_WORDS = r"\b(?:average|mean|avg)\b"


def _column_spans(text: str, columns: List[str]) -> List[tuple]:
    """(start, end, column) for each column named in the text, in order."""
    found = []
    for column in columns:
        label = re.escape(column.lower()).replace("_", "[ _]")
        for match in re.finditer(rf"\b{label}s?\b", text):
            found.append((match.start(), match.end(), column))
    return sorted(found)


def _column_mentions(text: str, columns: List[str]) -> List[str]:
    seen: List[str] = []
    for _, _, column in _column_spans(text, columns):
        if column not in seen:
            seen.append(column)
    return seen


def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def _value_filters(original: str, s: str, categories: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Category values named in the question, e.g. {"region": ["North"]}."""
    filters: Dict[str, List[str]] = {}
    for column, values in categories.items():
        hits = []
        for value in values:
            if len(value) <= 3:
                # Short codes ("ME", "CSE") must match case-sensitively, or "tell me" filters on ME.
                found = re.search(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", original)
            else:
                found = re.search(rf"\b{re.escape(value.lower())}\b", s)
            if found:
                hits.append(value)
        # "Aurora" inside "Aurora Pro" is not a second filter value.
        hits = [h for h in hits if not any(h != other and h.lower() in other.lower() for other in hits)]
        if hits:
            filters[column] = hits
    return filters


def build_dataset_code(text: str, datasets: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Filter / aggregate / group-by / arg-max templates for one uploaded CSV dataset.

    Every part of the question must be accounted for: a qualifier the template
    cannot express (an unattributed number, an unused column, a follow-up step
    it cannot apply) makes it decline rather than answer a different question.
    """
    head, *continuations = _split_steps(normalize(text)) or [""]
    if _COMPOUND_QUESTION.search(head):
        return None
    s = head
    name, name_match = resolve_dataset(s, datasets)
    if name is None:
        return None
    meta = datasets[name]
    columns: List[str] = meta.get("columns") or []
    numeric = set(meta.get("numeric_columns") or [])
    categories: Dict[str, List[str]] = meta.get("categories") or {}
    remaining = _blank(s, *name_match.span()) if name_match else s

    filters = _value_filters(text, s, categories)
    for values in filters.values():
        for value in values:
            remaining = re.sub(rf"\b{re.escape(value.lower())}\b", lambda m: " " * len(m.group(0)), remaining)

    comparisons: List[tuple] = []
    for match in _COMPARATOR.finditer(remaining):
        spans = [span for span in _column_spans(remaining, columns) if span[2] in numeric]
        before = [span for span in spans if match.start() - 30 <= span[1] <= match.start()]
        after = [span for span in spans if match.end() <= span[0] <= match.end() + 20]
        attached = before[-1] if before else after[0] if after else None
        if attached is None:
            if len({span[2] for span in spans}) != 1:
                return None  # a threshold that cannot be tied to one column
            attached = spans[0]
        word = re.sub(r"\s+", " ", match.group(1))
        symbol = (
            ">"
            if word.startswith(("greater", "more"))
            else "<"
            if word.startswith(("less", "fewer"))
            else _COMPARATOR_OPS[word]
        )
        comparisons.append((attached[2], symbol, match.group(2)))
        remaining = _blank(_blank(remaining, *match.span()), attached[0], attached[1])

    # "semester 3 students": a numeric column followed by one of its observed values.
    levels: Dict[str, List[float]] = meta.get("levels") or {}
    equalities: List[tuple] = []
    for start, end, column in _column_spans(remaining, list(levels)):
        follow = re.match(rf"\s*(?:=|is|of)?\s*({NUMBER_PATTERN})\b", remaining[end:])
        if follow and float(follow.group(1)) in levels[column]:
            equalities.append((column, follow.group(1)))
            remaining = _blank(remaining, start, end + follow.end())

    group = None
    group_match = re.search(r"\b(?:by|per|for\s+each|grouped\s+by)\s+([a-z_ ]+)", remaining)
    if group_match:
        group = next(iter(_column_mentions(group_match.group(1), columns)), None)
        if group:
            remaining = _blank(remaining, group_match.start(), group_match.end())

    unexplained = remaining
    for start, end, _ in _column_spans(remaining, columns):
        unexplained = _blank(unexplained, start, end)  # digits inside a column name such as "q1_sales"
    if re.findall(NUMBER_PATTERN, unexplained):
        return None  # a number the template would silently ignore
    if _ARITHMETIC_INSTRUCTION.search(unexplained):
        return None  # arithmetic the template would skip, printing the bare aggregate
    mentioned = _column_mentions(remaining, columns)
    targets = [column for column in mentioned if column in numeric]
    labels = [column for column in mentioned if column not in numeric and column not in filters]
    if len(targets) > 1:
        return None
    target = targets[0] if targets else None
    op = next((op for op, pattern in _DATASET_OPS if re.search(pattern, s)), None)
    if target is None and re.search(_COUNT_PHRASE, s):
        op = "count"
    # "How many units of Aurora were sold" asks for the total of a quantity column, not a count of rows.
    quantity = re.escape(target.lower().replace("_", " ")) if target else None
    if op == "count" and quantity and re.search(rf"\bhow\s+many\s+{quantity}s?\b", s):
        op = "sum"
    # "Which branch has the highest average CGPA" is an arg-max even though "average" matches first.
    extreme = next((name for name, pattern in _DATASET_OPS if name in ("max", "min") and re.search(pattern, s)), None)
    which = bool(extreme and re.search(r"\b(?:which|who)\b", s))
    if which:
        op = extreme
    label = None
    if which:
        label = labels.pop(0) if labels else meta.get("identifier")
        if label is None:
            return None
    if op == "unique" and group is None:
        if labels:
            group = labels.pop(0)
        elif target:
            group, target = target, None
    if labels:
        return None  # a column the question names but the template would not use

    reducer: Optional[str]
    if which:
        if continuations:
            return None
        if target is None:
            reducer = "count"
        elif re.search(_MEAN_WORDS, s):
            reducer = "mean"
        elif re.search(_TOTAL_WORDS, s):
            reducer = "sum"
        else:
            reducer = op
    else:
        reducer = None
    if op == "unique" and group is None:
        return None
    query = DatasetQuery(
        dataset=name,
        op=op,
        target=target,
        group=group,
        label=label,
        reducer=reducer,
        filters=filters,
        comparisons=comparisons,
        equalities=equalities,
        continuations=continuations,
    )
    return dataset_program(query)


@dataclass
class DatasetQuery:
    """A fully resolved question about one dataset; ``dataset_program`` turns it into code.

    Built either by the rule-based parser (``build_dataset_code``) or from a
    language-model frame (``frame_compiler``); both share the code generation.
    """

    dataset: str
    op: Optional[str]  # sum | mean | median | max | min | count | unique | None (lookup)
    target: Optional[str] = None
    group: Optional[str] = None
    label: Optional[str] = None  # set for "which/who" questions: the column to name
    reducer: Optional[str] = None  # how a label question scores each group: sum | mean | max | min | count
    filters: Dict[str, List[str]] = field(default_factory=dict)
    comparisons: List[tuple] = field(default_factory=list)  # (column, symbol, number)
    equalities: List[tuple] = field(default_factory=list)  # (column, number)
    continuations: List[str] = field(default_factory=list)


_REDUCERS = {
    "sum": "sum(values)",
    "mean": "statistics.mean(values)",
    "median": "statistics.median(values)",
    "max": "max(values)",
    "min": "min(values)",
    "count": "len(values)",
}


def dataset_program(query: DatasetQuery) -> Optional[str]:
    """Python for the sandbox, or None when the query cannot be expressed exactly."""
    target, group, continuations = query.target, query.group, query.continuations
    lines = ["import statistics", "from collections import defaultdict", f"rows = load_dataset({query.dataset!r})"]
    conditions = [f"row[{column!r}] in {values!r}" for column, values in query.filters.items()]
    conditions += [
        f"isinstance(row[{column!r}], (int, float)) and row[{column!r}] {symbol} {number}"
        for column, symbol, number in query.comparisons
    ]
    conditions += [f"row[{column!r}] == {number}" for column, number in query.equalities]
    if conditions:
        lines.append(f"rows = [row for row in rows if {' and '.join(conditions)}]")

    if query.label:
        if continuations or query.op not in ("max", "min") or query.reducer not in _REDUCERS:
            return None
        if target is None and query.reducer != "count":
            return None
        value_of = f"row[{target!r}]" if target else "1"
        keep = f"isinstance(row[{target!r}], (int, float))" if target else "True"
        reducer = "sum(values)" if target is None else _REDUCERS[query.reducer]
        lines += [
            "groups = defaultdict(list)",
            f"for row in rows:\n    if {keep}:\n        groups[row[{query.label!r}]].append({value_of})",
            f"scores = {{key: round({reducer}, 4) for key, values in groups.items()}}",
            f"best = {query.op}(scores.values())",
            "winners = sorted(str(key) for key, value in scores.items() if value == best)",
            'print(", ".join(winners) + ": " + str(best))',
        ]
        return "\n".join(lines)

    if query.op == "unique":
        if group is None or continuations:
            return None
        lines.append(f"print(sorted({{row[{group!r}] for row in rows}}))")
        return "\n".join(lines)

    if query.op == "count" and target is None:
        if continuations:
            return None
        if group:
            lines += [
                "counts = defaultdict(int)",
                f"for row in rows:\n    counts[row[{group!r}]] += 1",
                "print(dict(sorted(counts.items())))",
            ]
        else:
            lines.append("print(len(rows))")
        return "\n".join(lines)

    if target is None:
        return None
    numeric_filter = f"isinstance(row[{target!r}], (int, float))"
    if query.op is None:
        # A lookup such as "What is Aarav's attendance?": filters select the rows.
        if not conditions or group or continuations:
            return None
        lines += [
            f"values = [row[{target!r}] for row in rows if {numeric_filter}]",
            "print(values[0] if len(values) == 1 else values)",
        ]
        return "\n".join(lines)

    aggregate = _REDUCERS.get(query.op)
    if aggregate is None:
        return None
    reducer = aggregate
    if group:
        if continuations:
            return None
        lines += [
            "groups = defaultdict(list)",
            f"for row in rows:\n    if {numeric_filter}:\n        groups[row[{group!r}]].append(row[{target!r}])",
            f"result = {{key: round({reducer}, 4) for key, values in sorted(groups.items())}}",
            "print(result)",
        ]
        return "\n".join(lines)

    steps = [_continuation(clause) for clause in continuations]
    if any(step is None for step in steps):
        return None
    lines += [f"values = [row[{target!r}] for row in rows if {numeric_filter}]", f"value = {reducer}"]
    lines += [f"value = value {step}" for step in steps]
    lines.append("print(round(value, 4) if isinstance(value, float) else value)")
    return "\n".join(lines)


# ── Knowledge and document tools ───────────────────────────────────────────

_URL = re.compile(r"https?://[^\s)\]>\"']+")
_QUERY_PREFIX = re.compile(
    r"^(?:please\s+)?(?:search(?:\s+the\s+web)?\s+for|look\s+up|find\s+(?:out|information\s+about)?|"
    r"research|tell\s+me\s+about|what\s+does\s+the\s+\w+\s+say\s+about|according\s+to\s+[\w\s]+?,)\s*",
    re.IGNORECASE,
)


def build_search_query(text: str) -> Optional[str]:
    query = _QUERY_PREFIX.sub("", text.strip()).strip(" ?.")
    query = re.sub(r"\s+", " ", query)
    return query[:300] if len(re.findall(r"[A-Za-z]{2,}", query)) >= 1 and len(query) >= 2 else None


def _first_url(text: str, upstream_outputs: List[Any]) -> Optional[str]:
    match = _URL.search(text)
    if match:
        return match.group(0).rstrip(".,;")
    for output in upstream_outputs:
        if isinstance(output, dict) and isinstance(output.get("results"), list):
            for result in output["results"]:
                if isinstance(result, dict) and str(result.get("url", "")).startswith("http"):
                    return str(result["url"])
    return None


REPORT_INTENT = re.compile(
    r"\b(?:save|write|export|store|create|generate)\b.*\b(?:report|file|summary|document)\b", re.IGNORECASE
)


def requests_report(text: str) -> bool:
    """Precondition for the report writer: the task must ask for a saved report."""
    return bool(REPORT_INTENT.search(text))


def build_report(description: str, goal: str, upstream_outputs: List[Any]) -> Optional[Dict[str, str]]:
    from backend.llm.synthesizer import summarize_output

    if not upstream_outputs or not requests_report(description):
        return None
    sections = [
        f"## Result {index}\n\n{summarize_output(output, limit=4000)}"
        for index, output in enumerate(upstream_outputs, 1)
    ]
    title = (goal or description).strip().rstrip(".")[:100] or "Darkrai report"
    content = f"_Generated by Darkrai for the goal:_ {goal or description}\n\n" + "\n\n".join(sections)
    return {"title": title, "content": content}


# ── Public entry point ─────────────────────────────────────────────────────


@dataclass
class BuildContext:
    """Run-level information argument builders may use."""

    goal: str = ""
    datasets: Dict[str, Dict[str, Any]] = field(default_factory=dict)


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


LANGUAGE_MODES = ("rules", "model", "hybrid")
MODEL_TOOLS = {"calculator", "python", "document_search", "web_search"}


class ToolArgumentBuilder:
    """Turns a task description into validated arguments for a chosen tool.

    Language understanding runs in one of three modes:

    * ``rules``: the rule-based compiler and templates in this module.
    * ``model``: Darkrai's trained language model reads the request into a
      frame, and ``frame_compiler`` turns it into input deterministically.
    * ``hybrid``: the model first, the rules when the model's frame does not
      compile.

    When none of them can build an input, a fixable cause (a misspelled column,
    a vague "best") becomes a clarifying question instead of a dead end. An LLM
    argument generator, when configured, is tried before asking. The executor
    validates every input against the tool's schema either way, and the report
    writer asks the LLM first because prose benefits most.
    """

    LLM_FIRST = {"report_writer"}

    def __init__(
        self, llm_generator: Any = None, registry: Any = None, nlu: Any = None, mode: str = "rules", math: Any = None
    ):
        self.llm_generator = llm_generator
        self.registry = registry
        self.nlu = nlu
        if mode not in LANGUAGE_MODES:
            raise ValueError(f"language mode must be one of {LANGUAGE_MODES}")
        self.mode = mode if nlu is not None else "rules"
        # The maths model (ml/mathwp) handles multi-step word problems after the frames and rules decline.
        self.math = math if self.mode != "rules" else None
        self._compiler: Any = None

    def math_based(
        self, tool_id: str, description: str, upstream: List[Any], context: BuildContext
    ) -> Optional[ArgumentProposal]:
        """The maths model's template, filled and checked by ``ml.mathwp.solver``; None when not applicable."""
        if self.math is None or tool_id != "calculator":
            return None
        if upstream and REFERENCE_PATTERN.search(description):
            return None  # "then double it" continues an earlier result; the rules handle that
        from ml.mathwp.solver import solve

        template, confidence, alternatives = self.math.predict(description)
        solution = solve(description, template, confidence)
        details = {
            "math_template": template,
            "confidence": round(confidence, 3),
            "alternatives": [(name, round(p, 3)) for name, p in alternatives],
            "model": getattr(self.math, "name", "math"),
        }
        if solution.expression is None:
            return ArgumentProposal(None, "math_model", solution.reason, details)
        return ArgumentProposal({"expression": solution.expression}, "math_model", solution.reason, details)

    def model_based(
        self, tool_id: str, description: str, upstream: List[Any], context: BuildContext
    ) -> Optional[ArgumentProposal]:
        """The trained model's reading, compiled; None when the model does not cover this tool."""
        if self.nlu is None or tool_id not in MODEL_TOOLS:
            return None
        from backend.agent.executor.frame_compiler import FrameCompiler, context_for

        if self._compiler is None:
            self._compiler = FrameCompiler()
        # The model reads only the first clause: "Add 120 and 80, then divide by 4" is an addition
        # with a follow-up step, which the compiler applies deterministically.
        head = (_split_steps(normalize(description)) or [description])[0]
        frame = self.nlu.predict(head, context_for(context))
        return self._compiler.compile(frame, tool_id, description, context, _upstream_numbers(upstream))

    def deterministic(
        self, tool_id: str, description: str, upstream: List[Any], context: BuildContext
    ) -> ArgumentProposal:
        """Rules and/or the trained model (per mode), plus a clarifying question when both fail."""
        from backend.agent.executor.clarify import ClarificationNeeded, detect

        clarification = None
        attempts: List[ArgumentProposal] = []
        order = {"rules": ["rules"], "model": ["model", "math"], "hybrid": ["model", "rules", "math"]}[self.mode]
        if tool_id not in MODEL_TOOLS or self.nlu is None:
            order = ["rules"]
        builders: Dict[str, Callable[..., Optional[ArgumentProposal]]] = {
            "rules": self.rule_based,
            "model": self.model_based,
            "math": self.math_based,
        }
        for strategy in order:
            try:
                proposal = builders[strategy](tool_id, description, upstream, context)
            except ClarificationNeeded as needed:
                clarification = clarification or needed.clarification
                continue
            if proposal is None:
                continue
            if proposal.args is not None:
                return proposal
            attempts.append(proposal)
        result = (
            attempts[-1]
            if attempts
            else ArgumentProposal(None, "model", "The language model could not read this request.")
        )
        if len(attempts) > 1:
            result.note = " / ".join(dict.fromkeys(p.note for p in attempts if p.note))
        if tool_id == "python" and context.datasets:
            clarification = clarification or detect(description, context.datasets)
        result.clarification = clarification
        return result

    def rule_based(
        self,
        tool_id: str,
        description: str,
        upstream_outputs: Optional[List[Any]] = None,
        context: Optional[BuildContext] = None,
    ) -> ArgumentProposal:
        upstream = upstream_outputs or []
        context = context or BuildContext()
        if tool_id == "calculator":
            expression = build_calculator_expression(description, _upstream_numbers(upstream))
            if expression is None:
                return ArgumentProposal(
                    None, "rule_based", "No complete arithmetic expression could be derived from the task text."
                )
            return ArgumentProposal({"expression": expression}, "rule_based", details={"expression": expression})
        if tool_id == "python":
            if context.datasets:
                code = build_dataset_code(description, context.datasets)
                if code:
                    return ArgumentProposal({"code": code}, "template_library")
            code = build_python_code(description)
            if code is None:
                return ArgumentProposal(
                    None,
                    "template_library",
                    "No vetted Python template matches this task, and no code block was provided.",
                )
            source = "explicit_code_block" if _FENCED_CODE.search(description) else "template_library"
            return ArgumentProposal({"code": code}, source)
        if tool_id in ("web_search", "document_search"):
            query = build_search_query(description)
            if query is None:
                return ArgumentProposal(None, "rule_based", "The task text contains no searchable terms.")
            args: Dict[str, Any] = {"query": query}
            args["max_results" if tool_id == "web_search" else "top_k"] = 5 if tool_id == "web_search" else 3
            return ArgumentProposal(args, "rule_based")
        if tool_id == "web_fetch":
            url = _first_url(description, upstream)
            if url is None:
                return ArgumentProposal(None, "rule_based", "No URL in the task text or upstream search results.")
            return ArgumentProposal({"url": url}, "rule_based")
        if tool_id == "report_writer":
            report = build_report(description, context.goal, upstream)
            if report is None:
                return ArgumentProposal(None, "rule_based", "There are no upstream results to write into a report.")
            return ArgumentProposal(dict(report), "rule_based")
        return ArgumentProposal(None, "unsupported", f"No argument builder is registered for tool '{tool_id}'.")

    def _llm(
        self, tool_id: str, description: str, upstream: List[Any], context: BuildContext
    ) -> Optional[ArgumentProposal]:
        if self.llm_generator is None or self.registry is None:
            return None
        tool = next((t for t in self.registry.list_tools() if t["tool_id"] == tool_id), None)
        if tool is None:
            return None
        from backend.llm.grounding import ungrounded_input
        from backend.llm.provider import LLMError

        try:
            columns = {name: info.get("columns", []) for name, info in context.datasets.items()}
            args = self.llm_generator.generate(tool, description, upstream, columns)
        except LLMError as exc:
            return ArgumentProposal(None, "llm", f"LLM argument generation failed: {exc}")
        # "Book a cab at 6 am" once became the expression 6 * 3600, and later print("Cab booked ..."),
        # both of which "succeeded".
        reason = ungrounded_input(tool_id, args, [description, context.goal], _upstream_numbers(upstream))
        if reason:
            return ArgumentProposal(None, "llm", reason)
        return ArgumentProposal(args, "llm")

    def build(
        self,
        tool_id: str,
        description: str,
        upstream_outputs: Optional[List[Any]] = None,
        context: Optional[BuildContext] = None,
    ) -> ArgumentProposal:
        upstream = upstream_outputs or []
        context = context or BuildContext()
        if tool_id in self.LLM_FIRST:
            proposal = self._llm(tool_id, description, upstream, context)
            if proposal is not None and proposal.args is not None:
                return proposal
        proposal = self.deterministic(tool_id, description, upstream, context)
        if proposal.args is None and tool_id not in self.LLM_FIRST:
            llm_proposal = self._llm(tool_id, description, upstream, context)
            if llm_proposal is not None:
                if llm_proposal.args is not None:
                    return llm_proposal
                proposal.note = f"{proposal.note} {llm_proposal.note}".strip()
        return proposal

    def deterministic_available(
        self, tool_id: str, description: str, upstream: List[Any], context: BuildContext
    ) -> bool:
        """Affordance feature for the tool policy: can input be built without an LLM (or after one question)?"""
        proposal = self.deterministic(tool_id, description, upstream, context)
        return proposal.args is not None or proposal.clarification is not None
