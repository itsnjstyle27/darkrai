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


def _column_mentions(text: str, columns: List[str]) -> List[str]:
    found = []
    for column in columns:
        label = re.escape(column.lower()).replace("_", "[ _]")
        match = re.search(rf"\b{label}s?\b", text)
        if match:
            found.append((match.start(), column))
    return [column for _, column in sorted(found)]


def build_dataset_code(text: str, datasets: Dict[str, Dict[str, List[str]]]) -> Optional[str]:
    """Aggregate/group-by templates for questions about one uploaded CSV dataset."""
    s = normalize(text)
    name = next((n for n in datasets if re.search(rf"\b{re.escape(n).replace('_', '[ _]')}\b", s)), None)
    if name is None and len(datasets) == 1 and re.search(r"\b(?:dataset|data|csv|table|rows?)\b", s):
        name = next(iter(datasets))
    if name is None:
        return None
    columns = datasets[name].get("columns", [])
    numeric = set(datasets[name].get("numeric_columns", []))
    group_match = re.search(r"\b(?:by|per|for\s+each|grouped\s+by)\s+([a-z_ ]+)", s)
    group = None
    if group_match:
        group = next(iter(_column_mentions(group_match.group(1), columns)), None)
    mentioned = [c for c in _column_mentions(s, columns) if c != group]
    target = next((c for c in mentioned if c in numeric), None)
    op = next((op for op, pattern in _DATASET_OPS if re.search(pattern, s)), None)
    if op is None:
        return None

    lines = ["import statistics", "from collections import defaultdict", f"rows = load_dataset({name!r})"]
    if op == "count" and target is None:
        if group:
            lines += [
                "counts = defaultdict(int)",
                f"for row in rows:\n    counts[row[{group!r}]] += 1",
                "print(dict(sorted(counts.items())))",
            ]
        else:
            lines.append("print(len(rows))")
        return "\n".join(lines)
    if op == "unique":
        column = group or (mentioned[0] if mentioned else None)
        if column is None:
            return None
        lines.append(f"print(sorted({{row[{column!r}] for row in rows}}))")
        return "\n".join(lines)
    if target is None:
        return None
    reducer = {
        "sum": "sum(values)",
        "mean": "statistics.mean(values)",
        "median": "statistics.median(values)",
        "max": "max(values)",
        "min": "min(values)",
        "count": "len(values)",
    }[op]
    numeric_filter = f"isinstance(row[{target!r}], (int, float))"
    if group:
        lines += [
            "groups = defaultdict(list)",
            f"for row in rows:\n    if {numeric_filter}:\n        groups[row[{group!r}]].append(row[{target!r}])",
            f"result = {{key: round({reducer}, 4) for key, values in sorted(groups.items())}}",
            "print(result)",
        ]
    else:
        lines += [
            f"values = [row[{target!r}] for row in rows if {numeric_filter}]",
            f"value = {reducer}",
            "print(round(value, 4) if isinstance(value, float) else value)",
        ]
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
    datasets: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)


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
    """Turns a task description into validated arguments for a chosen tool.

    Deterministic builders run first (fast, exact, free). When they cannot
    interpret a task and an LLM argument generator is configured, the LLM
    proposes arguments, which the executor still validates against the tool's
    schema. The report writer asks the LLM first because prose benefits most.
    """

    LLM_FIRST = {"report_writer"}

    def __init__(self, llm_generator: Any = None, registry: Any = None):
        self.llm_generator = llm_generator
        self.registry = registry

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
        from backend.llm.provider import LLMError

        try:
            columns = {name: info.get("columns", []) for name, info in context.datasets.items()}
            args = self.llm_generator.generate(tool, description, upstream, columns)
        except LLMError as exc:
            return ArgumentProposal(None, "llm", f"LLM argument generation failed: {exc}")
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
        proposal = self.rule_based(tool_id, description, upstream, context)
        if proposal.args is None and tool_id not in self.LLM_FIRST:
            llm_proposal = self._llm(tool_id, description, upstream, context)
            if llm_proposal is not None:
                if llm_proposal.args is None:
                    llm_proposal.note = f"{proposal.note} {llm_proposal.note}".strip()
                return llm_proposal
        return proposal

    def deterministic_available(
        self, tool_id: str, description: str, upstream: List[Any], context: BuildContext
    ) -> bool:
        """Affordance feature for the tool policy: can rules alone build valid input?"""
        return self.rule_based(tool_id, description, upstream, context).args is not None
