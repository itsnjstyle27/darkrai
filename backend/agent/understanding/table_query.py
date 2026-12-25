"""A fully resolved question about one uploaded table, the code that answers it, and its plain-English reading."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

REDUCERS = {
    "sum": "sum(values)",
    "mean": "statistics.mean(values)",
    "median": "statistics.median(values)",
    "max": "max(values)",
    "min": "min(values)",
    "count": "len(values)",
}
MAX_LISTED = 200
NO_ROWS = "No matching rows"
_MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
    "December",
]  # fmt: skip
_SYMBOL_WORDS = {">": "above", ">=": "at least", "<": "below", "<=": "at most"}


@dataclass
class DatasetQuery:
    """What to compute. Built from the user's words and always shown back to them (``describe``)."""

    dataset: str
    # sum | mean | median | max | min | count | unique | distinct_count | share | top_k | list | record | None (lookup)
    op: Optional[str]
    target: Optional[str] = None
    group: Optional[str] = None
    label: Optional[str] = None  # the column that names the answer of a "which/who" question
    reducer: Optional[str] = None  # how a label question scores each group: sum | mean | max | min | count
    filters: Dict[str, List[str]] = field(default_factory=dict)
    excluded: Dict[str, List[str]] = field(default_factory=dict)
    comparisons: List[tuple] = field(default_factory=list)  # (column, symbol, number)
    equalities: List[tuple] = field(default_factory=list)  # (column, number)
    periods: List[tuple] = field(default_factory=list)  # (date column, format, "year" | "month", number)
    period_group: Optional[tuple] = None  # (date column, format, "year" | "month")
    k: Optional[int] = None
    nth: Optional[int] = None  # 2 for "second highest"
    descending: bool = True
    difference: bool = False
    continuations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DatasetQuery:
        values = {key: data[key] for key in cls.__dataclass_fields__ if key in data}
        for key in ("comparisons", "equalities", "periods"):
            values[key] = [tuple(item) for item in values.get(key) or []]
        if values.get("period_group"):
            values["period_group"] = tuple(values["period_group"])
        return cls(**values)

    @property
    def narrowed(self) -> bool:
        return bool(self.filters or self.excluded or self.comparisons or self.equalities or self.periods)


# ── Code generation ──────────────────────────────────────────────────────────
_PERIOD_SLICES = {
    ("ymd", "year"): "[:4]",
    ("ymd", "month"): "[5:7]",
    ("dmy", "year"): "[6:10]",
    ("dmy", "month"): "[3:5]",
    ("mdy", "year"): "[6:10]",
    ("mdy", "month"): "[:2]",
}


def _period(column: str, layout: str, unit: str) -> str:
    return f"int(str(row[{column!r}]){_PERIOD_SLICES[(layout, unit)]})"


def _conditions(query: DatasetQuery) -> List[str]:
    conditions = [f"row[{column!r}] in {values!r}" for column, values in query.filters.items()]
    conditions += [f"row[{column!r}] not in {values!r}" for column, values in query.excluded.items()]
    conditions += [
        f"isinstance(row[{column!r}], (int, float)) and row[{column!r}] {symbol} {number}"
        for column, symbol, number in query.comparisons
    ]
    conditions += [f"row[{column!r}] == {number}" for column, number in query.equalities]
    conditions += [
        f"str(row[{column!r}]).strip() and {_period(column, layout, unit)} == {number}"
        for column, layout, unit, number in query.periods
    ]
    return conditions


def dataset_program(query: DatasetQuery) -> Optional[str]:
    """Python for the sandbox, or None when the query cannot be expressed exactly."""
    target, continuations = query.target, query.continuations
    lines = ["import statistics", "from collections import defaultdict", f"rows = load_dataset({query.dataset!r})"]
    conditions = _conditions(query)
    numeric = f"isinstance(row[{target!r}], (int, float))" if target else "True"
    value_of = f"row[{target!r}]" if target else "1"

    if query.op == "share":
        return _share_program(query, lines, conditions, numeric, value_of)
    if conditions:
        lines.append(f"rows = [row for row in rows if {' and '.join(conditions)}]")
        if query.op not in ("count", "distinct_count"):  # a total of nothing is not a total of 0
            body = _body(query, continuations)
            if body is None:
                return None
            return "\n".join([*lines, "if not rows:", f"    print({NO_ROWS!r})", "else:", _indent(body)])
    body = _body(query, continuations)
    return None if body is None else "\n".join([*lines, body])


def _indent(code: str) -> str:
    return "\n".join(f"    {line}" for line in code.splitlines())


def _body(query: DatasetQuery, continuations: List[str]) -> Optional[str]:
    """The part of the program after the rows have been filtered."""
    from backend.agent.executor.argument_builder import _continuation

    target, conditions = query.target, query.narrowed
    numeric = f"isinstance(row[{target!r}], (int, float))" if target else "True"
    value_of = f"row[{target!r}]" if target else "1"
    lines: List[str] = []
    if query.op == "record":
        if not conditions or continuations:
            return None
        lines += ["row = rows[0]", "print({str(key): value for key, value in row.items()})"]
        return "\n".join(lines)

    if query.op == "list":
        if query.label is None or continuations:
            return None
        lines += [
            f"names = list(dict.fromkeys(str(row[{query.label!r}]) for row in rows))",
            f"print(names[:{MAX_LISTED + 1}])",  # one more than is shown, so the answer can say there are more
        ]
        return "\n".join(lines)

    if query.label:  # "which/who": score each label and name the best
        if continuations or query.reducer not in REDUCERS or (target is None and query.reducer != "count"):
            return None
        reducer = "sum(values)" if target is None else REDUCERS[query.reducer]
        if query.group:  # the best label within each group
            if query.op not in ("max", "min"):
                return None
            key = f"(row[{query.group!r}], row[{query.label!r}])"
            lines += [
                "groups = defaultdict(list)",
                f"for row in rows:\n    if {numeric}:\n        groups[{key}].append({value_of})",
                "scores = defaultdict(dict)",
                f"for (group, label), values in groups.items():\n    scores[group][str(label)] = round({reducer}, 4)",
                f"best = {{group: {query.op}(found.values()) for group, found in scores.items()}}",
                "print({group: ', '.join(sorted(k for k, v in found.items() if v == best[group])) + ': ' + str(best[group]) "
                "for group, found in sorted(scores.items())})",
            ]
            return "\n".join(lines)
        lines += [
            "groups = defaultdict(list)",
            f"for row in rows:\n    if {numeric}:\n        groups[row[{query.label!r}]].append({value_of})",
            f"scores = {{key: round({reducer}, 4) for key, values in groups.items()}}",
        ]
        if query.op == "top_k":
            sign = "-" if query.descending else ""
            lines += [
                f"ranked = sorted(scores.items(), key=lambda item: ({sign}item[1], str(item[0])))",
                f"print({{str(key): value for key, value in ranked[:{int(query.k or 1)}]}})",
            ]
            return "\n".join(lines)
        if query.op not in ("max", "min"):
            return None
        lines += [
            f"best = {_place(query, 'scores.values()')}",
            "winners = sorted(str(key) for key, value in scores.items() if value == best)",
            'print(", ".join(winners) + ": " + str(best))',
        ]
        return "\n".join(lines)

    if query.op in ("unique", "distinct_count"):
        if query.group is None or continuations:
            return None
        values = f"{{row[{query.group!r}] for row in rows if str(row[{query.group!r}]).strip()}}"
        lines.append(f"print(sorted({values}))" if query.op == "unique" else f"print(len({values}))")
        return "\n".join(lines)

    group = f"row[{query.group!r}]" if query.group else None
    if query.period_group:
        column, layout, unit = query.period_group
        year = _period(column, layout, "year")
        group = year if unit == "year" else f"'%04d-%02d' % ({year}, {_period(column, layout, 'month')})"
        lines.append(f"rows = [row for row in rows if str(row[{column!r}]).strip()]")

    if query.op == "count" and target is None:
        if continuations:
            return None
        if group:
            lines += [
                "counts = defaultdict(int)",
                f"for row in rows:\n    counts[{group}] += 1",
                "print(dict(sorted(counts.items())))",
            ]
        else:
            lines.append("print(len(rows))")
        return "\n".join(lines)

    if target is None:
        return None
    if query.op is None:
        # A lookup such as "What is Aarav's attendance?": filters select the rows.
        if not conditions or group or continuations:
            return None
        lines += [
            f"values = [row[{target!r}] for row in rows if {numeric}]",
            "print(values[0] if len(values) == 1 else values)",
        ]
        return "\n".join(lines)

    if query.op not in REDUCERS:
        return None
    reducer = REDUCERS[query.op]
    if group:
        if continuations:
            return None
        lines += [
            "groups = defaultdict(list)",
            f"for row in rows:\n    if {numeric}:\n        groups[{group}].append(row[{target!r}])",
            f"result = {{key: round({reducer}, 4) for key, values in sorted(groups.items())}}",
        ]
        if query.difference:
            lines += [
                "low, high = sorted(result.values())",
                "result['Difference'] = round(high - low, 4)",
            ]
        lines.append("print(result)")
        return "\n".join(lines)

    if query.op in ("max", "min"):
        reducer = _place(query, "values")
    steps = [_continuation(clause) for clause in continuations]
    if any(step is None for step in steps):
        return None
    lines += [f"values = [row[{target!r}] for row in rows if {numeric}]", f"value = {reducer}"]
    lines += [f"value = value {step}" for step in steps]
    lines.append("print(round(value, 4) if isinstance(value, float) else value)")
    return "\n".join(lines)


def _place(query: DatasetQuery, values: str) -> str:
    """The highest or lowest of ``values``, or the second, third... different one."""
    if not query.nth or query.nth == 1:
        return f"{query.op}({values})"
    return f"sorted(set({values}), reverse={query.op == 'max'})[{int(query.nth) - 1}]"


def _share_program(
    query: DatasetQuery, lines: List[str], conditions: List[str], numeric: str, value_of: str
) -> Optional[str]:
    """Percentages of a total: of the named part, or of every group."""
    if query.continuations:
        return None
    if query.group:
        if conditions:
            lines.append(f"rows = [row for row in rows if {' and '.join(conditions)}]")
        lines += [
            "groups = defaultdict(list)",
            f"for row in rows:\n    if {numeric}:\n        groups[row[{query.group!r}]].append({value_of})",
            "whole = sum(sum(values) for values in groups.values())",
            "print({key: round(sum(values) / whole * 100, 4) for key, values in sorted(groups.items())})",
        ]
        return "\n".join(lines)
    if not conditions:
        return None
    lines += [
        f"whole = sum({value_of} for row in rows if {numeric})",
        f"part = sum({value_of} for row in rows if {numeric} and {' and '.join(conditions)})",
        "print(round(part / whole * 100, 4))",
    ]
    return "\n".join(lines)


# ── Plain-English reading ────────────────────────────────────────────────────
def display(column: str) -> str:
    """A column name as words: "shipping_cost", "BoxOffice" and "Amount (INR)" -> lower-case words."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", column)
    return re.sub(r"\s+", " ", re.sub(r"[_\-.]+", " ", spaced)).strip().lower()


_IE_WORDS = {"movies", "cookies", "pies", "ties", "series", "species", "calories", "rookies", "selfies", "zombies"}


def singular(word: str) -> str:
    if word in _IE_WORDS:
        return word if word in ("series", "species") else word[:-1]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ses", "xes", "ches", "shes")):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word


def plural(word: str) -> str:
    if word.endswith("s"):
        return word
    if word.endswith("y") and word[-2:-1] not in "aeiou":
        return word[:-1] + "ies"
    return word + ("es" if word.endswith(("x", "ch", "sh")) else "s")


def join_words(items: List[str], word: str = "and") -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {word} {items[-1]}"


def describe_filters(query: DatasetQuery) -> str:
    parts = [f"{display(column)} is {join_words(values, 'or')}" for column, values in query.filters.items()]
    parts += [f"{display(column)} is not {join_words(values, 'or')}" for column, values in query.excluded.items()]
    parts += [f"{display(column)} is {number}" for column, number in query.equalities]
    parts += [f"{display(column)} is {_SYMBOL_WORDS[symbol]} {number}" for column, symbol, number in query.comparisons]
    months = {number for *_, unit, number in query.periods if unit == "month"}
    years = {number for *_, unit, number in query.periods if unit == "year"}
    if months or years:
        when = " ".join([*(_MONTH_NAMES[int(m) - 1] for m in months), *(str(y) for y in years)])
        parts.append(f"{display(query.periods[0][0])} is in {when}")
    return " and ".join(parts)


_ORDINALS = dict(
    enumerate(["second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"], start=2)
)
_OP_NAMES = {"sum": "total", "mean": "average", "median": "median", "max": "highest", "min": "lowest"}


def describe(query: DatasetQuery) -> str:
    """How the question was read, in one phrase: "Total revenue where region is South"."""
    if query.op == "record":
        return f"Everything about {join_words([value for values in query.filters.values() for value in values])}"
    target = display(query.target) if query.target else None
    place = f"{_ORDINALS.get(query.nth, '')} " if query.nth and query.nth > 1 else ""
    dataset = display(query.dataset)
    rows = dataset if dataset.isalpha() and dataset.endswith("s") else f"rows in {dataset}"
    label = display(query.label) if query.label else None
    if query.op == "share":
        head = f"share of {f'total {target}' if target else 'all rows'}"
    elif query.op == "list":
        head = f"list of {plural(label or 'row')}"
    elif query.op == "top_k":
        measure = f"{_score_name(query.reducer)}{target}" if target else f"number of {rows}"
        head = f"{'top' if query.descending else 'bottom'} {query.k} {plural(label or 'row')} by {measure}"
    elif query.label:
        measure = f"{_score_name(query.reducer)}{target}" if target else f"number of {rows}"
        head = f"{label} with the {place}{_OP_NAMES[query.op or 'max']} {measure}"
    elif query.op == "unique":
        head = f"{'' if query.narrowed else 'different '}{plural(display(query.group or ''))}"
    elif query.op == "distinct_count":
        head = f"number of different {plural(display(query.group or ''))}"
    elif query.op == "count":
        head = f"number of {rows}"
    elif query.op is None:
        head = target or ""
    else:
        head = f"{place}{_OP_NAMES[query.op]} {target}"
    if query.op not in ("unique", "distinct_count"):
        if query.group:
            head += f" for each {display(query.group)}"
        elif query.period_group:
            head += f" for each {query.period_group[2]}"
    where = describe_filters(query)
    text = f"{head} where {where}" if where else head
    for step in query.continuations:
        text += f", then {step.strip()}"
    return text[:1].upper() + text[1:]


def _score_name(reducer: Optional[str]) -> str:
    return {"sum": "total ", "mean": "average ", "count": ""}.get(reducer or "", "")


def period_label(value: str) -> str:
    """ "2026-08" -> "August 2026"."""
    match = re.fullmatch(r"(\d{4})-(\d{2})", value)
    return f"{_MONTH_NAMES[int(match.group(2)) - 1]} {match.group(1)}" if match else value


_DATE_LAYOUTS: List[Tuple[str, str]] = [
    (r"\d{4}[-/]\d{2}[-/]\d{2}(?:[ T].*)?", "ymd"),
    (r"\d{2}[-/.]\d{2}[-/.]\d{4}(?:[ T].*)?", "dmy_or_mdy"),
]


def date_layout(values: List[str]) -> Optional[str]:
    """ "ymd", "dmy" or "mdy" when every value is a date in one layout; None when unsure.

    "03/04/2026" alone could be April or March, so day-first and month-first are
    only told apart by a value above 12.
    """
    filled = [value.strip() for value in values if value.strip()]
    for pattern, layout in _DATE_LAYOUTS:
        if filled and all(re.fullmatch(pattern, value) for value in filled):
            if layout == "ymd":
                return layout
            first = max(int(value[:2]) for value in filled)
            second = max(int(value[3:5]) for value in filled)
            if first > 12 >= second:
                return "dmy"
            return "mdy" if second > 12 >= first else None
    return None
