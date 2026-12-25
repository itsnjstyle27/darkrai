"""Follow-up questions: "what about south?", "and the lowest?", "double it".

A follow-up is resolved into a complete question before anything runs, and the
complete question is shown to the user. Four things carry over from the last
answer: the table question that was asked, the row or group it named, the
number it gave, and the document it came from. A new calculation that says
nothing about which rows it wants ("how many units?") stays with the rows of
the last answer; "overall" asks about all of them again. A follow-up containing
a word that means nothing here is not resolved; it is then treated as a
question of its own.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

from backend.agent.text_rules import normalize
from backend.agent.understanding import lexicon as L
from backend.agent.understanding.answers import worked_out
from backend.agent.understanding.casual import quick_math, tidy
from backend.agent.understanding.router import Understanding, from_query, understand
from backend.agent.understanding.table_query import DatasetQuery, dataset_program, describe, singular
from backend.agent.understanding.table_question import Linked, Table
from backend.documents.relevance import best_passage

# "what about", "same for" and "only" always continue; "and" or "now" may also start a new question.
_CONTINUES = re.compile(
    r"^(?:(?:and|but|so|ok|okay|then|now)\s+)*(?:what about|how about|what if|same (?:thing |again )?(?:for|but|with|in)|"
    r"only|just|instead|what of)\s+(?:for\s+|if\s+(?:it\s+(?:was|were|is)\s+)?)?",
    re.IGNORECASE,
)
_CONNECTS = re.compile(r"^(?:and|but|so|ok|okay|then|now|also)\s*,?\s+", re.IGNORECASE)
_PRONOUN = re.compile(r"\b(?:it|its|that|this|they|their|them|those|these|he|his|she|her)\b", re.IGNORECASE)
_IT = r"(?:it|that|this|the (?:result|answer))"
_OPERATOR_FIRST = re.compile(r"^(?:[+\-*/x]|plus|minus|times|divided by|multiplied by|to the power|less|with)\s*\d")
_FULL_QUESTION = re.compile(
    r"\b(?:how many|how much|what is|what are|which|who|whose|when|where|why|does|do|is|are|can)\b"
)
_WHO_ARE_THEY = re.compile(
    r"^(?:and )?(?:who(?: are they| is it| is that)?|which ones?|names?|list them|name them|show them)$"
)
_EVERY_ROW = re.compile(
    r"\b(?:all|overall|altogether|everything|everyone|everybody|entire|whole|in total|combined|each|every|across)\b"
)
_ONLY_EVERY_ROW = re.compile(
    r"^(?:for |in |across |of )?(?:all|overall|altogether|everything|everyone|everybody|in total|all of (?:it|them))$"
)
_EVERY_VALUE = re.compile(r"^(?:for |in |across |of )?(?:all|every|any)(?: the)? ([a-z ]+)$")
# "Tell me about Ravi" is a question of its own, unless it is about "it" or "them".
_NEW_TOPIC = re.compile(
    r"^(?:tell me|show me|give me)\s+(?:more\s+|everything\s+|details\s+)?(?:about|on)\s+(?!(?:it|its|that|this|they|them|those|these|him|her)\b)"
)

# The parts of a query that say what to work out, as opposed to on which rows.
_CALCULATION = ("op", "target", "group", "label", "reducer", "period_group", "k", "nth", "descending", "difference")


@dataclass
class FollowUp:
    text: str  # the complete question the follow-up stands for
    understanding: Understanding


def resolve(text: str, context: Optional[Dict[str, Any]], datasets: Dict[str, Dict[str, Any]]) -> Optional[FollowUp]:
    """The complete question behind a follow-up, or None when ``text`` stands on its own."""
    if not context or not text.strip():
        return None
    value = tidy(text).strip().rstrip("?.! ").strip()
    if _NEW_TOPIC.match(value.lower()):
        return None
    continues = bool(_CONTINUES.match(value))
    body = _CONTINUES.sub("", value) if continues else value
    connects = bool(_CONNECTS.match(body))
    body = _CONNECTS.sub("", body).strip()
    if not body:
        return None
    return (
        _continue_number(body, context)
        or _continue_table(body, continues, connects, context, datasets)
        or _continue_document(body, continues or connects, context)
    )


# ── Numbers ──────────────────────────────────────────────────────────────────
def _literal(number: float) -> str:
    return str(int(number)) if float(number).is_integer() else repr(round(float(number), 10))


def _continue_number(body: str, context: Dict[str, Any]) -> Optional[FollowUp]:
    number = context.get("number")
    if number is None:
        return None
    from backend.agent.executor.argument_builder import build_calculator_expression

    plain, shown = normalize(body), _literal(number)
    expression = None
    if _OPERATOR_FIRST.match(plain):
        continued = f"{shown} {plain.removeprefix('with ')}"
        expression = quick_math(continued) or build_calculator_expression(continued)
    elif re.search(rf"\b{_IT}\b", plain):
        expression = quick_math(re.sub(rf"\b{_IT}\b", shown, plain))
        if expression is None and re.search(r"\d", plain):
            expression = build_calculator_expression(plain, [float(number)])
        elif expression is None and re.fullmatch(rf"(?:halve|half) {_IT}", plain):
            expression = f"{shown} / 2"
    if expression is None:
        expression = _replace_number(plain, context.get("sum"))
    if expression is None or not re.search(r"\d", expression):
        return None
    return FollowUp(expression, Understanding("calculator", {"expression": expression}, worked_out(expression)))


def _replace_number(plain: str, last_sum: Optional[str]) -> Optional[str]:
    """ "what about 20%?" after "15% of 2400": the same sum with the matching number swapped."""
    match = re.fullmatch(r"(?:on |of |for )?(\d+(?:\.\d+)?)\s*(%|percent)?", plain)
    if not match or not last_sum:
        return None
    before = normalize(tidy(last_sum))
    percents = [m.span(1) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", before)]
    others = [m.span() for m in re.finditer(r"\d+(?:\.\d+)?", before) if m.span() not in percents]
    spots = percents if match.group(2) else others
    if len(spots) != 1:
        return None
    start, end = spots[0]
    return quick_math(before[:start] + match.group(1) + before[end:])


# ── Tables ───────────────────────────────────────────────────────────────────
def _continue_table(
    body: str, continues: bool, connects: bool, context: Dict[str, Any], datasets: Dict[str, Dict[str, Any]]
) -> Optional[FollowUp]:
    if not context.get("query"):
        return None
    last = DatasetQuery.from_dict(context["query"])
    if last.dataset not in datasets or last.continuations:
        return None
    table = Table(last.dataset, datasets[last.dataset])
    if _WHO_ARE_THEY.match(body.lower()):
        query = _names(last, table)
        return _finish(query, last, []) if query else None
    if _ONLY_EVERY_ROW.match(body.lower()):  # "overall" on its own is not a request to add everything up
        return _finish(_every_row(last, table), last, []) if last.narrowed else None
    everywhere = _EVERY_VALUE.match(body.lower())
    if everywhere:  # "for all regions" after "revenue in south"
        opened = [c for c in last.filters if singular(everywhere.group(1)) == singular(table.display.get(c, ""))]
        if opened:
            kept = {column: values for column, values in last.filters.items() if column not in opened}
            return _finish(replace(last, filters=kept, op=last.op or _default_op(table, last.target)), last, [])
    # "and me?" names the ME branch; "for" marks a lone word as a value, which "me" needs to be read as one.
    linked = Linked(body if " " in body else f"for {body}", table)
    ordinals = [i for i in linked.unknown if linked.tokens[i] in L.ORDINALS]
    if ordinals and len(linked.unknown) == 1 and last.op in ("max", "min"):
        linked.unknown, linked.nth = [], L.ORDINALS[linked.tokens[ordinals[0]]]
    if linked.unknown or not linked.terms and linked.nth is None:
        return None
    same_rows = _same_rows(body, last, linked, context.get("winner"), datasets)
    if not continues and _is_complete(linked, body):
        query = same_rows or (_merge(last, linked, table) if _PRONOUN.search(body) and last.narrowed else None)
    elif context.get("winner") and _PRONOUN.search(body):  # "and its revenue?"
        query = same_rows or _merge(last, linked, table)
    else:
        query = _merge(last, linked, table) or same_rows
    return _finish(query, last, linked.notes) if query else None


def _finish(query: DatasetQuery, last: DatasetQuery, notes: List[str]) -> Optional[FollowUp]:
    if query.to_dict() == last.to_dict() or dataset_program(query) is None:
        return None
    return FollowUp(describe(query), from_query(query, notes))


def _every_row(last: DatasetQuery, table: Table) -> DatasetQuery:
    """ "and overall?" after "total revenue in south"."""
    query = replace(last, filters={}, excluded={}, comparisons=[], equalities=[], periods=[])
    if query.op in (None, "record"):  # one row's value has no counterpart for the whole table but its usual summary
        query.op = _default_op(table, query.target)
    return query


def _same_rows(
    body: str,
    last: DatasetQuery,
    linked: Linked,
    winner: Optional[Dict[str, Any]],
    datasets: Dict[str, Dict[str, Any]],
) -> Optional[DatasetQuery]:
    """ "how many units?" after "total revenue from Aurora": a new calculation on the rows that answer was about.

    None when the question says itself which rows it wants, or asks for a ranking or a breakdown.
    """
    if not (last.narrowed or winner) or _EVERY_ROW.search(body.lower()):
        return None
    asked = understand(body, datasets, preferred=last.dataset).query
    if asked is None or asked.dataset != last.dataset or asked.narrowed or asked.continuations:
        return None
    named_only = asked.op in ("unique", "distinct_count", "list")  # "which branch?", "how many products?"
    if asked.op == "share" or asked.period_group or (asked.group or asked.label) and not named_only:
        return None
    label = linked.table.row_label()
    one_row = len(last.filters.get(str(label), [])) == 1 or any(column == label for column, _ in last.equalities)
    if one_row and (linked.of("op") or asked.op == "count") and not _PRONOUN.search(body):
        return None  # "average cgpa" after "Diya's attendance" is not about Diya
    query = replace(copy.deepcopy(last), **{name: getattr(asked, name) for name in _CALCULATION})
    if winner and _means_the_winner(body, linked, winner["column"], asked):
        column, name = winner["column"], winner["name"]
        if column in linked.table.numeric:
            query.equalities.append((column, name))
        else:
            tied = name.split(", ")
            known = set(linked.table.categories.get(column, []))
            query.filters[column] = tied if known.issuperset(tied) else [name]
        one_row = one_row or column == label
    if one_row and asked.op in ("sum", "mean"):
        query.op = None  # one row has a value, not a total
    if not query.narrowed or query.group in query.filters or query.label in query.filters:
        return None
    return query


def _means_the_winner(body: str, linked: Linked, column: str, asked: DatasetQuery) -> bool:
    """After "which product sold the most": "its revenue" and "how much revenue?" do, "average revenue" does not."""
    if _PRONOUN.search(body):
        return True
    return not linked.of("op") and not (asked.op == "count" and column == linked.table.row_label())


def _is_complete(linked: Linked, body: str) -> bool:
    """A question that needs nothing from before: it says what to measure and what to do with it."""
    if re.fullmatch(r"(?:which|what) [a-z ]+", body.lower()) and {t.kind for t in linked.terms} == {"dimension"}:
        return False  # "which product?"
    measured = linked.of("measure", "entity", "dataset")
    asks = linked.of("op", "count", "value", "compare", "level", "period", "dimension", "group")
    if _FULL_QUESTION.search(body.lower()) and measured:
        return True
    return bool(measured and asks) or bool(linked.of("count") and linked.of("dimension"))


def _default_op(table: Table, target: Optional[str]) -> str:
    return "mean" if target and table.is_rate(target) else "sum"


def _names(last: DatasetQuery, table: Table) -> Optional[DatasetQuery]:
    """ "who are they?" after a count, "who is that?" after a highest value."""
    label = table.row_label()
    if label is None or last.group or last.label:
        return None
    query = copy.deepcopy(last)
    query.label = label
    if last.op == "count":
        query.op, query.target = "list", None
        return query
    if last.op in ("max", "min"):
        query.reducer = last.op
        return query
    return None


def _merge(last: DatasetQuery, linked: Linked, table: Table) -> Optional[DatasetQuery]:
    """The last question with the parts the follow-up names put in place of the old ones."""
    query = copy.deepcopy(last)
    query.difference = False
    old_default = _default_op(table, last.target)

    # Filters: a new value replaces the old one of the same column and otherwise narrows further.
    values: Dict[str, List[str]] = {}
    for term in linked.of("value"):
        values.setdefault(str(term.column), []).append(term.value)
    for column, named in values.items():
        query.filters[column] = list(dict.fromkeys(named))
        query.excluded.pop(column, None)
        if len(named) == 1 and (query.group == column or column == table.identifier):
            query.group = None  # one row, or one group, has nothing left to divide
        if query.label == column and len(named) == 1:
            query.label, query.op, query.reducer = None, query.reducer, None
            query.nth = query.k = None
        elif len(named) > 1 and query.op not in ("list", "share", "top_k") and query.label is None:
            query.group = column
            query.op = query.op or old_default
    for term in linked.of("excluded"):
        query.filters.pop(str(term.column), None)
        query.excluded.setdefault(str(term.column), []).append(term.value)
    for term in linked.of("level"):
        query.equalities = [item for item in query.equalities if item[0] != term.column]
        query.equalities.append((term.column, _number(term.value)))
    for term in linked.of("period"):
        unit = term.value[2]
        query.periods = [item for item in query.periods if item[2] != unit] + [term.value]
    for term in linked.of("compare"):
        compared = term.column or last.target or (last.comparisons[0][0] if last.comparisons else None)
        if compared is None:
            return None
        query.comparisons = [item for item in query.comparisons if item[0] != compared]
        query.comparisons += [(compared, symbol, number) for symbol, number in term.value]

    # What to work out.
    used = {term.column for term in linked.of("level", "compared")}
    targets = [t.column for t in linked.of("measure") if t.column not in used and not t.grouped]
    targets += [t.column for t in linked.of("op") if t.column]  # "youngest" also names the age
    if len(set(targets)) > 1:
        return None
    if targets:
        query.target = targets[0]
        new_default = _default_op(table, query.target)
        if query.op in ("count", "list", "unique", "distinct_count", "record", None):
            single = query.op in (None, "record") and not query.group
            query.op, query.label = (None if single else new_default), None
        elif query.op == old_default:
            query.op = new_default
        if query.reducer == "count" or query.reducer == old_default:
            query.reducer = new_default
        if query.op == "count" or query.reducer == "count":
            return None
    if linked.of("count") and not targets:
        query.op, query.target, query.label, query.reducer = "count", None, None, None
        query.nth = query.k = None

    grouped = [t.column for t in linked.of("dimension", "measure", "entity") if t.grouped and t.column]
    periods = linked.of("period_group")
    if len(set(grouped)) > 1 or grouped and periods:
        return None
    if grouped or periods:
        if query.label:
            query.op, query.label, query.reducer = query.reducer, None, None
            query.nth = query.k = None
        query.group = grouped[0] if grouped else None
        query.period_group = periods[0].value if periods else None
        query.filters.pop(str(query.group), None)
        if query.op in (None, "record", "list", "unique"):
            query.op = old_default if query.target else "count"
    elif [t for t in linked.of("dimension") if str(t.column) not in values]:
        dims = {t.column for t in linked.of("dimension")}
        # "which product?" after a total: rank the products by it.
        asks_which = set(linked.tokens) & {"which", "who", "what"}
        if len(dims) == 1 and query.target and (query.op in ("max", "min") or asks_which) and not query.label:
            query.label = dims.pop()
            query.reducer = query.op if query.op in ("sum", "mean", "median") else _default_op(table, query.target)
            query.op = query.op if query.op in ("max", "min") else "max"
        else:
            return None

    operations = {t.value for t in linked.of("op")}
    for operation in ("sum", "mean", "median"):
        if operation in operations:
            if query.label:
                query.reducer = operation
            elif query.target:
                query.op = operation
            else:
                return None
    if "share" in operations:
        if query.target and table.is_rate(query.target) or query.label:
            return None
        query.op = "share"
    if "compare" in operations or "distinct" in operations:
        return None
    extremes = operations & {"max", "min"}
    if len(extremes) > 1:
        return None
    if extremes or linked.k or linked.nth:
        extreme = extremes.pop() if extremes else "max" if query.op != "min" else "min"
        ranked = query.label or query.group
        if ranked is None and set(linked.tokens) & {"who", "which", "whose"} | ({"k"} if linked.k else set()):
            ranked = table.row_label()
            query.reducer = extreme
            if ranked is None or query.target is None:
                return None
        elif query.group:
            query.reducer = query.op
            query.group = None
        query.label = ranked
        query.nth, query.k = linked.nth, linked.k
        if linked.k:
            if ranked is None:
                return None
            query.op, query.descending = "top_k", extreme == "max"
        else:
            query.op = extreme
            if ranked and query.reducer in ("max", "min"):
                query.reducer = extreme
            if ranked is None and query.target is None:
                return None
    return query


def _number(value: Any) -> str:
    return _literal(float(value))


# ── Documents ────────────────────────────────────────────────────────────────
def _continue_document(body: str, marked: bool, context: Dict[str, Any]) -> Optional[FollowUp]:
    """ "how long does it take to charge?" after an answer from the Aurora FAQ: look in the same document."""
    document = context.get("document")
    if not document or not (marked or _PRONOUN.search(body)) or len(re.findall(r"[A-Za-z]{3,}", body)) < 1:
        return None
    question = body[:1].upper() + body[1:]
    understanding = Understanding(
        "document_search", {"query": body, "top_k": 3, "document": document}, f"Looked in {document}"
    )
    return FollowUp(question, understanding)


# ── What the next question may refer to ──────────────────────────────────────
def remember(
    question: str, understanding: Optional[Understanding], output: Any, previous: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """The context a verified answer leaves for the next question."""
    context: Dict[str, Any] = {"question": question, "query": None, "number": None, "document": None, "sum": None}
    context["winner"] = None  # the row or group a "which" question named
    context["about"] = "number"  # what the last answer was about, for suggestions
    if understanding is not None and understanding.query is not None:
        context["query"] = understanding.query.to_dict()
        context["about"] = "table"
    if isinstance(output, dict):
        if isinstance(output.get("result"), (int, float)):
            context["number"] = output["result"]
            context["sum"] = question if quick_math(question) else None
            context["query"] = context["query"] or (previous or {}).get("query")
        elif isinstance(output.get("stdout"), str):
            text = output["stdout"].strip()
            if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
                context["number"] = float(text)
            elif understanding is not None and understanding.query is not None:
                context["winner"] = _winner(understanding.query, text)
        elif output.get("matches"):
            context["document"] = best_passage(output["matches"]).get("document")
            context["about"] = "document"
    return context


def _winner(query: DatasetQuery, printed: str) -> Optional[Dict[str, Any]]:
    """What "it" and "they" stand for after "which product sold the most": the name in "Aurora: 140"."""
    match = re.fullmatch(r"(.+): -?\d+(?:\.\d+)?(?:e[+-]?\d+)?", printed)
    if not match or query.label is None or query.group or query.op not in ("max", "min"):
        return None
    return {"column": query.label, "name": match.group(1)}
