"""Decide, before any tool is chosen, whether a request has one exact reading.

Short sums, short lists of numbers and questions about uploaded tables can be
read exactly, and an exact reading settles which tool to use. Everything else
(word problems, sequences, documents, the web) is left to the trained language
model, the rules and the tool policy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.agent.executor.clarify import Clarification, ClarificationNeeded
from backend.agent.text_rules import NUMBER_PATTERN, as_number_literal, longest_number_list, normalize_cased
from backend.agent.understanding.answers import worked_out
from backend.agent.understanding.casual import quick_list, quick_math, quick_rate, tidy
from backend.agent.understanding.table_query import DatasetQuery, dataset_program, describe, display, singular
from backend.agent.understanding.table_question import FrameReader, Unreadable, read_table_question

_CODE_OR_URL = re.compile(r"```|https?://")
# "What is the total revenue and how many days of leave do I get": two questions in one.
_TWO_QUESTIONS = re.compile(r"\band\s+(?:how|what|which|who|when|where|why)\b", re.IGNORECASE)
# "My marks were 78, 91 and 66": the numbers to work with are in the question.
_NUMBERS = rf"{NUMBER_PATTERN}(?:\s*(?:,\s*and|,|and)\s*{NUMBER_PATTERN}){{2,}}"
_STATES_NUMBERS = re.compile(rf"(?:\b(?:were|was|are|is|of)\b|[:=])\s*{_NUMBERS}", re.IGNORECASE)


@dataclass
class Understanding:
    """What a request means, as far as it can be read exactly."""

    tool: Optional[str] = None  # the one tool that answers it, when the reading is exact
    args: Optional[Dict[str, Any]] = None
    reading: str = ""  # the reading in plain English, shown to the user
    notes: List[str] = field(default_factory=list)  # assumptions, such as a corrected spelling
    query: Optional[DatasetQuery] = None
    clarification: Optional[Clarification] = None
    # True when the question to ask concerns a clear request ("best price"), false for a bare name ("Aurora").
    asks_about_data: bool = False
    reason: str = ""  # why the uploaded tables cannot answer it
    about_data: bool = False  # the request names something in the tables, so ``reason`` is worth showing
    concerns_table: bool = False  # it names a column or a kind of row, not only a value such as "North"

    @property
    def exact(self) -> bool:
        return self.args is not None

    def details(self) -> Dict[str, Any]:
        """A form that can be stored with the task and turned back with ``from_details``."""
        return {
            "tool": self.tool,
            "args": self.args,
            "reading": self.reading,
            "notes": self.notes,
            "query": self.query.to_dict() if self.query else None,
            "reason": self.reason if self.about_data else "",
            "concerns_table": self.concerns_table,
        }

    @classmethod
    def from_details(cls, details: Dict[str, Any]) -> Understanding:
        query = DatasetQuery.from_dict(details["query"]) if details.get("query") else None
        return cls(
            details.get("tool"), details.get("args"), details.get("reading", ""), details.get("notes") or [], query
        )


def from_query(query: DatasetQuery, notes: Optional[List[str]] = None) -> Understanding:
    program = dataset_program(query)
    if program is None:
        return Understanding(reason="I understood the question but cannot calculate that yet.", about_data=True)
    return Understanding("python", {"code": program}, describe(query), list(notes or []), query)


def understand(
    text: str,
    datasets: Dict[str, Dict[str, Any]],
    read_frame: Optional[FrameReader] = None,
    preferred: Optional[str] = None,
) -> Understanding:
    """Read one request. ``read_frame`` and ``preferred`` are passed on to the table reader."""
    from backend.agent.executor.argument_builder import _split_steps, emit_list_program

    if _CODE_OR_URL.search(text):
        return Understanding()
    head, *continuations = _split_steps(normalize_cased(tidy(text))) or [""]
    if not continuations:
        expression = quick_math(head)
        if expression:
            return Understanding("calculator", {"expression": expression}, worked_out(expression))
        rate = quick_rate(head)
        if rate:
            return Understanding("calculator", {"expression": rate}, worked_out(rate))
        listed = quick_list(head)
        if listed:
            operation, values = listed
            literal = "[" + ", ".join(as_number_literal(value) for value in values) + "]"
            expression, scalar = _LIST_EXPRESSIONS[operation]
            program = emit_list_program(literal, [], [(expression, scalar)], [])
            return Understanding("python", {"code": program}, _LIST_READING[operation])
    if not datasets:
        return Understanding()
    if _TWO_QUESTIONS.search(head):
        return Understanding(reason="That is two questions in one. Ask them one at a time.")
    try:
        table = read_table_question(head, datasets, read_frame, continuations, preferred)
    except (ClarificationNeeded, Unreadable) as problem:
        if _brings_its_own_numbers(head, datasets):
            return Understanding()
        if isinstance(problem, Unreadable):
            return Understanding(
                reason=problem.reason, about_data=problem.about_data, concerns_table=problem.concerns_table
            )
        needed = problem
        clear = needed.clarification.kind != "measure" or bool(_ASKS_SOMETHING.search(head))
        return Understanding(
            clarification=needed.clarification, asks_about_data=clear, about_data=True, concerns_table=clear
        )
    return from_query(table.query, table.notes)


def _brings_its_own_numbers(text: str, datasets: Dict[str, Dict[str, Any]]) -> bool:
    """ "I scored 78, 91 and 66": a list to work on. "Units for orders 1001, 1002, 1003" picks rows of the table."""
    if len(longest_number_list(text) or []) < 3:
        return False
    text = re.sub(r"\b(?:in|ascending|descending|increasing|decreasing) order\b", " ", text.lower())  # not order_id
    columns = [column for name, meta in datasets.items() for column in (name, *meta["columns"])]
    named = {singular(word) for column in columns for word in display(column).split()}
    before = re.search(rf"([a-z]+)?[^a-z\d]*{_NUMBERS}", text)
    word = (before.group(1) if before else None) or ""
    if singular(word) in named:
        return False
    if _STATES_NUMBERS.search(text) or not named & {singular(w) for w in re.findall(r"[a-z]+", text)}:
        return True
    return word not in ("", "for", "in", "from", "with", "between")


_JOINS = re.compile(r"\s*(?:[,;]\s*(?:and\s+|also\s+)?|\band\s+(?:also\s+)?|\balso\s+)", re.IGNORECASE)
_STARTS_A_QUESTION = re.compile(
    r"^(?:how|what|which|who|whose|when|where|why|is|are|do|does|can|find|calculate|show|tell|give|list|get)\b",
    re.IGNORECASE,
)


def split_questions(text: str, datasets: Dict[str, Dict[str, Any]]) -> List[str]:
    """ "30 percent of 90 and total units by region" -> its two questions; ``[text]`` when it is one.

    Only called for text without an exact reading of its own, so "average for CSE
    and ECE" is never cut. One part must be an exact question. Next to a sum the
    other part must at least start like a question; next to a table question it
    need not, because answering only the part that was understood would drop it.
    """
    joints = [match.span() for match in _JOINS.finditer(text)][:4]
    for start, end in joints:
        first, rest = text[:start].strip(), text[end:].strip()
        if not first or not rest:
            continue
        read = [understand(part, datasets) for part in (first, rest)]
        exact = [part.exact for part in read]
        about_tables = any(part.exact and part.query is not None for part in read)
        if all(exact) or about_tables or (any(exact) and _STARTS_A_QUESTION.search(first if exact[1] else rest)):
            following = [rest] if exact[1] else split_questions(rest, datasets)
            return [first, *following]
    return [text]


# A request that says what to do with a number, unlike a bare "Aurora" or "tell me about Aurora".
_ASKS_SOMETHING = re.compile(
    r"\b(?:total|sum|average|avg|mean|median|highest|lowest|best|worst|top|bottom|most|least|max|min|how much|"
    r"above|below|over|under|more than|less than|share|percent|compare|vs|by|per)\b",
    re.IGNORECASE,
)
_LIST_EXPRESSIONS = {
    "mean": ("statistics.mean(values)", True),
    "median": ("statistics.median(values)", True),
    "sum": ("sum(values)", True),
    "max": ("max(values)", True),
    "min": ("min(values)", True),
    "range": ("max(values) - min(values)", True),
    "count": ("len(values)", True),
    "sort_asc": ("sorted(values)", False),
    "sort_desc": ("sorted(values, reverse=True)", False),
}
_LIST_READING = {
    "mean": "Average of the numbers given",
    "median": "Median of the numbers given",
    "sum": "Sum of the numbers given",
    "max": "Largest of the numbers given",
    "min": "Smallest of the numbers given",
    "range": "Range of the numbers given (largest minus smallest)",
    "count": "How many numbers were given",
    "sort_asc": "The numbers in ascending order",
    "sort_desc": "The numbers in descending order",
}
