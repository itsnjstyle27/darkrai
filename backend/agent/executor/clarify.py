"""Ask instead of failing: detect requests that one question to the user would fix.

When no tool input can be built, these rules look for a specific, fixable
cause and turn it into a multiple-choice question:

* a probable typo of a column name ("average revenu" -> "revenue")
* a superlative without a direction ("best CGPA" -> highest or lowest?)
* a category value the dataset does not contain ("Central region")

Each option carries the text replacement to apply, so after the user answers
the task is rewritten and the normal (exact) builders run again. Nothing is
ever guessed: an unanswered question leaves the task failed.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from backend.agent.text_rules import normalize

# Words that never name a column or a value.
_STOPWORDS_TEXT = """
what which who whom how many much does did the a an of in on at to for from by with and or is are was were be
total average mean median sum count number highest lowest most least maximum minimum each every per all any
dataset data table rows csv show give find list tell me there have has had their than then please value
values different unique distinct among across overall more less over under above below between
"""
_STOPWORDS = frozenset(_STOPWORDS_TEXT.split())
_VAGUE = re.compile(r"\b(best|worst|better|worse)\b(?!\s+\d)\s+(?:(?:average|mean|total)\s+)?([a-z][a-z_ ]*)")


@dataclass
class Clarification:
    question: str
    options: List[str]
    kind: str  # column | direction | value
    replacements: Dict[str, Tuple[str, str]] = field(default_factory=dict)  # option -> (find, replace)

    def to_dict(self) -> Dict[str, Any]:
        return {"question": self.question, "options": self.options, "kind": self.kind}

    def apply(self, text: str, option: str) -> Optional[str]:
        """The task text rewritten for the chosen option (case-insensitive, whole words)."""
        if option not in self.replacements:
            return None
        find, replace = self.replacements[option]
        if not find:  # the question left something out: the answer is added at the end
            return f"{text.rstrip(' ?.!')}{replace}"
        rewritten, count = re.subn(rf"\b{re.escape(find)}\b", replace, text, count=1, flags=re.IGNORECASE)
        return rewritten if count else None


class ClarificationNeeded(Exception):
    def __init__(self, clarification: Clarification):
        super().__init__(clarification.question)
        self.clarification = clarification


def _display(column: str) -> str:
    return column.replace("_", " ").lower()


def _mentions(text: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(phrase)}s?\b", text))


def resolve_dataset(text: str, datasets: Dict[str, Dict[str, Any]]) -> Tuple[Optional[str], Optional[re.Match]]:
    """Which dataset a question is about: named ("students"/"student"), else the only one whose columns it mentions.

    Returns (name, match of the name in ``text``) so callers can ignore the name
    when checking that every word of the question is accounted for.
    """
    for name in datasets:
        label = re.escape(name).replace("_", "[ _]")
        singular = label[:-1] if name.endswith("s") else label
        match = re.search(rf"\b(?:{label}|{singular})\b", text)
        if match:
            return name, match
    scores = {}
    for name, meta in datasets.items():
        score = sum(_mentions(text, _display(column)) for column in meta.get("columns") or [])
        for values in (meta.get("categories") or {}).values():
            score += sum(len(value) > 3 and _mentions(text, value.lower()) for value in values)
        if score:
            scores[name] = score
    if len(scores) == 1:
        return next(iter(scores)), None
    if not scores and len(datasets) == 1 and re.search(r"\b(?:dataset|data|csv|table|rows?)\b", text):
        return next(iter(datasets)), None
    return None, None


def _fuzzy_dataset(text: str, datasets: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Like ``resolve_dataset``, but a close misspelling of a column also counts."""
    name, _ = resolve_dataset(text, datasets)
    if name:
        return name
    tokens = set(re.findall(r"[a-z]+", text))
    hits = [
        name
        for name, meta in datasets.items()
        if any(
            difflib.get_close_matches(token, [_display(c) for c in meta.get("columns") or []], n=1, cutoff=0.8)
            for token in tokens
        )
    ]
    return hits[0] if len(hits) == 1 else None


def detect(text: str, datasets: Dict[str, Dict[str, Any]]) -> Optional[Clarification]:
    """A clarifying question for a dataset request that could not be built, or None."""
    if not datasets:
        return None
    s = normalize(text)
    name = _fuzzy_dataset(s, datasets)
    if name is None:
        return None
    meta = datasets[name]
    columns = [_display(c) for c in meta.get("columns") or []]
    numeric = {_display(c) for c in meta.get("numeric_columns") or []}
    categories: Dict[str, List[str]] = {_display(c): v for c, v in (meta.get("categories") or {}).items()}
    known = (
        set(columns)
        | {plural for c in columns for plural in (c + "s", c + "es")}
        | {name.lower(), name.lower().rstrip("s")}
    )
    known |= {value.lower() for values in categories.values() for value in values}

    # 1. A misspelled column name.
    for token in dict.fromkeys(re.findall(r"[a-z]+", s)):
        if len(token) < 4 or token in known or token in _STOPWORDS:
            continue
        match = difflib.get_close_matches(token, columns, n=1, cutoff=0.8)
        if match:
            column = match[0]
            return Clarification(
                f"The {name} dataset has no column called '{token}'. Did you mean '{column}'?",
                [column],
                "column",
                {column: (token, column)},
            )

    # 2. A superlative that does not say which direction is better.
    vague = _VAGUE.search(s)
    if vague:
        word, rest = vague.group(1), vague.group(2)
        column = next((c for c in sorted(numeric, key=len, reverse=True) if rest.startswith(c)), None)
        if column:
            direction = {"best": "highest", "better": "higher", "worst": "lowest", "worse": "lower"}[word]
            opposite = {"highest": "lowest", "higher": "lower", "lowest": "highest", "lower": "higher"}[direction]
            return Clarification(
                f"'{word} {column}' is ambiguous. Do you mean the {direction} or the {opposite} {column}?",
                [direction, opposite],
                "direction",
                {direction: (word, direction), opposite: (word, opposite)},
            )

    # 3. A category value the column does not contain ("Central region").
    for column, values in categories.items():
        if len(values) > 12:
            continue  # identifier-like columns: listing every value would not help
        for found in re.finditer(rf"\b([a-z]+)\s+{re.escape(column)}s?\b", s):
            word = found.group(1)
            if (
                word in _STOPWORDS
                or word in known
                or not re.search(rf"\b{word[0].upper()}{re.escape(word[1:])}\b", text)
            ):
                continue
            options = sorted(values)
            return Clarification(
                f"There is no {column} called '{word.title()}' in {name}. Which {column} did you mean?",
                options,
                "value",
                {value: (word, value) for value in options},
            )
    return None
