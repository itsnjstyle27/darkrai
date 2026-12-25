"""Read a question about an uploaded table, giving every word a job.

Reading happens in two steps:

1. **Link.** Each word is matched to a column, a category value, a date, a
   comparison, an operation, or filler. Typos, synonyms and short forms are
   matched too, and noted so the user can see them.
2. **Interpret.** The linked parts decide the calculation (``DatasetQuery``).
   Where the wording leaves the operation open, the trained language model's
   frame decides.

A word that matches nothing is never dropped. "Total revenue for drones" says
that nothing in the data is called "drones"; it does not answer with the total.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from backend.agent.executor.clarify import Clarification, ClarificationNeeded
from backend.agent.text_rules import as_number_literal, normalize_cased
from backend.agent.understanding import lexicon as L
from backend.agent.understanding.table_query import DatasetQuery, display, join_words, singular

_WORD = re.compile(r"\d+(?:\.\d+)?%?|[A-Za-z]+|'[A-Za-z]+|[^\sA-Za-z0-9]")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# How sure the language model must be before it may read an unknown word as "highest" or "lowest".
WORDING_CONFIDENCE = 0.9
_MODEL_EXTREMES = {
    "data.argmax_total": "max",
    "data.argmax_mean": "max",
    "data.argmax_row": "max",
    "data.max": "max",
    "data.argmin_total": "min",
    "data.argmin_mean": "min",
    "data.argmin_row": "min",
    "data.min": "min",
}
NO_SINGLE_FILE = "No single file covers all of that"
Datasets = Dict[str, Dict[str, Any]]
FrameReader = Callable[[], Any]  # returns the language model's Frame for the question, or None


class Unreadable(Exception):
    """The question cannot be read exactly against this data; the message says why, for the user."""

    def __init__(
        self, reason: str, unknown: Sequence[str] = (), about_data: bool = False, concerns_table: Optional[bool] = None
    ):
        super().__init__(reason)
        # False when only a value matched ("president of North Korea"), which may be a coincidence.
        self.concerns_table = about_data if concerns_table is None else concerns_table
        self.reason = reason
        self.unknown = list(unknown)
        # True when the question clearly concerns the table, so the reason is worth showing.
        self.about_data = about_data


@dataclass
class TableReading:
    query: DatasetQuery
    notes: List[str] = field(default_factory=list)


@dataclass
class Term:
    kind: str  # measure | dimension | value | entity | dataset | op | count | group | compare | level | period | word
    start: int
    end: int
    column: Optional[str] = None
    value: Any = None
    grouped: bool = False


def _same(word: str, base: str) -> bool:
    """Equal up to a plural or a possessive typed without its apostrophe."""
    return word == base or singular(word) == base or word == singular(base) or word == base + "s"


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _edits(a: str, b: str) -> int:
    """Damerau-Levenshtein distance (a swap of neighbours is one edit)."""
    previous2: List[int] = []
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            cost = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                cost = min(cost, previous2[j - 2] + 1)
            current.append(cost)
        previous2, previous = previous, current
    return previous[-1]


def _is_typo_of(word: str, target: str) -> bool:
    if len(word) < 4 or len(target) < 5 or word[0] != target[0]:
        return False
    return _edits(word, target) <= (2 if len(target) >= 8 else 1)


class Table:
    """What the reader needs to know about one dataset, prepared for matching."""

    def __init__(self, name: str, meta: Dict[str, Any]):
        self.name = name
        self.columns: List[str] = list(meta.get("columns") or [])
        self.numeric = set(meta.get("numeric_columns") or [])
        self.categories: Dict[str, List[str]] = meta.get("categories") or {}
        self.levels: Dict[str, List[float]] = meta.get("levels") or {}
        self.dates: Dict[str, str] = meta.get("dates") or {}
        self.identifier: Optional[str] = meta.get("identifier")
        self.display = {column: display(column) for column in self.columns}
        self.words = {
            column: re.findall(r"[a-z]+", re.sub(r"\(.*?\)", " ", text)) or re.findall(r"[a-z]+", text)
            for column, text in self.display.items()
        }
        self.id_columns = {c for c in self.numeric if self.words[c] and self.words[c][-1] in L.ID_WORDS}
        self.measures = [c for c in self.columns if c in self.numeric and c not in self.id_columns]
        self.dimensions = [c for c in self.columns if c not in self.numeric and c not in self.dates]
        dataset_words = display(name).split()
        # Nouns for one row: "student", "order" (from order_id), and the dataset's own name.
        nouns = {singular(dataset_words[-1]), singular(" ".join(dataset_words))}
        nouns |= {" ".join(self.words[c][:-1]) for c in self.columns if len(self.words[c]) > 1 and self._is_id(c)}
        if self.identifier:
            nouns.add(self.display[self.identifier])
        if self.person_column():
            nouns |= {"person", "people", "someone"}
        self.nouns = {noun for noun in nouns if noun}
        self.column_phrases = self._phrases()
        self.value_phrases = [
            (column, value, [w.lower() for w in _WORD.findall(value)])
            for column, values in self.categories.items()
            for value in values
        ]
        self.short_values = self._short_values()

    def _short_values(self) -> Dict[str, Tuple[str, str]]:
        """Single words that point at one multi-word value: "bilal" for Bilal Khan, "spare" for Spare Parts."""
        owners: Dict[str, set] = {}
        for column, value, phrase in self.value_phrases:
            for word in set(phrase) if len(phrase) > 1 else ():
                if len(word) >= 3 and word.isalpha():
                    owners.setdefault(word, set()).add((column, value))
        taken = {word for words in self.words.values() for word in words} | {
            phrase[0] for _, _, phrase in self.value_phrases if len(phrase) == 1
        }
        reserved = L.FILLER | L.NEVER_FILLER | L.OPERATION_OF.keys() | L.GROUP_WORDS | L.EXCLUDE_WORDS
        return {w: next(iter(o)) for w, o in owners.items() if len(o) == 1 and w not in taken and w not in reserved}

    def _is_id(self, column: str) -> bool:
        return self.words[column][-1] in L.ID_WORDS

    def _phrases(self) -> List[Tuple[List[str], str]]:
        """Ways to say each column: its full name, then any part of it that no other column shares."""
        phrases = [(words, column) for column, words in self.words.items() if words]
        parts: Dict[Tuple[str, ...], set] = {}
        for column, words in self.words.items():
            if len(words) < 2 or self._is_id(column):
                continue
            for part in {tuple(words[:-1]), tuple(words[1:]), (words[0],), (words[-1],)}:
                if all(w in L.FILLER or w in L.OPERATION_OF or w in L.NEVER_FILLER for w in part):
                    continue
                # "by" alone never means a "Paid By" column.
                if len(part) == 1 and part[0] in L.FILLER | L.OPERATION_OF.keys() | L.GROUP_WORDS | L.EXCLUDE_WORDS:
                    continue
                parts.setdefault(part, set()).add(column)
        full = {tuple(words) for words, _ in phrases}
        phrases += [(list(part), next(iter(c))) for part, c in parts.items() if len(c) == 1 and part not in full]
        return sorted(phrases, key=lambda item: -len(item[0]))

    def is_rate(self, column: str) -> bool:
        """A column whose values are averaged, never added: a rating, a price, a semester number."""
        words = set(self.words[column])
        return bool(words & (L.RATE_WORDS | L.LABEL_WORDS)) and "total" not in words

    def person_column(self) -> Optional[str]:
        named = [c for c in self.dimensions if set(self.words[c]) & L.PERSON_WORDS]
        if self.identifier in named or not named:
            return self.identifier
        return named[0] if len(named) == 1 else None

    def row_label(self) -> Optional[str]:
        """The column that names a row: the text identifier, else an id column such as order_id."""
        if self.identifier:
            return self.identifier
        ids = [c for c in self.columns if self.words[c] and self._is_id(c)]
        return ids[0] if ids else None

    def summary(self) -> str:
        """What can be asked about, in a few words: "units and revenue, for each region or product"."""
        measures = [self.display[c] for c in self.measures] or ["no numbers"]
        groups = [self.display[c] for c in self.categories if c != self.identifier]
        return join_words(measures) + (f", for each {join_words(groups, 'or')}" if groups else "")


# ── Step 1: linking ──────────────────────────────────────────────────────────
class Linked:
    """The question's words, each with a job, for one table."""

    def __init__(self, text: str, table: Table, read_frame: Optional[FrameReader] = None):
        self.table = table
        self.cased = _WORD.findall(normalize_cased(text))
        self.tokens = [t.lower() for t in self.cased]
        self.jobs: List[Optional[Term]] = [None] * len(self.tokens)
        self.terms: List[Term] = []
        self.notes: List[str] = []
        self.k: Optional[int] = None
        self.nth: Optional[int] = None
        self.unknown: List[int] = []
        self._link_names()
        self._link_comparisons()
        self._link_operations()
        self._link_numbers()
        self._link_periods()
        self._link_groups()
        self._link_exclusions()
        self._link_near_misses()
        self._collect_unknown()
        self._ask_the_model(read_frame)

    def fit(self) -> int:
        """How well the table suits "who" and verbs such as "earn", which name no column themselves."""
        words = set(self.tokens)
        kinds = [columns for verbs, columns in L.MEASURE_HINTS if words & verbs]
        named = [set(self.table.words[c]) & columns for columns in kinds for c in self.table.measures]
        # "salary" says it better than "amount", which any file about money has.
        money = max((2 if found - {"amount", "total"} else 1 for found in named if found), default=0)
        return money + bool(words & {"who", "whose"} and self.table.person_column())

    # Helpers
    def free(self, start: int, end: int) -> bool:
        return end <= len(self.tokens) and all(job is None for job in self.jobs[start:end])

    def add(self, kind: str, start: int, end: int, column: Optional[str] = None, value: Any = None) -> Term:
        term = Term(kind, start, end, column, value)
        for index in range(start, end):
            self.jobs[index] = term
        self.terms.append(term)
        return term

    def of(self, *kinds: str) -> List[Term]:
        return sorted((t for t in self.terms if t.kind in kinds), key=lambda t: t.start)

    def _matches(self, start: int, phrase: List[str]) -> bool:
        end = start + len(phrase)
        if not phrase or not self.free(start, end):
            return False
        window = self.tokens[start:end]
        return window[:-1] == phrase[:-1] and _same(window[-1], phrase[-1])

    def _column_term(self, start: int, end: int, column: str) -> Term:
        table = self.table
        kind = "period_column" if column in table.dates else "measure" if column in table.measures else "dimension"
        if column in table.id_columns:
            kind = "entity"
        return self.add(kind, start, end, column)

    # Columns, values, the dataset's name and its row noun
    def _link_names(self) -> None:
        table, size = self.table, len(self.tokens)
        dataset = display(table.name).split()
        for start in range(size):
            if self.jobs[start] is not None:
                continue
            best: Tuple[int, str, Any] = (0, "", None)
            for column, value, phrase in table.value_phrases:
                if len(phrase) > best[0] and self._matches(start, phrase) and self._is_value(start, value, phrase):
                    best = (len(phrase), "value", (column, value))
            for phrase, column in table.column_phrases:
                if len(phrase) > best[0] and self._matches(start, phrase) and not self._is_cue(start, phrase):
                    best = (len(phrase), "column", column)
            named = self._matches(start, dataset) or self._matches(start, [singular(w) for w in dataset])
            follower = self.tokens[start + len(dataset)] if start + len(dataset) < size else ""
            marked = follower in ("dataset", "data", "table", "file", "csv", "sheet", "spreadsheet")
            # In a file called marks.csv with a "marks" column, "marks by subject" means the column.
            own_column = best[1] == "column" and best[2] in table.measures and table.display[best[2]].split() == dataset
            if named and (marked or len(dataset) >= best[0] and best[1] != "value" and not own_column):
                kind = "dataset" if marked else "entity"
                self.add(kind, start, start + len(dataset))
                continue
            if best[0] == 0:
                for noun in table.nouns:
                    phrase = noun.split()
                    if len(phrase) > best[0] and self._matches(start, phrase):
                        best = (len(phrase), "noun", None)
            length, kind, found = best
            if kind == "value":
                self.add("value", start, start + length, *found)
            elif kind == "column" and table.display[found] in table.nouns and found not in table.numeric:
                self.add("entity", start, start + length, found)
            elif kind == "column":
                self._column_term(start, start + length, found)
            elif kind == "noun":
                self.add("entity", start, start + length)

    def _is_cue(self, start: int, phrase: List[str]) -> bool:
        """A column called "total" or "count" gives way to the operation of that name when another measure is named."""
        if len(phrase) > 1 or not (phrase[0] in L.OPERATION_OF or phrase[0] in ("count", "number")):
            return False
        others = [c for c in self.table.measures if self.table.words[c] != phrase]
        return any(self.table.words[c][-1] in {singular(t) for t in self.tokens} | set(self.tokens) for c in others)

    def _is_value(self, start: int, value: str, phrase: List[str]) -> bool:
        """Short codes are easily confused with English ("me", "in"), so they need their own case or a clear place."""
        word = self.tokens[start]
        if len(phrase) > 1 or word not in L.SHORT_ENGLISH:
            return True
        if self.cased[start] == value:
            return True
        before = self.tokens[start - 1] if start else ""
        after = self.tokens[start + 1] if start + 1 < len(self.tokens) else ""
        places = ("in", "of", "from", "for", "about", "and", "or", "vs")
        return before in places and (after in ("", "?") or any(_same(after, noun) for noun in self.table.nouns))

    # "above 90", "between 5 and 10", "75 or more"
    def _link_comparisons(self) -> None:
        for start in range(len(self.tokens)):
            if self.tokens[start] in ("between", "from") and self._range(start):
                continue
            for phrase, symbol in L.COMPARATORS:
                end = start + len(phrase)
                if tuple(self.tokens[start:end]) != phrase or not self.free(start, end):
                    continue
                at = end + (self.tokens[end : end + 1] in (["a"], ["of"], ["rs"]))
                if at < len(self.tokens) and self.jobs[at] is None and _NUMBER.fullmatch(self.tokens[at]):
                    term = self.add("compare", start, at + 1, value=[(symbol, self.tokens[at])])
                    if phrase[0] in L.COMPARED:
                        named = [c for c in self.table.measures if set(self.table.words[c]) & L.COMPARED[phrase[0]]]
                        term.column = named[0] if len(named) == 1 else self._compared_column(term)
                        if term.column is None:  # "older than 30" with no age column stays unread
                            self.terms.remove(term)
                            self.jobs[start : at + 1] = [None] * (at + 1 - start)
                break
        for index, token in enumerate(self.tokens):
            if self.jobs[index] is None and _NUMBER.fullmatch(token):
                tail = tuple(self.tokens[index + 1 : index + 3])
                limit = ""
                if tail in (("or", "more"), ("or", "above"), ("and", "above"), ("or", "higher")):
                    limit = ">="
                elif tail in (("or", "less"), ("or", "below"), ("or", "fewer"), ("and", "below"), ("or", "lower")):
                    limit = "<="
                if limit and self.free(index, index + 3):
                    self.add("compare", index, index + 3, value=[(limit, token)])
        for term in self.of("compare"):
            term.column = term.column or self._compared_column(term)

    def _range(self, start: int) -> bool:
        window = self.tokens[start : start + 4]
        if len(window) < 4 or not self.free(start, start + 4) or window[2] not in ("and", "to"):
            return False
        if not (_NUMBER.fullmatch(window[1]) and _NUMBER.fullmatch(window[3])):
            return False
        low, high = sorted((window[1], window[3]), key=float)
        self.add("compare", start, start + 4, value=[(">=", low), ("<=", high)])
        return True

    def _compared_column(self, term: Term) -> Optional[str]:
        """The measure a comparison is about: just before it, just after it, or the only one named."""
        gap = {"is", "are", "was", "of", "a", "an", "at", "with", "the", "or", "scores", "score", "that"}
        for step, edge in ((-1, term.start - 1), (1, term.end)):
            index = edge
            while 0 <= index < len(self.tokens) and self.jobs[index] is None and self.tokens[index] in gap:
                index += step
            job = self.jobs[index] if 0 <= index < len(self.tokens) else None
            if job is not None and job.kind == "measure":
                job.kind = "compared"
                return job.column
        return None

    def _link_operations(self) -> None:
        for phrase in L.COUNT_PHRASES:
            for start in range(len(self.tokens)):
                end = start + len(phrase)
                if tuple(self.tokens[start:end]) == phrase and self.free(start, end):
                    self.add("count", start, end)
        for index, token in enumerate(self.tokens):
            if self.jobs[index] is None and token in L.OPERATION_OF:
                self.add("op", index, index + 1, value=L.OPERATION_OF[token])
            elif self.jobs[index] is None and token in L.IMPLIED:
                op, words = L.IMPLIED[token]
                named = [c for c in self.table.measures if set(self.table.words[c]) & words]
                if len(named) == 1:
                    self.add("op", index, index + 1, named[0], op)

    def _link_numbers(self) -> None:
        for index, token in enumerate(self.tokens):
            if token in L.ORDINALS and self.jobs[index] is None and self._is_extreme(index + 1):
                self.nth = L.ORDINALS[token]
                self.add("nth", index, index + 1)
            if self.jobs[index] is not None or not _NUMBER.fullmatch(token):
                continue
            near = [i for i in (index - 1, index + 1) if 0 <= i < len(self.tokens)]
            if self.tokens[index + 1 : index + 2] and self.tokens[index + 1] in ("st", "nd", "rd", "th"):
                if self._is_extreme(index + 2) and 1 <= float(token) <= 20:
                    self.nth = int(token)
                    self.add("nth", index, index + 2)
                    continue
                near.append(index + 2)
            level = self._level_near(near, float(token))
            if level or self._numbered(index):
                self.add("level", index, index + 1, level or self._numbered(index), token)
                continue
            if (
                any(self._is_extreme(i) for i in near)
                and float(token).is_integer()
                and 1 <= int(token) <= 100
                and self.k is None
            ):
                self.k = int(token)
                self.add("k", index, index + 1)
                continue
            years = [c for c, values in self.table.levels.items() if float(token) in values and _looks_like_year(token)]
            if len(years) == 1:
                self.add("level", index, index + 1, years[0], token)

    def _numbered(self, index: int) -> Optional[str]:
        """The id column when the number names one row: "order 1005", "order id 1005", "order #1005"."""
        before = [token for token in self.tokens[max(index - 3, 0) : index] if token not in ("#", "no", "number", "id")]
        columns = [c for c in self.table.id_columns if before and self.table.words[c][:-1] == before[-1:]]
        return columns[0] if len(columns) == 1 else None

    def _is_extreme(self, index: int) -> bool:
        job = self.jobs[index] if 0 <= index < len(self.jobs) else None
        return job is not None and job.kind == "op" and job.value in ("max", "min")

    def _level_near(self, near: List[int], number: float) -> Optional[str]:
        for index in near:
            job, token = self.jobs[index], self.tokens[index]
            if job is not None and job.column in self.table.levels and job.kind in ("measure", "level_name", "entity"):
                if number in self.table.levels[job.column]:
                    job.kind = "level_name"
                    return job.column
            elif job is None and len(token) >= 3 and token.isalpha():
                short = [c for c in self.table.levels if self.table.words[c][0].startswith(token)]
                if len(short) == 1 and number in self.table.levels[short[0]]:
                    self.add("level_name", index, index + 1, short[0])
                    return short[0]
        return None

    # Months and years, for tables with a date column
    def _link_periods(self) -> None:
        if len(self.table.dates) != 1:
            return
        column, layout = next(iter(self.table.dates.items()))
        for index, token in enumerate(self.tokens):
            if self.jobs[index] is not None:
                continue
            before = self.tokens[index - 1] if index else ""
            if token in L.MONTHS and (token not in ("may", "mar", "march") or before in ("in", "of", "for", "during")):
                self.add("period", index, index + 1, column, (column, layout, "month", L.MONTHS[token]))
            elif _looks_like_year(token):
                self.add("period", index, index + 1, column, (column, layout, "year", int(token)))
            elif token in ("month", "year") and before in ("by", "per", "each", "every"):
                self.add("period_group", index, index + 1, column, (column, layout, token))
            elif token in ("monthly", "yearly"):
                self.add("period_group", index, index + 1, column, (column, layout, token.removesuffix("ly")))

    def _link_groups(self) -> None:
        """ "by region", "per product", "region wise" mark a dimension to group by."""
        for index, token in enumerate(self.tokens):
            if self.jobs[index] is not None or token not in L.GROUP_WORDS:
                continue
            at = index + 1
            while (
                at < len(self.tokens) and self.jobs[at] is None and self.tokens[at] in ("the", "of", "different", "all")
            ):
                at += 1
            after = self.jobs[at] if at < len(self.tokens) else None
            before = self.jobs[index - 1] if index else None
            if token == "wise" and before is not None and before.kind in ("dimension", "entity"):
                before.grouped = True
            elif after is not None and after.kind in ("dimension", "entity", "measure", "value", "period_group"):
                after.grouped = after.kind in ("dimension", "entity") or after.column in self.table.levels
            else:
                continue
            self.add("group", index, index + 1)

    def _link_exclusions(self) -> None:
        for index, token in enumerate(self.tokens):
            if self.jobs[index] is not None:
                continue
            pair = " ".join(self.tokens[index : index + 2])
            if token not in L.EXCLUDE_WORDS and pair not in (
                "other than",
                "apart from",
                "not from",
                "not in",
                "but not",
            ):
                continue
            end = index + (1 if token in L.EXCLUDE_WORDS else 2)
            following = [t for t in self.of("value") if t.start >= end]
            if following and all(
                self.jobs[i] is None and self.tokens[i] in L.FILLER for i in range(end, following[0].start)
            ):
                for term in following:
                    term.kind = "excluded"
                self.add("exclude", index, end)

    # Typos, synonyms and short forms
    def _link_near_misses(self) -> None:
        for index, token in enumerate(self.tokens):
            if self.jobs[index] is not None or not token.isalpha():
                continue
            if token in L.FILLER or token in L.NEVER_FILLER or len(token) < 3:
                continue
            if self._short_value(index, token) or self._synonym(index, token) or self._short_form(index, token):
                continue
            self._typo(index, token)

    def _short_value(self, index: int, token: str) -> bool:
        found = self.table.short_values.get(token)
        if found is None:
            return False
        self.add("value", index, index + 1, *found)
        self.notes.append(f"'{token}' read as {found[1]}")
        return True

    def _synonym(self, index: int, token: str) -> bool:
        wanted = L.SYNONYMS.get(token) or L.SYNONYMS.get(singular(token)) or frozenset()
        columns = [c for c in self._named_columns() if set(self.table.words[c]) & wanted]
        columns = columns or [
            c for c in self._named_columns() if any(_related(token, w) or _does(token, w) for w in self.table.words[c])
        ]
        if len(columns) != 1:
            return False
        self._column_term(index, index + 1, columns[0])
        if _stem(token) != _stem(self.table.words[columns[0]][-1]):
            self.notes.append(f"'{token}' read as {self.table.display[columns[0]]}")
        return True

    def _named_columns(self) -> List[str]:
        return self.table.measures + self.table.dimensions

    def _short_form(self, index: int, token: str) -> bool:
        """ "sem" for semester, "rev" for revenue: the start of exactly one column name."""
        columns = [
            c
            for c in self._named_columns()
            if any(w.startswith(token) and len(w) > len(token) for w in self.table.words[c])
        ]
        if len(columns) != 1 or token in L.english_words() and len(token) > 4:
            return False
        if self.tokens[max(index - 1, 0)] == "how":  # "how far" is not short for a fare
            return False
        self._column_term(index, index + 1, columns[0])
        self.notes.append(f"'{token}' read as {self.table.display[columns[0]]}")
        return True

    def _typo(self, index: int, token: str) -> bool:
        """Correct a misspelling, but only of a word that is not itself an English word ("store" is not "score")."""
        known = L.english_words()
        if not known or token in known:
            return False
        table = self.table
        targets: Dict[str, Tuple[str, Any]] = {
            word: ("op", op) for word, op in L.OPERATION_OF.items() if word.isalpha()
        }
        for column in self._named_columns():
            for word in table.words[column]:
                if word not in L.FILLER:
                    targets[word] = ("column", column)
        targets.update({phrase[0]: ("value", (c, v)) for c, v, phrase in table.value_phrases if len(phrase) == 1})
        targets.update(dict.fromkeys(table.nouns, ("noun", None)))
        close = [target for target in targets if _is_typo_of(token, target) or _is_typo_of(singular(token), target)]
        if not close:
            return False
        close.sort(key=lambda target: _edits(token, target))
        if len(close) > 1 and _edits(token, close[0]) == _edits(token, close[1]):
            return False
        kind, found = targets[close[0]]
        if kind == "op":
            self.add("op", index, index + 1, value=found)
            return True
        if kind == "column":
            self._column_term(index, index + 1, found)
        elif kind == "value":
            self.add("value", index, index + 1, *found)
        else:
            self.add("entity", index, index + 1)
        self.notes.append(f"'{token}' read as {found[1] if kind == 'value' else close[0]}")
        return True

    def _collect_unknown(self) -> None:
        for index, token in enumerate(self.tokens):
            if self._is_worth(index):
                self.unknown.append(index)
                continue
            if self.jobs[index] is not None or token in L.FILLER and not _NUMBER.fullmatch(token):
                continue
            if token.startswith("'") and token in ("'s", "'re", "'ve", "'d", "'ll", "'m"):
                continue
            after = self.jobs[index + 1] if index + 1 < len(self.jobs) else None
            if token == "about" and after is not None and after.kind == "value":  # "tell me about Diya"
                continue
            if token == "#" and after is not None and after.kind == "level":  # "order #1005"
                continue
            self.unknown.append(index)

    def _is_worth(self, index: int) -> bool:
        """ "Stock value" is the stock times its price, which is not the stock."""
        before = self.jobs[index - 1] if index else None
        if self.jobs[index] is not None or before is None or before.kind != "measure":
            return False
        quantity = set(self.table.words[str(before.column)]) & L.QUANTITY
        return self.tokens[index] in ("value", "worth") and bool(quantity)

    def _ask_the_model(self, read_frame: Optional[FrameReader]) -> None:
        """Let the language model read one unknown word as the operation ("which branch is *struggling*").

        Only when nothing else in the question names an operation, so the word
        cannot be a restriction the model overlooked ("how many students failed").
        """
        if read_frame is None or len(self.unknown) != 1 or self.of("op", "count") or not self.of("measure"):
            return
        frame = read_frame()
        if frame is None or frame.confidence < WORDING_CONFIDENCE:
            return
        index = self.unknown[0]
        word = self.tokens[index]
        named = {w for span in frame.spans for w in frame.words[span.start : span.end]}
        operation = _MODEL_EXTREMES.get(frame.frame)
        if operation is None or word in named or word in L.NEVER_FILLER or word in L.MONTHS:
            return
        if not word.isalpha() or not self.cased[index].islower() or word not in L.english_words():
            return
        self.unknown = []
        self.add("op", index, index + 1, value=operation)
        self.notes.append(f"'{word}' read as {'highest' if operation == 'max' else 'lowest'}")

    def unknown_words(self) -> List[str]:
        """Unknown words, neighbours joined: ["civil"], ["service bots"]."""
        runs: List[List[int]] = []
        for index in self.unknown:
            if runs and index == runs[-1][-1] + 1:
                runs[-1].append(index)
            else:
                runs.append([index])
        return [" ".join(self.cased[i] for i in run) for run in runs]


def _looks_like_year(token: str) -> bool:
    return bool(re.fullmatch(r"(?:19|20)\d{2}", token))


def _related(word: str, other: str) -> bool:
    """The same root: "rated" and "rating"."""
    return len(word) >= 5 and len(other) >= 5 and len(_stem(word)) >= 3 and _stem(word) == _stem(other)


def _does(word: str, noun: str) -> bool:
    """The verb of a doer: "supplies" and "supplier", "directed" and "director"."""
    doer = re.fullmatch(r"([a-z]{3,}?)(?:ier|er|or)", noun)
    verb = re.fullmatch(r"([a-z]{3,}?)(?:ies|ied|es|ed|s|y)?", word)
    return bool(doer and verb and doer.group(1) == verb.group(1) and word != noun)


# ── Step 2: interpretation ───────────────────────────────────────────────────
class Interpreter:
    def __init__(self, linked: Linked, continuations: Sequence[str] = ()):
        self.linked = linked
        self.table = linked.table
        self.notes = list(linked.notes)
        self.continuations = list(continuations)
        self.ops = [t.value for t in linked.of("op")]
        self.count = bool(linked.of("count"))
        self.implied = next((t.column for t in linked.of("op") if t.column), None)
        self.words = set(linked.tokens) | {singular(token) for token in linked.tokens}
        self.who = bool(self.words & {"who", "whose", "whom"})
        self.which = self.who or "which" in self.words

    def query(self) -> DatasetQuery:
        linked, table = self.linked, self.table
        measures = [t.column for t in linked.of("measure")]
        measures = list(dict.fromkeys(m for m in measures if m)) or ([self.implied] if self.implied else [])
        filters: Dict[str, List[str]] = {}
        for term in linked.of("value"):
            values = filters.setdefault(str(term.column), [])
            if term.value not in values:
                values.append(term.value)
        excluded: Dict[str, List[str]] = {}
        for term in linked.of("excluded"):
            excluded.setdefault(str(term.column), []).append(term.value)
        equalities = [(t.column, t.value) for t in linked.of("level")]
        # "who joined in 2023": the column is already used up by the filter.
        measures = [m for m in measures if m not in {column for column, _ in equalities}]
        dims = [t for t in linked.of("dimension") if t.grouped or str(t.column) not in filters]
        # A named level column with no number ("by semester") is something to group by.
        level_groups = [t for t in linked.of("measure") if t.grouped and t.column in table.levels]
        if level_groups and (len(measures) > 1 or self.count):
            dims += level_groups
            measures = [m for m in measures if m not in {t.column for t in level_groups}]
        entities = linked.of("entity")
        # "Stock by item" with one row per item wants every item's stock, not the average of them.
        by_name = [t for t in entities if t.grouped and self._each_row(t)]
        if by_name and not dims and not self.count and set(self.ops) <= {"sum"}:
            dims = [replace(t, column=table.row_label()) for t in by_name]
            entities = [t for t in entities if t not in by_name]
        # "the booking with the highest price" asks which one; "the highest price in bookings" does not.
        self.names_row = any(not self._after_preposition(t) for t in entities)
        if len(measures) > 1:
            raise Unreadable(
                f"That names more than one number ({', '.join(table.display[str(m)] for m in measures)}). Ask for one at a time.",
                about_data=True,
            )
        self.best_in: Optional[str] = None
        columns = list(dict.fromkeys(t.column for t in dims))
        grouped = list(dict.fromkeys(t.column for t in dims if t.grouped))
        if len(columns) == 2 and len(grouped) == 1 and {"max", "min"} & set(self.ops):
            self.best_in = grouped[0]  # "which product sold the most in each region"
            dims = [t for t in dims if t.column != self.best_in]
        elif len(columns) > 1 and not (len(columns) == 2 and table.row_label() in columns and not grouped):
            names = ", ".join(dict.fromkeys(table.display[str(t.column)] for t in dims))
            raise Unreadable(f"That groups by more than one thing ({names}). Ask for one at a time.", about_data=True)
        self.measure = measures[0] if measures else None
        # "What room type did Anita book": the booking is the row itself, not a second thing to group by.
        if len(columns) == 2:
            dims = [t for t in dims if t.column != table.row_label()] or dims
        self.dim = dims[0].column if dims else None
        self.dim_grouped = bool(dims and dims[0].grouped)
        self.entity = any(not self._means_an_amount(t) for t in entities) or table.row_label() in columns
        per_row = any(t.grouped for t in entities)
        self.base: Dict[str, Any] = {
            "dataset": table.name,
            "filters": filters,
            "excluded": excluded,
            "equalities": equalities,
            "comparisons": self._comparisons(),
            "periods": [t.value for t in linked.of("period")],
            "continuations": self.continuations,
        }
        self.narrowed = any(self.base[key] for key in ("filters", "excluded", "equalities", "comparisons", "periods"))
        period_groups = linked.of("period_group")
        self.base["period_group"] = period_groups[0].value if period_groups else None

        maximum, minimum = "max" in self.ops, "min" in self.ops
        if maximum and minimum:
            raise Unreadable("That asks for both the highest and the lowest. Ask for one at a time.", about_data=True)
        extreme = "max" if maximum else "min" if minimum else None
        first = linked.tokens[0]
        if first == "where" and self.dim is None and extreme:
            self.dim = self._place_column()  # "where did we sell the most"
        if "when" in self.words and self.dim is None and (extreme or not (self.measure or self.ops or self.count)):
            self.dim = self._date_column()
            if extreme is None and self.narrowed:
                return DatasetQuery(op="unique", group=self.dim, **self.base)
        reduction = self._reduction()
        if "distinct" in self.ops and (self.measure or reduction or extreme):
            raise Unreadable("I cannot combine 'different' with another calculation.", about_data=True)
        if self.count and reduction and extreme is None:
            # "average number of units" is about the units; "average number of orders" is an average of counts.
            if self.measure is None and reduction != "sum":
                raise Unreadable("I can count rows or average a number, but not average a count yet.", about_data=True)
            self.count = self.measure is None
        several = [column for column, values in filters.items() if len(values) > 1]
        if "share" in self.ops:
            return self._share()
        if several and extreme is None or "compare" in self.ops:
            return self._compare(several)
        if extreme:
            return self._extreme(extreme)
        if self.count:
            return self._count(entities)
        if first == "where" and self.dim is None and self.narrowed and not self.measure:
            return DatasetQuery(op="unique", group=self._place_column(), **self.base)
        if self._asks_for_names() or self._asks_what_they_did():
            return self._names()
        if "distinct" in self.ops and self.dim:
            return DatasetQuery(op="unique", group=self.dim, **self.base)
        if self.measure or self._reduction() or self.dim_grouped or self.base["period_group"]:
            return self._aggregate(per_row)
        if self.dim:
            return DatasetQuery(op="unique", group=self.dim, **self.base)
        if self.narrowed and self._hint():
            return self._aggregate(per_row)
        asks_whether = first in ("is", "are", "was", "were", "do", "does", "did", "has", "have")
        if self._names_one_row() and not (asks_whether and len(filters) > 1):
            return DatasetQuery(op="record", **self.base)
        if self.narrowed and asks_whether:
            return self._count(entities)  # "is dev patel in goa": how many rows say so
        if self.narrowed:
            return self._aggregate(per_row)  # asks which number is meant
        raise Unreadable("That does not say what to work out from the data.")

    # Parts
    def _each_row(self, term: Term) -> bool:
        """ "Stock per item" and "nights by booking" go through the rows; "nights per booking" is an average."""
        label = self.table.row_label()
        named = term.column is not None and term.column == self.table.identifier
        return label is not None and (named or term.start > 0 and self.linked.tokens[term.start - 1] == "by")

    def _after_preposition(self, term: Term) -> bool:
        index = term.start - 1
        while index >= 0 and self.linked.tokens[index] in ("the", "my", "our", "all", "any", "these", "those"):
            index -= 1
        return index >= 0 and self.linked.tokens[index] in (
            "in",
            "of",
            "from",
            "for",
            "among",
            "amongst",
            "across",
            "on",
            "at",
        )

    def _means_an_amount(self, term: Term) -> bool:
        """ "sales by region" is about the money, "how many sales" and "which sales" are about the rows."""
        words, before = self.linked.tokens[term.start : term.end], self.linked.tokens[: term.start]
        if self.count or "list" in before or before[-1:] == ["which"] or self.linked.of("compare"):
            return False
        return len(words) == 1 and words[0] in L.MONEY_IN | L.MONEY_OUT | L.SCORE

    def _date_column(self) -> str:
        named = [str(t.column) for t in self.linked.of("period_column")] or list(self.table.dates)
        if len(set(named)) != 1:
            why = "has more than one date" if named else "has no dates"
            raise Unreadable(f"{self.table.name} {why}, so I cannot say when.", about_data=True)
        return named[0]

    def _place_column(self) -> str:
        places = [c for c in self.table.dimensions if set(self.table.words[c]) & L.PLACE_WORDS]
        if len(places) != 1:
            raise Unreadable(f"{self.table.name} does not say where, as far as I can tell.", about_data=True)
        return places[0]

    def _asks_what_they_did(self) -> bool:
        """ "What does Kraft supply", "what did Anita book": the rows that have the named value."""
        tokens = self.linked.tokens
        asks = len(tokens) > 1 and tokens[0] == "what" and tokens[1] in ("do", "does", "did")
        return asks and self.narrowed and not (self.measure or self.ops or self.dim) and not self._names_one_row()

    def _names_one_row(self) -> bool:
        identifier = self.table.identifier
        return identifier is not None and len(self.base["filters"].get(identifier, [])) == 1

    def _numbers_one_row(self) -> bool:
        return any(column == self.table.row_label() for column, _ in self.base["equalities"])

    def _comparisons(self) -> List[tuple]:
        result = []
        for term in self.linked.of("compare"):
            column = term.column or self._only_measure() or self._ask_measure("compare", " by ")
            result += [(column, symbol, number) for symbol, number in term.value]
        return result

    def _only_measure(self) -> Optional[str]:
        candidates = [c for c in self.table.measures if not self._is_label_like(c)]
        return self._hint() or (candidates[0] if len(candidates) == 1 else None)

    def _is_label_like(self, column: str) -> bool:
        """ "semester" or "year": a number that labels rows instead of measuring them."""
        return bool(set(self.table.words[column]) & L.LABEL_WORDS)

    def _hint(self) -> Optional[str]:
        """The one column the question's verb points at: "how much did north *make*" -> revenue."""
        for verbs, kinds in L.MEASURE_HINTS:
            if self.words & verbs:
                named = [c for c in self.table.measures if set(self.table.words[c]) & kinds]
                if len(named) == 1:
                    return named[0]
        return None

    def _measure_or_default(self) -> str:
        if self.measure:
            return self.measure
        chosen = self._only_measure()
        if chosen:
            self.measure = chosen
            return chosen
        return self._ask_measure("answer", " by ")

    def _ask_measure(self, purpose: str, glue: str) -> str:
        table = self.table
        options = [table.display[c] for c in table.measures if not self._is_label_like(c)][:6]
        if not options:
            raise Unreadable(f"{table.name} has no number to work with.", about_data=True)
        raise ClarificationNeeded(
            Clarification(
                f"Which number should I use from {table.name}?",
                options,
                "measure",
                {option: ("", f"{glue}{option}") for option in options},
            )
        )

    def _reduction(self) -> Optional[str]:
        named = [op for op in ("mean", "median", "sum") if op in self.ops]
        if len(named) > 1:
            raise Unreadable(f"That asks for {' and '.join(named)} at once. Ask for one at a time.", about_data=True)
        return named[0] if named else None

    def _default_reduction(self, column: str) -> str:
        return "mean" if self.table.is_rate(column) else "sum"

    # Question shapes
    def _share(self) -> DatasetQuery:
        measure = self.measure
        if measure is None and not self.count and not self.entity:
            measure = self._measure_or_default()
        if measure is not None and self.table.is_rate(measure):
            raise Unreadable(f"A share of {self.table.display[measure]} does not add up to a whole.", about_data=True)
        if not self.narrowed and self.dim is None:
            raise Unreadable("That asks for a share, but not whose share.", about_data=True)
        group = None if self.narrowed and not self.dim_grouped else self.dim
        return DatasetQuery(op="share", target=measure, group=group, **self.base)

    def _compare(self, several: List[str]) -> DatasetQuery:
        if len(several) > 1 or self.dim and several and self.dim != several[0]:
            raise Unreadable("That compares more than one thing. Ask for one comparison at a time.", about_data=True)
        group = several[0] if several else self.dim
        if group is None:
            raise Unreadable("That asks for a comparison, but I could not tell what to compare.", about_data=True)
        if self.count and self.measure is None or self.measure is None and self.entity and not self._reduction():
            return DatasetQuery(op="count", group=group, **self.base)
        target = self._measure_or_default()
        if "difference" in self.linked.tokens and not (several and len(self.base["filters"][group]) == 2):
            raise Unreadable("A difference needs exactly two things to compare.", about_data=True)
        return DatasetQuery(
            op=self._reduction() or self._default_reduction(target),
            target=target,
            group=group,
            difference="difference" in self.linked.tokens,
            **self.base,
        )

    def _extreme(self, extreme: str) -> DatasetQuery:
        table, reduction = self.table, self._reduction()
        k = self.linked.k
        if self.dim_grouped and (self.which or self.names_row) and not k:
            self.best_in = self.dim  # "top student in each branch"
            self.dim = (table.person_column() if self.who else None) or table.row_label()
        if self.words & L.POPULAR and self.measure is None:
            sold = [c for c in table.measures if set(table.words[c]) & L.SOLD]
            self.measure, self.entity = (sold[0], self.entity) if len(sold) == 1 else (None, True)
        if self.best_in:
            if k or reduction or self.linked.nth or self.dim is None or self.base["period_group"]:
                raise Unreadable("I can only name the single best one in each group.", about_data=True)
            rows_themselves = self.dim == table.row_label()
            counting = not rows_themselves and self.measure is None and self.entity and not self._hint()
            target = None if counting else self._measure_or_default()
            if target:
                self._check_direction(target)
            reducer = "count" if target is None else extreme if rows_themselves else self._default_reduction(target)
            return DatasetQuery(
                op=extreme, target=target, label=self.dim, group=self.best_in, reducer=reducer, **self.base
            )
        if self.dim_grouped or self.base["period_group"]:
            # "highest revenue per region": one value for each group.
            if self.which or k or reduction:
                raise Unreadable(
                    "That asks for a best within each group, which I cannot work out yet.", about_data=True
                )
            return DatasetQuery(op=extreme, target=self._measure_or_default(), group=self.dim, **self.base)
        label, one_row_each = self.dim, False
        if label is None and (self.which or self.names_row or k):
            label = (table.person_column() if self.who else None) or table.row_label()
            if label is None:
                raise Unreadable(
                    f"No column of {table.name} names its rows, so I cannot say which one.", about_data=True
                )
            one_row_each = label == table.row_label()
        # "which region has the most orders" counts rows; "which order has the most units" does not.
        nothing_measured = self.measure is None and self._hint() is None
        if label is not None and not one_row_each and (self.count or self.entity and nothing_measured):
            return self._ranked(extreme, None, label, "count", k)
        target = self._measure_or_default()
        self._check_direction(target)
        if label is None:
            if reduction:
                raise Unreadable(
                    f"That asks for the {extreme} of an average or total, but not across what (for example, by "
                    f"{table.display[table.dimensions[0]] if table.dimensions else 'group'}).",
                    about_data=True,
                )
            return DatasetQuery(op=extreme, target=target, nth=self.linked.nth, **self.base)
        # "When was the longest stay" is about one row, "when did we sell the most" about a day's total.
        one_row_each = one_row_each or label in table.dates and not self.words & {"most", "least"}
        reducer = reduction or (extreme if one_row_each else self._default_reduction(target))
        return self._ranked(extreme, target, label, reducer, k)

    def _ranked(self, extreme: str, target: Optional[str], label: str, reducer: str, k: Optional[int]) -> DatasetQuery:
        if self.continuations:
            raise Unreadable(
                "I can name the best one, but not calculate further with it in the same step.", about_data=True
            )
        if k:
            return DatasetQuery(
                op="top_k", target=target, label=label, reducer=reducer, k=k, descending=extreme == "max", **self.base
            )
        return DatasetQuery(op=extreme, target=target, label=label, reducer=reducer, nth=self.linked.nth, **self.base)

    def _check_direction(self, column: str) -> None:
        """The "best" price is the lowest to a buyer and the highest to a seller: ask."""
        words = [w for w in self.linked.tokens if w in L.SUBJECTIVE]
        if words and set(self.table.words[column]) & L.LOWER_IS_BETTER:
            word, name = words[0], self.table.display[column]
            raise ClarificationNeeded(
                Clarification(
                    f"By '{word}' {name}, do you mean the highest or the lowest?",
                    ["highest", "lowest"],
                    "direction",
                    {"highest": (word, "highest"), "lowest": (word, "lowest")},
                )
            )

    def _count(self, entities: List[Term]) -> DatasetQuery:
        if "distinct" in self.ops and self.dim:
            return DatasetQuery(op="distinct_count", group=self.dim, **self.base)
        if self.measure and set(self.table.words[self.measure]) & (L.MONEY_IN | L.MONEY_OUT):
            return DatasetQuery(op="count", group=self.dim, **self.base)  # "how many payments": rows, not money
        if self.measure is None and not entities and self.dim is None:
            # "How many pencils": the number in stock, not the one row about pencils.
            amounts = [
                c for c in self.table.measures if set(self.table.words[c]) & L.QUANTITY and not self.table.is_rate(c)
            ]
            if self._names_one_row() and len(amounts) == 1:
                return DatasetQuery(op=None, target=amounts[0], **self.base)
            if self._hint() in amounts:
                return DatasetQuery(op="sum", target=self._hint(), **self.base)  # "how many did we sell"
        after = min((t.end for t in self.linked.of("count")), default=0)
        following = next(
            (t for t in sorted(self.linked.terms, key=lambda t: t.start) if t.start >= after and t.kind != "op"), None
        )
        if (
            self.measure
            and following is not None
            and following.kind == "measure"
            and not self.table.is_rate(self.measure)
        ):
            return DatasetQuery(op="sum", target=self.measure, group=self.dim, **self.base)  # "how many units"
        if self.measure and self.measure not in self.table.levels:
            if self._hint() == self.measure or not self.table.is_rate(self.measure):
                return DatasetQuery(op="sum", target=self.measure, group=self.dim, **self.base)
            raise Unreadable(
                f"I am not sure what to count about {self.table.display[self.measure]}. Try 'above' or 'below' a number.",
                about_data=True,
            )
        if (
            self.dim
            and not self.dim_grouped
            and not entities
            and following is not None
            and following.column == self.dim
        ):
            return DatasetQuery(op="distinct_count", group=self.dim, **self.base)
        return DatasetQuery(op="count", group=self.dim, **self.base)

    def _asks_for_names(self) -> bool:
        """ "students with cgpa above 9", "movies from 2022", "who has attendance below 80", "salary above 50000"."""
        if self.measure or self._reduction() or self.dim_grouped or not self.narrowed or self.ops:
            return False
        if self.base["period_group"]:
            return False
        if self.dim is None and self._numbers_one_row():
            return False  # "order 1005" already names its row
        if self.who or self.entity or self.which and self.dim is not None:
            return True
        return bool(self.base["comparisons"]) and self.dim is None and self.table.row_label() is not None

    def _names(self) -> DatasetQuery:
        label = self.dim or (self.table.person_column() if self.who else None) or self.table.row_label()
        if label is None:
            raise Unreadable(
                f"No column of {self.table.name} names its rows, so I cannot list them. You can ask how many there are.",
                about_data=True,
            )
        return DatasetQuery(op="list", label=label, **self.base)

    def _aggregate(self, per_row: bool) -> DatasetQuery:
        table, reduction = self.table, self._reduction()
        if (
            self.measure is None
            and reduction is None
            and self.entity
            and not self._hint()
            and not self._numbers_one_row()
        ):
            return DatasetQuery(op="count", group=self.dim, **self.base)  # "orders per region"
        target = self._measure_or_default()
        grouping = self.dim is not None or self.base["period_group"] is not None
        if reduction is None:
            if self._names_one_row() and not grouping:
                return DatasetQuery(op=None, target=target, **self.base)
            reduction = "mean" if per_row else self._default_reduction(target)
        elif reduction == "sum" and table.is_rate(target) and self.notes:
            raise Unreadable(
                f"Adding up {table.display[target]} values would not mean much. Try the average.", about_data=True
            )
        return DatasetQuery(op=reduction, target=target, group=self.dim, **self.base)


# ── Entry point ──────────────────────────────────────────────────────────────
def read_table_question(
    text: str,
    datasets: Datasets,
    read_frame: Optional[FrameReader] = None,
    continuations: Sequence[str] = (),
    preferred: Optional[str] = None,
) -> TableReading:
    """The calculation a question asks for, or ``Unreadable`` / ``ClarificationNeeded``.

    ``text`` is one clause; ``read_frame`` gets the language model's reading of
    it when needed; ``preferred`` is the table the conversation is already about.
    """
    if not datasets:
        raise Unreadable("No data file has been uploaded.")
    linked = _choose(text, datasets, read_frame, preferred)
    unknown = linked.unknown_words()
    if unknown:
        _ask_about_unknown(linked, unknown, text)
        table = linked.table
        words = " and ".join(f"'{word}'" for word in unknown)
        missing = f"I could not find {words} in {table.name}."
        if all(word in L.MONTHS for word in unknown) and not table.dates:
            missing = f"There are no dates in {table.name}, so I cannot pick out {words}."
        raise Unreadable(
            f"{missing} You can ask about {table.summary()}.",
            unknown,
            about_data=_touches(linked),
            concerns_table=bool(linked.of("measure", "dimension", "entity", "dataset", "compared")),
        )
    interpreter = Interpreter(linked, continuations)
    query = interpreter.query()
    if linked.nth and query.nth is None:
        raise Unreadable("I can only place things by highest or lowest.", about_data=True)
    query.equalities = [(column, as_number_literal(float(number))) for column, number in query.equalities]
    return TableReading(query, list(dict.fromkeys(interpreter.notes)))


def _touches(linked: Linked) -> bool:
    return bool(linked.of("measure", "value", "dimension", "entity", "dataset", "compared", "level"))


def _choose(text: str, datasets: Datasets, read_frame: Optional[FrameReader], preferred: Optional[str]) -> Linked:
    """The table the question is about: named, or the only one that explains the most words."""
    readings = [Linked(text, Table(name, meta), read_frame) for name, meta in datasets.items()]
    named = [r for r in readings if r.of("dataset")]
    if len(named) == 1:
        return named[0]
    pool = named or readings

    def rank(reading: Linked) -> Tuple[int, int, int]:
        links = reading.of("measure", "compared", "dimension", "value", "level", "entity", "period", "excluded")
        return len(reading.unknown), -len(links), len(reading.notes)

    pool = sorted(pool, key=rank)
    if len(pool) == 1 or rank(pool[0]) < rank(pool[1]) and _touches(pool[0]):
        return pool[0]
    tied = [r for r in pool if rank(r) == rank(pool[0])]
    about = [r for r in tied if r.table.name == preferred]
    if about:
        return about[0]
    fits = [r.fit() for r in tied]
    if max(fits) > 0 and fits.count(max(fits)) == 1:
        return tied[fits.index(max(fits))]
    if not _touches(pool[0]) and not pool[0].of("op", "count"):
        raise Unreadable("That does not mention anything in your data files.", pool[0].unknown_words())
    if pool[0].unknown:
        missing = "; ".join(f"{r.table.name} has no {join_words(r.unknown_words(), 'or')}" for r in tied[:3])
        # A word problem ("150 pages in 5 days") matches no file, and saying so would explain nothing.
        on_topic = _touches(pool[0]) or not any(re.search(r"\d", word) for word in pool[0].unknown_words())
        raise Unreadable(f"{NO_SINGLE_FILE}: {missing}.", pool[0].unknown_words(), about_data=on_topic)
    options = [r.table.name for r in tied][:6]
    raise ClarificationNeeded(
        Clarification(
            "Which file do you mean?",
            options,
            "dataset",
            {option: ("", f" in the {display(option)} data") for option in options},
        )
    )


def _ask_about_unknown(linked: Linked, unknown: List[str], text: str) -> None:
    """One question that would settle an unknown word: a near spelling, or a value of the column it sits next to."""
    if len(unknown) != 1 or " " in unknown[0] or not unknown[0].isalpha():
        return
    word, index, table = unknown[0], linked.unknown[0], linked.table
    lowered = word.lower()
    if lowered in L.NEVER_FILLER or lowered.endswith("est") or not _touches(linked) and not linked.of("op", "count"):
        return
    names: Dict[str, str] = {}
    for column in table.measures + table.dimensions:
        for name in table.words[column]:
            if name not in L.FILLER and len(name) > 3:
                names[name] = table.display[column]
    values = {value.lower(): value for _, value, phrase in table.value_phrases if len(phrase) == 1 and len(value) > 3}
    close = difflib.get_close_matches(lowered, [*names, *values], n=1, cutoff=0.8) if len(lowered) >= 4 else []
    if close:
        found = values.get(close[0]) or names[close[0]]
        kind = "value" if close[0] in values else "column"
        raise ClarificationNeeded(
            Clarification(
                f"There is nothing called '{word}' in {table.name}. Did you mean '{found}'?",
                [found],
                kind,
                {found: (word, found)},
            )
        )
    for neighbour in (index + 1, index - 1):
        job = linked.jobs[neighbour] if 0 <= neighbour < len(linked.jobs) else None
        if job is None or job.kind != "dimension" or job.grouped:
            continue
        options = sorted(table.categories.get(str(job.column), []))
        if 1 < len(options) <= 12:
            column = table.display[str(job.column)]
            raise ClarificationNeeded(
                Clarification(
                    f"There is no {column} called '{word}' in {table.name}. Which {column} did you mean?",
                    options,
                    "value",
                    {option: (word, option) for option in options},
                )
            )
