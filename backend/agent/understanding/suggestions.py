"""Questions the user could ask next, built from their own files.

Every suggestion is checked with the same code that would answer it, so a
suggestion never leads to "I could not find that".
"""

from __future__ import annotations

from itertools import chain, zip_longest
from typing import Any, Dict, List, Optional

from backend.agent.understanding import dialogue
from backend.agent.understanding.router import understand
from backend.agent.understanding.table_query import DatasetQuery, display, plural
from backend.agent.understanding.table_question import Table

LIMIT = 4
Datasets = Dict[str, Dict[str, Any]]


def _groups(table: Table) -> List[str]:
    """Columns worth grouping by: a few different values, not one per row."""
    return [c for c in table.dimensions if c != table.identifier and 1 < len(table.categories.get(c, [])) <= 12]


def table_questions(name: str, meta: Dict[str, Any]) -> List[str]:
    table = Table(name, meta)
    groups = _groups(table)
    questions: List[str] = []
    main = sorted((c for c in table.measures if not _is_label(table, c)), key=lambda c: table.columns.index(c))
    for column in reversed(main):  # the last number in a file is usually the one that matters (revenue, amount, score)
        measure = table.display[column]
        reducer = "average" if table.is_rate(column) else "total"
        if groups:
            questions.append(f"{reducer} {measure} by {table.display[groups[0]]}".capitalize())
            questions.append(f"Which {table.display[groups[-1]]} has the highest {measure}?")
        if table.identifier:
            questions.append(f"Top 3 {plural(table.display[table.identifier])} by {measure}")
    if groups:
        value = table.categories[groups[0]][0]
        questions.append(f"How many {display(name)} are in {value}?")
    return [q for q in questions if understand(q, {name: meta}).exact]


def _is_label(table: Table, column: str) -> bool:
    from backend.agent.understanding.lexicon import LABEL_WORDS

    return bool(set(table.words[column]) & LABEL_WORDS)


def follow_ups(last: Dict[str, Any], datasets: Datasets) -> List[str]:
    """Short continuations of the last table question ("What about South?", "By product")."""
    query = DatasetQuery.from_dict(last)
    if query.dataset not in datasets:
        return []
    table = Table(query.dataset, datasets[query.dataset])
    options: List[str] = []
    groups = _groups(table)
    for column, values in query.filters.items():
        other = [v for v in table.categories.get(column, []) if v not in values]
        options += [f"What about {value}?" for value in other[:1]]
    if query.narrowed and query.op in ("sum", "mean", "median", "max", "min", "count"):
        options.append("And overall?")
    if query.group and not query.label:
        options.append(f"Which {table.display[query.group]} is the highest?")
    if query.label:
        options += ["And the lowest?" if query.op == "max" else "And the highest?", "Top 3?"]
    if query.op == "count" and not query.group:
        options.append("Who are they?" if table.person_column() else "List them")
    options += [
        f"By {table.display[c]}" for c in groups if c not in (query.group, query.label) and c not in query.filters
    ]
    others = [c for c in table.measures if c != query.target and not _is_label(table, c)]
    options += [f"What about {table.display[c]}?" for c in others[:1] if query.target]
    context = {"query": last}
    return [option for option in options if dialogue.resolve(option, context, datasets) is not None]


def suggest(
    datasets: Datasets,
    documents: Any = None,
    last: Optional[Dict[str, Any]] = None,
    asked: str = "",
    limit: int = LIMIT,
) -> List[str]:
    """A few things to ask: continuations of the last answer first, then questions about the user's files."""
    about = (last or {}).get("about")
    found: List[str] = []
    if last and about == "table" and last.get("query"):
        found = follow_ups(last["query"], datasets)
    elif last and about == "document" and documents is not None:
        found = documents.example_questions(last.get("document"))
    if len(found) < 2:
        sources = [table_questions(name, meta) for name, meta in datasets.items()]
        if documents is not None:
            sources.append(documents.example_questions())
        mixed = [q for q in chain.from_iterable(zip_longest(*sources)) if q]
        found += mixed
    return [q for q in dict.fromkeys(found) if q.lower().strip("?. ") != asked.lower().strip("?. ")][:limit]
