"""Frame and tag inventory shared by the data generator, the models, and the compiler.

A frame is ``intent.operation``. Numbers are not tagged: the compiler extracts
them deterministically in textual order, and operations whose result depends on
order come in both directions (``arith.div`` is first / second, ``arith.div_rev``
is second / first). Slot tags mark the words the compiler must link to a dataset:

* TARGET: the measure being aggregated ("revenue", "salary")
* GROUP:  the dimension to group by or to name in the answer ("region", "who")
* VALUE:  a category value used as a filter ("North", "CSE")
* COND:   a condition, with its column when there is one ("above 90",
          "attendance above 90", "semester 5", "even", "between 20 and 40")
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

FRAMES: List[str] = [
    # Arithmetic on the numbers in the text (word problems included).
    "arith.add",
    "arith.mul",
    "arith.sub",  # first - second
    "arith.sub_rev",  # second - first
    "arith.div",  # first / second
    "arith.div_rev",  # second / first
    "arith.pct_of",  # p% of base (p is the number marked with % or "percent")
    "arith.pct_increase",
    "arith.pct_decrease",
    "arith.ratio_pct",  # first as a percentage of second
    "arith.ratio_pct_rev",  # second as a percentage of first
    "arith.pct_change",  # change from first to second, as a percentage of first
    "arith.pct_base",  # the whole, from a part and its percentage ("30 is 20% of what")
    "arith.pow",
    "arith.sqrt",
    "arith.square",
    # Statistics over an inline list of numbers.
    "list.mean",
    "list.median",
    "list.sum",
    "list.max",
    "list.min",
    "list.range",
    "list.count",
    "list.sort_asc",
    "list.sort_desc",
    "list.stdev",
    "list.variance",
    "list.filter",
    "list.top_k",
    # Integer sequences.
    "seq.factorial",
    "seq.fib_list",
    "seq.fib_sum",
    "seq.is_prime",
    "seq.primes",
    # Questions about an uploaded CSV dataset.
    "data.sum",
    "data.mean",
    "data.median",
    "data.max",
    "data.min",
    "data.count",
    "data.argmax_total",
    "data.argmax_mean",
    "data.argmax_row",
    "data.argmin_total",
    "data.argmin_mean",
    "data.argmin_row",
    "data.distinct",
    "data.lookup",
    # Routing only.
    "doc.ask",  # answered by uploaded documents
    "web.ask",  # general knowledge (web search)
    "oos",  # no tool can do this (actions, creative writing, live data)
]
FRAME_INDEX: Dict[str, int] = {name: index for index, name in enumerate(FRAMES)}

SLOTS = ["TARGET", "GROUP", "VALUE", "COND"]
TAGS: List[str] = ["O"] + [f"{prefix}-{slot}" for slot in SLOTS for prefix in ("B", "I")]
TAG_INDEX: Dict[str, int] = {name: index for index, name in enumerate(TAGS)}

# Words: numbers (with an optional %), words, clitics such as "'s" as separate
# words (so "priya's" tags "priya" as a VALUE), or single symbols.
_WORD = re.compile(r"\d+(?:\.\d+)?%?|[a-z]+|'[a-z]+|[^\sa-z0-9]")


def intent_of(frame: str) -> str:
    return frame.split(".", 1)[0]


def words(text: str) -> List[str]:
    """Tokenize already-normalized text (see ``backend.agent.text_rules.normalize``)."""
    return _WORD.findall(text)


@dataclass
class Span:
    slot: str
    start: int  # word index, inclusive
    end: int  # word index, exclusive
    text: str


@dataclass
class Frame:
    """A model prediction for one task."""

    frame: str
    confidence: float
    words: List[str]
    spans: List[Span] = field(default_factory=list)
    alternatives: List[Tuple[str, float]] = field(default_factory=list)
    source: str = "model"

    @property
    def intent(self) -> str:
        return intent_of(self.frame)

    def slot_texts(self, slot: str) -> List[str]:
        return [span.text for span in self.spans if span.slot == slot]


def format_context(datasets: List[Tuple[str, List[str], List[str]]]) -> str:
    """Schema context given to the model next to the question.

    ``datasets`` holds (name, numeric columns, label columns). The same format is
    used in training (synthetic schemas) and at runtime (uploaded CSV files), so
    the model learns to relate question words to whatever columns exist.
    """
    if not datasets:
        return "no datasets"
    parts = [
        f"{_display(name)}: numbers {_column_list(numeric)}; labels {_column_list(labels)}"
        for name, numeric, labels in datasets
    ]
    return " | ".join(parts)


def _display(name: str) -> str:
    return name.replace("_", " ").lower()


def _column_list(columns: List[str]) -> str:
    return ", ".join(_display(column) for column in columns) or "none"


def spans_from_tags(tokens: List[str], tags: List[str]) -> List[Span]:
    """Decode BIO tags into spans; an I- tag without a matching B- starts a new span."""
    spans: List[Span] = []
    current: Tuple[str, int] | None = None
    for index, tag in enumerate([*tags, "O"]):
        prefix, _, slot = tag.partition("-")
        continues = current is not None and prefix == "I" and slot == current[0]
        if current is not None and not continues:
            slot_name, start = current
            spans.append(Span(slot_name, start, index, " ".join(tokens[start:index])))
            current = None
        if prefix in ("B", "I") and not continues:
            current = (slot, index)
    return spans
