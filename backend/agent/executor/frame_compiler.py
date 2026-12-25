"""Compile a language-model frame into tool arguments, deterministically.

The model only *reads* the request: it picks a frame (intent + operation) and
tags the words that name a measure, a grouping, a filter value, or a condition.
Everything that produces the answer stays deterministic and checkable here:

* numbers come from the text, never from the model;
* every tagged span must link exactly to a real column or category value;
* every number and every named column in the request must be used;
* the frame must suit the tool the policy chose.

Any check that fails declines with a reason (an honest failure). A link that
is close but not exact (a typo, a synonym) becomes a clarifying question.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from backend.agent.executor.argument_builder import (
    _ARITHMETIC_INSTRUCTION,
    _BETWEEN,
    _UP_TO,
    UNEXPRESSED_OPERATION,
    ArgumentProposal,
    BuildContext,
    _bounds,
    _clean,
    _continuation,
    _split_steps,
    build_calculator_expression,
    build_search_query,
    emit_list_program,
    factorial_program,
    fibonacci_program,
    prime_check_program,
)
from backend.agent.executor.clarify import Clarification, ClarificationNeeded, resolve_dataset
from backend.agent.text_rules import (
    NUMBER_PATTERN,
    RATE_QUESTION,
    REFERENCE_PATTERN,
    as_number_literal,
    asks_for_a_total,
    longest_number_list,
    normalize,
)
from backend.agent.understanding.table_query import DatasetQuery, dataset_program
from backend.tools.calculator import safe_arithmetic_eval
from ml.nlu.schema import Frame, Span, format_context, words

FRAME_TOOLS = {
    "arith": {"calculator"},
    "list": {"python"},
    "seq": {"python"},
    "data": {"python"},
    "doc": {"document_search"},
    "web": {"web_search"},
    "oos": set(),
}
MIN_CONFIDENCE = 0.5
DIRECTION_MARGIN = 0.3
# Frames whose opposite also yields a plausible-looking answer: reading the direction
# backwards ("120 sweets shared between 8 kids" as 8 / 120, ascending as descending)
# passes verification, so the model must clearly prefer one of the pair.
OPPOSITES = {
    "arith.sub": "arith.sub_rev",
    "arith.div": "arith.div_rev",
    "arith.ratio_pct": "arith.ratio_pct_rev",
    "list.sort_asc": "list.sort_desc",
    "list.max": "list.min",
    "data.max": "data.min",
    "data.argmax_total": "data.argmin_total",
    "data.argmax_mean": "data.argmin_mean",
    "data.argmax_row": "data.argmin_row",
}
OPPOSITES.update({value: key for key, value in list(OPPOSITES.items())})
# Unambiguous operation words. A frame that contradicts them is a misreading
# ("Add 120 and 80, then divide by 4" is not a division of 120 by 80).
_ARITH_CUES = {
    "add": r"^\s*(?:add|sum)\b|\bplus\b",
    "sub": r"^\s*(?:subtract|deduct)\b|\bminus\b",
    "mul": r"^\s*multiply\b|\btimes\b|\bmultiplied by\b|\bproduct of\b|\bmultiplication of\b",
    "div": r"^\s*divide\b|\bdivided by\b|\bquotient\b",
    "pct": r"%|\bpercent(?:age)?\b|\bper cent\b",
    "pow": r"\bto the power\b|\braised to\b",
    "sqrt": r"\bsquare root\b",
    "square": r"\bsquared\b",
}
_ARITH_FAMILY = {
    "add": "add",
    "mul": "mul",
    "sub": "sub",
    "sub_rev": "sub",
    "div": "div",
    "div_rev": "div",
    "pct_of": "pct",
    "pct_increase": "pct",
    "pct_decrease": "pct",
    "ratio_pct": "pct",
    "ratio_pct_rev": "pct",
    "pct_change": "pct",
    "pct_base": "pct",
    "pow": "pow",
    "sqrt": "sqrt",
    "square": "square",
}
# Phrasings whose syntax fixes the order of two numbers.
_ORDER_SYNTAX = [
    (r"\b(?:subtract|deduct|take away|remove)\b[^.?!]*\bfrom\b", "sub_rev"),  # subtract A from B = B - A
    (r"^\s*divide\b[^.?!]*\bby\b", "div"),  # divide A by B = A / B
    (r"\bdivided by\b", "div"),
    (r"\bout of\b", "ratio_pct"),  # A out of B = A / B
]
# A question that asks for a rate ("how many km per litre", "how many in each box",
# "how much does each pay"); "if each costs 12" in a condition does not count.
# Words that filter numbers; arithmetic frames have no condition slot to hold them.
# "What percent did it fall by" expects 25, not -25.
_FALLING = r"\b(?:drop(?:ped|s)?|fell|fall(?:en|s)?|decreas(?:e|ed|es)|declin(?:e|ed)|los[et]|loss|reduc(?:ed|tion)|less|down|off|discount|saved?)\b"
_CONDITION_WORDS = r"\b(?:odd|even|primes?|greater than|less than|above|below|unique|duplicates?|distinct)\b"
_LIST_CUES = {
    "sum": r"\b(?:sum|total|add up)\b",
    "mean": r"\b(?:mean|average|avg)\b",
    "median": r"\b(?:median|middle value)\b",
    "count": r"\b(?:how many|count|number of)\b",
    "range": r"\brange\b",
    "stdev": r"\bstandard deviation\b",
    "variance": r"\bvariance\b",
    "sort": r"\b(?:sort|arrange|order|rank)\b",
    "max": r"\b(?:max|maximum|largest|highest|biggest)\b",
    "min": r"\b(?:min|minimum|smallest|lowest|least)\b",
}
_LIST_ALLOWED = {
    "sort_asc": {"sort", "max", "min"},
    "sort_desc": {"sort", "max", "min"},
    "top_k": {"max", "sort"},
    "filter": set(),
}
_ASCENDING = r"\b(?:ascending|increasing|smallest to largest|lowest to highest|low to high|least to greatest)\b"
_DESCENDING = r"\b(?:descending|decreasing|largest to smallest|highest to lowest|high to low|biggest to smallest)\b"
_NUMBER_TOKEN = re.compile(r"^\d+(?:\.\d+)?%?$")
_PERCENT_WORDS = ("percent", "percentage")


class FrameDecline(Exception):
    """The frame cannot be compiled exactly; the message says why."""


def context_for(context: BuildContext) -> str:
    """The schema context string the model was trained with, for the uploaded datasets."""
    triples = []
    for name, meta in context.datasets.items():
        numeric = list(meta.get("numeric_columns") or [])
        labels = [c for c in meta.get("columns") or [] if c not in numeric]
        triples.append((name, numeric, labels))
    return format_context(triples)


class FrameCompiler:
    def __init__(self, min_confidence: float = MIN_CONFIDENCE):
        self.min_confidence = min_confidence

    def compile(
        self,
        frame: Frame,
        tool_id: str,
        text: str,
        context: BuildContext,
        upstream_numbers: Optional[List[float]] = None,
    ) -> ArgumentProposal:
        details: Dict[str, Any] = {
            "frame": frame.frame,
            "confidence": round(frame.confidence, 3),
            "spans": [(s.slot, s.text) for s in frame.spans],
            "model": frame.source,
        }
        try:
            args = self._compile(frame, tool_id, text, context, upstream_numbers or [], details)
        except FrameDecline as decline:
            return ArgumentProposal(None, "model", str(decline), details)
        return ArgumentProposal(args, "model", f"language model: {frame.frame} ({frame.confidence:.0%})", details)

    # ── Dispatch ─────────────────────────────────────────────────────────────
    def _compile(self, frame, tool_id, text, context, upstream, details) -> Dict[str, Any]:
        if frame.confidence < self.min_confidence:
            raise FrameDecline(
                f"The language model is not confident about this request ({frame.frame}, {frame.confidence:.0%})."
            )
        intent = frame.intent
        if tool_id not in FRAME_TOOLS.get(intent, set()):
            if intent == "oos":
                raise FrameDecline(
                    f"No available tool can do this; the language model reads it as out of scope ({frame.confidence:.0%})."
                )
            raise FrameDecline(f"The language model reads this as {frame.frame}, which {tool_id} cannot answer.")
        head = (_split_steps(normalize(text)) or [""])[0]
        _check_direction(frame)
        _check_cues(frame, head)
        if intent == "arith":
            return {"expression": self._arithmetic(frame, text, upstream)}
        if intent == "list":
            return {"code": self._list(frame, text)}
        if intent == "seq":
            return {"code": self._sequence(frame, text)}
        if intent == "data":
            return {"code": self._dataset(frame, text, context, details)}
        query = build_search_query(text) or text.strip()
        return {"query": query}

    # ── Arithmetic ───────────────────────────────────────────────────────────
    def _arithmetic(self, frame: Frame, text: str, upstream: List[float]) -> str:
        if upstream and REFERENCE_PATTERN.search(text):
            # "then add 35 to it": the step continues the previous result, which the model cannot
            # see; the shared continuation compiler applies it deterministically.
            continued = build_calculator_expression(text, upstream)
            if continued is not None:
                return continued
        head, *continuations = _split_steps(normalize(text)) or [""]
        tokens = words(head)
        numbers: List[Tuple[str, bool]] = []
        for index, token in enumerate(tokens):
            if _NUMBER_TOKEN.match(token):
                following = tokens[index + 1 : index + 3]
                is_percent = (
                    token.endswith("%")
                    or (following[:1] and following[0] in _PERCENT_WORDS)
                    or following == ["per", "cent"]
                )
                numbers.append((token.rstrip("%"), bool(is_percent)))
        if not numbers and upstream and REFERENCE_PATTERN.search(text):
            raise FrameDecline("Could not apply this step to the previous result.")
        op = frame.frame.split(".", 1)[1]
        values = [value for value, _ in numbers]

        def need(count: int) -> None:
            if len(values) != count:
                raise FrameDecline(f"{frame.frame} needs {count} number(s) but the request has {len(values)}.")

        if op in ("add", "mul"):
            if len(values) < 2:
                raise FrameDecline(f"{frame.frame} needs at least two numbers.")
            listed = longest_number_list(head) or []
            if len(values) > 2 and len(listed) != len(values):
                # "Add 450, 275 and 125" lists its operands together. "John has 5 apples and buys 3 bags
                # with 4 apples each" does not: 5 + 3 + 4 = 12 was once verified (the answer is 17).
                raise FrameDecline(
                    f"{frame.frame} would combine all {len(values)} numbers, but they play different roles here."
                )
            expression = (" + " if op == "add" else " * ").join(values)
        elif op in ("sub", "sub_rev", "div", "div_rev", "pow", "ratio_pct", "ratio_pct_rev"):
            need(2)
            a, b = values
            if op.endswith("_rev"):
                a, b = b, a
            base = op.removesuffix("_rev")
            expression = {
                "sub": f"{a} - {b}",
                "div": f"{a} / {b}",
                "pow": f"{a} ** {b}",
                "ratio_pct": f"{a} / {b} * 100",
            }[base]
        elif op == "pct_change":
            need(2)
            old, new = values
            if any(is_percent for _, is_percent in numbers) or float(old) == 0:
                raise FrameDecline("A percentage change needs an old and a new value.")
            falling = bool(re.search(_FALLING, head))
            expression = f"({old} - {new}) / {old} * 100" if falling else f"({new} - {old}) / {old} * 100"
        elif op in ("pct_of", "pct_increase", "pct_decrease", "pct_base"):
            need(2)
            percents = [value for value, is_percent in numbers if is_percent]
            others = [value for value, is_percent in numbers if not is_percent]
            if len(percents) != 1:
                raise FrameDecline("A percentage problem needs exactly one number marked as a percent.")
            p, b = percents[0], others[0]
            expression = {
                "pct_of": f"{p} / 100 * {b}",
                "pct_increase": f"{b} * (1 + {p} / 100)",
                "pct_decrease": f"{b} * (1 - {p} / 100)",
                "pct_base": f"{b} / ({p} / 100)",
            }[op]
        elif op in ("sqrt", "square"):
            need(1)
            expression = f"{values[0]} ** 0.5" if op == "sqrt" else f"{values[0]} ** 2"
        else:
            raise FrameDecline(f"Unsupported arithmetic frame {frame.frame}.")
        for clause in continuations:
            step = _continuation(clause)
            if step is None:
                raise FrameDecline(f"Could not apply the follow-up step '{clause.strip()}'.")
            expression = f"({expression}) {step}"
        if re.search(r"\bhow many\b", head):
            # "How many apples are in each box?" expects a count of at least one; 40 / 1200 or a
            # negative difference means the numbers were combined the wrong way round.
            value = safe_arithmetic_eval(expression)
            if value < 1:
                raise FrameDecline(f"'How many' cannot be {value:g}; the numbers were probably combined the wrong way.")
        return expression

    # ── Lists ────────────────────────────────────────────────────────────────
    def _list(self, frame: Frame, text: str) -> str:
        head, *continuations = _split_steps(normalize(text)) or [""]
        values = longest_number_list(head)
        if not values or len(values) < 2:
            raise FrameDecline("A list question needs at least two numbers.")
        between = _BETWEEN.search(head)
        if between and sorted(values) == list(_bounds(between)):
            # "primes between 10 and 30" names a range; filtering the two-item list [10, 30]
            # would return a wrong answer that still looks like a result.
            raise FrameDecline("This names a range of numbers, not a list.")
        consumed = list(values)
        filters: List[str] = []
        for span in frame.spans:
            if span.slot != "COND":
                continue
            expression, numbers = _list_condition(span.text)
            filters.append(expression)
            consumed += numbers
        op = frame.frame.split(".", 1)[1]
        population = "p" if re.search(r"\bpopulation\b", head) else ""
        aggregates = {
            "mean": ("statistics.mean(values)", True),
            "median": ("statistics.median(values)", True),
            "sum": ("sum(values)", True),
            "max": ("max(values)", True),
            "min": ("min(values)", True),
            "range": ("max(values) - min(values)", True),
            "count": ("len(values)", True),
            "sort_asc": ("sorted(values)", False),
            "sort_desc": ("sorted(values, reverse=True)", False),
            "stdev": (f"statistics.{population}stdev(values)", True),
            "variance": (f"statistics.{population}variance(values)", True),
        }
        chosen: List[Tuple[str, bool]] = []
        if op == "top_k":
            k_match = re.search(
                r"\b(?:top|largest|highest|biggest)\s+(\d+)\b|\b(\d+)\s+(?:largest|highest|biggest|top)\b", head
            )
            if not k_match:
                raise FrameDecline("Could not find how many top values to return.")
            k = int(k_match.group(1) or k_match.group(2))
            consumed.append(k)
            chosen.append((f"sorted(values, reverse=True)[:{k}]", False))
        elif op in aggregates:
            chosen.append(aggregates[op])
        elif op != "filter":
            raise FrameDecline(f"Unsupported list frame {frame.frame}.")
        elif not filters:
            raise FrameDecline("A filter question needs a condition the model could identify.")
        _require_consumed(head, consumed)
        program = emit_list_program(_clean(values), filters, chosen, continuations)
        if program is None:
            raise FrameDecline("The follow-up step cannot be applied to this result.")
        return program

    # ── Sequences ────────────────────────────────────────────────────────────
    def _sequence(self, frame: Frame, text: str) -> str:
        head, *continuations = _split_steps(normalize(text)) or [""]
        if continuations:
            raise FrameDecline("Sequence answers cannot take a follow-up step.")
        numbers = [float(n) for n in re.findall(NUMBER_PATTERN, head)]
        op = frame.frame.split(".", 1)[1]
        if op == "primes":
            # The range itself is read deterministically: from the tagged condition, else the whole clause.
            span_text = " ".join(frame.slot_texts("COND"))
            if not (_BETWEEN.search(span_text) or _UP_TO.search(span_text)):
                span_text = head
            between = _BETWEEN.search(span_text)
            if between:
                low, high = _bounds(between)
                start, stop, stated = int(low), int(high) + 1, [low, high]
            elif bound := _UP_TO.search(span_text):
                limit = int(bound.group(2))
                start, stop, stated = 1, limit + (1 if bound.group(1).startswith("up") else 0), [float(limit)]
            else:
                raise FrameDecline("Could not find the range of numbers to search for primes.")
            _require_consumed(head, stated)
            if stop - start > 100_000:
                raise FrameDecline("That range is too large.")
            program = emit_list_program(
                f"list(range({start}, {stop}))", ["sorted(v for v in values if is_prime(v))"], [], []
            )
            assert program is not None
            return program
        if len(numbers) != 1 or not numbers[0].is_integer():
            raise FrameDecline(f"{frame.frame} needs exactly one whole number.")
        n = int(numbers[0])
        if op == "factorial":
            program = factorial_program(n)
        elif op in ("fib_list", "fib_sum"):
            program = fibonacci_program(n, with_sum=op == "fib_sum")
        elif op == "is_prime":
            program = prime_check_program(n)
        else:
            program = None
        if program is None:
            raise FrameDecline(f"{frame.frame} is out of range for {n}.")
        return program

    # ── Datasets ─────────────────────────────────────────────────────────────
    def _dataset(self, frame: Frame, text: str, context: BuildContext, details: Dict[str, Any]) -> str:
        if not context.datasets:
            raise FrameDecline("No dataset has been uploaded.")
        head, *continuations = _split_steps(normalize(text)) or [""]
        tokens = words(head)
        spans = _relocate(frame.spans, frame.words, tokens)
        name = self._choose_dataset(head, spans, context.datasets)
        meta = context.datasets[name]
        columns: List[str] = list(meta.get("columns") or [])
        numeric = set(meta.get("numeric_columns") or [])
        categories: Dict[str, List[str]] = meta.get("categories") or {}
        levels: Dict[str, List[float]] = meta.get("levels") or {}
        identifier: Optional[str] = meta.get("identifier")
        links: Dict[str, str] = {}

        targets = [
            self._link_column(s.text, [c for c in columns if c in numeric], name) for s in spans if s.slot == "TARGET"
        ]
        groups = [self._link_column(s.text, columns, name) for s in spans if s.slot == "GROUP"]
        if len(targets) > 1 or len(groups) > 1:
            raise FrameDecline("The request names more than one measure or grouping; ask one question at a time.")
        target = targets[0] if targets else None
        group = groups[0] if groups else None
        filters: Dict[str, List[str]] = {}
        for span in spans:
            if span.slot == "VALUE":
                column, value = self._link_value(span.text, text, categories, name)
                filters.setdefault(column, []).append(value)
        comparisons: List[tuple] = []
        equalities: List[tuple] = []
        consumed: List[float] = []
        for span in spans:
            if span.slot == "COND":
                kind, payload, numbers = _data_condition(span.text, columns, numeric, levels)
                (comparisons if kind == "compare" else equalities).append(payload)
                consumed += numbers
        for span in spans:
            if span.slot == "VALUE":
                consumed += [float(n) for n in re.findall(NUMBER_PATTERN, span.text)]  # ids such as "a101"
        _require_consumed(head, consumed)
        self._require_values_used(head, text, categories, filters)
        self._require_columns_used(
            head,
            spans,
            columns,
            name,
            {target, group, *filters, *[c[0] for c in comparisons], *[e[0] for e in equalities]},
        )

        op_name = frame.frame.split(".", 1)[1]
        label = reducer = None
        if op_name.startswith(("argmax", "argmin")):
            op = "max" if op_name.startswith("argmax") else "min"
            kind = op_name.split("_", 1)[1]
            label = group or identifier
            if label is None:
                raise FrameDecline("The dataset has no column that names its rows.")
            if kind == "row":
                reducer = op
                if target is None:
                    raise FrameDecline("Which measure should be compared? The model found none.")
            elif kind == "mean":
                reducer = "mean"
                if target is None:
                    raise FrameDecline("An average needs a measure; the model found none.")
            else:
                reducer = "sum" if target else "count"
            group = None
        elif op_name == "distinct":
            op = "unique"
            if group is None and target is not None:
                group, target = target, None
        elif op_name == "lookup":
            op = None
        elif op_name in ("sum", "mean", "median", "max", "min", "count"):
            op = op_name
        else:
            raise FrameDecline(f"Unsupported dataset frame {frame.frame}.")
        if target is not None and target not in numeric:
            raise FrameDecline(f"'{target}' is not a numeric column.")
        details["links"] = {"dataset": name, "target": target, "group": group, "label": label, **links}
        program = dataset_program(
            DatasetQuery(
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
        )
        if program is None:
            raise FrameDecline(f"{frame.frame} could not be expressed with the columns the model found.")
        return program

    def _choose_dataset(self, head: str, spans: List[Span], datasets: Dict[str, Dict[str, Any]]) -> str:
        name, _ = resolve_dataset(head, datasets)
        if name:
            return name
        scores: Counter[str] = Counter()
        for dataset, meta in datasets.items():
            names = {_display(c) for c in meta.get("columns") or []}
            values = {v.lower() for vs in (meta.get("categories") or {}).values() for v in vs}
            for span in spans:
                text = _strip(span.text)
                scores[dataset] += int(text in names or text.rstrip("s") in names or text in values)
        best = scores.most_common(2)
        if best and best[0][1] > 0 and (len(best) == 1 or best[0][1] > best[1][1]):
            return best[0][0]
        if len(datasets) == 1:
            return next(iter(datasets))
        raise FrameDecline("Could not tell which dataset the question is about.")

    def _link_column(self, span_text: str, candidates: List[str], dataset: str) -> str:
        wanted = _strip(span_text)
        by_display = {_display(c): c for c in candidates}
        for display, column in by_display.items():
            if wanted in (display, display + "s", display + "es") or wanted.rstrip("s") == display:
                return column
        close = difflib.get_close_matches(wanted, list(by_display), n=1, cutoff=0.8)
        if close:
            column = close[0]
            raise ClarificationNeeded(
                Clarification(
                    f"The {dataset} dataset has no column called '{wanted}'. Did you mean '{column}'?",
                    [column],
                    "column",
                    {column: (wanted, column)},
                )
            )
        suggestion = _semantic_match(wanted, list(by_display))
        if suggestion:
            raise ClarificationNeeded(
                Clarification(
                    f"The {dataset} dataset has no column called '{wanted}'. Did you mean '{suggestion}'?",
                    [suggestion],
                    "column",
                    {suggestion: (wanted, suggestion)},
                )
            )
        raise FrameDecline(f"'{wanted}' does not match any column of {dataset}.")

    def _link_value(
        self, span_text: str, original: str, categories: Dict[str, List[str]], dataset: str
    ) -> Tuple[str, str]:
        wanted = _strip(span_text)
        compact = wanted.replace(" ", "")
        for column, values in categories.items():
            for value in values:
                lowered = value.lower()
                if wanted == lowered or compact == lowered.replace(" ", ""):
                    if len(value) <= 3 and not re.search(
                        rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", original
                    ):
                        continue  # short codes must appear in their own case ("ME", not "me")
                    return column, value
        every = [value for values in categories.values() for value in values]
        close = difflib.get_close_matches(wanted, [v.lower() for v in every], n=1, cutoff=0.85)
        if close:
            value = next(v for v in every if v.lower() == close[0])
            raise ClarificationNeeded(
                Clarification(
                    f"'{wanted}' is not in {dataset}. Did you mean '{value}'?",
                    [value],
                    "value",
                    {value: (wanted, value)},
                )
            )
        raise FrameDecline(f"'{wanted}' is not a value in {dataset}.")

    def _require_values_used(
        self, head: str, original: str, categories: Dict[str, List[str]], used: Dict[str, List[str]]
    ) -> None:
        """A category value named in the question ("Service Plan orders") but absent from the frame is a dropped filter."""
        chosen = {value for values in used.values() for value in values}
        for values in categories.values():
            for value in values:
                if value in chosen:
                    continue
                if len(value) <= 3:
                    named = re.search(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", original)
                else:
                    named = re.search(rf"\b{re.escape(value.lower())}\b", head)
                if named:
                    raise FrameDecline(f"The question mentions '{value}', but the language model did not use it.")

    def _require_columns_used(self, head: str, spans: List[Span], columns: List[str], dataset: str, used: set) -> None:
        """A column named in the question but absent from the frame means the model missed part of it."""
        covered = " ".join(span.text for span in spans)
        for column in columns:
            display = _display(column)
            if column in used or display == dataset.lower() or display.rstrip("s") == dataset.lower().rstrip("s"):
                continue
            if re.search(rf"\b{re.escape(display)}s?\b", head) and not re.search(
                rf"\b{re.escape(display)}s?\b", covered
            ):
                raise FrameDecline(f"The question mentions '{display}', but the language model did not use it.")


# ── Consistency checks between the frame and the text ───────────────────────
def _check_direction(frame: Frame) -> None:
    opposite = OPPOSITES.get(frame.frame)
    if opposite is None:
        return
    opposite_p = next((p for name, p in frame.alternatives if name == opposite), 0.0)
    if frame.confidence - opposite_p < DIRECTION_MARGIN:
        raise FrameDecline(
            f"The direction is ambiguous ({frame.frame} {frame.confidence:.0%} vs {opposite} {opposite_p:.0%})."
        )


def _check_cues(frame: Frame, head: str) -> None:
    """Reject frames that contradict unambiguous words in the request."""
    intent, _, op = frame.frame.partition(".")
    if intent == "arith":
        unexpressed = UNEXPRESSED_OPERATION.search(head)
        if unexpressed:
            # No arithmetic frame means remainder, rounding, gcd, ...; the model would pick the
            # nearest frame ("63 mod 8" was read as 63 - 8 = 55 and verified).
            raise FrameDecline(f"The request asks for '{unexpressed.group(0)}', which no arithmetic frame expresses.")
        cued = {family for family, pattern in _ARITH_CUES.items() if re.search(pattern, head)}
        family = _ARITH_FAMILY.get(op)
        if family == "square" and "sqrt" in cued:
            cued.discard("square")  # "square root" is not "squared"
        if cued and (len(cued) > 1 or family not in cued):
            raise FrameDecline(
                f"The request says {', '.join(sorted(cued))}, but the language model read {frame.frame}."
            )
        for pattern, required in _ORDER_SYNTAX:
            if re.search(pattern, head) and family == _ARITH_FAMILY[required] and op != required:
                raise FrameDecline(
                    f"The wording fixes the order of the numbers ({required}), but the language model read {frame.frame}."
                )
        # "The percent change from 8000 to 9200" names two values; it is not a range.
        if op != "pct_change" and _BETWEEN.search(head) and not re.search(r"\bdifference between\b", head):
            raise FrameDecline("These numbers describe a range, not two values to combine.")
        if re.search(_CONDITION_WORDS, head):
            raise FrameDecline("The request filters numbers (a condition), which an arithmetic frame cannot express.")
        if family == "mul" and re.search(RATE_QUESTION, head):
            raise FrameDecline(
                "The question asks for an amount per unit or per person, which multiplication cannot give."
            )
        if family == "div" and asks_for_a_total(head):
            raise FrameDecline("The question asks for a total, which a division cannot give.")
    elif intent == "list":
        cued = {name for name, pattern in _LIST_CUES.items() if re.search(pattern, head)}
        allowed = _LIST_ALLOWED.get(op, {op})
        if cued - allowed:
            raise FrameDecline(
                f"The request asks for {', '.join(sorted(cued - allowed))}, but the language model read {frame.frame}."
            )
        if op == "sort_desc" and re.search(_ASCENDING, head) or op == "sort_asc" and re.search(_DESCENDING, head):
            raise FrameDecline(f"The request's sort order contradicts the language model's reading ({frame.frame}).")
    elif intent == "data" and _ARITHMETIC_INSTRUCTION.search(head):
        # "Divide the total revenue by the number of orders" was read as data.sum and printed the total.
        raise FrameDecline("The request does arithmetic between results, which one dataset frame cannot express.")


# ── Helpers ──────────────────────────────────────────────────────────────────
def _display(column: str) -> str:
    return column.replace("_", " ").lower()


def _strip(text: str) -> str:
    value = re.sub(r"\s*'s$", "", text.strip().lower())
    return re.sub(r"^(?:the|a|an)\s+", "", value)


def _relocate(spans: List[Span], frame_words: List[str], head_words: List[str]) -> List[Span]:
    """Keep only spans inside the head clause (before any "then ..." continuation)."""
    return [
        span
        for span in spans
        if span.end <= len(head_words) and frame_words[span.start : span.end] == head_words[span.start : span.end]
    ]


def _require_consumed(head: str, consumed: List[float]) -> None:
    remaining = Counter(float(n) for n in re.findall(NUMBER_PATTERN, head))
    remaining.subtract(Counter(float(n) for n in consumed))
    leftover = [as_number_literal(n) for n, count in remaining.items() if count > 0]
    if leftover:
        raise FrameDecline(f"The number(s) {', '.join(leftover)} in the request are not used by the model's reading.")


_COMPARE = re.compile(
    rf"\b(above|over|greater than|more than|exceeding|at least|of at least|below|under|less than|fewer than|at most|of at most)\s+({NUMBER_PATTERN})"
)


def _symbol(word: str) -> str:
    word = word.replace("of ", "")
    if word in ("at least",):
        return ">="
    if word in ("at most",):
        return "<="
    return "<" if word in ("below", "under", "less than", "fewer than") else ">"


def _list_condition(text: str) -> Tuple[str, List[float]]:
    """A COND span over a plain list -> (filter expression, numbers it uses)."""
    span = text.lower()
    between = _BETWEEN.search(span)
    if between:
        low, high = _bounds(between)
        return f"[v for v in values if {as_number_literal(low)} <= v <= {as_number_literal(high)}]", [low, high]
    compare = _COMPARE.search(span)
    if compare:
        return f"[v for v in values if v {_symbol(compare.group(1))} {compare.group(2)}]", [float(compare.group(2))]
    if re.search(r"\beven\b", span):
        return "[v for v in values if v % 2 == 0]", []
    if re.search(r"\bodd\b", span):
        return "[v for v in values if v % 2 == 1]", []
    if re.search(r"\bprimes?\b", span):
        return "sorted(v for v in values if is_prime(v))", []
    if re.search(r"\b(?:duplicates?|unique|distinct)\b", span):
        return "sorted(set(values))", []
    raise FrameDecline(f"Could not interpret the condition '{text}'.")


def _data_condition(
    text: str, columns: List[str], numeric: set, levels: Dict[str, List[float]]
) -> Tuple[str, tuple, List[float]]:
    """A COND span over a dataset -> ("compare", (column, symbol, number)) or ("equal", (column, number))."""
    span = text.lower()
    mentioned = [c for c in columns if c in numeric and re.search(rf"\b{re.escape(_display(c))}s?\b", span)]
    compare = _COMPARE.search(span)
    if compare:
        if len(mentioned) != 1:
            raise FrameDecline(f"Could not tell which column the condition '{text}' applies to.")
        return "compare", (mentioned[0], _symbol(compare.group(1)), compare.group(2)), [float(compare.group(2))]
    for column, observed in levels.items():
        match = re.search(rf"\b{re.escape(_display(column))}\s*(?:=|is|of)?\s*({NUMBER_PATTERN})\b", span)
        if match and float(match.group(1)) in observed:
            return "equal", (column, match.group(1)), [float(match.group(1))]
    raise FrameDecline(f"Could not interpret the condition '{text}'.")


_ENCODER_CACHE: Dict[str, Any] = {}


def _semantic_match(word: str, candidates: List[str], threshold: float = 0.5, margin: float = 0.08) -> Optional[str]:
    """A column whose name means about the same as ``word`` ("earnings" ~ "revenue"), used only to *suggest*."""
    if not candidates or not word:
        return None
    try:
        from backend.memory.memory import _get_sentence_encoder

        encoder = _ENCODER_CACHE.setdefault("encoder", _get_sentence_encoder("all-MiniLM-L6-v2"))
    except Exception:
        return None
    vectors = encoder.encode([word, *candidates], normalize_embeddings=True)
    scores = sorted(((float(vectors[0] @ vectors[i + 1]), c) for i, c in enumerate(candidates)), reverse=True)
    best = scores[0]
    runner_up = scores[1][0] if len(scores) > 1 else -1.0
    return best[1] if best[0] >= threshold and best[0] - runner_up >= margin else None
