"""Deterministic text normalization shared by the rule-based goal parser,
planner, and tool-argument builder.

These rules are the offline fallback path. They are intentionally narrow: when
they cannot interpret a request they return nothing, so the runtime records an
honest failure instead of executing a guessed input.
"""

import re
from typing import List, Optional

_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_NUMBER_WORDS = set(_UNITS) | set(_TENS) | set(_SCALES) | {"hundred"}

NUMBER_PATTERN = r"-?\d+(?:\.\d+)?"
REFERENCE_PATTERN = re.compile(
    r"\b(it|that|this result|the result|the answer|the total|the quotient|the product|"
    r"the sum|the difference|previous|above result)\b|^\s*then\b",
    re.IGNORECASE,
)


def words_to_numbers(text: str) -> str:
    """Replace English number words ("nine hundred forty five") with digits.

    Composition follows English grammar, so "five and six" stays two numbers
    while "one hundred and five" becomes 105.
    """
    parts = re.split(r"([A-Za-z]+)", text)  # letters at odd indices
    output: List[str] = []
    state = {"total": 0, "current": 0, "active": False}
    glue: List[str] = []

    def can_follow(word: str) -> bool:
        if not state["active"]:
            return word in _UNITS or word in _TENS
        current, total = state["current"], state["total"]
        after_scale = current % 100 == 0 and (current > 0 or total > 0)
        if word in _UNITS:
            return after_scale or (current % 100 >= 20 and current % 10 == 0)
        if word in _TENS:
            return after_scale
        if word == "hundred":
            return 0 < current < 100
        return current > 0

    def flush():
        if state["active"]:
            output.append(str(state["total"] + state["current"]))
        output.extend(glue)
        glue.clear()
        state.update(total=0, current=0, active=False)

    for index, part in enumerate(parts):
        word = part.lower()
        if index % 2 == 1 and word in _NUMBER_WORDS:
            if not can_follow(word):
                flush()
                if not can_follow(word):  # "hundred" with no leading number is just a word
                    output.append(part)
                    continue
            glue.clear()
            state["active"] = True
            if word in _UNITS:
                state["current"] += _UNITS[word]
            elif word in _TENS:
                state["current"] += _TENS[word]
            elif word == "hundred":
                state["current"] *= 100
            else:
                state["total"] += state["current"] * _SCALES[word]
                state["current"] = 0
        elif state["active"] and ((index % 2 == 0 and re.fullmatch(r"[ \t-]+", part)) or word == "and"):
            glue.append(part)  # may join "one hundred and five" / "twenty-one"
        else:
            flush()
            output.append(part)
    flush()
    return "".join(output)


# 18,50,000: Indian digit grouping (two digits per group, then a final three).
_INDIAN_GROUPING = re.compile(r"(?<![\d,])\d{1,2}(?:,\d{2})+,\d{3}(?![\d,])")


def normalize_cased(text: str) -> str:
    """Convert number words and strip digit separators, keeping the letters' case."""
    value = words_to_numbers(text)
    value = _INDIAN_GROUPING.sub(lambda match: match.group(0).replace(",", ""), value)
    value = re.sub(r"(?<=\d),(?=\d{3}\b)", "", value)
    return value.replace("×", " * ").replace("÷", " / ")


def normalize(text: str) -> str:
    """Lowercase, convert number words, and strip digit separators."""
    return normalize_cased(text).lower()


def numbers_in(text: str) -> List[float]:
    return [float(match) for match in re.findall(NUMBER_PATTERN, normalize(text))]


def longest_number_list(text: str) -> Optional[List[float]]:
    """Return the longest comma/space-separated run of 2+ numbers (the task's data)."""
    value = normalize(text)
    best: List[str] = []
    for match in re.finditer(rf"{NUMBER_PATTERN}(?:\s*(?:,|;|\band\b|\s)\s*{NUMBER_PATTERN})+", value):
        items = re.findall(NUMBER_PATTERN, match.group(0))
        if len(items) > len(best):
            best = items
    if len(best) < 2:
        return None
    return [float(item) for item in best]


# "How many does each get?", "per night?": an amount for one, which only a division gives.
RATE_QUESTION = (
    r"\b(?:how many|how much|what)\b[^.?!]*"
    r"\b(?:per\s+[a-z]+|in each|each (?:get|gets|pay|pays|receive|receives|have|has)|for each|apiece|for one)\b"
    r"|[,.;]\s*(?:per|each)(?:\s+[a-z]+)?\s*\??\s*$"
)
_TOTAL_QUESTION = re.compile(r"\b(?:in total|altogether|in all)\b[^,.;?!]*[?.!\s]*$")


def asks_for_a_total(text: str) -> bool:
    """ "5 boxes of 12, how many in total": never a division, unless a rate is given ("12 per box, how many boxes")."""
    return bool(_TOTAL_QUESTION.search(text)) and not re.search(r"\b(?:per|each|every|average)\b", text)


def as_number_literal(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))
