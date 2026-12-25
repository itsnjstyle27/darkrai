"""Read casual typing: chat spellings, "3 lakh", and short sums such as "15% off 2400".

``tidy`` rewrites spelling only; it never adds or removes meaning. ``quick_math``
and ``quick_list`` are full-match grammars: they answer only when the whole
request is one of the listed forms, so nothing in it can be skipped.
"""

from __future__ import annotations

import ast
import re
from typing import List, Optional, Tuple

from backend.agent.text_rules import longest_number_list, normalize
from backend.agent.understanding.lexicon import FILLER, NEVER_FILLER

_CHAT_SPELLINGS = {
    "whats": "what is",
    "wats": "what is",
    "wat": "what",
    "whos": "who is",
    "hows": "how is",
    "wheres": "where is",
    "whens": "when is",
    "avg": "average",
    "pls": "please",
    "plz": "please",
    "r": "are",
    "u": "you",
    "ur": "your",
    "cud": "could",
    "gimme": "give me",
    "lemme": "let me",
    "wanna": "want to",
    "dept": "department",
    "govt": "government",
    "n": "and",
}
_LEAD = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|so|um|darkrai)\b[\s,!]*)+(?=\S)|"
    r"^(?:please\s+)?(?:can|could|would|will)\s+you\s+(?:please\s+|kindly\s+)?(?=\S)|"
    r"^(?:i\s+(?:want|need|would\s+like|wanna)\s+(?:to\s+(?:know|see)\s+)?)(?=\S)|"
    r"^please\s+(?=\S)",
    re.IGNORECASE,
)
_TAIL = re.compile(r"[\s,]+(?:please|thanks|thank\s+you|thx|pls|plz)\s*([?.!]*)\s*$", re.IGNORECASE)
_SCALES = {"k": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7}
_SCALED = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(k|lakhs?|lacs?|crores?|cr)\b", re.IGNORECASE)
_BIG = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "hundred": 1e2}
_BIG_SCALED = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s+(hundred|thousand|million|billion)\b", re.IGNORECASE)


def _plain(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(round(value, 10))


def tidy(text: str) -> str:
    """The same request in standard spelling ("whats 5% of 3 lakh pls" -> "what is 5% of 300000")."""
    value = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    value = re.sub(r"[\u2013\u2014\u2212]", "-", value).strip()
    for _ in range(3):
        shorter = _TAIL.sub(r"\1", _LEAD.sub("", value)).strip()
        if shorter == value or not shorter:
            break
        value = shorter
    value = re.sub(
        r"(?<![\w'])[A-Za-z]+(?![\w'])",
        lambda m: _CHAT_SPELLINGS.get(m.group(0).lower(), m.group(0)) if m.group(0) != "R" else m.group(0),
        value,
    )
    value = re.sub(r"(?:\u20b9|\brs\.?|\binr\b)\s*(?=\d)", "", value, flags=re.IGNORECASE)
    value = re.sub(r"[$\u20ac\u00a3]\s*(?=\d)", "", value)
    value = _SCALED.sub(lambda m: _plain(float(m.group(1)) * _SCALES[m.group(2).lower()]), value)
    value = _BIG_SCALED.sub(lambda m: _plain(float(m.group(1)) * _BIG[m.group(2).lower()]), value)
    return re.sub(r"[ \t]+", " ", value)


# ── Short sums ───────────────────────────────────────────────────────────────
_N = r"(\d+(?:\.\d+)?)"
_PCT = r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent|pct)"
_TAX = r"(?:gst|tax|vat|tip|interest|service charge|service)"
_FORMS: List[Tuple[str, str]] = [
    (rf"{_PCT} (?:of|on|from) {_N}", "{0} / 100 * {1}"),
    (rf"{_PCT} {_TAX} (?:of|on|for) {_N}", "{0} / 100 * {1}"),
    (rf"{_TAX} (?:of|at) {_PCT} (?:of|on|for) {_N}", "{0} / 100 * {1}"),
    (rf"{_PCT} (?:discount|off)(?: on| of| from| for)? {_N}", "{1} * (1 - {0} / 100)"),
    (rf"{_N} (?:with|at|after|less|minus|-)(?: a)? {_PCT}(?: discount| off)?", "{0} * (1 - {1} / 100)"),
    (rf"{_N} {_PCT} off", "{0} * (1 - {1} / 100)"),
    (rf"(?:reduce|decrease) {_N} by {_PCT}", "{0} * (1 - {1} / 100)"),
    (rf"(?:take|subtract|remove|deduct) {_PCT} (?:off|from) {_N}", "{1} * (1 - {0} / 100)"),
    (rf"add {_PCT}(?: {_TAX})? (?:to|on) {_N}", "{1} * (1 + {0} / 100)"),
    (rf"{_N} (?:plus|\+|and|with|add) {_PCT}(?: {_TAX})?", "{0} * (1 + {1} / 100)"),
    (rf"increase {_N} by {_PCT}", "{0} * (1 + {1} / 100)"),
    (rf"half of {_N}", "{0} / 2"),
    (rf"(?:a |one )?quarter of {_N}", "{0} / 4"),
    (rf"(?:a |one |1 )?third of {_N}", "{0} / 3"),
    (rf"(?:two|2) thirds of {_N}", "{0} * 2 / 3"),
    (rf"(?:three|3) quarters of {_N}", "{0} * 3 / 4"),
    (rf"(?:double|twice) (?:of )?{_N}", "{0} * 2"),
    (rf"(?:triple|thrice) (?:of )?{_N}", "{0} * 3"),
    (rf"(?:square root|sqrt|root)(?: of)? {_N}", "{0} ** 0.5"),
    (rf"(?:square|sq) of {_N}|{_N} square[d]?", "{0} ** 2"),
    (rf"cube of {_N}|{_N} cube[d]?", "{0} ** 3"),
    (rf"cube root of {_N}", "{0} ** (1 / 3)"),
    (rf"{_N} (?:to the |raised to(?: the)? |to )?power(?: of)? {_N}", "{0} ** {1}"),
    (rf"{_N} raised to {_N}", "{0} ** {1}"),
    (rf"{_N} [a-z]+ of {_N}(?: [a-z]+)?,? (?:how many )?(?:[a-z]+ )?(?:in total|total|altogether|in all)", "{0} * {1}"),
    (rf"difference (?:between|of) {_N} (?:and|&) {_N}", "abs:{0}:{1}"),
    (rf"{_N} (?:out )?of {_N} (?:in|as|as a|in a) (?:%|percent|percentage|per cent)", "{0} / {1} * 100"),
    (rf"{_N} is what (?:%|percent|percentage)(?: of)? {_N}", "{0} / {1} * 100"),
    (rf"what (?:%|percent|percentage) (?:is {_N} of|of {_N} is) {_N}", "pct:{0}:{1}"),
    (rf"(?:percentage|percent|%) (?:change|increase|decrease|difference) from {_N} to {_N}", "({1} - {0}) / {0} * 100"),
    (rf"{_N} to {_N} (?:percentage|percent|%) (?:change|increase|decrease|difference)", "({1} - {0}) / {0} * 100"),
]
_COMPILED = [(re.compile(pattern), template) for pattern, template in _FORMS]
_ASK = re.compile(
    r"^(?:(?:what is|what's|how much is|how much would be|calculate|compute|work out|find|solve|evaluate|the|value of|=)\s+)+"
)
_SYMBOLS_ONLY = re.compile(r"^[\d.\s+\-*/()^%]+$")


def _core(text: str) -> str:
    value = normalize(tidy(text)).strip().rstrip("?.!= ").strip()
    return re.sub(r"\s+", " ", _ASK.sub("", value)).strip()


def quick_math(text: str) -> Optional[str]:
    """The expression for a request that is nothing but a short sum, or None."""
    value = _core(text)
    if not re.search(r"\d", value):
        return None
    symbols = re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(])", " * ", value)
    if _SYMBOLS_ONLY.match(symbols) and "%" not in symbols:
        expression = re.sub(r"\s+", " ", symbols.replace("^", " ** ").replace("*  *", "**")).strip()
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            return None
        return expression if any(isinstance(node, ast.BinOp) for node in ast.walk(tree)) else None
    for pattern, template in _COMPILED:
        match = pattern.fullmatch(value)
        if not match:
            continue
        numbers = [group for group in match.groups() if group is not None]
        if template.startswith("abs:"):
            a, b = sorted((float(numbers[0]), float(numbers[1])), reverse=True)
            return f"{_plain(a)} - {_plain(b)}"
        if template.startswith("pct:"):
            part, whole = numbers if f"is {numbers[0]} of" in value else reversed(numbers)
            return f"{part} / {whole} * 100"
        return template.format(*numbers)
    return None


# ── "150 pages in 5 days, how many a day" ───────────────────────────────────
_PER_ONE = re.compile(r"\b(?:per|each|every|(?:in|for|of) (?:a|an|one|each|every)|a|an|one)\s+([a-z]+)\b")
# Anything that changes the amounts or states a rate already needs more than one division.
_MORE_THAN_A_RATE_TEXT = """
per each every at percent except but after before left remain remaining remains more less fewer extra another half
double twice triple without skip skips skipped lost loses broke broken gave gives away then first last next least most
"""
_MORE_THAN_A_RATE = frozenset(_MORE_THAN_A_RATE_TEXT.split())


def _one(word: str) -> str:
    for ending, single in (("ies", "y"), ("ches", "ch"), ("shes", "sh"), ("sses", "ss"), ("xes", "x")):
        if word.endswith(ending):
            return word[: -len(ending)] + single
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def quick_rate(text: str) -> Optional[str]:
    """The division for "A in N days, how many a day": two numbers, and the thing after one of them is asked about."""
    value = normalize(re.sub(r"\bone(?= [a-z])", "a", tidy(text).lower())).strip().rstrip("?.! ")
    numbers = list(re.finditer(r"(?<![\w.])\d+(?:\.\d+)?(?![\w%])", value))
    if len(numbers) != 2 or len(re.findall(r"\d+(?:\.\d+)?", value)) != 2:
        return None
    given, _, asked = value.rpartition(
        max(re.findall(r"[,.;?]\s|\bhow (?:many|much)\b", value), key=value.rfind, default="\0")
    )
    if not given or re.search(r"\d", asked) or set(re.findall(r"[a-z]+", given)) & _MORE_THAN_A_RATE:
        return None
    counted = []
    for number in numbers:
        noun = re.match(r"\s*([a-z]+)", given[number.end() :])
        counted.append(_one(noun.group(1)) if noun else "")
    units = {_one(word) for word in _PER_ONE.findall(asked)}
    if re.search(r"\beach$", asked) and re.search(r"\b(?:for|between|among|by|to)\s+$", given[: numbers[1].start()]):
        units.add(counted[1])  # "90 rupees for 6 pens, how much each"
    divisors = [index for index, noun in enumerate(counted) if noun and noun in units]
    if len(divisors) != 1:
        return None
    amount, count = numbers[1 - divisors[0]].group(), numbers[divisors[0]].group()
    # "3 packs of 12 pens" already says how many are in a pack.
    states_it = re.match(
        r"\s*[a-z]+\s+(?:of|with|containing|holding|having|have|has|hold)\b", given[numbers[0].end() :]
    )
    if float(count) == 0 or divisors[0] == 0 and states_it:
        return None
    if "how many" in value and float(amount) < float(count):
        return None
    return f"{amount} / {count}"


# ── Short lists ──────────────────────────────────────────────────────────────
_LIST_WORDS = {
    "mean": "mean average",
    "median": "median middle",
    "sum": "sum total add",
    "max": "max maximum largest highest biggest greatest",
    "min": "min minimum smallest lowest least",
    "range": "range",
    "sort_asc": "sort arrange order ascending",
    "sort_desc": "descending",
    "count": "count",
}
_LIST_OP = {word: op for op, words in _LIST_WORDS.items() for word in words.split()}
_LIST_CONDITION_TEXT = """
odd even prime primes positive negative unique distinct different duplicate duplicates above below over under greater
less more fewer than between second third square squares cube cubes multiple multiples divisible
"""
_LIST_CONDITIONS = frozenset(_LIST_CONDITION_TEXT.split())
_LIST_FILLER = FILLER | frozenset(
    ["up", "these", "numbers", "number", "set", "value", "one", "following", "term", "my"]
)


def quick_list(text: str) -> Optional[Tuple[str, List[float]]]:
    """(operation, values) when the request is one operation word plus a list of numbers, else None."""
    value = normalize(tidy(text))
    values = longest_number_list(value)
    if not values or len(re.findall(r"\d+(?:\.\d+)?", value)) != len(values) or re.search(r"[%*/+=]", value):
        return None
    small, large = r"(?:smallest|lowest|least|low|small)", r"(?:largest|highest|greatest|biggest|high|large)"
    phrased = re.sub(rf"\b{small} to {large}\b", "ascending", value)
    words = re.findall(r"[a-z]+", re.sub(rf"\b{large} to {small}\b", "descending", phrased))
    operations = {_LIST_OP[word] for word in words if word in _LIST_OP}
    if operations == {"sort_asc", "sort_desc"}:
        operations = {"sort_desc"}
    if len(operations) != 1:
        return None
    unexplained = [word for word in words if word not in _LIST_OP and word not in _LIST_FILLER]
    # A label in front ("marks 55 60 74, average?") names the numbers. "The sum of the odd numbers" narrows them.
    if len(unexplained) > 1 or set(unexplained) & (NEVER_FILLER | _LIST_CONDITIONS):
        return None
    # "between 4 and 9" is a range of numbers, not a list of two.
    if len(values) == 2 and re.search(r"\b(?:between|from)\b", value):
        return None
    return operations.pop(), values
