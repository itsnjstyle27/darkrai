"""Word lists for reading short, casual questions about a table.

A question is only answered when every word in it has a job: it names a column
or value, it asks for an operation, or it is filler listed here. A word with no
job ("total revenue for *drones*") must never be dropped, so when in doubt a
word stays out of these lists.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, FrozenSet, List, Set, Tuple


def _set(text: str) -> FrozenSet[str]:
    return frozenset(text.split())


# ── Operations ───────────────────────────────────────────────────────────────
OPERATIONS: Dict[str, FrozenSet[str]] = {
    "mean": _set("average mean avg averages typical typically"),
    "median": _set("median"),
    "sum": _set("total sum overall altogether combined totals sums"),
    "max": _set(
        "highest max maximum largest biggest top best most greatest peak leading topped topper topping tops leads strongest"
    ),
    "min": _set("lowest min minimum smallest least worst fewest bottom weakest poorest"),
    "distinct": _set("different unique distinct"),
    "share": _set("percent percentage % share proportion fraction contribution"),
    "compare": _set("compare compared comparison vs versus difference between"),
}
OPERATION_OF: Dict[str, str] = {word: op for op, words in OPERATIONS.items() for word in words}
COUNT_PHRASES = [
    ("how", "many"),
    ("number", "of"),
    ("count", "of"),
    ("no", "of"),
    ("count",),
    ("counts",),
    ("headcount",),
]
ORDINALS = {"second": 2, "third": 3, "fourth": 4, "fifth": 5}
# Opinions about a number. They read as highest and lowest, except where a low number is the good one.
SUBJECTIVE = _set("best worst strongest weakest poorest")
LOWER_IS_BETTER = _set(
    """
    price cost fare fee expense expenses spend spending expenditure tariff late delay delays absence absences absent
    error errors defect defects complaint complaints returns refunds duration time latency debt loss losses rank
    """
)
# "cheapest" names a direction and a kind of measure at once.
IMPLIED: Dict[str, Tuple[str, FrozenSet[str]]] = {
    "cheapest": ("min", _set("price cost fare fee amount tariff rent rate")),
    "expensive": ("max", _set("price cost fare fee amount tariff rent rate")),
    "costliest": ("max", _set("price cost fare fee amount tariff rent rate")),
    "priciest": ("max", _set("price cost fare fee amount tariff rent rate")),
    "oldest": ("max", _set("age")),
    "youngest": ("min", _set("age")),
    "heaviest": ("max", _set("weight load")),
    "lightest": ("min", _set("weight load")),
    "tallest": ("max", _set("height")),
    "shortest": ("min", _set("height distance duration length stay nights days hours minutes runtime")),
    "longest": ("max", _set("distance duration length delay stay nights days hours minutes runtime")),
}

# ── Grouping, filters and comparisons ────────────────────────────────────────
GROUP_WORDS = _set("by per each every wise across")
EXCLUDE_WORDS = _set("except excluding without excludes minus")
COMPARATORS: List[Tuple[Tuple[str, ...], str]] = [
    (("greater", "than", "or", "equal", "to"), ">="),
    (("less", "than", "or", "equal", "to"), "<="),
    (("more", "than"), ">"),
    (("greater", "than"), ">"),
    (("higher", "than"), ">"),
    (("less", "than"), "<"),
    (("fewer", "than"), "<"),
    (("lower", "than"), "<"),
    (("older", "than"), ">"),
    (("younger", "than"), "<"),
    (("heavier", "than"), ">"),
    (("lighter", "than"), "<"),
    (("taller", "than"), ">"),
    (("shorter", "than"), "<"),
    (("longer", "than"), ">"),
    (("at", "least"), ">="),
    (("at", "most"), "<="),
    (("up", "to"), "<="),
    (("above",), ">"),
    (("over",), ">"),
    (("exceeding",), ">"),
    (("beyond",), ">"),
    (("below",), "<"),
    (("under",), "<"),
    ((">", "="), ">="),
    (("<", "="), "<="),
    ((">",), ">"),
    (("<",), "<"),
]
# Comparisons that also name what is compared.
COMPARED: Dict[str, FrozenSet[str]] = {
    "older": _set("age"),
    "younger": _set("age"),
    "heavier": _set("weight load"),
    "lighter": _set("weight load"),
    "taller": _set("height"),
    "shorter": _set("height length duration distance"),
    "longer": _set("length duration distance"),
}
MONTHS: Dict[str, int] = {
    name: number
    for number, names in enumerate(
        [
            "january jan",
            "february feb",
            "march mar",
            "april apr",
            "may",
            "june jun",
            "july jul",
            "august aug",
            "september sep sept",
            "october oct",
            "november nov",
            "december dec",
        ],
        start=1,
    )
    for name in names.split()
}

# ── Words that carry no filter and no operation ──────────────────────────────
FILLER = _set(
    """
    a an the of in on at to for from with within among amongst out into and or as
    is are was were be been being am do does did done has have had having can could would will shall should
    what which who whom whose where how much many when
    me my i we our us you your it its this that these those them they their he she his her there here
    show give tell list find get display name names print see check know want need let say calculate compute work
    please kindly just also only so then ok okay hey hi well all any some every
    data dataset datasets table file csv sheet spreadsheet rows row records record entry entries column
    value values figure figures number numbers amount
    make made makes making earn earned earns bring brings brought generate generated generates generating
    sell sold sells selling score scored scores spend spent spends pay paid pays buy bought buys gross grossed
    account accounts accounted come comes came produce produced contribute contributed contributes
    record recorded records report reported register registered log logged go went
    s th st nd rd ' " ? . , ! : ; ( ) - / & =
    popular common frequent
    stay stays stayed staying rupee rupees rs inr dollar dollars usd euro euros eur pound pounds gbp
    using use based got gets currently available exist exists present appear appears include includes included
    """
)
# Real restrictions or operations no template computes. Listed so that nothing (not even a confident
# language model) may treat them as filler.
NEVER_FILLER = _set(
    """
    today yesterday tomorrow now week weekly weekday weekend daily day days month months quarter quarterly year years
    yearly annual annually last next previous current recent recently latest first earliest newest ago since until before after
    not no never none neither nor except but if unless
    growth grow grew growing change changed trend trends trending increase increased decrease decreased drop dropped
    forecast predict predicted expected projected correlation correlate relationship cumulative running moving
    percentile quartile deviation variance spread range ratio rate margin per
    double half twice triple times divided multiplied plus worth
    """
)

# ── Which measure a question means when it names none ────────────────────────
MONEY_IN = _set("revenue sales income earnings turnover takings proceeds amount total salary wage")
MONEY_OUT = _set(
    "amount spend spending spent expense expenses expenditure cost costs payment payments price bill salary wage"
)
QUANTITY = _set("units unit quantity qty pieces count volume stock")
SCORE = _set("cgpa gpa sgpa marks mark score scores grade grades percentage points result rating")
CURRENCY = _set("rupee rupees rs inr dollar dollars usd euro euros eur pound pounds gbp")
MEASURE_HINTS: List[Tuple[FrozenSet[str], FrozenSet[str]]] = [
    (
        _set("make made makes making earn earned earns bring brings brought generate generated generates gross"),
        MONEY_IN,
    ),
    (_set("spend spent spends spending pay paid pays cost costs"), MONEY_OUT),
    (_set("sell sold sells selling buy bought buys ordered"), QUANTITY),
    (_set("topped topper scored score scores tops"), SCORE),
    (_set("stay stays stayed staying"), _set("nights days duration stay")),
    (CURRENCY, MONEY_IN | MONEY_OUT),
]
# "The most popular product" is the one sold most, or else the one with the most rows.
POPULAR = _set("popular common frequent")
SOLD = _set("units unit quantity qty sold")
PLACE_WORDS = _set("city town place location country state region area address branch store site venue destination")
PERSON_WORDS = _set(
    """
    by name person people employee student customer player member staff user author owner teacher doctor patient
    salesperson rep manager passenger client driver candidate buyer seller worker agent guest visitor tenant resident
    traveller traveler subscriber supplier vendor artist singer actor director coach officer assignee
    """
)

# Asked word -> column words it may stand for. One-directional and deliberately small: "profit" is
# not revenue, and "cost" is not revenue, so neither is here; those become questions or refusals.
SYNONYMS: Dict[str, FrozenSet[str]] = {
    "sales": _set("revenue income turnover"),
    "sale": _set("revenue income turnover"),
    "earnings": _set("revenue income sales turnover salary"),
    "earning": _set("revenue income sales turnover salary"),
    "income": _set("revenue salary earnings"),
    "turnover": _set("revenue sales"),
    "takings": _set("revenue sales income"),
    "revenue": _set("sales turnover income"),
    "money": _set("revenue amount sales income"),
    "spending": _set("amount cost expense expenses expenditure spend"),
    "spend": _set("amount cost expense expenses expenditure spending"),
    "spent": _set("amount cost expense expenses expenditure spending spend"),
    "expense": _set("amount cost expenses expenditure"),
    "expenses": _set("amount cost expense expenditure"),
    "expenditure": _set("amount cost expense expenses spend"),
    "paid": _set("amount payment price"),
    "payment": _set("amount"),
    "payments": _set("amount"),
    "pay": _set("salary wage wages amount"),
    "wage": _set("salary pay"),
    "wages": _set("salary pay"),
    "salary": _set("pay wage wages"),
    "cost": _set("price amount expense"),
    "costs": _set("price amount expense"),
    "quantity": _set("units qty"),
    "qty": _set("units quantity"),
    "units": _set("quantity qty"),
    "unit": _set("quantity qty"),
    "pieces": _set("units quantity qty"),
    "gpa": _set("cgpa sgpa"),
    "cgpa": _set("gpa"),
    "grade": _set("cgpa gpa marks score"),
    "grades": _set("cgpa gpa marks score"),
    "marks": _set("cgpa gpa score grade points percentage"),
    "score": _set("cgpa gpa marks rating points"),
    "scores": _set("cgpa gpa marks rating points"),
    "points": _set("score marks"),
    "stars": _set("rating"),
    "old": _set("age"),
    "tall": _set("height"),
    "far": _set("distance km kilometres kilometers miles"),
    "heavy": _set("weight"),
    "presence": _set("attendance"),
    "area": _set("region zone territory"),
    "zone": _set("region area territory"),
    "territory": _set("region zone area"),
    "item": _set("product"),
    "items": _set("product"),
    "goods": _set("product"),
    "type": _set("category genre kind"),
    "types": _set("category genre kind"),
    "kind": _set("category genre type"),
    "town": _set("city"),
    "client": _set("customer"),
    "clients": _set("customer"),
    "buyer": _set("customer"),
    "department": _set("branch dept team"),
    "stream": _set("branch department"),
    "dept": _set("department branch"),
    "worker": _set("employee"),
    "staff": _set("employee"),
    "film": _set("movie title"),
    "films": _set("movie title"),
}
# Columns where a total means nothing: the default is an average, and groups compare by average.
RATE_WORDS = _set(
    """
    average avg mean rate rating ratio percent percentage pct score cgpa gpa sgpa grade marks mark price age temperature
    temp height weight speed attendance margin discount experience rank index bmi humidity salary wage tariff fare fee
    satisfaction efficiency occupancy percentile stars mileage duration delay
    """
)
# Numbers that label a row rather than measure it.
LABEL_WORDS = _set("semester year level floor class month quarter week attempt batch grade stars")
ID_WORDS = _set("id ids no number code pin pincode zip zipcode phone mobile roll sku serial uuid key index")
# Lower-case short words that are English first and category codes second ("tell me", "in").
SHORT_ENGLISH = _set(
    """
    a an am as at be by do go he hi i if in is it me my no of on or so to up us we all and any are can for get had has
    her him his how its let may new not now off old one our out own per see she the too top two use was way who why yes
    you
    """
)


@lru_cache(maxsize=1)
def english_words() -> FrozenSet[str]:
    """Whole words in the sentence encoder's vocabulary (about 22,000 common English words).

    Used to tell a typo ("averge") from a real word that is not in the data ("store"): only the
    first may be corrected without asking. Empty when the encoder is not available.
    """
    try:
        from backend.memory.memory import _get_sentence_encoder

        vocabulary: Set[str] = set(_get_sentence_encoder("all-MiniLM-L6-v2").tokenizer.get_vocab())
    except Exception:
        return frozenset()
    return frozenset(word for word in vocabulary if len(word) > 2 and re.fullmatch(r"[a-z]+", word))
