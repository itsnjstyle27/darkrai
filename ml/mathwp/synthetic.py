"""Generated multi-step word problems in the style Darkrai's users write.

The public datasets rarely phrase everyday problems the way they come up in
practice ("buys 3 bags with 4 apples each", "pays with a 500 rupee note").
Each structure below is one kind of problem, written as an expression over
named quantities, with several phrasings. The template label is derived by
aligning the expression with the numbers in the generated text, exactly as for
the downloaded datasets, so phrasings may state the numbers in any order.

The last phrasing of every structure with three or more phrasings is held out
as a test of generalization to new wording.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List

from ml.mathwp.data import Problem
from ml.mathwp.expression import AlignmentError, evaluate, masked_text, text_numbers, to_template
from ml.nlu import templates as T

# Numbers that templates use as constants; text numbers must avoid them, or alignment would
# mistake a constant ("twice" -> 2) for a number in the text.
_RESERVED = {1, 2, 3, 7, 12, 24, 60, 100}


@dataclass
class Structure:
    name: str
    expression: str  # over a, b, c, d
    phrasings: List[str]
    numbers: Callable[[random.Random], Dict[str, int]]


def _n(rng: random.Random, low: int, high: int) -> int:
    while True:
        value = rng.randint(low, high)
        if value not in _RESERVED:
            return value


def _distinct(values: Dict[str, int]) -> bool:
    return len(set(values.values())) == len(values)


def _a_b(low: int, high: int, low2: int, high2: int) -> Callable[[random.Random], Dict[str, int]]:
    return lambda rng: {"a": _n(rng, low, high), "b": _n(rng, low2, high2)}


def _more(rng: random.Random) -> Dict[str, int]:
    a = _n(rng, 5, 400)
    return {"a": a, "b": _n(rng, a + 4, a + 400)}


def _less(rng: random.Random) -> Dict[str, int]:
    b = _n(rng, 4, 300)
    return {"a": _n(rng, b + 4, b + 500), "b": b}


def _divisible(rng: random.Random) -> Dict[str, int]:
    b = _n(rng, 4, 40)
    return {"a": b * _n(rng, 4, 60), "b": b}


def _not_divisible(rng: random.Random) -> Dict[str, int]:
    b = _n(rng, 4, 25)
    return {"a": b * _n(rng, 4, 40) + rng.randint(1, b - 1), "b": b}


def _start_groups(rng: random.Random) -> Dict[str, int]:
    return {"a": _n(rng, 4, 200), "b": _n(rng, 4, 30), "c": _n(rng, 4, 30)}


def _groups_used(rng: random.Random) -> Dict[str, int]:
    b, c = _n(rng, 4, 30), _n(rng, 4, 30)
    return {"a": b, "b": c, "c": _n(rng, 4, max(5, b * c - 1))}


def _change(rng: random.Random) -> Dict[str, int]:
    a, b = _n(rng, 4, 90), _n(rng, 4, 20)
    return {"a": a, "b": b, "c": a * b + _n(rng, 5, 400)}


def _four(rng: random.Random) -> Dict[str, int]:
    return {"a": _n(rng, 4, 20), "b": _n(rng, 5, 200), "c": _n(rng, 4, 20), "d": _n(rng, 5, 200)}


def _sold_twice(rng: random.Random) -> Dict[str, int]:
    b, c = _n(rng, 4, 150), _n(rng, 4, 150)
    return {"a": b + c + _n(rng, 4, 300), "b": b, "c": c}


def _keep_share(rng: random.Random) -> Dict[str, int]:
    c = _n(rng, 4, 20)
    b = _n(rng, 4, 60)
    return {"a": b + c * _n(rng, 4, 40), "b": b, "c": c}


def _goal(rng: random.Random) -> Dict[str, int]:
    a, b = _n(rng, 5, 500), _n(rng, 5, 200)
    return {"a": a, "b": b, "c": a + b * _n(rng, 4, 30)}


def _percent(rng: random.Random) -> Dict[str, int]:
    return {"a": rng.choice([5, 10, 15, 20, 25, 30, 40, 45, 50, 75]), "b": _n(rng, 4, 400) * 20}


def _three(rng: random.Random) -> Dict[str, int]:
    return {"a": _n(rng, 30, 99), "b": _n(rng, 30, 99), "c": _n(rng, 30, 99)}


STRUCTURES: List[Structure] = [
    Structure(
        "add_more",
        "a + b",
        [
            "{name} has {a} {items}. {Pron} buys {b} more. How many {items} does {pron} have now?",
            "There were {a} {items} in the store. {b} more {items} arrived today. How many {items} are there now?",
            "{name} collected {a} {items} on Monday and {b} {items} on Tuesday. How many {items} did {pron} collect in all?",
            "A shop sold {a} {items} last week and {b} {items} this week. How many {items} were sold altogether?",
        ],
        _a_b(4, 900, 4, 900),
    ),
    Structure(
        "take_away",
        "a - b",
        [
            "{name} had {a} {items} and gave away {b}. How many {items} are left?",
            "There are {a} {items} in a warehouse. {b} of them are shipped out. How many {items} remain?",
            "{name} made {a} {items} and sold {b} of them. How many {items} does {pron} have left?",
            "A {container} held {a} {items}. After {b} were removed, how many {items} were still in it?",
        ],
        _less,
    ),
    Structure(
        "compare_more",
        "b - a",
        [
            "{name} has {a} {items} and {other} has {b} {items}. How many more {items} does {other} have?",
            "A small {container} holds {a} {items} and a big one holds {b}. How many more {items} does the big one hold?",
            "{name} read {a} pages and {other} read {b} pages. How many more pages did {other} read than {name}?",
        ],
        _more,
    ),
    Structure(
        "groups_each",
        "a * b",
        [
            "{name} buys {a} {containers} with {b} {items} in each. How many {items} does {pron} buy?",
            "There are {a} {containers} and each {container} holds {b} {items}. How many {items} are there in total?",
            "Each {container} has {b} {items}. How many {items} are in {a} {containers}?",
            "{a} {people} each brought {b} {items}. How many {items} did they bring altogether?",
        ],
        _a_b(4, 60, 4, 60),
    ),
    Structure(
        "start_plus_groups",
        "a + b * c",
        [
            "{name} has {a} {items}. {Pron} buys {b} {containers} with {c} {items} each. How many {items} does {pron} have now?",
            "A shop had {a} {items}. It received {b} {containers} of {c} {items} each. How many {items} does it have now?",
            "There were {a} {items} on the shelf. Then {b} {containers} holding {c} {items} each were added. How many {items} are on the shelf now?",
        ],
        _start_groups,
    ),
    Structure(
        "groups_minus_used",
        "a * b - c",
        [
            "{name} bought {a} {containers} with {b} {items} each and used {c} of them. How many {items} are left?",
            "A school orders {a} {containers} of {b} {items} each. If {c} {items} are damaged, how many good {items} are there?",
            "There are {a} {containers} with {b} {items} in each. {c} {items} are sold. How many {items} remain?",
        ],
        _groups_used,
    ),
    Structure(
        "price_quantity",
        "a * b",
        [
            "One {item} costs {a} {cur}. How much do {b} {items} cost?",
            "{name} buys {b} {items} at {a} {cur} each. How much does {pron} spend?",
            "If a {item} is priced at {a} {cur}, what is the cost of {b} {items}?",
        ],
        _a_b(5, 900, 4, 40),
    ),
    Structure(
        "change_from_note",
        "c - a * b",
        [
            "{Items} cost {a} {cur} each. {name} buys {b} {items} and pays with a {c} {cur} note. How much change does {pron} get?",
            "{name} has {c} {cur}. {Pron} buys {b} {items} at {a} {cur} each. How much money is left?",
            "With {c} {cur}, {name} bought {b} {items} costing {a} {cur} each. How much does {pron} have left?",
        ],
        _change,
    ),
    Structure(
        "two_purchases",
        "a * b + c * d",
        [
            "{name} buys {a} {items} at {b} {cur} each and {c} {items2} at {d} {cur} each. How much does {pron} spend in total?",
            "A {item} costs {b} {cur} and a {item2} costs {d} {cur}. What is the total cost of {a} {items} and {c} {items2}?",
            "{name} bought {a} {items} for {b} {cur} each and {c} {items2} for {d} {cur} each. What did {pron} pay altogether?",
        ],
        _four,
    ),
    Structure(
        "sold_twice",
        "a - b - c",
        [
            "A baker made {a} {items}. {Pron2} sold {b} in the morning and {c} in the afternoon. How many {items} are left?",
            "{name} had {a} {cur}. {Pron} spent {b} {cur} on lunch and {c} {cur} on a book. How much money is left?",
            "There were {a} {items} in a {container}. {name} took {b} and then {other} took {c}. How many {items} remain?",
        ],
        _sold_twice,
    ),
    Structure(
        "share_equally",
        "a / b",
        [
            "{a} {items} are shared equally among {b} {people}. How many {items} does each get?",
            "{name} packs {a} {items} equally into {b} {containers}. How many {items} go into each {container}?",
            "If {b} {people} split {a} {cur} equally, how much does each one get?",
        ],
        _divisible,
    ),
    Structure(
        "keep_then_share",
        "(a - b) / c",
        [
            "{name} has {a} {items}. {Pron} keeps {b} and shares the rest equally among {c} {people}. How many does each get?",
            "Out of {a} {items}, {b} are set aside and the rest are packed equally into {c} {containers}. How many {items} are in each {container}?",
            "{name} had {a} {cur}. After spending {b} {cur}, {pron} divides the rest equally among {c} {people}. How much does each get?",
        ],
        _keep_share,
    ),
    Structure(
        "how_many_groups",
        "a / b",
        [
            "{name} has {a} {items} and puts {b} in each {container}. How many {containers} does {pron} fill?",
            "How many {containers} of {b} {items} each can be made from {a} {items}?",
            "{a} {items} are packed {b} to a {container}. How many {containers} are needed?",
        ],
        _divisible,
    ),
    Structure(
        "left_over",
        "a % b",
        [
            "{name} puts {a} {items} into {containers} of {b}. How many {items} are left over?",
            "{a} {items} are packed {b} to a {container}. How many {items} remain unpacked?",
        ],
        _not_divisible,
    ),
    Structure(
        "distance",
        "a * b",
        [
            "A {vehicle} travels at {a} km per hour for {b} hours. How far does it go?",
            "{name} cycles at {a} km an hour. How many km does {pron} cover in {b} hours?",
            "Moving at {a} km per hour, how far does a {vehicle} go in {b} hours?",
        ],
        _a_b(10, 90, 4, 11),
    ),
    Structure(
        "speed",
        "a / b",
        [
            "A {vehicle} covers {a} km in {b} hours. What is its average speed in km per hour?",
            "{name} walked {a} km in {b} hours. How many km did {pron} walk per hour?",
            "In {b} hours a {vehicle} travels {a} km. What is its speed?",
        ],
        _divisible,
    ),
    Structure(
        "travel_time",
        "a / b",
        [
            "A {vehicle} travels {a} km at {b} km per hour. How many hours does the trip take?",
            "How long does it take to drive {a} km at {b} km per hour?",
        ],
        _divisible,
    ),
    Structure(
        "per_litre",
        "a / b",
        [
            "A {vehicle} goes {a} km on {b} litres of fuel. How many km does it go per litre?",
            "A {vehicle} uses {b} litres of fuel for a {a} km trip. How many km does it travel on each litre?",
            "On {b} litres of fuel, a {vehicle} covers {a} km. What is its mileage in km per litre?",
        ],
        _divisible,
    ),
    Structure(
        "per_week",
        "a * 7",
        [
            "{name} reads {a} pages every day. How many pages does {pron} read in a week?",
            "A {vehicle} makes {a} trips a day. How many trips does it make in a week?",
        ],
        _a_b(4, 90, 4, 5),
    ),
    Structure(
        "hours_to_minutes",
        "a * 60",
        [
            "A job takes {a} hours. How many minutes is that?",
            "{name} practised for {a} hours. How many minutes did {pron} practise?",
        ],
        _a_b(4, 30, 4, 5),
    ),
    Structure(
        "percent_of",
        "a / 100 * b",
        [
            "{a}% of the {b} {items} in a shop are red. How many {items} are red?",
            "A class has {b} students and {a} percent of them passed. How many students passed?",
            "Out of {b} {items}, {a}% are defective. How many {items} are defective?",
        ],
        _percent,
    ),
    Structure(
        "discount",
        "b * (1 - a / 100)",
        [
            "A {item} costs {b} {cur}. It is sold at a {a}% discount. What is the sale price?",
            "{name} buys a {item} priced at {b} {cur} with {a} percent off. How much does {pron} pay?",
            "After a {a}% discount, what does a {b} {cur} {item} cost?",
        ],
        _percent,
    ),
    Structure(
        "price_increase",
        "b * (1 + a / 100)",
        [
            "A {item} costs {b} {cur} before a {a}% tax. What is the price after tax?",
            "The price of a {item} was {b} {cur}. It went up by {a} percent. What is the new price?",
        ],
        _percent,
    ),
    Structure(
        "average_of_three",
        "(a + b + c) / 3",
        [
            "{name} scored {a} in maths, {b} in science and {c} in history. What is {poss} average score?",
            "A shop sold {a} {items} on Monday, {b} on Tuesday and {c} on Wednesday. What is the average number sold per day?",
        ],
        _three,
    ),
    Structure(
        "twice_total",
        "a + 2 * a",
        [
            "{name} has {a} {items}. {other} has twice as many. How many {items} do they have together?",
            "On Monday a shop sold {a} {items}. On Tuesday it sold twice as many. How many {items} were sold on both days?",
        ],
        _a_b(4, 400, 4, 5),
    ),
    Structure(
        "half_total",
        "a + a / 2",
        [
            "{name} sold {a} {items} in April and half as many in May. How many {items} did {pron} sell in both months?",
            "A farm picked {a} {items} on Monday and half as many on Tuesday. How many {items} were picked in total?",
        ],
        lambda rng: {"a": 2 * _n(rng, 4, 300)},
    ),
    Structure(
        "times_as_many",
        "a * b",
        [
            "{name} has {a} {items}. {other} has {b} times as many. How many {items} does {other} have?",
            "A {container} holds {a} {items}. A crate holds {b} times as many. How many {items} does the crate hold?",
        ],
        _a_b(4, 90, 4, 9),
    ),
    Structure(
        "rectangle_area",
        "a * b",
        [
            "A garden is {a} m long and {b} m wide. What is its area?",
            "What is the area of a room that is {a} m by {b} m?",
        ],
        _a_b(4, 90, 4, 60),
    ),
    Structure(
        "rectangle_perimeter",
        "2 * (a + b)",
        [
            "A garden is {a} m long and {b} m wide. What is its perimeter?",
            "How much fencing is needed to go around a field {a} m long and {b} m wide?",
        ],
        _a_b(4, 90, 4, 60),
    ),
    Structure(
        "earnings",
        "a * b",
        [
            "{name} earns {a} {cur} per {period}. How much does {pron} earn in {b} {periods}?",
            "A worker is paid {a} {cur} for each {period}. What does the worker earn for {b} {periods}?",
        ],
        _a_b(50, 900, 4, 30),
    ),
    Structure(
        "savings_goal",
        "(c - a) / b",
        [
            "{name} has saved {a} {cur} and saves {b} {cur} every week. How many weeks until {pron} has {c} {cur}?",
            "{name} needs {c} {cur} for a bike. {Pron} already has {a} {cur} and saves {b} {cur} a week. How many weeks will it take?",
        ],
        _goal,
    ),
]


def _render(text: str, values: Dict[str, int], rng: random.Random) -> str:
    name, pronoun = rng.choice(T.NAMES)
    other = rng.choice([n for n, _ in T.NAMES if n != name])
    item, items = rng.choice(T.ITEMS)
    item2, items2 = rng.choice([pair for pair in T.ITEMS if pair[0] != item])
    container, containers = rng.choice(T.CONTAINERS)
    people = rng.choice(T.GROUPS_OF_PEOPLE)[1]
    period, periods = rng.choice(T.PERIODS)
    fields = {
        "name": name,
        "other": other,
        "pron": pronoun,
        "Pron": pronoun.capitalize(),
        "Pron2": rng.choice(["She", "He"]),
        "poss": {"she": "her", "he": "his"}.get(pronoun, "their"),
        "item": item,
        "items": items,
        "Items": items.capitalize(),
        "item2": item2,
        "items2": items2,
        "container": container,
        "containers": containers,
        "people": people,
        "period": period,
        "periods": periods,
        "cur": rng.choice(T.CURRENCIES),
        "vehicle": rng.choice(T.VEHICLES),
        **{
            key: (f"{value:,}" if value >= 1000 and rng.random() < 0.5 else str(value)) for key, value in values.items()
        },
    }
    return text.format(**fields)


def generate(per_structure: int, split: str, seed: int = 13) -> List[Problem]:
    """``split="train"`` uses all phrasings but each structure's last (when it has 3+); ``"test"`` only that one."""
    rng = random.Random(seed if split == "train" else seed + 1)
    problems: List[Problem] = []
    for structure in STRUCTURES:
        held_out = structure.phrasings[-1:] if len(structure.phrasings) >= 3 else []
        pool = [p for p in structure.phrasings if p not in held_out] if split == "train" else held_out
        if not pool:
            continue
        made, attempts = 0, 0
        while made < per_structure and attempts < per_structure * 20:
            attempts += 1
            values = structure.numbers(rng)
            if not _distinct(values):
                continue
            text = _render(rng.choice(pool), values, rng)
            concrete = structure.expression
            for key, value in values.items():
                concrete = concrete.replace(key, str(value)) if len(key) == 1 else concrete
            answer = evaluate(structure.expression.replace("a", "n1").replace("b", "n2").replace("c", "n3").replace("d", "n4"),
                              [values.get(k, 0) for k in "abcd"])  # fmt: skip
            numbers = text_numbers(text)
            try:
                template = to_template(concrete, numbers)
            except AlignmentError:
                continue
            if answer is None or evaluate(template, numbers) != answer:
                continue
            problems.append(
                Problem(
                    text,
                    masked_text(text),
                    template,
                    answer,
                    "darkrai_wp",
                    split,
                    f"wp-{split}-{structure.name}-{made}",
                )
            )
            made += 1
    rng.shuffle(problems)
    return problems
