"""Procedurally generated evaluation tasks with programmatic answer checkers.

Every task has a ground-truth answer computed independently of the agent, so
success is measured, never self-reported. Categories:

* arithmetic   — natural-language arithmetic (calculator)
* list_stats   — statistics/filters over inline number lists (python)
* sequences    — Fibonacci, factorials, primality (python)
* dataset_qa   — questions over the bundled CSV datasets (python + load_dataset)
* document_qa  — questions answered by the bundled documents (document_search)
* multi_step   — dependent steps whose second step consumes the first result
* knowledge    — encyclopedic questions (web_search; online only)
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.llm.synthesizer import summarize_output

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
OFFLINE_CATEGORIES = ["arithmetic", "list_stats", "sequences", "dataset_qa", "document_qa", "multi_step"]


@dataclass
class EvalTask:
    task_id: str
    category: str
    prompt: str
    expected_tool: str
    check: Dict[str, Any]
    meta: Dict[str, Any] = field(default_factory=dict)
    turns: List[str] = field(default_factory=list)  # earlier questions of the same conversation
    data: Optional[str] = None  # a file in tasks/data that replaces the bundled examples

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── Checking ─────────────────────────────────────────────────────────────────
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers(text: str) -> List[float]:
    return [float(n) for n in _NUMBER.findall(text.replace(",", ""))]


def check_output(task: EvalTask, outputs: List[Any]) -> bool:
    """True when the task's verified outputs contain the expected answer."""
    text = "\n".join(summarize_output(output, limit=20_000) for output in outputs if output is not None)
    kind, value = task.check["type"], task.check["value"]
    if kind == "only_number":
        # The answer must be this number and no other: printing the revenue of every
        # region does not answer "revenue in south".
        found = _answer_numbers(outputs[-1]) if outputs else []
        tolerance = float(task.check.get("tolerance", 6e-5))
        return len(found) == 1 and math.isclose(found[0], float(value), rel_tol=1e-6, abs_tol=tolerance)
    if kind == "number":
        return any(math.isclose(found, float(value), rel_tol=1e-6, abs_tol=6e-5) for found in _numbers(text))
    if kind == "final_number":
        last = summarize_output(outputs[-1], limit=20_000) if outputs else ""
        return any(math.isclose(found, float(value), rel_tol=1e-6, abs_tol=6e-5) for found in _numbers(last))
    if kind == "contains":
        return all(str(part).lower() in text.lower() for part in (value if isinstance(value, list) else [value]))
    if kind == "exact_line":
        return any(line.strip() == str(value) for line in text.splitlines())
    if kind == "contains_only":
        # The answer must name the expected value and none of the alternatives,
        # so printing every group does not count as answering "which one".
        lowered = text.lower()
        wanted = value if isinstance(value, list) else [value]
        return all(str(item).lower() in lowered for item in wanted) and not any(
            str(other).lower() in lowered for other in task.check["exclude"]
        )
    raise ValueError(f"Unknown check type {kind}")


def _answer_numbers(output: Any) -> List[float]:
    """The numbers one tool output reports as its answer (a calculator's result, not its expression)."""
    if isinstance(output, dict) and isinstance(output.get("result"), (int, float)):
        return [float(output["result"])]
    return _numbers(summarize_output(output, limit=20_000)) if output is not None else []


HANDWRITTEN_TASKS = Path(__file__).resolve().parent / "tasks" / "handwritten.json"


def load_handwritten(path: Path = HANDWRITTEN_TASKS) -> List[EvalTask]:
    """Hand-written prompts (see the file's description). ``decline`` tasks expect no claimed success."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalTask(
            item["id"],
            item["category"],
            item["prompt"],
            item.get("expected_tool", "any"),
            item["check"],
            turns=item.get("turns", []),
            data=item.get("data"),
        )
        for item in data["tasks"]
    ]


# ── Generators ───────────────────────────────────────────────────────────────
def _arithmetic(rng: random.Random, index: int) -> EvalTask:
    a, b, c = rng.randint(12, 480), rng.randint(2, 40), rng.randint(5, 300)
    templates = [
        (f"Compute {a} times {b}, then add {c}", a * b + c),
        (f"What is {a} plus {b} minus {c}?", a + b - c),
        (f"Calculate the sum of {a}, {b} and {c}", a + b + c),
        (f"Divide {a * b} by {b}, then multiply the quotient by {c}", a * c),
        (f"Take {b} percent of {a * 100}, then subtract {c}", b * a - c),
        (f"Work out the product of {a} and {b}", a * b),
        (f"How much is {b} to the power of 2 plus {c}?", b**2 + c),
        (f"Calculate ({a} + {b}) * {c / 5:.0f}", (a + b) * round(c / 5)),
    ]
    prompt, answer = templates[index % len(templates)]
    return EvalTask(f"arith_{index}", "arithmetic", prompt, "calculator", {"type": "number", "value": answer})


def _list_stats(rng: random.Random, index: int) -> EvalTask:
    values = rng.sample(range(2, 99), rng.randint(5, 8))
    listing = ", ".join(map(str, values))
    threshold = sorted(values)[len(values) // 2]
    k = rng.randint(2, 3)
    primes = sorted(v for v in values if v > 1 and all(v % d for d in range(2, int(v**0.5) + 1)))
    templates: List[Tuple[str, Dict[str, Any]]] = [
        (f"Find the median of these samples: {listing}", {"type": "number", "value": statistics.median(values)}),
        (f"What is the mean of {listing}?", {"type": "number", "value": statistics.mean(values)}),
        (
            f"Return the top {k} values from these scores in descending order: {listing}",
            {"type": "exact_line", "value": str(sorted(values, reverse=True)[:k])},
        ),
        (f"Which of these numbers are prime? {listing}", {"type": "exact_line", "value": str(primes)}),
        (
            f"List the values above {threshold} from {listing}",
            {"type": "exact_line", "value": str([v for v in values if v > threshold])},
        ),
        (f"Sort these readings in ascending order: {listing}", {"type": "exact_line", "value": str(sorted(values))}),
        (f"What is the range of {listing}?", {"type": "number", "value": max(values) - min(values)}),
    ]
    prompt, check = templates[index % len(templates)]
    return EvalTask(f"list_{index}", "list_stats", prompt, "python", check)


def _sequence_bank() -> List[Tuple[str, Dict[str, Any]]]:
    bank: List[Tuple[str, Dict[str, Any]]] = []
    for n in range(6, 41):
        fib = [0, 1]
        while len(fib) < n:
            fib.append(fib[-1] + fib[-2])
        bank.append(
            (
                f"Evaluate the Fibonacci series up to the {n}th term and compute the sum",
                {"type": "number", "value": sum(fib[:n])},
            )
        )
        bank.append((f"Compute the sum of the first {n} Fibonacci numbers", {"type": "number", "value": sum(fib[:n])}))
        bank.append((f"List the first {n} Fibonacci numbers", {"type": "exact_line", "value": str(fib[:n])}))
    for n in range(3, 21):
        bank.append((f"What is the factorial of {n}?", {"type": "number", "value": math.factorial(n)}))
        bank.append((f"Calculate the factorial of {n}", {"type": "number", "value": math.factorial(n)}))
    for n in range(41, 400, 6):
        is_prime = all(n % d for d in range(2, int(n**0.5) + 1))
        bank.append((f"Is {n} a prime number?", {"type": "exact_line", "value": str(is_prime)}))
    return bank


def _sequences(rng: random.Random, index: int) -> EvalTask:
    prompt, check = _BANKS["sequences"][index % len(_BANKS["sequences"])]
    return EvalTask(f"seq_{index}", "sequences", prompt, "python", check)


def _load_csv(name: str) -> List[Dict[str, Any]]:
    with open(EXAMPLES / "datasets" / f"{name}.csv", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = int(value)
            except ValueError:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


_REDUCERS: Dict[str, Callable[[List[float]], float]] = {
    "total": sum,
    "average": statistics.mean,
    "median": statistics.median,
    "highest": max,
    "lowest": min,
}
_DATASETS = {
    "sales": {"numeric": ["units", "revenue"], "groups": ["region", "product"]},
    "students": {"numeric": ["cgpa", "attendance"], "groups": ["branch", "semester"]},
}


def _dataset_bank() -> List[Tuple[str, Dict[str, Any]]]:
    """Operation × column × grouping × phrasing over the bundled CSVs, with computed answers."""
    bank: List[Tuple[str, Dict[str, Any]]] = []
    for name, spec in _DATASETS.items():
        rows = _load_csv(name)
        bank.append((f"How many rows are in the {name} dataset?", {"type": "number", "value": len(rows)}))
        for column in spec["numeric"]:
            values = [row[column] for row in rows]
            for op, reducer in _REDUCERS.items():
                value = reducer(values)
                bank.append((f"What is the {op} {column} in the {name} dataset?", {"type": "number", "value": value}))
                bank.append((f"Find the {op} {column} in the {name} data", {"type": "number", "value": value}))
                for group in spec["groups"]:
                    groups: Dict[Any, List[float]] = {}
                    for row in rows:
                        groups.setdefault(row[group], []).append(row[column])
                    key = sorted(groups)[0]
                    expected = round(reducer(groups[key]), 4)
                    fragment = f"{key!r}: {expected!r}"
                    bank.append(
                        (
                            f"What is the {op} {column} by {group} in the {name} dataset?",
                            {"type": "contains", "value": [fragment]},
                        )
                    )
                    bank.append(
                        (f"Show the {op} {column} per {group} in {name}", {"type": "contains", "value": [fragment]})
                    )
        for group in spec["groups"]:
            counts: Dict[Any, int] = {}
            for row in rows:
                counts[row[group]] = counts.get(row[group], 0) + 1
            key = sorted(counts)[0]
            bank.append(
                (
                    f"How many rows are there per {group} in the {name} dataset?",
                    {"type": "contains", "value": [f"{key!r}: {counts[key]}"]},
                )
            )
    return bank


def _dataset_qa(rng: random.Random, index: int) -> EvalTask:
    prompt, check = _BANKS["dataset_qa"][index % len(_BANKS["dataset_qa"])]
    return EvalTask(f"data_{index}", "dataset_qa", prompt, "python", check)


def _shuffled(bank: List[Tuple[str, Dict[str, Any]]]) -> List[Tuple[str, Dict[str, Any]]]:
    random.Random(2026).shuffle(bank)  # fixed order so indices are stable across runs
    return bank


_BANKS = {"sequences": _shuffled(_sequence_bank()), "dataset_qa": _shuffled(_dataset_bank())}


_DOC_QUESTIONS = [
    ("How many days of paid annual leave do employees get?", "24 days"),
    ("What does the handbook say about carrying over unused leave?", "5 unused days"),
    ("How many days per week can employees work remotely?", "3 days per week"),
    ("What is the annual learning budget for each employee?", "40,000"),
    ("How long is the probation period?", "6 months"),
    ("What is the notice period after confirmation?", "60 days"),
    ("What is the payload capacity of the Aurora robot?", "120 kg"),
    ("How long does Aurora's battery last on a full charge?", "9 hours"),
    ("What is Aurora's top speed in open aisles?", "2.2 metres per second"),
    ("Which safety certification does Aurora have?", "ISO 3691-4"),
    ("What warranty comes with an Aurora unit?", "24-month warranty"),
    ("How often does Aurora receive firmware updates?", "every quarter"),
    ("What volume discount applies to large Aurora fleets?", "12%"),
    ("How much home-internet reimbursement do employees get?", "1,500"),
]


def _document_qa(rng: random.Random, index: int) -> EvalTask:
    question, answer = _DOC_QUESTIONS[index % len(_DOC_QUESTIONS)]
    return EvalTask(f"doc_{index}", "document_qa", question, "document_search", {"type": "contains", "value": answer})


def _multi_step(rng: random.Random, index: int) -> EvalTask:
    a, b, c = rng.randint(10, 300), rng.randint(10, 300), rng.randint(2, 9)
    templates = [
        (f"Calculate {a} + {b}; then double it", 2 * (a + b)),
        (f"Compute {a} times {c}; then add {b} to it", a * c + b),
        (f"Calculate {a * c} divided by {c}; then square it", a**2),
    ]
    prompt, answer = templates[index % len(templates)]
    return EvalTask(f"multi_{index}", "multi_step", prompt, "calculator", {"type": "final_number", "value": answer})


_KNOWLEDGE = [
    ("What is the capital of Australia?", "Canberra"),
    ("Who developed the theory of general relativity?", "Einstein"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Which planet is known as the Red Planet?", "Mars"),
]


def _knowledge(rng: random.Random, index: int) -> EvalTask:
    question, answer = _KNOWLEDGE[index % len(_KNOWLEDGE)]
    return EvalTask(f"know_{index}", "knowledge", question, "web_search", {"type": "contains", "value": answer})


GENERATORS = {
    "arithmetic": _arithmetic,
    "list_stats": _list_stats,
    "sequences": _sequences,
    "dataset_qa": _dataset_qa,
    "document_qa": _document_qa,
    "multi_step": _multi_step,
    "knowledge": _knowledge,
}


def generate_tasks(
    seed: int, per_category: int, categories: Optional[List[str]] = None, offset: int = 0
) -> List[EvalTask]:
    """Deterministic task set: same seed and arguments → identical tasks."""
    rng = random.Random(seed)
    tasks = []
    for category in categories or OFFLINE_CATEGORIES:
        for i in range(per_category):
            task = GENERATORS[category](rng, offset + i)
            task.task_id = f"{task.task_id}_s{seed}"
            tasks.append(task)
    rng.shuffle(tasks)
    return tasks


def generate_split(seed: int, train_per_category: int, test_per_category: int, categories: Optional[List[str]] = None):
    """Disjoint train/test tasks for one seed: no test prompt ever appears in training.

    Document questions come from a fixed bank, so train uses even-indexed
    questions and test odd ones. Bank-based categories start at a seed-dependent
    offset; every other category is regenerated until its prompt is unseen.
    """
    rng_train, rng_test = random.Random(seed), random.Random(seed + 10_007)
    train: List[EvalTask] = []
    test: List[EvalTask] = []
    for category in categories or OFFLINE_CATEGORIES:
        if category == "document_qa":
            train += [_document_qa(rng_train, i) for i in range(0, len(_DOC_QUESTIONS), 2)][:train_per_category]
            test += [_document_qa(rng_test, i) for i in range(1, len(_DOC_QUESTIONS), 2)][:test_per_category]
            continue
        generator = GENERATORS[category]
        base = seed * 37 if category in _BANKS else 0
        seen: set = set()
        for split, rng, wanted, start in (
            (train, rng_train, train_per_category, base),
            (test, rng_test, test_per_category, base + train_per_category),
        ):
            added, index = 0, start
            while added < wanted and index < start + 50 * max(1, wanted):
                task = generator(rng, index)
                index += 1
                if task.prompt in seen:
                    continue
                seen.add(task.prompt)
                split.append(task)
                added += 1
    for split, label in ((train, "train"), (test, "test")):
        for task in split:
            task.task_id = f"{task.task_id}_{label}_s{seed}"
    rng_train.shuffle(train)
    return train, test
