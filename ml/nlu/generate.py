"""Labelled training data for the Darkrai language model.

Examples come from two sources:

* **Generated**: paraphrase templates (``templates.py``) filled with random
  numbers, word-problem contexts, and synthetic dataset schemas.
* **Hand-written**: ``data/handwritten.txt``, written to cover phrasings the
  templates do not.

Splits measure generalization rather than memorization: the generated test
split uses templates and schemas held out of training. Every example is also
checked against the hand-written evaluation prompts, and near-duplicates are
dropped (``decontaminate``), so those prompts remain a blind test.
"""

from __future__ import annotations

import difflib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.agent.text_rules import normalize
from ml.nlu import short_forms as S
from ml.nlu import templates as T
from ml.nlu.schema import FRAMES, format_context, words

DATA_DIR = Path(__file__).resolve().parent / "data"
HANDWRITTEN = DATA_DIR / "handwritten.txt"
_TASKS = Path(__file__).resolve().parents[2] / "experiments" / "tasks"
EVAL_TASK_FILES = sorted([*_TASKS.glob("handwritten*.json"), *_TASKS.glob("natural*.json")])
# How many examples each kind of question gets. Tables have an exact reader of their own
# (backend/agent/understanding), so word problems and routing get the larger share.
FRAME_SHARE = {"arith": 1.5, "doc": 2.6, "web": 1.8, "oos": 2.6, "list": 0.7, "seq": 0.6, "data": 0.7}
_MARKER = re.compile(r"<(T|G|V|C)>(.*?)</\1>")
_SLOT_OF = {"T": "TARGET", "G": "GROUP", "V": "VALUE", "C": "COND"}


@dataclass
class Example:
    text: str
    tokens: List[str]
    tags: List[str]
    frame: str
    context: str
    source: str  # "generated" | "handwritten"
    template: str = ""
    schema: str = ""
    split: str = "train"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── Annotation parsing ───────────────────────────────────────────────────────
def parse_annotated(annotated: str) -> Optional[Tuple[str, List[str], List[str]]]:
    """``"total <T>salary</T> by <G>city</G>"`` -> (raw text, tokens, BIO tags).

    Returns None when segment-wise tokenization disagrees with tokenizing the
    whole normalized text, which is what the model will see at inference.
    """
    tokens: List[str] = []
    tags: List[str] = []
    raw_parts: List[str] = []
    position = 0
    for match in _MARKER.finditer(annotated):
        before = annotated[position : match.start()]
        raw_parts.append(before)
        for token in words(normalize(before)):
            tokens.append(token)
            tags.append("O")
        slot = _SLOT_OF[match.group(1)]
        inner = match.group(2)
        raw_parts.append(inner)
        for index, token in enumerate(words(normalize(inner))):
            tokens.append(token)
            tags.append(f"{'B' if index == 0 else 'I'}-{slot}")
        position = match.end()
    tail = annotated[position:]
    raw_parts.append(tail)
    for token in words(normalize(tail)):
        tokens.append(token)
        tags.append("O")
    raw = re.sub(r"\s+", " ", "".join(raw_parts)).strip()
    if words(normalize(raw)) != tokens:
        return None
    return raw, tokens, tags


# ── Rendering helpers ────────────────────────────────────────────────────────
_SMALL_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]  # fmt: skip


def render_number(value: float, rng: random.Random, words_ok: bool = True) -> str:
    if float(value).is_integer():
        value = int(value)
        if words_ok and 0 <= value <= 20 and rng.random() < 0.15:
            return _SMALL_WORDS[value]
        if value >= 1000 and rng.random() < 0.5:
            return f"{value:,}"
        return str(value)
    return f"{value:.2f}".rstrip("0").rstrip(".")


def render_percent(value: int, rng: random.Random) -> str:
    return rng.choice([f"{value}%", f"{value} percent", f"{value} per cent", f"{value}%"])


def plural(word: str) -> str:
    if word.endswith("y") and word[-2:-1] not in "aeiou":
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "ch", "sh")):
        return word + "es"
    return word + "s"


def render_list(rng: random.Random, low: int = 1, high: int = 99) -> Tuple[str, List[int]]:
    values = [rng.randint(low, high) for _ in range(rng.randint(3, 8))]
    rendered = [str(v) for v in values]
    style = rng.random()
    if style < 0.6:
        text = ", ".join(rendered)
    elif style < 0.85:
        text = ", ".join(rendered[:-1]) + " and " + rendered[-1]
    else:
        text = " ".join(rendered)
    return text, values


class Filler(dict):
    """A format mapping that creates placeholder values on first use."""

    def __init__(self, factory: Callable[[str, Filler], str]):
        super().__init__()
        self.factory = factory

    def __missing__(self, key: str) -> str:
        value = self.factory(key, self)
        self[key] = value
        return value


# ── Placeholder factories ────────────────────────────────────────────────────
def _arith_numbers(frame: str, rng: random.Random) -> Dict[str, float]:
    scale = rng.choice([10, 50, 100, 500, 1000, 5000])
    if frame in ("arith.add", "arith.mul"):
        a, b = rng.randint(2, scale), rng.randint(2, max(3, scale // 10))
        if rng.random() < 0.5:
            a, b = b, a
        return {"a": a, "b": b}
    if frame == "arith.sub":
        b = rng.randint(1, scale)
        return {"a": b + rng.randint(1, scale), "b": b}
    if frame == "arith.sub_rev":
        a = rng.randint(1, scale)
        return {"a": a, "b": a + rng.randint(1, scale)}
    if frame == "arith.div":
        b = rng.randint(2, 60)
        return {"a": b * rng.randint(2, 120), "b": b}
    if frame == "arith.div_rev":
        a = rng.randint(2, 60)
        return {"a": a, "b": a * rng.randint(2, 120)}
    if frame == "arith.pct_change":
        a = rng.choice([40, 50, 80, 100, 200, 250, 500, 800, 1000, 2000, 12000, 25000, 60000])
        return {"a": a, "b": max(1, a + a * rng.choice([-50, -25, -20, -10, 5, 10, 12, 20, 25, 30, 50, 100]) // 100)}
    if frame.startswith("arith.pct"):
        return {
            "p": rng.choice([5, 10, 12, 15, 18, 20, 25, 30, 40, 50, 60, 75]),
            "b": rng.choice([100, 200, 400, 500, 800, 1000, 1200, 2500, 5000, 12000, 40000]),
        }
    if frame == "arith.ratio_pct":
        b = rng.choice([20, 25, 40, 50, 60, 80, 100, 120, 200, 400])
        return {"a": rng.randint(1, b - 1), "b": b}
    if frame == "arith.ratio_pct_rev":
        a = rng.choice([20, 25, 40, 50, 60, 80, 100, 120, 200, 400])
        return {"a": a, "b": rng.randint(1, a - 1)}
    if frame == "arith.pow":
        return {"a": rng.randint(2, 12), "b": rng.randint(2, 5)}
    if frame == "arith.sqrt":
        root = rng.randint(2, 99)
        return {"a": root * root if rng.random() < 0.8 else rng.randint(2, 5000)}
    if frame == "arith.square":
        return {"a": rng.randint(2, 99)}
    raise ValueError(frame)


def _word_problem_factory(frame: str, rng: random.Random) -> Callable[[str, Filler], str]:
    numbers = _arith_numbers(frame, rng)

    def factory(key: str, filled: Filler) -> str:
        if key in ("a", "b"):
            return render_number(numbers[key], rng)
        if key == "p":
            return render_percent(int(numbers["p"]), rng)
        if key in ("item", "items"):
            singular, many = rng.choice(T.ITEMS)
            filled["item"], filled["items"] = singular, many
            return filled[key]
        if key in ("container", "containers"):
            singular, many = rng.choice(T.CONTAINERS)
            filled["container"], filled["containers"] = singular, many
            return filled[key]
        if key == "people":
            return rng.choice(T.GROUPS_OF_PEOPLE)[1]
        if key in ("name", "pron"):
            name, pronoun = rng.choice(T.NAMES)
            filled["name"], filled["pron"] = name, pronoun
            return filled[key]
        if key == "cur":
            return rng.choice(T.CURRENCIES)
        if key == "vehicle":
            return rng.choice(T.VEHICLES)
        if key in ("period", "periods"):
            singular, many = rng.choice(T.PERIODS)
            filled["period"], filled["periods"] = singular, many
            return filled[key]
        if key == "cistern":
            return rng.choice(T.CONTAINERS_LIQUID)
        raise KeyError(key)

    return factory


def _list_factory(frame: str, rng: random.Random) -> Callable[[str, Filler], str]:
    def factory(key: str, filled: Filler) -> str:
        if key == "L":
            text, values = render_list(rng)
            filled["_values"] = json.dumps(values)
            return text
        if key == "t":
            return str(rng.randint(5, 90))
        if key == "parity":
            return rng.choice(["even", "odd"])
        if key in ("lo", "hi"):
            low = rng.randint(1, 50)
            filled["lo"], filled["hi"] = str(low), str(low + rng.randint(5, 40))
            return filled[key]
        if key == "k":
            return render_number(rng.randint(2, 4), rng)
        raise KeyError(key)

    return factory


def _seq_factory(frame: str, rng: random.Random) -> Callable[[str, Filler], str]:
    def factory(key: str, filled: Filler) -> str:
        if key == "n":
            if frame == "seq.factorial":
                return render_number(rng.randint(2, 15), rng)
            if frame in ("seq.fib_list", "seq.fib_sum"):
                return str(rng.randint(5, 30))
            if frame == "seq.is_prime":
                return str(rng.randint(10, 600))
            return str(rng.randint(15, 200))
        if key in ("lo", "hi"):
            low = rng.randint(2, 100)
            filled["lo"], filled["hi"] = str(low), str(low + rng.randint(10, 60))
            return filled[key]
        raise KeyError(key)

    return factory


_COMPARATORS = [
    "above",
    "over",
    "more than",
    "greater than",
    "below",
    "under",
    "less than",
    "of at least",
    "of at most",
]


def _data_factory(schema: T.Schema, rng: random.Random) -> Callable[[str, Filler], str]:
    def display(column: str) -> str:
        return column.replace("_", " ")

    def factory(key: str, filled: Filler) -> str:
        if key == "target":
            return display(rng.choice(schema.numeric))
        if key == "qty":
            if not schema.quantities:
                raise LookupError("schema has no quantity column")
            return display(rng.choice(schema.quantities))
        if key in ("group", "groups"):
            column = rng.choice(list(schema.categorical))
            filled["group"], filled["groups"] = display(column), plural(display(column))
            return filled[key]
        if key in ("value", "valcol"):
            column = rng.choice(list(schema.categorical))
            filled["value"], filled["valcol"] = rng.choice(schema.categorical[column]), display(column)
            return filled[key]
        if key == "cond":
            column = display(rng.choice(schema.numeric))
            comparator = rng.choice(_COMPARATORS)
            number = render_number(rng.choice([5, 10, 20, 50, 100, 500, 1000, 25000, 50000]), rng, words_ok=False)
            article = "a " if comparator.startswith("of") and rng.random() < 0.5 else ""
            return f"{article}{column} {comparator} {number}"
        if key == "levelcond":
            if not schema.levels:
                raise LookupError("schema has no level column")
            column = rng.choice(list(schema.levels))
            return f"{display(column)} {rng.choice(schema.levels[column])}"
        if key == "id":
            return rng.choice(schema.ids)
        if key == "identifier":
            return schema.identifier
        if key == "entity":
            return schema.entity
        if key == "dataset":
            return schema.name
        if key == "verb":
            return rng.choice(schema.verbs)
        raise KeyError(key)

    return factory


def _topic_factory(topics: Dict[str, List[str]], rng: random.Random) -> Callable[[str, Filler], str]:
    def factory(key: str, filled: Filler) -> str:
        if key in topics:
            return rng.choice(topics[key])
        if key == "n":
            return str(rng.randint(2, 10))
        if key == "year":
            return str(rng.randint(1950, 2022))
        raise KeyError(key)

    return factory


# ── Schema contexts ──────────────────────────────────────────────────────────
def schema_triple(schema: T.Schema) -> Tuple[str, List[str], List[str]]:
    numeric = list(schema.numeric) + list(schema.levels)
    labels = [schema.identifier] + list(schema.categorical)
    return schema.name, numeric, labels


def random_context(rng: random.Random, pool: Sequence[T.Schema], include: Optional[T.Schema] = None) -> str:
    chosen = [include] if include else []
    others = [s for s in pool if s is not include]
    chosen += rng.sample(others, k=min(len(others), rng.choice([0, 1, 1, 2])))
    rng.shuffle(chosen)
    return format_context([schema_triple(s) for s in chosen])


# ── Generation ───────────────────────────────────────────────────────────────
def _families() -> List[Tuple[str, List[Tuple[str, str]]]]:
    routing = (
        [("doc.ask", text) for text in T.DOC + S.DOC]
        + [("web.ask", text) for text in T.WEB + S.WEB]
        + [("oos", text) for text in T.OOS + S.OOS]
    )
    return [
        ("arith", T.ARITH + S.ARITH),
        ("list", T.LIST + S.LIST),
        ("seq", T.SEQ + S.SEQ),
        ("data", T.DATA + S.DATA),
        ("route", routing),
    ]


def _templates_by_frame() -> Dict[str, List[Tuple[int, str]]]:
    by_frame: Dict[str, List[Tuple[int, str]]] = {frame: [] for frame in FRAMES}
    counter = 0
    for _family, entries in _families():
        for frame, text in entries:
            by_frame[frame].append((counter, text))
            counter += 1
    missing = [frame for frame, entries in by_frame.items() if not entries]
    if missing:
        raise ValueError(f"frames without templates: {missing}")
    return by_frame


def is_held_out_template(position: int, total: int) -> bool:
    """Every fifth template of a frame (when it has at least four) is test-only."""
    return total >= 4 and position % 5 == 4


def _factory_for(frame: str, rng: random.Random, schema: Optional[T.Schema]) -> Callable[[str, Filler], str]:
    family = frame.split(".", 1)[0]
    if family == "arith":
        return _word_problem_factory(frame, rng)
    if family == "list":
        return _list_factory(frame, rng)
    if family == "seq":
        return _seq_factory(frame, rng)
    if family == "data":
        assert schema is not None
        return _data_factory(schema, rng)
    topics = {"doc": T.DOC_TOPICS, "web": T.WEB_TOPICS, "oos": T.OOS_TOPICS}[family]
    extra = S.EXTRA_TOPICS[family]
    return _topic_factory({key: values + extra.get(key, []) for key, values in topics.items()}, rng)


_LEAD = re.compile(r"^(?:what (?:is|are|was)|find|calculate|compute|tell me|give me|show me|show)\s+", re.IGNORECASE)


def casual(annotated: str, rng: random.Random) -> str:
    """The same request typed in a hurry: no lead-in, loose punctuation, now and then a typo."""
    text = annotated
    if rng.random() < 0.3:
        text = _LEAD.sub("", text)
    if rng.random() < 0.4:
        text = text.rstrip("?.! ")
    if rng.random() < 0.3:
        text = re.sub(r"\. (?=[A-Z])", ", ", text)
    if rng.random() < 0.12:
        plain = [m for m in re.finditer(r"(?<![<\w/])[a-z]{5,}(?![\w>])", text) if "<" not in text[: m.start()][-3:]]
        if plain:
            word = rng.choice(plain)
            cut = rng.randrange(word.start() + 1, word.end() - 1)
            swapped = text[cut + 1] + text[cut] if rng.random() < 0.5 else text[cut + 1]
            text = text[:cut] + swapped + text[cut + 2 :]
    return text


def generate_examples(seed: int, per_frame: int, split: str) -> List[Example]:
    """``split="train"`` uses training templates and schemas; ``"test"`` uses held-out ones."""
    rng = random.Random(seed)
    train_schemas = [s for s in T.SCHEMAS if s.name not in T.TEST_SCHEMAS]
    test_schemas = [s for s in T.SCHEMAS if s.name in T.TEST_SCHEMAS]
    examples: List[Example] = []
    for frame, entries in _templates_by_frame().items():
        family = frame.split(".", 1)[0]
        if split == "train":
            pool = [e for i, e in enumerate(entries) if not is_held_out_template(i, len(entries))]
            schemas = train_schemas
        else:
            # Unseen templates with any schema, plus any template with unseen schemas.
            pool = [e for i, e in enumerate(entries) if is_held_out_template(i, len(entries))] or entries
            schemas = test_schemas if family == "data" else T.SCHEMAS
        made, attempts = 0, 0
        wanted = round(per_frame * FRAME_SHARE[family]) if split == "train" else per_frame
        while made < wanted and attempts < wanted * 20:
            attempts += 1
            template_id, text = rng.choice(pool)
            if split == "test" and family == "data" and rng.random() < 0.5:
                template_id, text = rng.choice(entries)
            schema = rng.choice(schemas) if family == "data" else None
            filled = Filler(_factory_for(frame, rng, schema))
            try:
                annotated = text.format_map(filled)
            except LookupError:
                continue  # template needs a column this schema lacks
            parsed = parse_annotated(casual(annotated, rng))
            if parsed is None:
                continue
            raw, tokens, tags = parsed
            context_pool = test_schemas + train_schemas if split == "test" else train_schemas
            context = random_context(rng, context_pool, include=schema)
            examples.append(
                Example(
                    raw,
                    tokens,
                    tags,
                    frame,
                    context,
                    "generated",
                    str(template_id),
                    schema.name if schema else "",
                    split,
                )
            )
            made += 1
    rng.shuffle(examples)
    return examples


def load_handwritten(path: Path = HANDWRITTEN, seed: int = 0) -> List[Example]:
    """Hand-written examples: ``frame | schema-or-dash | annotated text``.

    Every fifth line goes to the hand-written dev split.
    """
    rng = random.Random(seed)
    by_name = {schema.name: schema for schema in T.SCHEMAS}
    pool = [s for s in T.SCHEMAS if s.name not in T.TEST_SCHEMAS]
    examples: List[Example] = []
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")
    ]
    for index, line in enumerate(lines):
        frame, schema_name, annotated = (part.strip() for part in line.split("|", 2))
        if frame not in FRAMES:
            raise ValueError(f"line {index + 1}: unknown frame {frame!r}")
        parsed = parse_annotated(annotated)
        if parsed is None:
            raise ValueError(f"line {index + 1}: annotation does not tokenize cleanly: {annotated!r}")
        raw, tokens, tags = parsed
        schema = by_name.get(schema_name)
        context = random_context(rng, pool, include=schema)
        split = "dev" if index % 5 == 4 else "train"
        examples.append(Example(raw, tokens, tags, frame, context, "handwritten", f"hw{index}", schema_name, split))
    return examples


# ── Decontamination ──────────────────────────────────────────────────────────
# Words ignored when comparing content for decontamination.
_FUNCTION_WORDS_TEXT = """
a an the of in on at to for from by with and or is are was were be what which who how many much do does did
me my i you your it its this that these those there please give find what's
"""
_FUNCTION_WORDS = frozenset(_FUNCTION_WORDS_TEXT.split())


def _masked(text: str) -> List[str]:
    """Words with numbers masked and runs of numbers collapsed ("the same question, other numbers")."""
    value = normalize(text).replace("per cent", "percent")
    masked: List[str] = []
    for token in words(value):
        token = "<n>" if re.fullmatch(r"\d+(?:\.\d+)?%?", token) else token
        if token in (",", "and") and masked and masked[-1] == "<n>":
            continue
        if token == "<n>" and masked and masked[-1] == "<n>":
            continue
        masked.append(token)
    return masked


def _content(masked: List[str]) -> set:
    return {token.rstrip("s") for token in masked if token.isalpha() and token not in _FUNCTION_WORDS}


def evaluation_prompts(files: Iterable[Path] = EVAL_TASK_FILES) -> List[str]:
    prompts: List[str] = []
    for path in files:
        for task in json.loads(path.read_text(encoding="utf-8"))["tasks"]:
            prompts += [*task.get("turns", []), task["prompt"]]
    return prompts


STRUCTURE_THRESHOLD = 0.85
CONTENT_THRESHOLD = 0.6


def decontaminate(examples: List[Example], prompts: List[str]) -> Tuple[List[Example], List[Dict[str, Any]]]:
    """Drop near-duplicates of evaluation prompts: the same wording up to numbers.

    An example is dropped when its number-masked word sequence matches a prompt
    (ratio >= 0.85) *and* they share most content words (Jaccard >= 0.6), so
    "What is the factorial of 4?" survives next to "What is the square root
    of 1764?" but "What is 20 per cent of 500?" does not survive next to
    "What is 25 percent of 840?".
    """
    targets = [(prompt, _masked(prompt), _content(_masked(prompt))) for prompt in prompts]
    kept: List[Example] = []
    dropped: List[Dict[str, Any]] = []
    cache: Dict[Tuple[str, ...], Optional[Tuple[str, float]]] = {}
    for example in examples:
        key = tuple(_masked(example.text))
        if key not in cache:
            hit = None
            content = _content(list(key))
            for prompt, masked, prompt_content in targets:
                union = content | prompt_content
                if not union or len(content & prompt_content) / len(union) < CONTENT_THRESHOLD:
                    continue
                ratio = difflib.SequenceMatcher(None, list(key), masked).ratio()
                if ratio >= STRUCTURE_THRESHOLD:
                    hit = (prompt, round(ratio, 3))
                    break
            cache[key] = hit
        if cache[key] is None:
            kept.append(example)
        else:
            prompt, ratio = cache[key]  # type: ignore[misc]
            dropped.append({"example": example.text, "prompt": prompt, "similarity": ratio})
    return kept, dropped


def build_corpus(seed: int = 13, train_per_frame: int = 170, test_per_frame: int = 30) -> Dict[str, Any]:
    """Train / dev / generated-test / hand-written-dev splits, decontaminated."""
    generated_train = generate_examples(seed, train_per_frame, "train")
    generated_test = generate_examples(seed + 1, test_per_frame, "test")
    handwritten = load_handwritten(seed=seed) if HANDWRITTEN.exists() else []
    prompts = evaluation_prompts()
    generated_train, dropped_train = decontaminate(generated_train, prompts)
    handwritten, dropped_hand = decontaminate(handwritten, prompts)
    rng = random.Random(seed)
    rng.shuffle(generated_train)
    cut = len(generated_train) // 10
    dev = generated_train[:cut]
    for example in dev:
        example.split = "dev"
    train = generated_train[cut:] + [e for e in handwritten if e.split == "train"]
    rng.shuffle(train)
    return {
        "train": train,
        "dev": dev,
        "test_generated": generated_test,
        "dev_handwritten": [e for e in handwritten if e.split == "dev"],
        "decontamination": {
            "structure_threshold": STRUCTURE_THRESHOLD,
            "content_threshold": CONTENT_THRESHOLD,
            "dropped": dropped_train + dropped_hand,
            "evaluation_prompts": len(prompts),
        },
    }
