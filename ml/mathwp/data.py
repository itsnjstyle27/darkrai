"""Public maths word-problem datasets, converted to expression templates.

    python -m ml.mathwp.data --download     # fetch the raw datasets (~9 MB) into data/external/

Sources (Hugging Face; licences in brackets):

* GSM8K, ``openai/gsm8k`` [MIT]: grade-school multi-step problems. The worked
  solutions carry calculator steps (``<<48/2=24>>``), which are composed into
  one expression.
* MAWPS, ``MU-NLPC/Calc-mawps`` [MIT]: one- and two-step problems with an
  expression.
* ASDiv, ``EleutherAI/asdiv`` [CC BY-NC 4.0, non-commercial]: diverse
  elementary problems with a formula.
* SVAMP, ``ChilleD/SVAMP`` [MIT]: variations of simple problems designed to
  break shallow models. Used only as a test set; it never reaches training.

Downloaded files are data: they are parsed as JSON and their equations are
parsed into syntax trees, never executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ml.mathwp.expression import AlignmentError, compose_steps, evaluate, masked_text, text_numbers, to_template

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "external"
ROWS_API = "https://datasets-server.huggingface.co/rows"

SOURCES: Dict[str, Tuple[str, str, List[str]]] = {
    # name: (dataset, config, splits)
    "gsm8k": ("openai/gsm8k", "main", ["train", "test"]),
    "mawps": ("MU-NLPC/Calc-mawps", "original-splits", ["train", "validation", "test"]),
    "asdiv": ("EleutherAI/asdiv", "asdiv", ["validation"]),
    "svamp": ("ChilleD/SVAMP", "default", ["train", "test"]),
}


@dataclass
class Problem:
    text: str
    masked: str
    template: str
    answer: float
    source: str
    split: str  # train | test
    uid: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── Download ─────────────────────────────────────────────────────────────────
def download(names: Iterable[str] = SOURCES, page: int = 100, pause: float = 1.5) -> None:
    import httpx

    client = httpx.Client(timeout=60)
    for name in names:
        dataset, config, splits = SOURCES[name]
        for split in splits:
            target = RAW_DIR / name / f"{split}.jsonl"
            if target.exists():
                print(f"{target.relative_to(PROJECT_ROOT)} already present")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            rows: List[Dict[str, Any]] = []
            offset = 0
            while True:
                params: Dict[str, Any] = {
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": page,
                }
                for attempt in range(8):  # the viewer API rate-limits (429) and returns occasional 502s
                    response = client.get(ROWS_API, params=params)
                    if response.status_code < 500 and response.status_code != 429:
                        break
                    wait = float(response.headers.get("Retry-After") or 0) or 5.0 * (attempt + 1)
                    time.sleep(min(wait, 60.0))
                response.raise_for_status()
                body = response.json()
                batch = [item["row"] for item in body.get("rows", [])]
                rows += batch
                offset += len(batch)
                if not batch or offset >= body.get("num_rows_total", 0):
                    break
                time.sleep(pause)
            target.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            print(f"{target.relative_to(PROJECT_ROOT)}: {len(rows)} rows, {target.stat().st_size:,} bytes")


def _rows(name: str, split: str) -> List[Dict[str, Any]]:
    path = RAW_DIR / name / f"{split}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ── Conversion ───────────────────────────────────────────────────────────────
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_GSM_STEP = re.compile(r"<<([^=<>]+)=([^<>]+)>>")


def _first_number(value: Any) -> Optional[float]:
    match = _NUMBER.search(str(value))
    return float(match.group(0).replace(",", "")) if match else None


def _problem(
    text: str, expression: str, answer: Optional[float], source: str, split: str, uid: str
) -> Optional[Problem]:
    """A Problem when the expression aligns with the text numbers and reproduces the answer.

    A test problem whose solution cannot be converted is still kept, labelled
    OTHER: it counts in the scores as a problem to get right or to decline, so
    the hardest problems are not silently left out of the test.
    """
    if answer is None:
        return None
    numbers = text_numbers(text)
    unconverted = Problem(text, masked_text(text), "OTHER", answer, source, split, uid) if split == "test" else None
    try:
        template = to_template(expression, numbers)
    except AlignmentError:
        return unconverted
    value = evaluate(template, numbers)
    if value is None or abs(value - answer) > 1e-4 * max(1.0, abs(answer)):
        return unconverted
    return Problem(text, masked_text(text), template, answer, source, split, uid)


def gsm8k(split: str) -> Tuple[List[Problem], int]:
    rows = _rows("gsm8k", split)
    problems = []
    for index, row in enumerate(rows):
        answer = _first_number(row["answer"].split("####")[-1])
        try:
            steps = [(expr, float(result.replace(",", ""))) for expr, result in _GSM_STEP.findall(row["answer"])]
            expression = compose_steps(steps, text_numbers(row["question"])) if steps else ""
        except (AlignmentError, ValueError):
            expression = ""  # a step written as a fraction or with units; kept only for testing
        problem = _problem(row["question"], expression, answer, "gsm8k", split, f"gsm8k-{split}-{index}")
        if problem:
            problems.append(problem)
    return problems, len(rows)


def mawps(split: str) -> Tuple[List[Problem], int]:
    rows = _rows("mawps", split)
    target = "test" if split == "test" else "train"
    problems = [
        p
        for p in (
            _problem(row["question"], row["expression"], row.get("result_float"), "mawps", target, row["id"])
            for row in rows
        )
        if p
    ]
    return problems, len(rows)


def _held_out(uid: str, percent: int) -> bool:
    return int(hashlib.sha1(uid.encode()).hexdigest(), 16) % 100 < percent


def asdiv() -> Tuple[List[Problem], int]:
    """ASDiv has one split; a stable 15% (by hash) is held out as its test set."""
    rows = _rows("asdiv", "validation")
    problems = []
    for index, row in enumerate(rows):
        formula = str(row.get("formula", ""))
        left = formula.split("=")[0] if formula.count("=") == 1 and ";" not in formula else ""
        uid = f"asdiv-{index}"
        text = f"{row['body']} {row['question']}"
        problem = _problem(
            text, left, _first_number(row["answer"]), "asdiv", "test" if _held_out(uid, 15) else "train", uid
        )
        if problem:
            problems.append(problem)
    return problems, len(rows)


def svamp() -> Tuple[List[Problem], int]:
    """All 1,000 SVAMP problems are test-only."""
    problems, total = [], 0
    for split in ("train", "test"):
        rows = _rows("svamp", split)
        total += len(rows)
        for row in rows:
            text = f"{row['Body']} {row['Question']}"
            problem = _problem(text, row["Equation"], _first_number(row["Answer"]), "svamp", "test", row["ID"])
            if problem:
                problems.append(problem)
    return problems, total


def load_all() -> Tuple[List[Problem], Dict[str, Dict[str, int]]]:
    """Every converted problem, and per source how many rows were read and kept."""
    problems: List[Problem] = []
    stats: Dict[str, Dict[str, int]] = {}
    batches = [
        ("gsm8k_train", gsm8k("train")),
        ("gsm8k_test", gsm8k("test")),
        ("mawps_train", mawps("train")),
        ("mawps_validation", mawps("validation")),
        ("mawps_test", mawps("test")),
        ("asdiv", asdiv()),
        ("svamp", svamp()),
    ]
    for name, (kept, total) in batches:
        problems += kept
        stats[name] = {"rows": total, "converted": len(kept)}
    return problems, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="fetch the raw datasets into data/external/")
    args = parser.parse_args()
    if args.download:
        download()
    problems, stats = load_all()
    for name, counts in stats.items():
        print(f"{name:18s} rows {counts['rows']:5d}  converted {counts['converted']:5d}")
    print(f"total {len(problems)} problems")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
