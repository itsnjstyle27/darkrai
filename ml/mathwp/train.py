"""Train and evaluate Darkrai's maths model.

    python -m ml.mathwp.data --download     # once: fetch the public datasets
    python -m ml.mathwp.train               # baseline + fine-tuned MiniLM (hours on a CPU)
    python -m ml.mathwp.train --quick       # baseline only (minutes)

Training data: GSM8K train, MAWPS train+validation, 85% of ASDiv, and the
arithmetic part of Darkrai's own generated and hand-written examples. Test
data, never trained on: SVAMP (all 1,000), GSM8K test, MAWPS test, and the
held-out 15% of ASDiv. Training problems that are near-copies of any test
problem or of Darkrai's hand-written evaluation prompts are removed first.

Writes ml/models/checkpoints/darkrai-math/ (git-ignored) and
experiments/reports/math_report.json.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.mathwp.data import Problem, load_all  # noqa: E402
from ml.mathwp.expression import canonical, evaluate, masked_text, text_numbers, unify  # noqa: E402
from ml.mathwp.model import OTHER, BaselineMath, build_vocabulary, to_labels  # noqa: E402
from ml.mathwp.solver import DEFAULT_MIN_CONFIDENCE, outcomes  # noqa: E402

CHECKPOINTS = PROJECT_ROOT / "ml" / "models" / "checkpoints" / "darkrai-math"
REPORT = PROJECT_ROOT / "experiments" / "reports" / "math_report.json"
TEST_SETS = ("svamp", "gsm8k", "mawps", "asdiv", "darkrai_wp")
THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)

# Darkrai's own arithmetic frames as templates over the numbers in reading order.
_FRAME_TEMPLATES = {
    "arith.add": "n1 + n2",
    "arith.mul": "n1 * n2",
    "arith.sub": "n1 - n2",
    "arith.sub_rev": "n2 - n1",
    "arith.div": "n1 / n2",
    "arith.div_rev": "n2 / n1",
    "arith.ratio_pct": "n1 / n2 * 100",
    "arith.ratio_pct_rev": "n2 / n1 * 100",
    "arith.pow": "n1 ** n2",
    "arith.sqrt": "n1 ** 0.5",
    "arith.square": "n1 ** 2",
}
_PERCENT_TEMPLATES = {
    "arith.pct_of": "{p} / 100 * {b}",
    "arith.pct_increase": "{b} * (1 + {p} / 100)",
    "arith.pct_decrease": "{b} * (1 - {p} / 100)",
}


def _template(expression: str) -> str:
    return canonical(ast.parse(expression, mode="eval").body)


def synthetic_problems(seed: int = 13) -> List[Problem]:
    """Darkrai's generated and hand-written arithmetic examples, labelled with templates."""
    from ml.nlu.generate import HANDWRITTEN, generate_examples, load_handwritten

    examples = [e for e in generate_examples(seed, 170, "train") if e.frame.startswith("arith.")]
    if HANDWRITTEN.exists():
        examples += [e for e in load_handwritten(seed=seed) if e.frame.startswith("arith.")]
    problems = []
    for index, example in enumerate(examples):
        numbers = text_numbers(example.text)
        masked = masked_text(example.text)
        if example.frame in _FRAME_TEMPLATES:
            expression = _FRAME_TEMPLATES[example.frame]
        elif example.frame not in _PERCENT_TEMPLATES:
            continue  # pct_change and pct_base: the language model reads these itself
        else:
            marked = [
                i
                for i in range(1, len(numbers) + 1)
                if f"n{i}%" in masked or f"n{i} percent" in masked or f"n{i} per cent" in masked
            ]
            if len(numbers) != 2 or len(marked) != 1:
                continue
            p = marked[0]
            expression = _PERCENT_TEMPLATES[example.frame].format(p=f"n{p}", b=f"n{3 - p}")
        template = _template(expression)
        value = evaluate(template, numbers)
        needed = {int(x[1:]) for x in template.replace("(", " ").replace(")", " ").split() if x.startswith("n")}
        if value is None or needed != set(range(1, len(numbers) + 1)):
            continue
        problems.append(Problem(example.text, masked, template, value, "darkrai", "train", f"darkrai-{index}"))
    return problems


def _dev(uid: str) -> bool:
    return int(hashlib.sha1(uid.encode()).hexdigest(), 16) % 100 < 5


def build_corpus(seed: int = 13) -> Dict[str, Any]:
    from ml.mathwp.synthetic import generate
    from ml.nlu.generate import decontaminate, evaluation_prompts

    problems, stats = load_all()
    problems += generate(300, "train", seed) + generate(40, "test", seed)
    stats["darkrai_wp"] = {"rows": 0, "converted": sum(p.source == "darkrai_wp" for p in problems)}
    # Templates that compute the same thing ("(n1 - n2) - n3", "n1 - (n2 + n3)") become one label.
    mapping = unify([p.template for p in problems])
    for problem in problems:
        problem.template = mapping.get(problem.template, problem.template)
    test = {name: [p for p in problems if p.split == "test" and p.source == name] for name in TEST_SETS}
    train_pool = [p for p in problems if p.split == "train"] + synthetic_problems(seed)
    prompts = [p.text for rows in test.values() for p in rows] + evaluation_prompts()
    kept_examples, dropped = decontaminate(train_pool, prompts)  # type: ignore[arg-type]
    kept: List[Problem] = list(kept_examples)  # type: ignore[arg-type]
    for problem in kept:
        problem.template = mapping.get(problem.template, problem.template)
    train = [p for p in kept if not _dev(p.uid)]
    dev = [p for p in kept if _dev(p.uid)]
    return {
        "train": train,
        "dev": dev,
        "test": test,
        "stats": stats,
        "decontamination": {"candidates": len(train_pool), "dropped": len(dropped), "sample": dropped[:15]},
    }


def score(model: Any, rows: Sequence[Problem], vocabulary: Sequence[str]) -> Dict[str, Any]:
    labels, confidences, _ = model.predict([p.masked for p in rows])
    gold = to_labels([p.template for p in rows], vocabulary)
    in_vocabulary = [g != OTHER for g in gold]
    result: Dict[str, Any] = {
        "problems": len(rows),
        "template_in_vocabulary": round(sum(in_vocabulary) / max(1, len(rows)), 4),
        "template_accuracy": round(sum(p == g for p, g in zip(labels, gold, strict=True)) / max(1, len(rows)), 4),
        "by_threshold": {},
    }
    for whole in (True, False):
        for threshold in THRESHOLDS:
            result_kind = outcomes(
                [p.text for p in rows],
                [p.answer for p in rows],
                list(zip(labels, confidences, strict=True)),
                threshold,
                whole,
            )
            counts = Counter(result_kind)
            key = f"{threshold}{'_whole_counts' if whole else ''}"
            result["by_threshold"][key] = {
                "correct": round(counts["correct"] / max(1, len(rows)), 4),
                "wrong": round(counts["wrong"] / max(1, len(rows)), 4),
                "declined": round(counts["declined"] / max(1, len(rows)), 4),
            }
    return result


def evaluate_model(model: Any, corpus: Dict[str, Any], vocabulary: Sequence[str]) -> Dict[str, Any]:
    out = {"dev": score(model, corpus["dev"], vocabulary)}
    for name, rows in corpus["test"].items():
        out[name] = score(model, rows, vocabulary)
    return out


def print_summary(results: Dict[str, Any]) -> None:
    key = str(DEFAULT_MIN_CONFIDENCE)
    print(f"\n{'model':18s} {'set':8s} correct  wrong  declined  (confidence >= {key})")
    for name, result in results.items():
        for split in ("dev", *TEST_SETS):
            row = result[split]["by_threshold"][key]
            print(f"{name:18s} {split:8s} {row['correct']:.3f}   {row['wrong']:.3f}  {row['declined']:.3f}")


def rescore(corpus: Dict[str, Any], vocabulary: Sequence[str], out: Path, report_path: Path) -> int:
    """Score saved checkpoints again (after changing the solver's checks), keeping the training history."""
    from ml.mathwp.model import NeuralMath

    report = json.loads(report_path.read_text(encoding="utf-8"))
    models: Dict[str, Any] = {"tfidf_logreg": BaselineMath.load(out / "baseline.pkl")}
    if (out / "minilm" / "config.json").exists():
        models["minilm_finetuned"] = NeuralMath.load(out / "minilm")
    for name, model in models.items():
        kept = {k: v for k, v in report["models"].get(name, {}).items() if k in ("train_seconds", "history")}
        report["models"][name] = {**kept, **evaluate_model(model, corpus, vocabulary)}
    report["config"]["default_min_confidence"] = DEFAULT_MIN_CONFIDENCE
    report["rescored_at"] = datetime.now(UTC).isoformat()
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print_summary(report["models"])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="train only the baseline")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--min-count", type=int, default=3)
    parser.add_argument("--checkpoints", default=str(CHECKPOINTS))
    parser.add_argument("--report", default=str(REPORT))
    parser.add_argument(
        "--evaluate-only", action="store_true", help="re-score saved checkpoints with the current solver settings"
    )
    args = parser.parse_args()
    out = Path(args.checkpoints)
    started = time.time()

    corpus = build_corpus(args.seed)
    train: List[Problem] = corpus["train"]
    vocabulary = build_vocabulary([p.template for p in train], args.min_count)
    train_labels = to_labels([p.template for p in train], vocabulary)
    dev_labels = to_labels([p.template for p in corpus["dev"]], vocabulary)
    print(
        f"train {len(train)} (sources {dict(Counter(p.source for p in train))}), dev {len(corpus['dev'])}, "
        f"tests { ({k: len(v) for k, v in corpus['test'].items()}) }; templates {len(vocabulary) - 1} + OTHER "
        f"({Counter(train_labels)[OTHER]} training problems are OTHER); "
        f"dropped {corpus['decontamination']['dropped']} near-copies"
    )

    results: Dict[str, Any] = {}
    if args.evaluate_only:
        return rescore(corpus, vocabulary, out, Path(args.report))
    print("baseline: TF-IDF + logistic regression")
    t0 = time.time()
    baseline = BaselineMath().fit([p.masked for p in train], train_labels)
    baseline.save(out / "baseline.pkl")
    results["tfidf_logreg"] = {
        "train_seconds": round(time.time() - t0, 1),
        **evaluate_model(baseline, corpus, vocabulary),
    }
    print(f"  done in {results['tfidf_logreg']['train_seconds']}s")

    if not args.quick:
        from ml.mathwp.model import ENCODER, NeuralMath

        print(f"fine-tuning {ENCODER}")
        model = NeuralMath.from_pretrained_encoder(vocabulary, seed=args.seed)
        dev_rows = corpus["dev"]

        def selection(candidate: Any) -> float:
            # Select the epoch by correct answers on dev at the default threshold.
            labels, confidences, _ = candidate.predict([p.masked for p in dev_rows])
            kinds = outcomes(
                [p.text for p in dev_rows],
                [p.answer for p in dev_rows],
                list(zip(labels, confidences, strict=True)),
                DEFAULT_MIN_CONFIDENCE,
            )
            return kinds.count("correct") / max(1, len(kinds)) - 3 * kinds.count("wrong") / max(1, len(kinds))

        t0 = time.time()
        history = model.fit(
            [p.masked for p in train],
            train_labels,
            [p.masked for p in dev_rows],
            dev_labels,
            epochs=args.epochs,
            seed=args.seed,
            score=selection,
        )
        seconds = round(time.time() - t0, 1)
        model.save(
            out / "minilm",
            {"encoder": ENCODER, "epochs": args.epochs, "seed": args.seed, "trained_at": datetime.now(UTC).isoformat()},
        )
        results["minilm_finetuned"] = {
            "train_seconds": seconds,
            "history": history,
            **evaluate_model(model, corpus, vocabulary),
        }

    report = {
        "status": "completed",
        "experiment": "darkrai_math",
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "seed": args.seed,
            "epochs": args.epochs,
            "min_count": args.min_count,
            "default_min_confidence": DEFAULT_MIN_CONFIDENCE,
            "python": platform.python_version(),
            "machine": platform.processor() or platform.machine(),
        },
        "data": {
            "sources": corpus["stats"],
            "train": len(train),
            "train_by_source": dict(Counter(p.source for p in train)),
            "dev": len(corpus["dev"]),
            "test": {k: len(v) for k, v in corpus["test"].items()},
            "templates": len(vocabulary) - 1,
            "top_templates": Counter(p.template for p in train).most_common(25),
            "decontamination": corpus["decontamination"],
        },
        "models": results,
        "total_seconds": round(time.time() - started, 1),
    }
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print_summary(results)
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
