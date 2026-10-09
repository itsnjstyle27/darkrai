"""Train and evaluate the Darkrai language models.

    python -m ml.nlu.train            # baseline + frozen-encoder ablation + fine-tuned MiniLM
    python -m ml.nlu.train --quick    # baseline only (seconds; used by tests and CI)

Writes checkpoints to ml/models/checkpoints/darkrai-nlu/ (git-ignored) and the
metrics to experiments/reports/nlu_report.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.nlu.baseline import BaselineNLU  # noqa: E402
from ml.nlu.generate import Example, build_corpus  # noqa: E402
from ml.nlu.metrics import coverage_curve, evaluate_predictions  # noqa: E402

CHECKPOINTS = PROJECT_ROOT / "ml" / "models" / "checkpoints" / "darkrai-nlu"
REPORT = PROJECT_ROOT / "experiments" / "reports" / "nlu_report.json"
EVAL_SPLITS = ("dev", "test_generated", "dev_handwritten")


def evaluate_model(model: Any, rows: Sequence[Example]) -> Dict[str, Any]:
    tokens = [r.tokens for r in rows]
    frames, confidences, tags, _ = model.predict(tokens, [r.context for r in rows])
    metrics = evaluate_predictions([r.frame for r in rows], frames, [r.tags for r in rows], tags, tokens)
    return metrics


def detailed(model: Any, rows: Sequence[Example]) -> Dict[str, Any]:
    tokens = [r.tokens for r in rows]
    frames, confidences, tags, _ = model.predict(tokens, [r.context for r in rows])
    gold = [r.frame for r in rows]
    metrics: Dict[str, Any] = dict(evaluate_predictions(gold, frames, [r.tags for r in rows], tags, tokens))
    metrics["coverage"] = coverage_curve(gold, frames, confidences, [0.0, 0.5, 0.7, 0.9])
    errors = [
        {"text": r.text, "gold": g, "predicted": p, "confidence": round(c, 3)}
        for r, g, p, c in zip(rows, gold, frames, confidences, strict=True)
        if g != p
    ]
    metrics["frame_errors_sample"] = errors[:15]
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="train only the baseline")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--checkpoints", default=str(CHECKPOINTS))
    parser.add_argument("--report", default=str(REPORT))
    args = parser.parse_args()
    out = Path(args.checkpoints)

    started = time.time()
    corpus = build_corpus(seed=args.seed)
    print(
        f"corpus: train {len(corpus['train'])}, dev {len(corpus['dev'])}, test {len(corpus['test_generated'])}, "
        f"hand-dev {len(corpus['dev_handwritten'])}; dropped {len(corpus['decontamination']['dropped'])} near-duplicates"
    )
    train: List[Example] = corpus["train"]
    results: Dict[str, Any] = {}

    print("baseline: TF-IDF + logistic regression")
    t0 = time.time()
    baseline = BaselineNLU().fit(
        [r.tokens for r in train], [r.context for r in train], [r.frame for r in train], [r.tags for r in train]
    )
    baseline.save(out / "baseline.pkl")
    results["tfidf_logreg"] = {
        "train_seconds": round(time.time() - t0, 1),
        **{s: detailed(baseline, corpus[s]) for s in EVAL_SPLITS},
    }

    if not args.quick:
        from ml.nlu.model import ENCODER, NeuralNLU

        for frozen in (True, False):
            label = "minilm_frozen" if frozen else "minilm_finetuned"
            print(f"{label}: {ENCODER} ({'heads only' if frozen else 'full fine-tune'})")
            model = NeuralNLU.from_pretrained_encoder(frozen_encoder=frozen, seed=args.seed)
            t0 = time.time()
            history = model.fit(train, corpus["dev"], epochs=args.epochs, seed=args.seed, evaluate=evaluate_model)
            seconds = round(time.time() - t0, 1)
            results[label] = {
                "train_seconds": seconds,
                "history": history,
                **{s: detailed(model, corpus[s]) for s in EVAL_SPLITS},
            }
            if not frozen:
                model.save(
                    out / "minilm",
                    {
                        "encoder": ENCODER,
                        "epochs": args.epochs,
                        "seed": args.seed,
                        "trained_at": datetime.now(UTC).isoformat(),
                    },
                )

    dropped = corpus["decontamination"]["dropped"]
    report = {
        "status": "completed",
        "experiment": "darkrai_nlu",
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "seed": args.seed,
            "epochs": args.epochs,
            "python": platform.python_version(),
            "machine": platform.processor() or platform.machine(),
        },
        "corpus": {
            split: {"examples": len(corpus[split]), "frames": len({r.frame for r in corpus[split]})}
            for split in ("train", *EVAL_SPLITS)
        },
        "decontamination": {
            **{k: v for k, v in corpus["decontamination"].items() if k != "dropped"},
            "dropped": len(dropped),
            "sample": dropped[:20],
        },
        "models": results,
        "total_seconds": round(time.time() - started, 1),
    }
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{'model':18s} {'split':16s} frame   intent  slotF1  exact")
    for name, result in results.items():
        for split in EVAL_SPLITS:
            m = result[split]
            print(
                f"{name:18s} {split:16s} {m['frame_accuracy']:.3f}  {m['intent_accuracy']:.3f}  {m['slot_f1']:.3f}  {m['exact_match']:.3f}"
            )
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
