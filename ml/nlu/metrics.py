"""Evaluation metrics for frame classification and slot tagging."""

from __future__ import annotations

from typing import Dict, List, Sequence, Set, Tuple

from ml.nlu.schema import intent_of, spans_from_tags


def span_set(tokens: Sequence[str], tags: Sequence[str]) -> Set[Tuple[str, int, int]]:
    return {(span.slot, span.start, span.end) for span in spans_from_tags(list(tokens), list(tags))}


def evaluate_predictions(
    gold_frames: List[str],
    pred_frames: List[str],
    gold_tags: List[List[str]],
    pred_tags: List[List[str]],
    tokens: List[List[str]],
) -> Dict[str, float]:
    """Frame/intent accuracy, slot span precision/recall/F1, and exact-match rate."""
    n = len(gold_frames)
    frame_hits = sum(g == p for g, p in zip(gold_frames, pred_frames, strict=True))
    intent_hits = sum(intent_of(g) == intent_of(p) for g, p in zip(gold_frames, pred_frames, strict=True))
    tp = fp = fn = 0
    exact = 0
    for g_frame, p_frame, g_tags, p_tags, toks in zip(
        gold_frames, pred_frames, gold_tags, pred_tags, tokens, strict=True
    ):
        gold = span_set(toks, g_tags)
        pred = span_set(toks, p_tags)
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        exact += int(g_frame == p_frame and gold == pred)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "examples": n,
        "frame_accuracy": round(frame_hits / n, 4) if n else 0.0,
        "intent_accuracy": round(intent_hits / n, 4) if n else 0.0,
        "slot_precision": round(precision, 4),
        "slot_recall": round(recall, 4),
        "slot_f1": round(f1, 4),
        "exact_match": round(exact / n, 4) if n else 0.0,
    }


def coverage_curve(
    gold: List[str], pred: List[str], confidence: List[float], thresholds: Sequence[float]
) -> List[Dict[str, float]]:
    """Accuracy among predictions above each confidence threshold, and how many remain."""
    rows = []
    for threshold in thresholds:
        kept = [(g, p) for g, p, c in zip(gold, pred, confidence, strict=True) if c >= threshold]
        accuracy = sum(g == p for g, p in kept) / len(kept) if kept else 1.0
        rows.append(
            {
                "threshold": threshold,
                "coverage": round(len(kept) / len(gold), 4) if gold else 0.0,
                "accuracy": round(accuracy, 4),
            }
        )
    return rows
