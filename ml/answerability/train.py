"""Train the passage checker and report how it does on documents it has not seen.

    python -m ml.answerability.train

The documents and questions in ``data/`` were written for this purpose and
have nothing to do with the files used in the evaluations. Every number in the
report comes from leaving one document out, training on the rest, and testing
on the one left out. Passages that have the subject of the question and those
that do not get a threshold each: the lowest one that lets at most
``ALLOWED_FALSE`` wrong passages through.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from backend.documents.relevance import word_rule
from backend.documents.store import chunk_text
from ml.answerability.model import FEATURES, MODEL_PATH, Embedder, _missing_code, has_subject, passage_features

DATA = Path(__file__).with_name("data")
# A wrong passage about the right thing is quoted with its source and does little harm; one about something else does.
ALLOWED_FALSE = {"subject_present": 5, "subject_missing": 1}


def load_data() -> Tuple[Dict[str, str], List[Tuple[str, str, str]]]:
    blocks = (DATA / "documents.md").read_text(encoding="utf-8").split("@@")[1:]
    documents = {name.strip(): body.strip() for name, _, body in (block.partition("\n") for block in blocks)}
    questions = []
    for line in (DATA / "questions.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, question, answer = (part.strip() for part in line.split("|"))
            if answer != "-" and answer.lower() not in documents[name].lower():
                raise ValueError(f"The answer is not in the document: {line}")
            questions.append((name, question, answer))
    return documents, questions


def _fit(x: np.ndarray, y: np.ndarray) -> Tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(x)
    return scaler, LogisticRegression(class_weight="balanced").fit(scaler.transform(x), y)


def _threshold(scores: np.ndarray, right: np.ndarray, owner: np.ndarray, among: np.ndarray, allowed: int) -> float:
    """The lowest score that at most ``allowed`` questions reach with a wrong passage, looking at some passages only."""
    wrong = []
    for number in np.unique(owner):
        index = np.where((owner == number) & among)[0]
        if len(index) and not right[top := index[np.argmax(scores[index])]]:
            wrong.append(float(scores[top]))
    return min(round(sorted(wrong, reverse=True)[allowed] + 0.005, 2), 0.99)


def train(encoder: Any) -> Dict[str, Any]:
    embed = Embedder(encoder)
    documents, questions = load_data()
    rows, labels, names, owners, blocked = [], [], [], [], []
    by_words: List[Tuple[bool, bool]] = []  # the word-counting rule on the same questions, for comparison
    for number, (name, question, answer) in enumerate(questions):
        chunks = chunk_text(documents[name])
        similarity = embed(chunks) @ embed([question])[0]
        top = np.argsort(-similarity)[:4]
        matches = [{"text": chunks[i], "score": float(similarity[i])} for i in top]
        for match, (features, sentence) in zip(matches, passage_features(question, matches, embed), strict=True):
            rows.append(features)
            labels.append(answer != "-" and answer.lower() in match["text"].lower())
            names.append(name)
            owners.append(number)
            blocked.append(_missing_code(question, match["text"]))
            match["sentence"], match["sentence_score"] = sentence, float(embed([sentence])[0] @ embed([question])[0])
        by_words.append((all(word_rule(question, matches).values()), labels[owners.index(number)]))
    x, y, groups, owner = np.array(rows), np.array(labels), np.array(names), np.array(owners)

    held_out = np.zeros(len(y))
    for name in documents:
        test = groups == name
        scaler, model = _fit(x[~test], y[~test])
        held_out[test] = model.predict_proba(scaler.transform(x[test]))[:, 1]
    held_out[np.array(blocked)] = 0.0
    present = np.array([has_subject(features) for features in rows])
    thresholds = {
        "subject_present": _threshold(held_out, y, owner, present, ALLOWED_FALSE["subject_present"]),
        "subject_missing": _threshold(held_out, y, owner, ~present, ALLOWED_FALSE["subject_missing"]),
    }
    needed = np.where(present, thresholds["subject_present"], thresholds["subject_missing"])
    accepted = np.where(held_out >= needed, held_out, 0.0)
    best = []  # for each question: was a passage accepted, and was it the right one
    for number in range(len(questions)):
        index = np.where(owner == number)[0]
        top = index[np.argmax(accepted[index])]
        best.append((bool(accepted[top]), bool(y[top])))

    answerable = sum(answer != "-" for *_, answer in questions)
    scaler, model = _fit(x, y)
    return {
        "features": FEATURES,
        "mean": scaler.mean_.round(6).tolist(),
        "scale": scaler.scale_.round(6).tolist(),
        "weights": model.coef_[0].round(6).tolist(),
        "bias": round(float(model.intercept_[0]), 6),
        "thresholds": thresholds,
        "held_out": {
            "answerable": answerable,
            "unanswerable": len(questions) - answerable,
            "found": sum(found and right for found, right in best),
            "false": sum(found and not right for found, right in best),
            "word_rule_found": sum(accepted and right for accepted, right in by_words),
            "word_rule_false": sum(accepted and not right for accepted, right in by_words),
            "either_found": sum((r if f else a and w) for (f, r), (a, w) in zip(best, by_words, strict=True)),
            "either_false": sum((not r if f else a and not w) for (f, r), (a, w) in zip(best, by_words, strict=True)),
        },
    }


if __name__ == "__main__":
    from backend.memory.memory import _get_sentence_encoder

    result = train(_get_sentence_encoder("all-MiniLM-L6-v2"))
    MODEL_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
