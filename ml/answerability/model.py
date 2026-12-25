"""Does this passage answer the question? A small model on top of the sentence encoder already in use.

Short questions share few words with the text that answers them ("probation
length" and "The first six months are a trial period"), so counting shared
words turns most of them away. Three measurements work better, and a logistic
regression weighs them (``train.py``; the weights are in ``model.json``):

* how close the best sentence is to the question, read together with its heading
  (the document's own name is left out of the question: every sentence fits it)
* whether the passage has the thing the question is about: 1 when each such word
  is in it, else how close the least covered one is to any word of the passage
  ("dogs" for "pets" is close, "maternity" for "annual leave" is not). Words for
  what is asked about it, such as "cost" or "days", do not count
* how far the passage is ahead of the other passages found

A passage that has the subject needs a lower score than one that does not: about
something else, it must be a near-certain rewording. A code or number in the
question ("error E7") must appear in the passage.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from backend.documents.relevance import (
    content_terms,
    missing_subjects,
    passage_parts,
    split_sentences,
    words,
)

MODEL_PATH = Path(__file__).with_name("model.json")
FEATURES = ["sentence_in_context", "subject_in_passage", "lead_over_next"]


class Embedder:
    """Unit vectors from the shared encoder, remembered per text because passage words repeat a lot."""

    def __init__(self, encoder: Any, limit: int = 20_000):
        self.encoder = encoder
        self.limit = limit
        self._cache: Dict[str, np.ndarray] = {}

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        cache = self._cache if len(self._cache) + len(texts) <= self.limit else {}
        missing = [text for text in dict.fromkeys(texts) if text not in cache]
        if missing:
            vectors = self.encoder.encode(missing, normalize_embeddings=True, show_progress_bar=False)
            cache.update(zip(missing, vectors, strict=True))
        self._cache = cache
        return np.stack([cache[text] for text in texts])


def _subject_in_passage(question: str, text: str, embed: Embedder) -> float:
    missing = missing_subjects(question, text)
    if not missing:
        return 1.0
    _, head, body = passage_parts(text)
    available = words(f"{head.split(' > ', 1)[-1] if ' > ' in head else ''} {body}")
    return float((embed(missing) @ embed(available or [body]).T).max(axis=1).min())


def _without_subject(question: str, title: str) -> str:
    """The question without the document's own name: every sentence about Aurora resembles "aurora colour"."""
    subject = set(words(title))
    kept = " ".join(word for word in question.split() if not subject & set(words(word)))
    return kept if content_terms(kept) else question


def _missing_code(question: str, text: str) -> bool:
    return any(code not in text.lower() for code in re.findall(r"\b[a-z]*\d+[a-z]*\b", question.lower()))


def passage_features(question: str, matches: List[Dict[str, Any]], embed: Embedder) -> List[Tuple[List[float], str]]:
    """For each passage: its features and the sentence that fits the question best."""
    scores = [float(match.get("score", 0.0)) for match in matches]
    found = []
    for index, match in enumerate(matches):
        title, head, body = passage_parts(str(match.get("text", "")))
        section = head.split(" > ", 1)[1] if " > " in head else ""
        sentences = split_sentences(body) or [body]
        vectors = embed([f"{section}: {s}" if section else s for s in sentences])
        similarity = float(max(vectors @ embed([_without_subject(question, title)])[0]))
        subject = _subject_in_passage(question, str(match.get("text", "")), embed)
        others = scores[:index] + scores[index + 1 :]
        lead = scores[index] - max(others) if others else 0.1
        # The sentence to quote is picked with the whole question: the name helps to choose within a passage.
        best = int(np.argmax(vectors @ embed([question])[0]))
        found.append(([similarity, subject, lead], sentences[best]))
    return found


@lru_cache(maxsize=1)
def load_model() -> Dict[str, Any]:
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


def _probability(features: List[float], model: Dict[str, Any]) -> float:
    scaled = ((x - m) / s for x, m, s in zip(features, model["mean"], model["scale"], strict=True))
    total = model["bias"] + sum(w * x for w, x in zip(model["weights"], scaled, strict=True))
    return 1 / (1 + math.exp(-total))


def has_subject(features: Sequence[float]) -> bool:
    return features[FEATURES.index("subject_in_passage")] == 1.0


def score_passages(question: str, matches: List[Dict[str, Any]], embed: Embedder) -> List[Tuple[float, bool, str]]:
    """For each passage: the probability that it answers the question, whether that is enough, and its best sentence."""
    model = load_model()
    scored = []
    for match, (features, sentence) in zip(matches, passage_features(question, matches, embed), strict=True):
        blocked = _missing_code(question, str(match.get("text", "")))
        probability = 0.0 if blocked else _probability(features, model)
        needed = model["thresholds"]["subject_present" if has_subject(features) else "subject_missing"]
        scored.append((probability, probability >= needed, sentence))
    return scored
