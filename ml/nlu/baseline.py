"""Classical baseline: TF-IDF + logistic regression for frames, per-word logistic regression for tags.

It sets the bar the fine-tuned transformer has to beat, and it is a usable
model in its own right (trains in seconds, no GPU, tiny on disk).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from ml.nlu.schema import TAGS


def context_words(context: str) -> set:
    return set(context.replace(",", " ").replace(";", " ").replace("|", " ").replace(":", " ").split())


def frame_text(tokens: Sequence[str], context: str) -> str:
    """Question words plus markers for words that also name a column in the context."""
    known = context_words(context)
    markers = [f"ctx_{token}" for token in tokens if token in known] + (
        ["ctx_any"] if any(t in known for t in tokens) else []
    )
    return " ".join(list(tokens) + markers)


def word_features(tokens: Sequence[str], index: int, known: set) -> Dict[str, Any]:
    token = tokens[index]
    features: Dict[str, Any] = {
        "w": token,
        "suffix3": token[-3:],
        "is_num": token.replace(".", "", 1).rstrip("%").isdigit(),
        "in_context": token in known,
        "first": index == 0,
    }
    for offset in (-2, -1, 1, 2):
        position = index + offset
        features[f"w{offset:+d}"] = tokens[position] if 0 <= position < len(tokens) else "<pad>"
        if 0 <= position < len(tokens):
            features[f"ctx{offset:+d}"] = tokens[position] in known
    return features


class BaselineNLU:
    name = "tfidf_logreg"

    def __init__(self, c_frame: float = 8.0, c_tags: float = 4.0):
        self.vectorizer = FeatureUnion(
            [
                ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"\S+")),
                ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]
        )
        self.frame_model = LogisticRegression(C=c_frame, max_iter=3000)
        self.tag_vectorizer = DictVectorizer()
        self.tag_model = LogisticRegression(C=c_tags, max_iter=3000)

    def fit(
        self, tokens: List[List[str]], contexts: List[str], frames: List[str], tags: List[List[str]]
    ) -> BaselineNLU:
        x = self.vectorizer.fit_transform([frame_text(t, c) for t, c in zip(tokens, contexts, strict=True)])
        self.frame_model.fit(x, frames)
        rows, labels = [], []
        for toks, ctx, row_tags in zip(tokens, contexts, tags, strict=True):
            known = context_words(ctx)
            for index in range(len(toks)):
                rows.append(word_features(toks, index, known))
                labels.append(row_tags[index])
        self.tag_model.fit(self.tag_vectorizer.fit_transform(rows), labels)
        return self

    def predict(
        self, tokens: List[List[str]], contexts: List[str]
    ) -> Tuple[List[str], List[float], List[List[str]], List[List[Tuple[str, float]]]]:
        x = self.vectorizer.transform([frame_text(t, c) for t, c in zip(tokens, contexts, strict=True)])
        probabilities = self.frame_model.predict_proba(x)
        classes = list(self.frame_model.classes_)
        frames, confidences, alternatives = [], [], []
        for row in probabilities:
            order = row.argsort()[::-1]
            frames.append(classes[order[0]])
            confidences.append(float(row[order[0]]))
            alternatives.append([(classes[i], float(row[i])) for i in order[:3]])
        tags: List[List[str]] = []
        for toks, ctx in zip(tokens, contexts, strict=True):
            if not toks:
                tags.append([])
                continue
            known = context_words(ctx)
            features = self.tag_vectorizer.transform([word_features(toks, i, known) for i in range(len(toks))])
            tags.append(repair_bio(list(self.tag_model.predict(features))))
        return frames, confidences, tags, alternatives

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(self, handle)

    @staticmethod
    def load(path: Path) -> BaselineNLU:
        # Only ever loads a file this project wrote into its own checkpoint directory.
        with open(path, "rb") as handle:
            model = pickle.load(handle)
        if not isinstance(model, BaselineNLU):
            raise TypeError(f"{path} is not a BaselineNLU checkpoint")
        return model


def repair_bio(tags: List[str]) -> List[str]:
    """An I- tag that does not continue a span of the same slot becomes B-."""
    repaired: List[str] = []
    for tag in tags:
        if tag not in TAGS:
            tag = "O"
        if tag.startswith("I-") and (not repaired or repaired[-1][2:] != tag[2:]):
            tag = "B-" + tag[2:]
        repaired.append(tag)
    return repaired
