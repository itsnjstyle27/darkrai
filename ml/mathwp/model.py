"""Template classifiers for word problems.

Both models read the problem with its numbers masked (``n1``, ``n2``, ...) and
choose one expression template from a vocabulary built from the training data,
or ``OTHER`` (decline) for structures seen too rarely to learn.

* ``BaselineMath``: TF-IDF over word and character n-grams + logistic regression.
* ``NeuralMath``: the MiniLM encoder used elsewhere in Darkrai, fine-tuned with a
  classification head over mean-pooled token vectors.
"""

from __future__ import annotations

import json
import math
import pickle
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

OTHER = "OTHER"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 256

Prediction = Tuple[List[str], List[float], List[List[Tuple[str, float]]]]


def build_vocabulary(templates: Sequence[str], min_count: int = 3) -> List[str]:
    """Templates seen at least ``min_count`` times in training, most frequent first, then OTHER."""
    counts = Counter(templates)
    kept = [template for template, count in counts.most_common() if count >= min_count and template != OTHER]
    return kept + [OTHER]


def to_labels(templates: Sequence[str], vocabulary: Sequence[str]) -> List[str]:
    known = set(vocabulary)
    return [template if template in known else OTHER for template in templates]


class BaselineMath:
    name = "math_tfidf_logreg"

    def __init__(self) -> None:
        self.vectorizer: Any = None
        self.classifier: Any = None
        self.labels: List[str] = []

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> BaselineMath:
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import SGDClassifier

        # Hundreds of template classes: a capped vocabulary and SGD keep memory to ~100 MB
        # (full logistic regression with L-BFGS needed several GB on this data).
        words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True, max_features=30000)
        features = hstack([words.fit_transform(texts), chars.fit_transform(texts)]).tocsr()
        self.vectorizer = (words, chars)
        self.classifier = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=40, tol=1e-4, random_state=13, n_jobs=-1)
        self.classifier.fit(features, list(labels))
        self.labels = list(self.classifier.classes_)
        return self

    def _features(self, texts: Sequence[str]) -> Any:
        from scipy.sparse import hstack

        words, chars = self.vectorizer
        return hstack([words.transform(texts), chars.transform(texts)]).tocsr()

    def predict(self, texts: Sequence[str]) -> Prediction:
        probabilities = self.classifier.predict_proba(self._features(texts))
        labels, confidences, alternatives = [], [], []
        for row in probabilities:
            order = row.argsort()[::-1][:3]
            labels.append(self.labels[order[0]])
            confidences.append(float(row[order[0]]))
            alternatives.append([(self.labels[i], float(row[i])) for i in order])
        return labels, confidences, alternatives

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            pickle.dump({"vectorizer": self.vectorizer, "classifier": self.classifier, "labels": self.labels}, stream)

    @classmethod
    def load(cls, path: Path) -> BaselineMath:
        with path.open("rb") as stream:
            state = pickle.load(stream)  # a checkpoint this project wrote itself
        model = cls()
        model.vectorizer, model.classifier, model.labels = state["vectorizer"], state["classifier"], state["labels"]
        return model


class NeuralMath:
    name = "math_minilm_finetuned"

    def __init__(self, network: Any, tokenizer: Any, labels: List[str]):
        self.network = network
        self.tokenizer = tokenizer
        self.labels = labels
        self.index = {label: i for i, label in enumerate(labels)}

    @staticmethod
    def _network(encoder: Any, classes: int) -> Any:
        import torch
        from torch import nn

        class MathNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = encoder
                self.dropout = nn.Dropout(0.1)
                self.head = nn.Linear(encoder.config.hidden_size, classes)

            def forward(self, input_ids: Any, attention_mask: Any, token_type_ids: Any = None) -> Any:
                kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
                if token_type_ids is not None:
                    kwargs["token_type_ids"] = token_type_ids
                hidden = self.encoder(**kwargs).last_hidden_state
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
                return self.head(self.dropout(pooled))

        torch.manual_seed(13)
        return MathNetwork()

    @classmethod
    def from_pretrained_encoder(cls, labels: List[str], encoder_name: str = ENCODER, seed: int = 13) -> NeuralMath:
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.manual_seed(seed)
        tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        encoder = AutoModel.from_pretrained(encoder_name)
        return cls(cls._network(encoder, len(labels)), tokenizer, labels)

    def _encode(self, texts: Sequence[str]) -> Any:
        return self.tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        dev_texts: Sequence[str],
        dev_labels: Sequence[str],
        epochs: int = 4,
        batch_size: int = 32,
        lr_encoder: float = 5e-5,
        lr_head: float = 1e-3,
        seed: int = 13,
        log: Callable[[str], None] = print,
        score: Optional[Callable[[NeuralMath], float]] = None,
    ) -> List[Dict[str, Any]]:
        import torch
        from torch import nn

        rng = random.Random(seed)
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(
            [
                {"params": list(self.network.head.parameters()), "lr": lr_head},
                {"params": list(self.network.encoder.parameters()), "lr": lr_encoder},
            ],
            weight_decay=0.01,
        )
        steps_per_epoch = math.ceil(len(texts) / batch_size)
        total = steps_per_epoch * epochs
        warmup = max(1, int(0.06 * total))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: min(1.0, (step + 1) / warmup) * max(0.0, (total - step) / max(1, total - warmup))
        )
        loss_fn = nn.CrossEntropyLoss()
        targets_all = [self.index[label] for label in labels]
        history: List[Dict[str, Any]] = []
        best, best_state = -1.0, None
        for epoch in range(1, epochs + 1):
            self.network.train()
            order = list(range(len(texts)))
            rng.shuffle(order)
            started, running = time.time(), 0.0
            for step in range(steps_per_epoch):
                rows = order[step * batch_size : (step + 1) * batch_size]
                batch = self._encode([texts[i] for i in rows])
                logits = self.network(**batch)
                loss = loss_fn(logits, torch.tensor([targets_all[i] for i in rows]))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running += float(loss)
                if step and step % 100 == 0:
                    log(f"    step {step}/{steps_per_epoch} loss {running / (step + 1):.4f}")
            predicted, _, _ = self.predict(dev_texts)
            dev_accuracy = sum(p == g for p, g in zip(predicted, dev_labels, strict=True)) / max(1, len(dev_labels))
            selection = score(self) if score is not None else dev_accuracy
            record = {
                "epoch": epoch,
                "loss": round(running / steps_per_epoch, 4),
                "dev_template_accuracy": round(dev_accuracy, 4),
                "dev_selection_score": round(selection, 4),
                "seconds": round(time.time() - started, 1),
            }
            history.append(record)
            log(f"  epoch {epoch}: {record}")
            if selection > best:
                best = selection
                best_state = {k: v.detach().clone() for k, v in self.network.state_dict().items()}
        if best_state is not None:
            self.network.load_state_dict(best_state)
        return history

    def predict(self, texts: Sequence[str], batch_size: int = 64) -> Prediction:
        import torch

        self.network.eval()
        labels, confidences, alternatives = [], [], []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                logits = self.network(**self._encode(texts[start : start + batch_size]))
                probabilities = logits.softmax(-1)
                top = probabilities.topk(min(3, len(self.labels)), dim=-1)
                for values, indices in zip(top.values, top.indices, strict=True):
                    labels.append(self.labels[int(indices[0])])
                    confidences.append(float(values[0]))
                    alternatives.append([(self.labels[int(i)], float(v)) for v, i in zip(values, indices, strict=True)])
        return labels, confidences, alternatives

    def save(self, directory: Path, metadata: Dict[str, Any]) -> None:
        import torch

        directory.mkdir(parents=True, exist_ok=True)
        self.network.encoder.save_pretrained(directory / "encoder")
        self.tokenizer.save_pretrained(directory / "encoder")
        torch.save(self.network.head.state_dict(), directory / "head.pt")
        (directory / "config.json").write_text(
            json.dumps({"labels": self.labels, "name": self.name, **metadata}, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> NeuralMath:
        import torch
        from transformers import AutoModel, AutoTokenizer

        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(directory / "encoder")
        encoder = AutoModel.from_pretrained(directory / "encoder")
        model = cls(cls._network(encoder, len(config["labels"])), tokenizer, config["labels"])
        model.network.head.load_state_dict(torch.load(directory / "head.pt", map_location="cpu", weights_only=True))
        return model
