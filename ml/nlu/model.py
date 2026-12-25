"""Fine-tuned transformer for frames and slot tags (multi-task).

A MiniLM encoder (all-MiniLM-L6-v2, 22M parameters, already used by Darkrai
for retrieval) reads the question paired with the schema context. Two heads
share it: a frame classifier over the mean-pooled sequence, and a BIO tagger
over the first sub-word of each question word. Context tokens are visible to
both heads but never tagged.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, PreTrainedModel

from ml.nlu.baseline import repair_bio
from ml.nlu.schema import FRAME_INDEX, FRAMES, TAG_INDEX, TAGS

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 128
IGNORE = -100


class NLUNetwork(nn.Module):
    def __init__(self, encoder: PreTrainedModel, hidden: int, dropout: float = 0.1, frames: int = len(FRAMES)):
        super().__init__()
        self.encoder: PreTrainedModel = encoder
        self.dropout = nn.Dropout(dropout)
        self.frame_head = nn.Linear(hidden, frames)
        self.tag_head = nn.Linear(hidden, len(TAGS))

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        hidden = self.encoder(**kwargs).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.frame_head(self.dropout(pooled)), self.tag_head(self.dropout(hidden))


def _context_words(context: str) -> List[str]:
    return context.replace(",", " ,").replace(";", " ;").replace("|", " |").split()


def encode(tokenizer, tokens: List[List[str]], contexts: List[str], tags: Optional[List[List[str]]] = None):
    """Tokenize (question words, context words) pairs and align word tags to sub-words."""
    batch = tokenizer(
        tokens,
        [_context_words(c) for c in contexts],
        is_split_into_words=True,
        truncation="only_second",
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    first_subword: List[List[int]] = []
    labels = torch.full(batch["input_ids"].shape, IGNORE, dtype=torch.long)
    for row in range(len(tokens)):
        sequence_ids = batch.sequence_ids(row)
        word_ids = batch.word_ids(row)
        positions = [-1] * len(tokens[row])
        previous = None
        for position, (sequence, word) in enumerate(zip(sequence_ids, word_ids, strict=True)):
            if sequence != 0:
                continue  # special tokens and context words are never tagged
            if word is not None and word != previous:
                positions[word] = position
                if tags is not None:
                    labels[row, position] = TAG_INDEX[tags[row][word]]
            previous = word
        first_subword.append(positions)
    return batch, labels, first_subword


class NeuralNLU:
    name = "minilm_finetuned"

    frames: List[str] = FRAMES  # a checkpoint trained before a frame was added knows fewer

    def __init__(self, network: NLUNetwork, tokenizer, frozen_encoder: bool = False):
        self.network = network
        self.tokenizer = tokenizer
        self.frozen_encoder = frozen_encoder
        if frozen_encoder:
            self.name = "minilm_frozen"

    @classmethod
    def from_pretrained_encoder(
        cls, encoder_name: str = ENCODER, frozen_encoder: bool = False, seed: int = 13
    ) -> NeuralNLU:
        torch.manual_seed(seed)
        tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        encoder = AutoModel.from_pretrained(encoder_name)
        network = NLUNetwork(encoder, encoder.config.hidden_size)
        if frozen_encoder:
            for parameter in network.encoder.parameters():
                parameter.requires_grad = False
        return cls(network, tokenizer, frozen_encoder)

    # ── Training ─────────────────────────────────────────────────────────────
    def fit(
        self,
        train: Sequence[Any],
        dev: Sequence[Any],
        epochs: int = 4,
        batch_size: int = 32,
        lr_encoder: float = 5e-5,
        lr_heads: float = 1e-3,
        seed: int = 13,
        log: Callable[[str], None] = print,
        evaluate: Optional[Callable[[NeuralNLU, Sequence[Any]], Dict[str, float]]] = None,
    ) -> List[Dict[str, Any]]:
        rng = random.Random(seed)
        torch.manual_seed(seed)
        head_params = list(self.network.frame_head.parameters()) + list(self.network.tag_head.parameters())
        groups = [{"params": head_params, "lr": lr_heads}]
        if not self.frozen_encoder:
            groups.append({"params": list(self.network.encoder.parameters()), "lr": lr_encoder})
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        steps_per_epoch = math.ceil(len(train) / batch_size)
        total = steps_per_epoch * epochs
        warmup = max(1, int(0.06 * total))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: min(1.0, (step + 1) / warmup) * max(0.0, (total - step) / max(1, total - warmup))
        )
        loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)
        history: List[Dict[str, Any]] = []
        best_score, best_state = -1.0, None
        for epoch in range(1, epochs + 1):
            self.network.train()
            order = list(range(len(train)))
            rng.shuffle(order)
            started, running = time.time(), 0.0
            for step in range(steps_per_epoch):
                rows = [train[i] for i in order[step * batch_size : (step + 1) * batch_size]]
                batch, labels, _ = encode(
                    self.tokenizer, [r.tokens for r in rows], [r.context for r in rows], [r.tags for r in rows]
                )
                frame_targets = torch.tensor([FRAME_INDEX[r.frame] for r in rows])
                frame_logits, tag_logits = self.network(**batch)
                loss = loss_fn(frame_logits, frame_targets) + loss_fn(
                    tag_logits.reshape(-1, len(TAGS)), labels.reshape(-1)
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running += float(loss)
            record: Dict[str, Any] = {
                "epoch": epoch,
                "loss": round(running / steps_per_epoch, 4),
                "seconds": round(time.time() - started, 1),
            }
            if evaluate is not None:
                record["dev"] = evaluate(self, dev)
                score = record["dev"]["frame_accuracy"] + record["dev"]["slot_f1"]
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().clone() for k, v in self.network.state_dict().items()}
            history.append(record)
            log(f"  epoch {epoch}: loss {record['loss']} ({record['seconds']}s) dev {record.get('dev')}")
        if best_state is not None:
            self.network.load_state_dict(best_state)
        return history

    # ── Inference ────────────────────────────────────────────────────────────
    @torch.no_grad()
    def predict(
        self, tokens: List[List[str]], contexts: List[str], batch_size: int = 64
    ) -> Tuple[List[str], List[float], List[List[str]], List[List[Tuple[str, float]]]]:
        self.network.eval()
        frames, confidences, all_tags, alternatives = [], [], [], []
        for start in range(0, len(tokens), batch_size):
            chunk_tokens = tokens[start : start + batch_size]
            chunk_contexts = contexts[start : start + batch_size]
            safe_tokens = [t if t else ["?"] for t in chunk_tokens]
            batch, _, first_subword = encode(self.tokenizer, safe_tokens, chunk_contexts)
            frame_logits, tag_logits = self.network(**batch)
            probabilities = frame_logits.softmax(-1)
            tag_ids = tag_logits.argmax(-1)
            for row in range(len(chunk_tokens)):
                top = probabilities[row].topk(3)
                frames.append(self.frames[int(top.indices[0])])
                confidences.append(float(top.values[0]))
                alternatives.append(
                    [(self.frames[int(i)], float(v)) for v, i in zip(top.values, top.indices, strict=True)]
                )
                positions = first_subword[row]
                row_tags = [TAGS[int(tag_ids[row, p])] if p >= 0 else "O" for p in positions]
                all_tags.append(repair_bio(row_tags) if chunk_tokens[row] else [])
        return frames, confidences, all_tags, alternatives

    # ── Persistence ──────────────────────────────────────────────────────────
    def save(self, directory: Path, metadata: Dict[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.network.encoder.save_pretrained(directory / "encoder")
        self.tokenizer.save_pretrained(directory / "encoder")
        torch.save(
            {"frame_head": self.network.frame_head.state_dict(), "tag_head": self.network.tag_head.state_dict()},
            directory / "heads.pt",
        )
        (directory / "config.json").write_text(
            json.dumps({"frames": self.frames, "tags": TAGS, "name": self.name, **metadata}, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> NeuralNLU:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if not set(config["frames"]) <= set(FRAMES) or config["tags"] != TAGS:
            raise ValueError("checkpoint label inventory does not match ml/nlu/schema.py; retrain the model")
        tokenizer = AutoTokenizer.from_pretrained(directory / "encoder")
        encoder = AutoModel.from_pretrained(directory / "encoder")
        network = NLUNetwork(encoder, encoder.config.hidden_size, frames=len(config["frames"]))
        heads = torch.load(directory / "heads.pt", map_location="cpu", weights_only=True)
        network.frame_head.load_state_dict(heads["frame_head"])
        network.tag_head.load_state_dict(heads["tag_head"])
        model = cls(network, tokenizer)
        model.frames = config["frames"]
        model.name = config.get("name", cls.name)
        return model
