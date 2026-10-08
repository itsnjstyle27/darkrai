"""Reproducible fine-tuning and evaluation for Darkrai's goal parser."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq

from ml.models.registry import ModelRegistry
from ml.preprocessing.dataset import GoalExample
from ml.goal_model.model import GoalUnderstandingModel
from ml.goal_model.prompt import add_goal_json_tokens, build_goal_prompt

logger = logging.getLogger(__name__)


class _TokenizedGoals(Dataset):
    def __init__(self, tokenizer, examples: List[Dict[str, Any]], max_input_length: int, max_target_length: int):
        inputs = [build_goal_prompt(item["prompt"]) for item in examples]
        targets = [
            json.dumps(
                {key: item[key] for key in ("objective", "entities", "constraints", "required_output")},
                ensure_ascii=False,
                sort_keys=False,
            )
            for item in examples
        ]
        self.inputs = tokenizer(
            inputs,
            max_length=max_input_length,
            truncation=True,
            padding=False,
        )
        self.targets = tokenizer(
            text_target=targets,
            max_length=max_target_length,
            truncation=True,
            padding=False,
        )
        self.unknown_target_tokens = sum(
            token_id == tokenizer.unk_token_id
            for sequence in self.targets["input_ids"]
            for token_id in sequence
        )

    def __len__(self) -> int:
        return len(self.inputs["input_ids"])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.inputs["input_ids"][index],
            "attention_mask": self.inputs["attention_mask"][index],
            "labels": self.targets["input_ids"][index],
        }


class TrainingPipeline:
    """Train a local/open-source seq2seq goal parser and measure held-out quality."""

    def __init__(
        self,
        model_name: str = "google/flan-t5-small",
        dataset_path: str = "ml/datasets/goals_dataset.json",
        output_dir: str = "ml/models/checkpoints",
        batch_size: int = 4,
        learning_rate: float = 3e-5,
        max_input_length: int = 256,
        max_target_length: int = 128,
    ):
        self.model_name = model_name
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.registry = ModelRegistry()
        self.dataset_sha256 = ""
        self.history: List[Dict[str, float]] = []

    def load_data(
        self, seed: int = 42
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Validate examples and create deterministic 70/15/15 splits."""
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset not found at {self.dataset_path}")

        with open(self.dataset_path, "rb") as stream:
            raw = stream.read()
        self.dataset_sha256 = hashlib.sha256(raw).hexdigest()
        records = json.loads(raw.decode("utf-8"))
        if not isinstance(records, list) or len(records) < 4:
            raise ValueError("Goal dataset must be a JSON list with at least four examples.")

        examples = [GoalExample.model_validate(record).model_dump() for record in records]
        shuffled = list(examples)
        random.Random(seed).shuffle(shuffled)
        train_end = max(1, int(len(shuffled) * 0.70))
        val_end = max(train_end + 1, int(len(shuffled) * 0.85))
        val_end = min(val_end, len(shuffled) - 1)
        train_set, val_set, test_set = shuffled[:train_end], shuffled[train_end:val_end], shuffled[val_end:]
        if not train_set or not val_set or not test_set:
            raise ValueError("Dataset is too small to create non-empty train, validation and test splits.")

        logger.info(
            "Loaded %s validated examples (train=%s, validation=%s, test=%s)",
            len(examples), len(train_set), len(val_set), len(test_set),
        )
        return train_set, val_set, test_set

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def train_and_checkpoint(
        self,
        train_set: List[Dict[str, Any]],
        val_set: List[Dict[str, Any]],
        epochs: int = 3,
        seed: int = 42,
        version_id: str = "v1.5.0",
    ) -> str:
        """Perform actual teacher-forced seq2seq training and save the best checkpoint."""
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("batch_size and learning_rate must be positive")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version_id):
            raise ValueError("version_id may contain only letters, numbers, dots, underscores and hyphens")
        if not train_set or not val_set:
            raise ValueError("Training and validation splits must both be non-empty")

        self._seed_everything(seed)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        added_json_tokens = add_goal_json_tokens(tokenizer, model)
        train_data = _TokenizedGoals(tokenizer, train_set, self.max_input_length, self.max_target_length)
        val_data = _TokenizedGoals(tokenizer, val_set, self.max_input_length, self.max_target_length)
        generator = torch.Generator().manual_seed(seed)
        collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
            label_pad_token_id=-100,
            return_tensors="pt",
        )
        train_loader = DataLoader(
            train_data,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=collator,
        )
        val_loader = DataLoader(val_data, batch_size=self.batch_size, shuffle=False, collate_fn=collator)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=0.01)

        checkpoint_path = os.path.join(self.output_dir, f"goal_model_{version_id}")
        os.makedirs(checkpoint_path, exist_ok=True)
        best_val_loss = float("inf")
        best_epoch = 0
        self.history = []

        for epoch in range(epochs):
            model.train()
            train_losses: List[float] = []
            for batch in train_loader:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            model.eval()
            val_losses: List[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = {key: value.to(self.device) for key, value in batch.items()}
                    val_losses.append(float(model(**batch).loss.detach().cpu()))

            train_loss = sum(train_losses) / len(train_losses)
            val_loss = sum(val_losses) / len(val_losses)
            if not all(torch.isfinite(torch.tensor(value)).item() for value in (train_loss, val_loss)):
                raise RuntimeError(f"Non-finite loss encountered in epoch {epoch + 1}; checkpoint was not accepted.")
            self.history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": val_loss})
            logger.info("Epoch %s/%s - train loss %.4f - validation loss %.4f", epoch + 1, epochs, train_loss, val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                model.save_pretrained(checkpoint_path)
                tokenizer.save_pretrained(checkpoint_path)

        metadata = {
            "version": version_id,
            "model_name": self.model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_path": self.dataset_path,
            "dataset_sha256": self.dataset_sha256 or self._hash_dataset(),
            "prompt_template_version": "goal-json-v2-brace-tokens",
            "added_json_tokens": list(("{", "}")),
            "added_json_tokens_count": added_json_tokens,
            "unknown_target_tokens": train_data.unknown_target_tokens + val_data.unknown_target_tokens,
            "train_samples": len(train_set),
            "validation_samples": len(val_set),
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "device": self.device,
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "epochs": epochs,
                "batch_size": self.batch_size,
                "seed": seed,
                "optimizer": "AdamW",
                "weight_decay": 0.01,
                "max_input_length": self.max_input_length,
                "max_target_length": self.max_target_length,
            },
            "history": self.history,
        }
        with open(os.path.join(checkpoint_path, "darkrai_training_metadata.json"), "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)
        logger.info("Saved best checkpoint (epoch %s) to %s", best_epoch, checkpoint_path)
        return checkpoint_path

    def _hash_dataset(self) -> str:
        with open(self.dataset_path, "rb") as stream:
            return hashlib.sha256(stream.read()).hexdigest()

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def evaluate(
        self,
        test_set: List[Dict[str, Any]],
        version_id: str = "v1.5.0",
        checkpoint_path: str = "",
        heldout_dataset_path: str = "",
    ) -> Dict[str, Any]:
        """Measure valid structured output and exact field matches on held-out goals."""
        if not checkpoint_path or not os.path.isdir(checkpoint_path):
            raise FileNotFoundError("A trained checkpoint is required for evaluation.")
        if not test_set:
            raise ValueError("The test split is empty.")

        goal_model = GoalUnderstandingModel(model_name=checkpoint_path, device=self.device)
        fields = ("objective", "entities", "constraints", "required_output")
        field_matches = {field: 0 for field in fields}
        field_recovered = {field: 0 for field in fields}
        exact_matches = 0
        valid_json_count = 0
        schema_valid_count = 0
        repaired_count = 0
        postprocessed_count = 0
        normalized_schema_valid_count = 0
        for item in test_set:
            prediction = goal_model.parse_goal(item["prompt"])
            valid_json_count += int(goal_model.last_output_valid)
            schema_valid_count += int(goal_model.last_output_schema_valid)
            repaired_count += int(goal_model.last_output_repaired)
            postprocessed_count += int(goal_model.last_output_postprocessed)
            for field in goal_model.last_recovered_fields:
                if field in field_recovered:
                    field_recovered[field] += 1
            expected = {field: item[field] for field in fields}
            normalized = {field: prediction.get(field) for field in fields}
            normalized_schema_valid_count += int(
                isinstance(normalized["objective"], str) and bool(normalized["objective"].strip())
                and isinstance(normalized["entities"], list)
                and all(isinstance(entity, str) for entity in normalized["entities"])
                and isinstance(normalized["constraints"], dict)
                and isinstance(normalized["required_output"], str)
                and bool(normalized["required_output"].strip())
            )
            for field in fields:
                field_matches[field] += int(self._canonical(normalized[field]) == self._canonical(expected[field]))
            exact_matches += int(self._canonical(normalized) == self._canonical(expected))

        total = len(test_set)
        metrics: Dict[str, Any] = {
            "test_samples": total,
            "valid_json_rate": round(valid_json_count / total, 4),
            "schema_valid_rate": round(schema_valid_count / total, 4),
            "repaired_output_rate": round(repaired_count / total, 4),
            "postprocessed_output_rate": round(postprocessed_count / total, 4),
            "field_recovery_rate": round(sum(field_recovered.values()) / (len(fields) * total), 4),
            "exact_match": round(exact_matches / total, 4),
            "field_accuracy": round(sum(field_matches.values()) / (len(fields) * total), 4),
            "recovered_fields": field_recovered,
            "field_matches": {field: round(count / total, 4) for field, count in field_matches.items()},
            "normalized_schema_valid_rate": round(normalized_schema_valid_count / total, 4),
        }
        if heldout_dataset_path:
            with open(heldout_dataset_path, "rb") as stream:
                metrics["heldout_dataset_sha256"] = hashlib.sha256(stream.read()).hexdigest()

        with open(self.dataset_path, "rb") as stream:
            dataset_version = f"sha256:{hashlib.sha256(stream.read()).hexdigest()[:12]}"
        metadata_path = os.path.join(checkpoint_path, "darkrai_training_metadata.json")
        hyperparameters: Dict[str, Any] = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as stream:
                training_metadata = json.load(stream)
                hyperparameters = dict(training_metadata.get("hyperparameters", {}))
                for key in (
                    "prompt_template_version",
                    "added_json_tokens",
                    "added_json_tokens_count",
                    "unknown_target_tokens",
                    "best_epoch",
                    "best_validation_loss",
                ):
                    if key in training_metadata:
                        hyperparameters[key] = training_metadata[key]
        self.registry.register_model(
            model_name=self.model_name,
            version=version_id,
            stage="goal_understanding",
            dataset_version=dataset_version,
            hyperparameters=hyperparameters,
            metrics=metrics,
            checkpoint_path=checkpoint_path,
        )
        logger.info("Held-out evaluation: %s", json.dumps(metrics, indent=2))
        return metrics


def run_pipeline(args: argparse.Namespace | None = None) -> Dict[str, Any]:
    args = args or build_parser().parse_args()
    pipeline = TrainingPipeline(
        model_name=args.model_name,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    train_set, val_set, test_set = pipeline.load_data(seed=args.seed)
    checkpoint = pipeline.train_and_checkpoint(
        train_set,
        val_set,
        epochs=args.epochs,
        seed=args.seed,
        version_id=args.version,
    )
    heldout = test_set
    if args.heldout:
        with open(args.heldout, "r", encoding="utf-8") as stream:
            heldout = [GoalExample.model_validate(row).model_dump() for row in json.load(stream)]
        if not 50 <= len(heldout) <= 100:
            raise ValueError("A separate held-out goal set must contain 50 to 100 examples")
        training_prompts = {item["prompt"].strip().casefold() for item in train_set + val_set + test_set}
        overlap = training_prompts.intersection(item["prompt"].strip().casefold() for item in heldout)
        if overlap:
            raise ValueError(f"Held-out prompts overlap training/validation data: {len(overlap)} duplicate(s)")
    metrics = pipeline.evaluate(
        heldout, version_id=args.version, checkpoint_path=checkpoint,
        heldout_dataset_path=args.heldout,
    )
    result = {"checkpoint_path": checkpoint, "metrics": metrics}
    print(json.dumps(result, indent=2))
    print(f"Use DARKRAI_GOAL_MODEL_PATH={checkpoint} when starting the backend to load this model.")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune and evaluate Darkrai's goal understanding model.")
    parser.add_argument("--model-name", default="google/flan-t5-small")
    parser.add_argument("--dataset", default="ml/datasets/goals_dataset.json")
    parser.add_argument("--output-dir", default="ml/models/checkpoints")
    parser.add_argument("--version", default="v1.5.0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heldout", help="Independent JSON goal set (50–100 examples) excluded from training")
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_pipeline()
