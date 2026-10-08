"""Fine-tune and evaluate planner/evaluator seq2seq models from labeled JSON data.

Planner input records use ``goal_objective``, ``entities``, ``constraints``,
``required_output`` and ``tasks``. Evaluator records use the schema in
``EvaluatorExample``. Evaluation prompts are deterministically separated from
training data and never used for gradient updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq

from ml.goal_model.prompt import add_goal_json_tokens
from ml.models.registry import ModelRegistry

logger = logging.getLogger(__name__)


def _record_prompt(stage: str, row: Dict[str, Any]) -> str:
    if stage == "planner":
        return (
            "Decompose this goal into a JSON array of tasks with description and dependency fields.\n"
            f"Objective: {row['goal_objective']}\n"
            f"Entities: {json.dumps(row.get('entities', []), ensure_ascii=False)}\n"
            f"Constraints: {json.dumps(row.get('constraints', {}), ensure_ascii=False)}\n"
            f"Required output: {row.get('required_output', 'text summary')}\nJSON array:"
        )
    observation = json.dumps(row["observation"], ensure_ascii=False)[:1000]
    return (
        "Evaluate this tool result. Return JSON with success_probability, quality_score, complete, failure_reason.\n"
        f"Task: {row['task_description']}\nAction: {row['action']}\nObservation: {observation}\nJSON:"
    )


def _target(stage: str, row: Dict[str, Any]) -> Any:
    if stage == "planner":
        return row["tasks"]
    return {
        "success_probability": row["success_probability"],
        "quality_score": row["quality_score"],
        "complete": row["complete"],
        "failure_reason": row.get("failure_reason"),
    }


def _validate_row(stage: str, row: Dict[str, Any]) -> None:
    if not isinstance(row, dict):
        raise ValueError("Every dataset row must be a JSON object")
    if stage == "planner":
        if not isinstance(row.get("goal_objective"), str) or not isinstance(row.get("tasks"), list) or not row["tasks"]:
            raise ValueError("planner rows require goal_objective and a non-empty tasks array")
        for task in row["tasks"]:
            if not isinstance(task, dict) or not isinstance(task.get("description"), str):
                raise ValueError("planner task entries require a description")
            if not isinstance(task.get("dependencies", []), list):
                raise ValueError("planner task dependencies must be a list")
        ids = [str(task.get("task_id") or f"task_{index + 1}") for index, task in enumerate(row["tasks"])]
        if len(set(ids)) != len(ids):
            raise ValueError("planner task ids must be unique within a plan")
        known = set(ids)
        if any(dependency not in known for task in row["tasks"] for dependency in task.get("dependencies", [])):
            raise ValueError("planner dependencies must reference task ids in the same plan")
    else:
        required = ("task_description", "action", "observation", "success_probability", "quality_score", "complete")
        if any(key not in row for key in required):
            raise ValueError(f"evaluator rows require {', '.join(required)}")
        for key in ("success_probability", "quality_score"):
            if (
                not isinstance(row[key], (int, float))
                or isinstance(row[key], bool)
                or not math.isfinite(row[key])
                or not 0 <= row[key] <= 1
            ):
                raise ValueError(f"{key} must be between zero and one")
        if not isinstance(row["complete"], bool) or not isinstance(row["observation"], dict):
            raise ValueError("complete must be boolean and observation must be an object")
        if row.get("failure_reason") is not None and not isinstance(row["failure_reason"], str):
            raise ValueError("failure_reason must be a string or null")


class _StructuredDataset(Dataset):
    def __init__(self, tokenizer, stage: str, rows: List[Dict[str, Any]], max_input: int, max_target: int):
        self.inputs = tokenizer(
            [_record_prompt(stage, row) for row in rows],
            max_length=max_input,
            truncation=True,
            padding=False,
        )
        self.targets = tokenizer(
            text_target=[json.dumps(_target(stage, row), ensure_ascii=False) for row in rows],
            max_length=max_target,
            truncation=True,
            padding=False,
        )

    def __len__(self):
        return len(self.inputs["input_ids"])

    def __getitem__(self, index):
        return {
            "input_ids": self.inputs["input_ids"][index],
            "attention_mask": self.inputs["attention_mask"][index],
            "labels": self.targets["input_ids"][index],
        }


class StructuredTrainingPipeline:
    def __init__(
        self,
        stage: str,
        dataset_path: str,
        model_name: str = "google/flan-t5-small",
        output_dir: str = "ml/models/checkpoints",
        batch_size: int = 4,
        learning_rate: float = 3e-5,
    ):
        if stage not in {"planner", "evaluator"}:
            raise ValueError("stage must be planner or evaluator")
        self.stage = stage
        self.dataset_path = dataset_path
        self.model_name = model_name
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.registry = ModelRegistry()

    def load_data(self, seed: int = 42) -> Tuple[List[dict], List[dict], List[dict], str]:
        with open(self.dataset_path, "rb") as stream:
            raw = stream.read()
        rows = json.loads(raw.decode("utf-8"))
        if not isinstance(rows, list) or len(rows) < 6:
            raise ValueError("Provide at least six labeled records for train/validation/test splits")
        for row in rows:
            _validate_row(self.stage, row)
        random.Random(seed).shuffle(rows)
        train_end = max(1, int(len(rows) * 0.70))
        val_end = max(train_end + 1, int(len(rows) * 0.85))
        val_end = min(val_end, len(rows) - 1)
        return rows[:train_end], rows[train_end:val_end], rows[val_end:], hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _valid_target(stage: str, decoded: str) -> bool:
        try:
            parsed = json.loads(decoded)
        except (TypeError, json.JSONDecodeError):
            return False
        if stage == "planner":
            return isinstance(parsed, list) and all(
                isinstance(item, dict)
                and isinstance(item.get("description"), str)
                and isinstance(item.get("dependencies", []), list)
                for item in parsed
            )
        return (
            isinstance(parsed, dict)
            and isinstance(parsed.get("complete"), bool)
            and all(
                isinstance(parsed.get(key), (int, float)) and 0 <= parsed[key] <= 1
                for key in ("success_probability", "quality_score")
            )
            and (parsed.get("failure_reason") is None or isinstance(parsed.get("failure_reason"), str))
        )

    def run(self, epochs: int = 10, seed: int = 42, version: str = "v1.0.0") -> Dict[str, Any]:
        if epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("epochs and batch_size must be positive and learning_rate must be positive")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
            raise ValueError("version may contain only letters, numbers, dots, underscores and hyphens")
        train_rows, val_rows, heldout_rows, dataset_hash = self.load_data(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        add_goal_json_tokens(tokenizer, model)
        train_set = _StructuredDataset(tokenizer, self.stage, train_rows, 384, 256)
        val_set = _StructuredDataset(tokenizer, self.stage, val_rows, 384, 256)
        collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100, return_tensors="pt")
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_set, batch_size=self.batch_size, shuffle=True, generator=generator, collate_fn=collator
        )
        val_loader = DataLoader(val_set, batch_size=self.batch_size, shuffle=False, collate_fn=collator)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=0.01)
        checkpoint = os.path.join(self.output_dir, f"{self.stage}_model_{version}")
        os.makedirs(checkpoint, exist_ok=True)
        best_loss = float("inf")
        best_epoch = 0
        history = []
        for epoch in range(epochs):
            model.train()
            train_losses = []
            for batch in train_loader:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))
            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = {key: value.to(self.device) for key, value in batch.items()}
                    val_losses.append(float(model(**batch).loss.detach().cpu()))
            val_loss = sum(val_losses) / max(1, len(val_losses))
            if not math.isfinite(val_loss):
                raise RuntimeError(f"Non-finite validation loss in epoch {epoch + 1}")
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": sum(train_losses) / max(1, len(train_losses)),
                    "validation_loss": val_loss,
                }
            )
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch + 1
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)

        # Reload the selected checkpoint to avoid evaluating the final epoch by accident.
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(self.device).eval()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        valid = exact = field_matches = field_total = 0
        with torch.no_grad():
            for row in heldout_rows:
                encoded = tokenizer(
                    _record_prompt(self.stage, row), return_tensors="pt", truncation=True, max_length=384
                ).to(self.device)
                output = model.generate(**encoded, max_new_tokens=256, do_sample=False)
                decoded = str(tokenizer.decode(output[0], skip_special_tokens=True))
                valid += int(self._valid_target(self.stage, decoded))
                try:
                    predicted = json.loads(decoded)
                except json.JSONDecodeError:
                    predicted = None
                expected = _target(self.stage, row)
                exact += int(json.dumps(predicted, sort_keys=True) == json.dumps(expected, sort_keys=True))
                if self.stage == "evaluator" and isinstance(predicted, dict):
                    fields = list(expected)
                    field_total += len(fields)
                    field_matches += sum(predicted.get(field) == expected.get(field) for field in fields)
        metrics = {
            "heldout_samples": len(heldout_rows),
            "valid_schema_rate": round(valid / len(heldout_rows), 4),
            "exact_match": round(exact / len(heldout_rows), 4),
            "field_accuracy": round(field_matches / field_total, 4) if field_total else None,
        }
        hyperparameters = {
            "epochs": epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "seed": seed,
        }
        metadata = {
            "stage": self.stage,
            "version": version,
            "dataset_sha256": dataset_hash,
            "train_samples": len(train_rows),
            "validation_samples": len(val_rows),
            "heldout_samples": len(heldout_rows),
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "hyperparameters": hyperparameters,
            "history": history,
            "metrics": metrics,
        }
        with open(os.path.join(checkpoint, "darkrai_training_metadata.json"), "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)
        self.registry.register_model(
            model_name=self.model_name,
            version=version,
            stage=self.stage,
            dataset_version=f"sha256:{dataset_hash[:12]}",
            hyperparameters=hyperparameters,
            metrics=metrics,
            checkpoint_path=checkpoint,
        )
        return {
            "checkpoint_path": checkpoint,
            "metrics": metrics,
            "best_epoch": best_epoch,
            "dataset_sha256": dataset_hash,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Darkrai planner or evaluator models")
    parser.add_argument("--stage", choices=("planner", "evaluator"), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-name", default="google/flan-t5-small")
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    args = parser.parse_args()
    pipeline = StructuredTrainingPipeline(
        args.stage,
        args.dataset,
        args.model_name,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    result = pipeline.run(args.epochs, args.seed, args.version)
    print(json.dumps(result, indent=2))
    variable = f"DARKRAI_{args.stage.upper()}_MODEL_PATH"
    print(f"Set ${variable} = '{result['checkpoint_path']}' before starting the backend to load this candidate.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
