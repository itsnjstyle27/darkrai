"""
Dataset schema and preprocessing pipeline for fine-tuning training data.
"""

import json
import os
from typing import Any, Dict, List

from pydantic import BaseModel


class GoalExample(BaseModel):
    """Schema for a single Goal Understanding training sample."""

    prompt: str
    objective: str
    entities: List[str]
    constraints: Dict[str, Any]
    required_output: str


class TaskExample(BaseModel):
    """Schema for a single Task Decomposition training sample."""

    goal_objective: str
    tasks: List[Dict[str, Any]]  # List of {description, dependencies}


class EvaluatorExample(BaseModel):
    """Schema for a single Evaluator training sample."""

    task_description: str
    action: str
    observation: Dict[str, Any]
    success_probability: float
    quality_score: float
    complete: bool
    failure_reason: str | None


def load_goal_dataset(path: str) -> List[GoalExample]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        data = json.load(f)
    return [GoalExample(**d) for d in data]


def load_task_dataset(path: str) -> List[TaskExample]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        data = json.load(f)
    return [TaskExample(**d) for d in data]


def split_dataset(dataset: list, train_pct=0.8, val_pct=0.1):
    """Splits a dataset into train/val/test splits."""
    n = len(dataset)
    train_end = int(n * train_pct)
    val_end = train_end + int(n * val_pct)
    return dataset[:train_end], dataset[train_end:val_end], dataset[val_end:]


def tokenize_goal_examples(examples: List[GoalExample], tokenizer, max_length=512):
    """Tokenizes goal examples into input/target pairs for Seq2Seq training."""
    inputs, targets = [], []
    for ex in examples:
        inputs.append(f"Parse this goal into JSON: {ex.prompt}")
        targets.append(
            json.dumps(
                {
                    "objective": ex.objective,
                    "entities": ex.entities,
                    "constraints": ex.constraints,
                    "required_output": ex.required_output,
                }
            )
        )

    tokenized_inputs = tokenizer(inputs, max_length=max_length, truncation=True, padding=True, return_tensors="pt")
    tokenized_targets = tokenizer(targets, max_length=max_length, truncation=True, padding=True, return_tensors="pt")
    return tokenized_inputs, tokenized_targets


# ── Seed data: a small starter dataset for bootstrapping fine-tuning ──────
SEED_GOAL_DATA = [
    {
        "prompt": "Research 5 laptops under 70000 rupees suitable for machine learning",
        "objective": "Research and compare laptops for ML within budget",
        "entities": ["laptops", "machine learning"],
        "constraints": {"max_price": 70000, "currency": "INR"},
        "required_output": "Comparison table with recommendations",
    },
    {
        "prompt": "Calculate the average price of the top 3 laptops found",
        "objective": "Compute average price",
        "entities": ["laptops", "price"],
        "constraints": {"count": 3},
        "required_output": "numeric average",
    },
]


def write_seed_data(output_path: str = "ml/datasets/goals_seed.json"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(SEED_GOAL_DATA, f, indent=2)
    print(f"Seed dataset written to {output_path}")


if __name__ == "__main__":
    write_seed_data()
