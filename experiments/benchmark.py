"""Reproducible baseline-vs-experience tool-selection experiment.

Training examples are executed with their labeled tool to create real replay and
semantic-memory records. The frozen evaluation set never updates either policy.
Every reported success comes from executing a tool and checking its observation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import statistics
import sys
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.executor.executor import TaskExecutor
from backend.agent.state.models import Task, TaskStatus
from backend.learning.experience import ExperienceReplay
from backend.memory.memory import MemorySystem
from backend.tools.calculator import CalculatorTool
from backend.tools.python_executor import PythonExecutorTool
from backend.tools.registry import ToolRegistry
from backend.tools.reliability import ToolReliabilityTracker
from ml.tool_selector.model import ToolSelectionModel

logger = logging.getLogger(__name__)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and set(actual) >= set(expected)
            and all(_matches(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_matches(left, right) for left, right in zip(actual, expected, strict=True))
        )
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(actual, (int, float)) and math.isclose(
            float(actual), float(expected), rel_tol=1e-7, abs_tol=1e-7
        )
    return actual == expected


def _build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(PythonExecutorTool())
    return registry


def _execute(
    description: str,
    tool_id: str,
    tool_args: Dict[str, Any],
    registry: ToolRegistry,
    work_dir: str,
) -> Dict[str, Any]:
    task = Task(description=description, status=TaskStatus.READY, selected_tool=tool_id)
    executor = TaskExecutor(
        registry,
        ToolReliabilityTracker(filepath=os.path.join(work_dir, "tool_reliability.json")),
    )
    executed = executor.execute_task(task, tool_args)
    observation = executed.observation.model_dump() if executed.observation else {"status": "error", "output": None}
    return {"status": str(executed.status.value), "observation": observation}


def _train_from_examples(
    examples: List[Dict[str, Any]],
    experience: ExperienceReplay,
    memory: MemorySystem,
    registry: ToolRegistry,
    work_dir: str,
) -> Dict[str, Any]:
    results = []
    for example in examples:
        execution = _execute(
            example["description"],
            example["tool"],
            example["tool_args"],
            registry,
            work_dir,
        )
        observation = execution["observation"]
        expected = example.get("expected_output")
        output_matches = expected is None or _matches(observation.get("output"), expected)
        reward = 1.0 if observation.get("status") == "success" and output_matches else 0.0
        experience.record(
            state={"task_desc": example["description"], "tool": example["tool"]},
            action=example["tool"],
            observation=observation,
            reward=reward,
        )
        memory.store_experience(
            task_desc=example["description"],
            tool_used=example["tool"],
            reward=reward,
            observation=observation,
        )
        results.append(
            {
                "task_id": example["task_id"],
                "tool": example["tool"],
                "reward": reward,
                "execution_status": execution["status"],
                "output_matches": output_matches,
            }
        )
    return {
        "examples": len(results),
        "executions": results,
        "mean_reward": statistics.mean(r["reward"] for r in results),
    }


def _evaluate_policy(
    tasks: List[Dict[str, Any]],
    model: ToolSelectionModel,
    registry: ToolRegistry,
    experience: ExperienceReplay,
    memory: MemorySystem,
    work_dir: str,
) -> Dict[str, Any]:
    rows = []
    for info in tasks:
        task = Task(description=info["description"])
        start = time.perf_counter()
        distribution = model.select_tool(
            task=task,
            registry=registry,
            experience_replay=experience,
            memory_system=memory,
        )
        chosen_tool = next(iter(distribution))
        decision_metadata = model.last_decision_metadata
        task.selected_tool = chosen_tool
        tool_args = info.get("tool_args", {}).get(chosen_tool, {})
        execution = _execute(info["description"], chosen_tool, tool_args, registry, work_dir)
        elapsed_ms = (time.perf_counter() - start) * 1000
        observation = execution["observation"]
        expected_output = info.get("expected_output")
        output_matches = expected_output is None or _matches(observation.get("output"), expected_output)
        correct_tool = chosen_tool == info["expected_tool"]
        success = correct_tool and observation.get("status") == "success" and output_matches
        rows.append(
            {
                "task_id": info["task_id"],
                "description": info["description"],
                "expected_tool": info["expected_tool"],
                "chosen_tool": chosen_tool,
                "distribution": {key: float(value) for key, value in distribution.items()},
                "memory_rationale": decision_metadata.get("memory_rationale"),
                "retrieved_memories": [
                    {
                        "text": memory.get("text"),
                        "similarity": memory.get("similarity", 0.0),
                        "tool": memory.get("metadata", {}).get("tool"),
                        "reward": memory.get("metadata", {}).get("reward"),
                    }
                    for memory in decision_metadata.get("retrieved_memories", [])
                ],
                "decision_factors": decision_metadata.get("decision_factors", {}),
                "tool_accuracy": float(correct_tool),
                "success": float(success),
                "reward": 1.0 if success else 0.0,
                "retries": 0,
                "latency_ms": elapsed_ms,
                "execution_status": execution["status"],
                "output_matches": output_matches,
                "observation": observation,
            }
        )
    return {"rows": rows, "metrics": _summarize_rows(rows)}


def _summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    return {
        "tool_accuracy": statistics.mean(row["tool_accuracy"] for row in rows),
        "success_rate": statistics.mean(row["success"] for row in rows),
        "avg_latency_ms": statistics.mean(row["latency_ms"] for row in rows),
        "avg_retries": statistics.mean(row["retries"] for row in rows),
        "avg_reward": statistics.mean(row["reward"] for row in rows),
    }


def _aggregate_trial_metrics(trials: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = trials[0].keys()
    return {
        key: {
            "mean": round(statistics.mean(trial[key] for trial in trials), 4),
            "variance": round(statistics.pvariance(trial[key] for trial in trials), 6),
        }
        for key in keys
    }


def run_benchmark(
    config_path: str = "experiments/config.json",
    report_path: str = "experiments/reports/benchmark_report.json",
) -> Dict[str, Any]:
    """Run fixed zero-experience and experience-backed policies on real tools."""
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = PROJECT_ROOT / config_file
    raw_config = config_file.read_bytes()
    config = json.loads(raw_config.decode("utf-8"))
    tasks = config.get("frozen_benchmark_tasks", [])
    training_examples = config.get("training_examples", [])
    trials = int(config.get("trials", 3))
    seed = int(config.get("seed", 42))
    if not tasks or not training_examples:
        raise ValueError("Benchmark config needs non-empty frozen_benchmark_tasks and training_examples.")
    if trials < 1:
        raise ValueError("trials must be at least 1")
    task_ids = {item["task_id"] for item in tasks}
    training_ids = {item["task_id"] for item in training_examples}
    if task_ids & training_ids:
        raise ValueError("Training examples and frozen evaluation tasks must have disjoint task IDs.")

    registry = _build_registry()
    available_tool_ids = {item["tool_id"] for item in registry.list_tools()}
    for item in tasks:
        if item.get("expected_tool") not in available_tool_ids:
            raise ValueError(f"Unknown expected tool in benchmark task {item.get('task_id')}")
    for item in training_examples:
        if item.get("tool") not in available_tool_ids:
            raise ValueError(f"Unknown training tool in example {item.get('task_id')}")

    model_name = config.get("model_versions", {}).get("tool_selector", "all-MiniLM-L6-v2")
    random.seed(seed)
    torch.manual_seed(seed)
    model = ToolSelectionModel(model_name=model_name, device="cpu")
    baseline_trial_metrics: List[Dict[str, float]] = []
    learned_trial_metrics: List[Dict[str, float]] = []
    baseline_trials: List[Dict[str, Any]] = []
    learned_trials: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="darkrai-benchmark-") as temporary_root:
        for trial_index in range(trials):
            trial_seed = seed + trial_index
            random.seed(trial_seed)
            torch.manual_seed(trial_seed)
            trial_dir = os.path.join(temporary_root, f"trial-{trial_index + 1}")
            os.makedirs(trial_dir, exist_ok=True)

            baseline_exp = ExperienceReplay(filepath=os.path.join(trial_dir, "baseline", "experiences.json"))
            baseline_memory = MemorySystem(base_dir=os.path.join(trial_dir, "baseline", "memory"))
            baseline_result = _evaluate_policy(
                tasks,
                model,
                registry,
                baseline_exp,
                baseline_memory,
                os.path.join(trial_dir, "baseline", "runtime"),
            )
            baseline_trials.append(baseline_result)
            baseline_trial_metrics.append(baseline_result["metrics"])

            learned_exp = ExperienceReplay(filepath=os.path.join(trial_dir, "learned", "experiences.json"))
            learned_memory = MemorySystem(base_dir=os.path.join(trial_dir, "learned", "memory"))
            training_summary = _train_from_examples(
                training_examples,
                learned_exp,
                learned_memory,
                registry,
                os.path.join(trial_dir, "learned", "training-runtime"),
            )
            learned_result = _evaluate_policy(
                tasks,
                model,
                registry,
                learned_exp,
                learned_memory,
                os.path.join(trial_dir, "learned", "runtime"),
            )
            learned_result["training"] = training_summary
            learned_trials.append(learned_result)
            learned_trial_metrics.append(learned_result["metrics"])

    baseline_report = _aggregate_trial_metrics(baseline_trial_metrics)
    learned_report = _aggregate_trial_metrics(learned_trial_metrics)

    def summarize_task_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        representative = dict(rows[0])
        selected_tools = Counter(row["chosen_tool"] for row in rows)
        representative["chosen_tool"] = selected_tools.most_common(1)[0][0]
        representative["distribution"] = {
            tool: statistics.mean(row["distribution"].get(tool, 0.0) for row in rows) for tool in available_tool_ids
        }
        for field in ("tool_accuracy", "success", "reward", "retries", "latency_ms"):
            representative[field] = statistics.mean(row[field] for row in rows)
        matching_choice = next(row for row in rows if row["chosen_tool"] == representative["chosen_tool"])
        representative["execution_status"] = matching_choice["execution_status"]
        representative["observation"] = matching_choice["observation"]
        representative["output_matches"] = matching_choice["output_matches"]
        return representative

    per_task = []
    for task_index in range(len(tasks)):
        baseline_row = summarize_task_rows([trial["rows"][task_index] for trial in baseline_trials])
        learned_row = summarize_task_rows([trial["rows"][task_index] for trial in learned_trials])
        l1_shift = statistics.mean(
            sum(
                abs(trial_base["distribution"].get(tool, 0.0) - trial_learned["distribution"].get(tool, 0.0))
                for tool in available_tool_ids
            )
            / 2
            for trial_base, trial_learned in zip(
                [trial["rows"][task_index] for trial in baseline_trials],
                [trial["rows"][task_index] for trial in learned_trials],
                strict=True,
            )
        )
        per_task.append(
            {
                "task_id": baseline_row["task_id"],
                "description": baseline_row["description"],
                "expected_tool": baseline_row["expected_tool"],
                "baseline": baseline_row,
                "learned": learned_row,
                "policy_changed": baseline_row["chosen_tool"] != learned_row["chosen_tool"],
                "probability_shift_l1": round(l1_shift, 6),
            }
        )

    report = {
        "status": "completed",
        "experiment": config.get("experiment_name", "baseline_vs_learned"),
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "trials": trials,
        "tasks_evaluated": len(tasks),
        "training_examples": len(training_examples),
        "config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "model_versions": config.get("model_versions", {}),
        "protocol": {
            "baseline": "Zero-shot selector with empty experience replay and semantic memory.",
            "learned": "Same selector after executing labeled training examples and recording their measured outcomes.",
            "evaluation": "Frozen tasks are executed by registered tools; success requires the expected tool, a successful observation, and any configured output match.",
            "feedback_leakage": "Evaluation tasks are never added to replay or memory.",
            "development_note": f"Selector retrieval settings were tuned against {config.get('development_config', 'a separate development set')}; this report uses different task IDs and input values.",
            "retries": "One tool attempt per evaluation task; replanning retries are outside this selector experiment.",
        },
        "baseline": baseline_report,
        "learned": learned_report,
        "deltas": {
            key: round(
                statistics.mean(trial[key] for trial in learned_trial_metrics)
                - statistics.mean(trial[key] for trial in baseline_trial_metrics),
                4,
            )
            for key in baseline_trial_metrics[0]
        },
        "task_results": per_task,
        "trial_details": [
            {
                "trial": index + 1,
                "seed": seed + index,
                "baseline": baseline_trials[index],
                "learned": learned_trials[index],
            }
            for index in range(trials)
        ],
    }
    output = Path(report_path)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    temporary_output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary_output.replace(output)
    logger.info("Benchmark completed. Measured report saved to %s", output)
    logger.info(
        "Tool accuracy: %.1f%% -> %.1f%% | success: %.1f%% -> %.1f%%",
        baseline_report["tool_accuracy"]["mean"] * 100,
        learned_report["tool_accuracy"]["mean"] * 100,
        baseline_report["success_rate"]["mean"] * 100,
        learned_report["success_rate"]["mean"] * 100,
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure Darkrai's zero-shot and experience-backed tool policies.")
    parser.add_argument("--config", default="experiments/config.json")
    parser.add_argument("--report", default="experiments/reports/benchmark_report.json")
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = build_parser().parse_args()
    run_benchmark(config_path=args.config, report_path=args.report)
