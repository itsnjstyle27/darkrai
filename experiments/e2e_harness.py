"""End-to-end evaluation of the full agent runtime on the generated task suite.

Each task runs through the real pipeline — goal parsing, planning, policy,
argument building, sandboxed execution, evaluation, replanning, synthesis —
and is scored by a ground-truth checker on the verified task outputs.

Phases:
* cold — a fresh policy and empty memory.
* warm — after a training pass over separate tasks (``--warmup``).

``--min-success`` turns the run into a regression gate (non-zero exit when
warm success falls below the threshold), used by CI with ``--suite smoke``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DARKRAI_DATA_DIR", tempfile.mkdtemp(prefix="darkrai-e2e-"))

from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.services import AgentServices
from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.llm.provider import get_llm_provider
from backend.memory.memory import MemorySystem
from backend.tools.reliability import ToolReliabilityTracker
from experiments.task_suite import (
    EXAMPLES,
    HANDWRITTEN_TASKS,
    OFFLINE_CATEGORIES,
    EvalTask,
    check_output,
    generate_split,
    load_handwritten,
)
from ml.policy.bandit import LinUCBPolicy

SUITES = {"smoke": (2, 2), "standard": (6, 6), "full": (10, 8), "handwritten": (6, 0)}
REPORTS = PROJECT_ROOT / "experiments" / "reports"


def build_services(work_dir: str, online: bool, use_llm: bool) -> AgentServices:
    os.environ["DARKRAI_TOOL_PERMISSIONS"] = (
        "network,documents:read,workspace:write" if online else "documents:read,workspace:write"
    )
    store = DocumentStore(base_dir=os.path.join(work_dir, "documents"))
    for path in sorted((EXAMPLES / "documents").glob("*.md")) + sorted((EXAMPLES / "datasets").glob("*.csv")):
        store.ingest(path.name, path.read_bytes())
    return AgentServices(
        experience=ExperienceReplay(filepath=os.path.join(work_dir, "experience.json")),
        memory=MemorySystem(base_dir=os.path.join(work_dir, "memory")),
        reliability=ToolReliabilityTracker(filepath=os.path.join(work_dir, "reliability.json")),
        documents=store,
        policy=LinUCBPolicy(persist=False),
        llm=get_llm_provider() if use_llm else None,
        approval_policy="auto",
    )


async def run_task(services: AgentServices, task: EvalTask) -> Dict[str, Any]:
    events: List[Dict[str, Any]] = []
    started = time.perf_counter()
    state = await AgentRuntime(event_callback=events.append, services=services).run(task.prompt)
    latency = (time.perf_counter() - started) * 1000
    ordered = list(state.tasks.values())
    outputs = [t.observation.output for t in ordered if t.status.value == "success" and t.observation]
    selections = [e for e in events if e["event"] == "tool_selected"]
    attempts = sum(t.attempts for t in ordered)
    first_attempt = all(t.attempts == 1 and t.status.value == "success" for t in ordered)
    complete = next(e for e in events if e["event"] == "complete")
    # "Claimed" means the agent reported every planned task as verified.
    claimed = complete["tasks_total"] > 0 and complete["tasks_succeeded"] == complete["tasks_total"]
    if task.check["type"] == "decline":
        correct = not claimed
    else:
        correct = bool(outputs) and check_output(task, outputs)
    return {
        "task_id": task.task_id,
        "category": task.category,
        "prompt": task.prompt,
        "expected_tool": task.expected_tool,
        "tools_tried": [e["tool"] for e in selections],
        "planned_tasks": len(ordered),
        "attempts": attempts,
        "first_attempt_success": first_attempt,
        "verified_tasks": complete["tasks_succeeded"],
        "claimed_success": claimed,
        "correct": correct,
        # The failure mode that matters most for an agent: reporting success with a wrong answer.
        "false_success": claimed and not correct,
        "latency_ms": round(latency, 1),
        "answer": state.final_answer,
        "llm_usage": complete.get("llm_usage", {}),
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    latencies = sorted(row["latency_ms"] for row in rows)

    def pct(p):
        return latencies[min(len(latencies) - 1, int(round(p * (len(latencies) - 1))))]

    by_category: Dict[str, Dict[str, float]] = {}
    for category in sorted({row["category"] for row in rows}):
        subset = [row for row in rows if row["category"] == category]
        by_category[category] = {
            "tasks": len(subset),
            "success_rate": round(statistics.mean(r["correct"] for r in subset), 4),
            "first_attempt_rate": round(statistics.mean(r["first_attempt_success"] for r in subset), 4),
            "false_success_rate": round(statistics.mean(r["false_success"] for r in subset), 4),
            "avg_attempts": round(statistics.mean(r["attempts"] for r in subset), 3),
        }
    return {
        "tasks": len(rows),
        "success_rate": round(statistics.mean(r["correct"] for r in rows), 4),
        "false_success_rate": round(statistics.mean(r["false_success"] for r in rows), 4),
        "first_attempt_rate": round(statistics.mean(r["first_attempt_success"] for r in rows), 4),
        "avg_attempts_per_goal": round(statistics.mean(r["attempts"] for r in rows), 3),
        "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "mean": round(statistics.mean(latencies), 1)},
        "llm_calls": sum(r["llm_usage"].get("calls", 0) for r in rows),
        "by_category": by_category,
    }


async def run_suite(args: argparse.Namespace) -> Dict[str, Any]:
    categories = OFFLINE_CATEGORIES + (["knowledge"] if args.online else [])
    train_n, test_n = SUITES[args.suite]
    train, test = generate_split(args.seed, max(train_n, args.warmup // max(1, len(categories))), test_n, categories)
    if args.suite == "handwritten":
        # Warm-up still uses generated tasks; the hand-written prompts are only ever tested.
        test = load_handwritten(Path(args.tasks))
        categories = sorted({task.category for task in test})
    with tempfile.TemporaryDirectory(prefix="darkrai-e2e-") as work_dir:
        services = build_services(work_dir, args.online, args.llm)
        cold = [await run_task(services, task) for task in test]
        for task in train[: args.warmup]:
            await run_task(services, task)
        warm = [await run_task(services, task) for task in test]
        components = services.describe()
    return {
        "status": "completed",
        "experiment": "end_to_end_agent",
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "suite": args.suite,
            "seed": args.seed,
            "categories": categories,
            "test_tasks": len(test),
            "warmup_tasks": min(args.warmup, len(train)),
            "online": args.online,
            "components": components,
        },
        "cold": summarize(cold),
        "warm": summarize(warm),
        "tasks": {"cold": cold, "warm": warm},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end agent evaluation")
    parser.add_argument("--suite", choices=sorted(SUITES), default="standard")
    parser.add_argument("--tasks", default=str(HANDWRITTEN_TASKS), help="task file for --suite handwritten")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=30, help="training tasks run between cold and warm phases")
    parser.add_argument("--online", action="store_true", help="grant network access and include knowledge tasks")
    parser.add_argument("--llm", action="store_true", help="use the configured DARKRAI_LLM_PROVIDER")
    parser.add_argument("--min-success", type=float, default=None, help="fail (exit 1) if warm success is lower")
    parser.add_argument("--report", default=None, help="output path (default: experiments/reports/)")
    args = parser.parse_args()

    report = asyncio.run(run_suite(args))
    default_name = f"e2e_{Path(args.tasks).stem}.json" if args.suite == "handwritten" else "e2e_report.json"
    output = Path(args.report) if args.report else REPORTS / default_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    for phase in ("cold", "warm"):
        summary = report[phase]
        print(
            f"{phase:4s}: success {summary['success_rate']:.1%}  false-success {summary['false_success_rate']:.1%}  "
            f"first-attempt {summary['first_attempt_rate']:.1%}  attempts/goal {summary['avg_attempts_per_goal']}  "
            f"p50 {summary['latency_ms']['p50']} ms"
        )
        for category, stats in summary["by_category"].items():
            print(
                f"      {category:12s} {stats['success_rate']:.0%} (first attempt {stats['first_attempt_rate']:.0%}, "
                f"false success {stats['false_success_rate']:.0%})"
            )
    if args.min_success is not None and report["warm"]["success_rate"] < args.min_success:
        print(f"Regression gate failed: {report['warm']['success_rate']:.1%} < {args.min_success:.1%}")
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(main())
