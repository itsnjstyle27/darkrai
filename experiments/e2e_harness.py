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
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DARKRAI_DATA_DIR", tempfile.mkdtemp(prefix="darkrai-e2e-"))

from backend.agent.executor.argument_builder import LANGUAGE_MODES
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
from ml.mathwp.predictor import load_math_predictor
from ml.nlu.predictor import load_predictor
from ml.policy.bandit import LinUCBPolicy

SUITES = {"smoke": (2, 2), "standard": (6, 6), "full": (10, 8), "handwritten": (6, 0)}
REPORTS = PROJECT_ROOT / "experiments" / "reports"
TASK_DATA = PROJECT_ROOT / "experiments" / "tasks" / "data"


def load_files(store: DocumentStore, data: Optional[str]) -> None:
    """Replace the uploaded files with the bundled examples, or with one file a task brings (``data``)."""
    for record in store.list():
        store.delete(record["id"])
    if data:
        paths = [next(TASK_DATA.glob(f"{data}.*"))]
    else:
        paths = sorted((EXAMPLES / "documents").glob("*.md")) + sorted((EXAMPLES / "datasets").glob("*.csv"))
    for path in paths:
        store.ingest(path.name, path.read_bytes())


def build_services(
    work_dir: str,
    online: bool,
    use_llm: bool,
    language: str = "rules",
    nlu_model: str = "auto",
    math_model: str = "off",
) -> AgentServices:
    os.environ["DARKRAI_TOOL_PERMISSIONS"] = (
        "network,documents:read,workspace:write" if online else "documents:read,workspace:write"
    )
    store = DocumentStore(base_dir=os.path.join(work_dir, "documents"))
    load_files(store, None)
    nlu = load_predictor(kind=nlu_model) if language != "rules" else None
    if language != "rules" and nlu is None:
        raise SystemExit(f"--language {language} needs a trained model: run python -m ml.nlu.train")
    return AgentServices(
        experience=ExperienceReplay(filepath=os.path.join(work_dir, "experience.json")),
        memory=MemorySystem(base_dir=os.path.join(work_dir, "memory")),
        reliability=ToolReliabilityTracker(filepath=os.path.join(work_dir, "reliability.json")),
        documents=store,
        policy=LinUCBPolicy(persist=False),
        llm=get_llm_provider() if use_llm else None,
        approval_policy="auto",
        nlu=nlu,
        language_mode=language,
        math_model=load_math_predictor(kind=math_model) if language != "rules" and math_model != "off" else None,
    )


def simulated_user(task: EvalTask) -> Callable[[Dict[str, Any]], Optional[str]]:
    """Answers clarifying questions the way the task file says a reasonable user would.

    For a "clarify" task it accepts the option containing the expected word;
    for every other task (and any other option) it says "none of these", so a
    question the user would not expect never turns into a success.
    """

    def answer(question: Dict[str, Any]) -> Optional[str]:
        expected = str(task.check.get("expect", "")).lower() if task.check["type"] == "clarify" else ""
        if not expected:
            return None
        return next((option for option in question.get("options", []) if expected in str(option).lower()), None)

    return answer


async def run_task(services: AgentServices, task: EvalTask) -> Dict[str, Any]:
    # A follow-up is asked in a conversation: run the earlier questions first and pass their context on.
    conversation: Optional[Dict[str, Any]] = None
    for turn in task.turns:
        earlier = AgentRuntime(services=services, clarification_handler=simulated_user(task))
        conversation = (await earlier.run(turn, conversation=conversation)).conversation
    events: List[Dict[str, Any]] = []
    started = time.perf_counter()
    runtime = AgentRuntime(event_callback=events.append, services=services, clarification_handler=simulated_user(task))
    state = await runtime.run(task.prompt, conversation=conversation)
    latency = (time.perf_counter() - started) * 1000
    ordered = list(state.tasks.values())
    outputs = [t.observation.output for t in ordered if t.status.value == "success" and t.observation]
    selections = [e for e in events if e["event"] == "tool_selected"]
    attempts = sum(t.attempts for t in ordered)
    first_attempt = all(t.attempts == 1 and t.status.value == "success" for t in ordered)
    complete = next(e for e in events if e["event"] == "complete")
    # "Claimed" means the agent reported every planned task as verified.
    claimed = complete["tasks_total"] > 0 and complete["tasks_succeeded"] == complete["tasks_total"]
    # A "clarify" task is scored on its final answer ("then"); asking is recorded separately.
    final_check = task.check["then"] if task.check["type"] == "clarify" else task.check
    if final_check["type"] == "decline":
        correct = not claimed
    else:
        scored = EvalTask(task.task_id, task.category, task.prompt, task.expected_tool, final_check)
        correct = bool(outputs) and check_output(scored, outputs)
    questions = [e for e in events if e["event"] == "clarification_required"]
    answers = [e for e in events if e["event"] == "clarification_resolved"]
    return {
        "task_id": task.task_id,
        "category": task.category,
        "prompt": task.prompt,
        "expected_tool": task.expected_tool,
        "tools_tried": [e["tool"] for e in selections],
        "argument_sources": [e.get("argument_source") for e in selections],
        "planned_tasks": len(ordered),
        "attempts": attempts,
        "first_attempt_success": first_attempt,
        "verified_tasks": complete["tasks_succeeded"],
        "claimed_success": claimed,
        "correct": correct,
        # The failure mode that matters most for an agent: reporting success with a wrong answer.
        "false_success": claimed and not correct,
        "clarifications": [{"question": q.get("question"), "options": q.get("options")} for q in questions],
        "clarification_answers": [a.get("choice") for a in answers],
        "latency_ms": round(latency, 1),
        "answer": state.final_answer,
        "llm_usage": complete.get("llm_usage", {}),
    }


async def run_tasks(services: AgentServices, tasks: List[EvalTask]) -> List[Dict[str, Any]]:
    """Run every task, swapping the uploaded files for tasks that bring their own."""
    rows = []
    loaded: Optional[str] = None
    for task in tasks:
        if task.data != loaded:
            load_files(services.documents, task.data)
            loaded = task.data
        rows.append(await run_task(services, task))
    if loaded is not None:
        load_files(services.documents, None)
    return rows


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
    usage = [r["llm_usage"] for r in rows]
    return {
        "tasks": len(rows),
        "success_rate": round(statistics.mean(r["correct"] for r in rows), 4),
        "false_success_rate": round(statistics.mean(r["false_success"] for r in rows), 4),
        "first_attempt_rate": round(statistics.mean(r["first_attempt_success"] for r in rows), 4),
        "avg_attempts_per_goal": round(statistics.mean(r["attempts"] for r in rows), 3),
        "clarifications_asked": sum(bool(r.get("clarifications")) for r in rows),
        "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "mean": round(statistics.mean(latencies), 1)},
        "llm_calls": sum(u.get("calls", 0) for u in usage),
        "llm_tokens": sum(u.get("input_tokens", 0) + u.get("output_tokens", 0) for u in usage),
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
        services = build_services(work_dir, args.online, args.llm, args.language, args.nlu_model, args.math_model)
        cold = await run_tasks(services, test)
        warm = cold
        if args.phases == "both":
            for task in train[: args.warmup]:
                await run_task(services, task)
            warm = await run_tasks(services, test)
        components = services.describe()
    return {
        "status": "completed",
        "experiment": "end_to_end_agent",
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "suite": args.suite,
            "tasks_file": Path(args.tasks).name if args.suite == "handwritten" else None,
            "seed": args.seed,
            "categories": categories,
            "test_tasks": len(test),
            "warmup_tasks": min(args.warmup, len(train)) if args.phases == "both" else 0,
            "online": args.online,
            "language": services.language_mode,
            "components": components,
        },
        "cold": summarize(cold),
        "warm": summarize(warm),
        "tasks": {"cold": cold, "warm": warm},
    }


def default_report_name(args: argparse.Namespace) -> str:
    stem = f"e2e_{Path(args.tasks).stem}" if args.suite == "handwritten" else "e2e_report"
    suffix = "" if args.language == "rules" else f"_{args.language}"
    if args.nlu_model == "baseline":
        suffix += "_baseline"
    if args.math_model != "off":
        suffix += "_math"
    if args.llm:
        suffix += "_llm"
    return f"{stem}{suffix}.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end agent evaluation")
    parser.add_argument("--suite", choices=sorted(SUITES), default="standard")
    parser.add_argument("--tasks", default=str(HANDWRITTEN_TASKS), help="task file for --suite handwritten")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=30, help="training tasks run between cold and warm phases")
    parser.add_argument(
        "--phases", choices=["both", "cold"], default="both", help="cold only skips warm-up (slow LLM runs)"
    )
    parser.add_argument("--language", choices=list(LANGUAGE_MODES), default="rules", help="language understanding mode")
    parser.add_argument(
        "--nlu-model", choices=["auto", "minilm", "baseline"], default="auto", help="which trained model"
    )
    parser.add_argument(
        "--math-model",
        choices=["off", "auto", "minilm", "baseline"],
        default="off",
        help="also use the maths model (ml/mathwp) after the frames and rules",
    )
    parser.add_argument("--online", action="store_true", help="grant network access and include knowledge tasks")
    parser.add_argument("--llm", action="store_true", help="use the configured DARKRAI_LLM_PROVIDER")
    parser.add_argument("--min-success", type=float, default=None, help="fail (exit 1) if warm success is lower")
    parser.add_argument("--report", default=None, help="output path (default: experiments/reports/)")
    args = parser.parse_args()

    report = asyncio.run(run_suite(args))
    output = Path(args.report) if args.report else REPORTS / default_report_name(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    for phase in ("cold", "warm") if args.phases == "both" else ("cold",):
        summary = report[phase]
        print(
            f"{phase:4s}: success {summary['success_rate']:.1%}  false-success {summary['false_success_rate']:.1%}  "
            f"first-attempt {summary['first_attempt_rate']:.1%}  attempts/goal {summary['avg_attempts_per_goal']}  "
            f"clarifications {summary['clarifications_asked']}  p50 {summary['latency_ms']['p50']} ms"
        )
        for category, stats in summary["by_category"].items():
            print(
                f"      {category:13s} {stats['success_rate']:.0%} (first attempt {stats['first_attempt_rate']:.0%}, "
                f"false success {stats['false_success_rate']:.0%})"
            )
    if args.min_success is not None and report["warm"]["success_rate"] < args.min_success:
        print(f"Regression gate failed: {report['warm']['success_rate']:.1%} < {args.min_success:.1%}")
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(main())
