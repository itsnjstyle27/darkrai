"""Does the tool policy improve with experience? Learning curves, ablations, and OPE.

Protocol (per seed):
1. Generate disjoint train and test task sets (see ``task_suite.generate_split``).
2. Execute every (task, tool) pair once with the real tools and rule-based
   argument builders, and score it twice: the runtime evaluator's verdict (the
   reward a policy observes) and the ground-truth checker (the reported metric).
   Network tools are offline here and therefore fail, exactly as in a
   deployment without the network permission.
3. Stream the training tasks through each policy. At checkpoints, freeze the
   policy and measure greedy first-attempt correctness on the test set.

Setting: every registered tool is a candidate (as when an LLM argument
generator is configured), so the policy must learn which tool works for which
kind of task; nothing is masked in advance.

Off-policy evaluation: decisions logged by a uniform-random behaviour policy
are used to estimate the trained bandit's value with IPS/SNIPS/DM/DR, and the
estimates are compared with its true value on the same tasks.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DARKRAI_DATA_DIR", tempfile.mkdtemp(prefix="darkrai-learning-curve-"))

import numpy as np

from backend.agent.executor.argument_builder import BuildContext, ToolArgumentBuilder
from backend.agent.executor.executor import TaskExecutor
from backend.agent.runtime.services import build_registry
from backend.agent.state.models import Task, TaskStatus
from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.memory.memory import MemorySystem, _get_sentence_encoder
from experiments.task_suite import EXAMPLES, EvalTask, check_output, generate_split
from ml.evaluator.rule_based import RuleBasedEvaluator
from ml.policy.bandit import BanditToolSelector, LinUCBPolicy
from ml.policy.ope import LoggedDecision, direct_method, doubly_robust, effective_sample_size, ips, snips
from ml.tool_selector.model import ToolSelectionModel

logger = logging.getLogger(__name__)
CATEGORIES = ["arithmetic", "list_stats", "sequences", "dataset_qa", "document_qa"]
OFFLINE_DENIED = {"web_search", "web_fetch"}
T_CRITICAL_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 10: 2.262}


# ── Environment: real tools, cached outcomes ─────────────────────────────────
class Environment:
    def __init__(self, work_dir: str):
        self.store = DocumentStore(base_dir=os.path.join(work_dir, "documents"))
        for path in sorted((EXAMPLES / "documents").glob("*.md")) + sorted((EXAMPLES / "datasets").glob("*.csv")):
            self.store.ingest(path.name, path.read_bytes())
        self.registry = build_registry(self.store)
        self.tools = self.registry.list_tools()
        self.tool_ids = [tool["tool_id"] for tool in self.tools]
        granted = {"documents:read", "workspace:write"}
        self.executor = TaskExecutor(self.registry, granted_permissions=granted)
        self.builder = ToolArgumentBuilder()
        self.context = BuildContext(datasets={d["name"]: d["meta"] for d in self.store.list("dataset")})
        self.evaluator = RuleBasedEvaluator()
        self.cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def outcome(self, task: EvalTask, tool_id: str) -> Dict[str, Any]:
        key = (task.prompt, tool_id)
        if key not in self.cache:
            proposal = self.builder.rule_based(tool_id, task.prompt, [], self.context)
            if proposal.args is None or tool_id in OFFLINE_DENIED or tool_id == "report_writer":
                result = {"verified": 0.0, "correct": 0.0, "affordance": proposal.args is not None}
            else:
                runtime_task = Task(description=task.prompt, status=TaskStatus.READY, selected_tool=tool_id)
                executed = self.executor.execute_task(runtime_task, proposal.args)
                observation = executed.observation.model_dump() if executed.observation else {"status": "error"}
                verdict = self.evaluator.evaluate(runtime_task, tool_id, observation)
                correct = observation.get("status") == "success" and check_output(task, [observation.get("output")])
                result = {"verified": float(verdict["complete"]), "correct": float(correct), "affordance": True}
            self.cache[key] = result
        return self.cache[key]

    def affordances(self, task: EvalTask) -> Dict[str, bool]:
        return {tool_id: self.outcome(task, tool_id)["affordance"] for tool_id in self.tool_ids}


# ── Policies under comparison ────────────────────────────────────────────────
class RandomPolicy:
    label, description = "Random", "Uniformly random tool (floor)."

    def __init__(self, env: Environment, seed: int):
        self.env, self.rng = env, random.Random(seed)

    def choose(self, task: EvalTask, explore: bool) -> str:
        return self.rng.choice(self.env.tool_ids)

    def learn(self, task: EvalTask, tool: str, reward: float) -> None:
        pass


class SemanticZeroShot:
    label, description = (
        "Semantic zero-shot",
        "Highest cosine similarity between task and tool description; never learns.",
    )

    def __init__(self, env: Environment, selector: BanditToolSelector):
        self.env, self.selector = env, selector

    def choose(self, task: EvalTask, explore: bool) -> str:
        _, factors = self.selector.contexts(task.prompt, self.env.tools)
        return max(factors, key=lambda tool: factors[tool]["semantic_similarity"])

    def learn(self, task: EvalTask, tool: str, reward: float) -> None:
        pass


class LegacyHeuristic:
    label = "Legacy heuristic + memory"
    description = "Original selector: similarity + global reward average + nearest-memory nudge."

    def __init__(self, env: Environment, work_dir: str):
        self.env = env
        self.model = ToolSelectionModel(device="cpu")
        self.experience = ExperienceReplay(filepath=os.path.join(work_dir, "experience.json"))
        self.memory = MemorySystem(base_dir=os.path.join(work_dir, "memory"))

    def choose(self, task: EvalTask, explore: bool) -> str:
        distribution = self.model.select_tool(
            task=Task(description=task.prompt),
            registry=self.env.registry,
            experience_replay=self.experience,
            memory_system=self.memory,
        )
        return next(iter(distribution))

    def learn(self, task: EvalTask, tool: str, reward: float) -> None:
        signed = 1.0 if reward else -1.0
        self.experience.record({"task_desc": task.prompt}, tool, {"status": "success" if reward else "error"}, signed)
        self.memory.store_experience(task.prompt, tool, signed, {"status": "success" if reward else "error"})


class BanditPolicy:
    def __init__(
        self, env: Environment, encoder: Any, seed: int, use_affordance: bool, learn: bool, label: str, description: str
    ):
        self.env = env
        self.selector = BanditToolSelector(encoder, policy=LinUCBPolicy(persist=False), seed=seed)
        self.use_affordance, self.learning = use_affordance, learn
        self.label, self.description = label, description
        self._last: Dict[str, Any] = {}

    def decide(self, task: EvalTask, explore: bool) -> Dict[str, Any]:
        affordances = self.env.affordances(task) if self.use_affordance else dict.fromkeys(self.env.tool_ids, False)
        return self.selector.choose(task.prompt, self.env.tools, affordances=affordances, explore=explore)

    def choose(self, task: EvalTask, explore: bool) -> str:
        self._last = self.decide(task, explore and self.learning)
        return self._last["chosen_tool"]

    def learn(self, task: EvalTask, tool: str, reward: float) -> None:
        if self.learning:
            self.selector.update(tool, self._last["contexts"][tool], reward)


def build_policies(env: Environment, encoder: Any, seed: int, work_dir: str) -> List[Any]:
    probe = BanditToolSelector(encoder, policy=LinUCBPolicy(persist=False))
    return [
        RandomPolicy(env, seed),
        SemanticZeroShot(env, probe),
        LegacyHeuristic(env, os.path.join(work_dir, f"legacy-{seed}")),
        BanditPolicy(
            env, encoder, seed, True, False, "Bandit prior only", "Contextual bandit prior with no updates (zero-shot)."
        ),
        BanditPolicy(
            env,
            encoder,
            seed,
            False,
            True,
            "Bandit w/o affordance",
            "Learning bandit without the input-feasibility feature (ablation).",
        ),
        BanditPolicy(
            env, encoder, seed, True, True, "Contextual bandit", "Learning bandit with all features (Darkrai default)."
        ),
    ]


# ── Experiment ───────────────────────────────────────────────────────────────
def evaluate(policy: Any, env: Environment, tasks: List[EvalTask]) -> Dict[str, Any]:
    correct: List[bool] = []
    by_category: Dict[str, List[bool]] = {}
    for task in tasks:
        tool = policy.choose(task, explore=False)
        hit = env.outcome(task, tool)["correct"]
        correct.append(hit)
        by_category.setdefault(task.category, []).append(hit)
    return {
        "accuracy": statistics.mean(correct),
        "by_category": {k: statistics.mean(v) for k, v in by_category.items()},
    }


def run_seed(seed: int, args: argparse.Namespace, env: Environment, encoder: Any, work_dir: str) -> Dict[str, Any]:
    train, test = generate_split(seed, args.train_per_category, args.test_per_category, CATEGORIES)
    checkpoints = sorted({c for c in args.checkpoints if c <= len(train)} | {len(train)})
    curves: Dict[str, List[Dict[str, Any]]] = {}
    finals: Dict[str, Dict[str, float]] = {}
    for policy in build_policies(env, encoder, seed, work_dir):
        points, cumulative = [], 0.0
        for step in range(len(train) + 1):
            if step in checkpoints:
                result = evaluate(policy, env, test)
                points.append({"n": step, "accuracy": result["accuracy"], "train_reward": cumulative / max(1, step)})
                if step == len(train):
                    finals[policy.label] = result["by_category"]
            if step == len(train):
                break
            task = train[step]
            tool = policy.choose(task, explore=True)
            reward = env.outcome(task, tool)["verified"]
            cumulative += reward
            policy.learn(task, tool, reward)
        curves[policy.label] = points
    return {
        "seed": seed,
        "train_size": len(train),
        "test_size": len(test),
        "curves": curves,
        "final_by_category": finals,
        "ope": run_ope(seed, train, env, encoder),
    }


def run_ope(seed: int, train: List[EvalTask], env: Environment, encoder: Any) -> Dict[str, float]:
    """Uniform-random logs on half the tasks; trained bandit evaluated on the other half."""
    rng = random.Random(seed + 99)
    fit, logged = train[: len(train) // 2], train[len(train) // 2 :]
    target = BanditPolicy(env, encoder, seed, True, True, "target", "")
    for task in fit:  # train the target policy on separate data
        tool = target.choose(task, explore=True)
        target.learn(task, tool, env.outcome(task, tool)["verified"])

    records, truth = [], []
    for task in logged:
        decision = target.decide(task, explore=False)
        action = rng.choice(env.tool_ids)
        records.append(
            LoggedDecision(decision["contexts"], action, 1.0 / len(env.tool_ids), env.outcome(task, action)["verified"])
        )
        truth.append(env.outcome(task, decision["chosen_tool"])["verified"])

    policy_model = target.selector.policy

    def target_policy(contexts):
        scores = policy_model.scores({tool: np.asarray(x) for tool, x in contexts.items()})
        best = max(scores, key=lambda tool: sum(scores[tool]))
        return {tool: 1.0 if tool == best else 0.0 for tool in contexts}

    def reward_model(tool, x):
        mean, _ = policy_model.scores({tool: np.asarray(x)})[tool]
        return float(min(1.0, max(0.0, mean)))

    return {
        "truth": statistics.mean(truth),
        "ips": ips(records, target_policy),
        "snips": snips(records, target_policy),
        "dm": direct_method(records, target_policy, reward_model),
        "dr": doubly_robust(records, target_policy, reward_model),
        "ess": effective_sample_size(records, target_policy),
        "logged": len(records),
    }


def _summary(values: List[float]) -> Dict[str, float]:
    mean = statistics.mean(values)
    if len(values) < 2:
        return {"mean": round(mean, 4), "ci_low": round(mean, 4), "ci_high": round(mean, 4), "std": 0.0}
    std = statistics.stdev(values)
    half = T_CRITICAL_95.get(len(values), 1.96) * std / math.sqrt(len(values))
    return {
        "mean": round(mean, 4),
        "ci_low": round(mean - half, 4),
        "ci_high": round(mean + half, 4),
        "std": round(std, 4),
    }


def aggregate(runs: List[Dict[str, Any]], descriptions: Dict[str, str]) -> Dict[str, Any]:
    policies = {}
    for label in runs[0]["curves"]:
        steps = [point["n"] for point in runs[0]["curves"][label]]
        curve = []
        for index, n in enumerate(steps):
            accuracy = [run["curves"][label][index]["accuracy"] for run in runs]
            curve.append({"n": n, **_summary(accuracy)})
        categories = runs[0]["final_by_category"][label].keys()
        policies[label] = {
            "description": descriptions[label],
            "curve": curve,
            "final_by_category": {
                c: round(statistics.mean(run["final_by_category"][label][c] for run in runs), 4) for c in categories
            },
        }
    ope_keys = ["truth", "ips", "snips", "dm", "dr", "ess"]
    ope = {key: _summary([run["ope"][key] for run in runs]) for key in ope_keys}
    ope["abs_error"] = {
        key: round(statistics.mean(abs(run["ope"][key] - run["ope"]["truth"]) for run in runs), 4)
        for key in ("ips", "snips", "dm", "dr")
    }
    return {"policies": policies, "ope": ope}


def write_svg(report: Dict[str, Any], path: Path) -> None:
    """Dependency-free SVG learning-curve chart for the README."""
    width, height, left, bottom, top, right = 760, 380, 60, 50, 30, 230
    plot_w, plot_h = width - left - right, height - top - bottom
    colors = ["#94a3b8", "#a78bfa", "#f59e0b", "#64748b", "#22d3ee", "#10b981"]
    policies = report["results"]["policies"]
    max_n = max(point["n"] for p in policies.values() for point in p["curve"]) or 1

    def x(n):
        return left + n / max_n * plot_w

    def y(v):
        return top + (1 - v) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="Segoe UI, sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(tick)}" y2="{y(tick)}" stroke="#e2e8f0"/>')
        parts.append(
            f'<text x="{left - 8}" y="{y(tick) + 4}" text-anchor="end" fill="#475569">{int(tick * 100)}%</text>'
        )
    for index, (label, data) in enumerate(policies.items()):
        color = colors[index % len(colors)]
        band = [f"{x(p['n'])},{y(min(1, p['ci_high']))}" for p in data["curve"]] + [
            f"{x(p['n'])},{y(max(0, p['ci_low']))}" for p in reversed(data["curve"])
        ]
        parts.append(f'<polygon points="{" ".join(band)}" fill="{color}" opacity="0.12"/>')
        line = " ".join(f"{x(p['n'])},{y(p['mean'])}" for p in data["curve"])
        parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        legend_y = top + 18 * index
        parts.append(f'<rect x="{left + plot_w + 20}" y="{legend_y}" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{left + plot_w + 38}" y="{legend_y + 10}" fill="#0f172a">{label}</text>')
    parts.append(
        f'<text x="{left + plot_w / 2}" y="{height - 12}" text-anchor="middle" fill="#334155">training tasks experienced</text>'
    )
    parts.append(
        f'<text x="16" y="{top + plot_h / 2}" fill="#334155" transform="rotate(-90 16 {top + plot_h / 2})" text-anchor="middle">first-attempt accuracy (test)</text>'
    )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--train-per-category", type=int, default=12)
    parser.add_argument("--test-per-category", type=int, default=8)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[0, 5, 10, 20, 30, 40, 50])
    parser.add_argument("--report", default=str(PROJECT_ROOT / "experiments" / "reports" / "learning_curve.json"))
    parser.add_argument("--svg", default=str(PROJECT_ROOT / "docs" / "assets" / "learning_curve.svg"))
    args = parser.parse_args()

    started = time.perf_counter()
    encoder = _get_sentence_encoder("all-MiniLM-L6-v2")
    with tempfile.TemporaryDirectory(prefix="darkrai-lc-") as work_dir:
        env = Environment(work_dir)
        runs = []
        for seed in args.seeds:
            random.seed(seed)
            np.random.seed(seed)
            runs.append(run_seed(seed, args, env, encoder, work_dir))
            logger.info("seed %s done", seed)
        descriptions = {p.label: p.description for p in build_policies(env, encoder, 0, work_dir)}
        tool_ids = env.tool_ids

    report: Dict[str, Any] = {
        "status": "completed",
        "experiment": "policy_learning_curve",
        "generated_at": datetime.now(UTC).isoformat(),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "config": {
            "seeds": args.seeds,
            "train_size": runs[0]["train_size"],
            "test_size": runs[0]["test_size"],
            "categories": CATEGORIES,
            "tools": tool_ids,
            "checkpoints": [p["n"] for p in next(iter(runs[0]["curves"].values()))],
            "setting": "All tools are candidates; network tools are offline and fail; rewards come from the runtime evaluator; accuracy from ground-truth checkers on disjoint test tasks.",
        },
        "results": aggregate(runs, descriptions),
        "per_seed": runs,
    }
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_svg(report, Path(args.svg))
    for label, data in report["results"]["policies"].items():
        first, last = data["curve"][0], data["curve"][-1]
        print(
            f"{label:28s} {first['mean']:.1%} -> {last['mean']:.1%}  (95% CI {last['ci_low']:.1%}–{last['ci_high']:.1%})"
        )
    ope = report["results"]["ope"]
    print(
        "OPE truth {:.3f} | IPS {:.3f} SNIPS {:.3f} DM {:.3f} DR {:.3f}".format(
            *(ope[k]["mean"] for k in ("truth", "ips", "snips", "dm", "dr"))
        )
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
