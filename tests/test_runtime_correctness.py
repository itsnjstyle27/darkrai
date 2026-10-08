"""End-to-end checks that the runtime computes real answers and learns only from real outcomes."""

import asyncio

import pytest

from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.services import AgentServices
from backend.agent.state.models import Goal
from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.memory.memory import MemorySystem
from backend.tools.reliability import ToolReliabilityTracker
from ml.evaluator.rule_based import RuleBasedEvaluator
from ml.planner_model.rule_based import RuleBasedPlanner
from ml.policy.bandit import LinUCBPolicy


@pytest.fixture
def services(tmp_path):
    return AgentServices(
        experience=ExperienceReplay(filepath=str(tmp_path / "experiences.json")),
        memory=MemorySystem(base_dir=str(tmp_path / "memory")),
        reliability=ToolReliabilityTracker(filepath=str(tmp_path / "reliability.json")),
        documents=DocumentStore(base_dir=str(tmp_path / "documents")),
        policy=LinUCBPolicy(persist=False),
        llm=None,
    )


def _run(services, prompt, failure_injection=False):
    events = []
    runtime = AgentRuntime(event_callback=events.append, services=services, failure_injection=failure_injection)
    state = asyncio.run(runtime.run(prompt))
    return state, events


def test_arithmetic_goal_returns_the_correct_value(services):
    state, events = _run(services, "Calculate 50 multiplied by 3")
    complete = next(event for event in events if event["event"] == "complete")
    assert complete["tasks_succeeded"] == complete["tasks_total"] == 1
    assert list(complete["final_outputs"].values()) == [{"result": 150}]
    executed = [event for event in events if event["event"] == "task_executed"]
    assert all(event["status"] in {"success", "failed"} for event in executed)  # not "TaskStatus.SUCCESS"


def test_list_goal_routes_to_python_and_computes(services):
    state, events = _run(services, "Determine the median of these samples: 31, 12, 18, 7, 24")
    complete = next(event for event in events if event["event"] == "complete")
    outputs = list(complete["final_outputs"].values())
    assert outputs and outputs[0]["stdout"].strip() == "18"


def test_unsupported_goal_fails_honestly(services):
    state, events = _run(services, "Research five laptops under 70000 rupees and create a report")
    complete = next(event for event in events if event["event"] == "complete")
    assert complete["tasks_succeeded"] == 0
    assert complete["final_outputs"] == {}
    rewards = [event["reward"] for event in events if event["event"] == "experience_recorded"]
    assert rewards and all(reward < 0 for reward in rewards)


def test_run_is_recorded_as_an_episode(services):
    _run(services, "Compute 72 times 6, then add 35")
    episode = services.memory.episodic.experiences[-1]
    assert episode["outcome"] == "success"
    assert episode["tools"] == ["calculator"]


def test_injected_failures_do_not_train_the_policy(services):
    state, events = _run(services, "Calculate 50 multiplied by 3", failure_injection=True)
    assert any(event["event"] == "experience_skipped" for event in events)
    assert any(event["event"] == "replanned" for event in events)
    recorded = services.experience.experiences
    assert recorded and not any((exp["observation"].get("evidence") or {}).get("failure_injected") for exp in recorded)
    assert all(profile["failure_count"] == 0 for profile in services.reliability.get_profiles().values())
    complete = next(event for event in events if event["event"] == "complete")
    assert list(complete["final_outputs"].values()) == [{"result": 150}]


def test_rule_based_planner_splits_only_at_step_boundaries():
    planner = RuleBasedPlanner()
    goal = Goal(original_prompt="", objective="", required_output="")
    goal.original_prompt = "Compute 72 times 6, then add 35"
    assert len(planner.decompose(goal)) == 1
    goal.original_prompt = "Calculate 15 * 4 and find the median of 3, 9, 4"
    tasks = planner.decompose(goal)
    assert [task.dependencies for task in tasks] == [[], []]
    goal.original_prompt = "Calculate 100 + 200; then double it"
    first, second = planner.decompose(goal)
    assert second.dependencies == [first.task_id]


def test_dependent_task_consumes_upstream_result(services):
    state, events = _run(services, "Calculate 100 + 200; then double it")
    complete = next(event for event in events if event["event"] == "complete")
    assert {"result": 600} in complete["final_outputs"].values()


def test_rule_based_evaluator_uses_observation_evidence():
    evaluator = RuleBasedEvaluator()
    ok = evaluator.evaluate(None, "calculator", {"status": "success", "output": {"result": 4}, "evidence": {}})
    assert ok["complete"] is True and ok["evaluator"] == "rule_based"
    failed = evaluator.evaluate(None, "python", {"status": "error", "output": None, "error": "boom"})
    assert failed["complete"] is False and failed["failure_reason"] == "boom"
