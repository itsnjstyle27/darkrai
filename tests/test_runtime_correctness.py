"""End-to-end checks that the runtime computes real answers and learns only from real outcomes."""

import asyncio
from pathlib import Path

import pytest

from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.services import AgentServices
from backend.agent.state.models import Goal, Task
from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.llm.synthesizer import summarize_output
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
    assert all(reward < 0 for reward in rewards)
    # No tool fits, so it says so instead of trying three that do not.
    assert any(event["event"] == "task_declined" for event in events)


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


def test_rule_based_planner_keeps_separate_questions_separate():
    """Regression: a second question without numbers was merged into the first step, and
    the first step's template answered only its own half while reporting success."""
    planner = RuleBasedPlanner()
    steps = planner.split_goal(
        "What is the total revenue by region in the sales dataset; "
        "how many days of paid annual leave do employees get; then save a report of the results"
    )
    assert len(steps) == 3
    assert steps[1].startswith("how many days")
    # Fragments that present or refer back to the previous result still belong to it.
    assert planner.split_goal("Find the median of 3, 9, 4 and report it") == [
        "Find the median of 3, 9, 4 and report it"
    ]
    assert len(planner.split_goal("Evaluate the Fibonacci series up to the 24th term and compute the sum")) == 1
    # A request about something else does not, even without numbers.
    assert len(planner.split_goal("Calculate 5 + 3 and find the leave policy in the handbook")) == 2


def test_mixed_goal_answers_every_question(services):
    """The README's demo goal: a dataset question, a document question, and a report of both."""
    examples = Path(__file__).resolve().parents[1] / "examples"
    for path in [examples / "datasets" / "sales.csv", examples / "documents" / "northwind_employee_handbook.md"]:
        services.documents.ingest(path.name, path.read_bytes())
    state, events = _run(
        services,
        "What is the total revenue by region in the sales dataset; "
        "how many days of paid annual leave do employees get; then save a report of the results",
    )
    complete = next(event for event in events if event["event"] == "complete")
    assert complete["tasks_succeeded"] == complete["tasks_total"] == 3
    rendered = " ".join(summarize_output(output, limit=5000) for output in complete["final_outputs"].values())
    assert "'South': 7720000" in rendered and "24 days" in rendered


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


def test_report_writer_cannot_be_used_to_reward_hack_follow_up_steps(services):
    """Regression: the policy once answered "then double it" by saving a report (verified as success)."""
    from backend.agent.executor.argument_builder import ToolArgumentBuilder

    assert ToolArgumentBuilder().rule_based("report_writer", "then double it", [{"result": 105}]).args is None
    verdict = RuleBasedEvaluator().evaluate(
        Task(description="then double it"),
        "report_writer",
        {"status": "success", "output": {"path": "r.md", "filename": "r.md", "bytes": 10}, "evidence": {}},
    )
    assert verdict["complete"] is False and "task_requests_report" in verdict["failure_reason"]
    for _ in range(3):  # repeated runs must not teach the policy to prefer the report writer
        state, events = _run(services, "Calculate 19 + 86; then double it")
        complete = next(event for event in events if event["event"] == "complete")
        assert {"result": 210} in complete["final_outputs"].values()


def test_unrelated_retrieval_is_not_accepted_as_an_answer():
    """Regression: a warm policy once answered a dataset question with an irrelevant handbook passage."""
    evaluator = RuleBasedEvaluator()
    task = Task(description="Show the total cgpa per branch in students")
    unrelated = {
        "status": "success",
        "evidence": {},
        "output": {
            "matches": [
                {
                    "document": "handbook.md",
                    "document_id": "d",
                    "chunk_index": 0,
                    "score": 0.31,
                    "text": "Every employee has an annual learning budget of 40,000.",
                }
            ]
        },
    }
    verdict = evaluator.evaluate(task, "document_search", unrelated)
    assert verdict["complete"] is False
    task = Task(description="What is the annual learning budget for each employee?")
    related = {**unrelated, "output": {"matches": [{**unrelated["output"]["matches"][0], "score": 0.62}]}}
    assert evaluator.evaluate(task, "document_search", related)["complete"] is True


def test_unrelated_web_results_are_not_accepted_as_an_answer():
    """Regression: in Docker (network on) the office Wi-Fi password was "verified" by a Wikipedia article."""
    evaluator = RuleBasedEvaluator()

    def search(title, snippet):
        return {
            "status": "success",
            "evidence": {},
            "output": {"backend": "wikipedia", "results": [{"title": title, "url": "u", "snippet": snippet}]},
        }

    unrelated = search(
        "Wi-Fi Protected Access",
        "Wi-Fi Protected Access (WPA) is a security certification programme for wireless computer networks.",
    )
    verdict = evaluator.evaluate(
        Task(description="What is the Wi-Fi password for the office?"), "web_search", unrelated
    )
    assert verdict["complete"] is False and "covers_question_terms" in verdict["failure_reason"]
    related = search("Canberra", "Canberra is the capital city of Australia.")
    assert evaluator.evaluate(Task(description="What is the capital of Australia?"), "web_search", related)["complete"]
