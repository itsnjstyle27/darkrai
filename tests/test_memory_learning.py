import pytest
from backend.memory.memory import MemorySystem
from backend.agent.planner.replanner import Replanner
from backend.agent.state.models import Task, TaskStatus, Observation
from backend.learning.reward import calculate_reward
from backend.learning.experience import ExperienceReplay

def test_memory_system():
    mem = MemorySystem()
    mem.store_strategy("math", ["calculator"], 0.95)
    results = mem.strategy.search("math task")
    assert len(results) > 0
    assert results[0]["metadata"]["success_rate"] == 0.95

def test_replanner():
    replanner = Replanner()
    obs = Observation(status="error", output=None, error="connection failed")
    task = Task(description="Do something", selected_tool="python", attempts=1, observation=obs)
    new_task = replanner.replan(task, "state", None)

    assert new_task.status == TaskStatus.READY
    assert new_task.description == "Do something"
    assert "connection failed" in new_task.recovery_note
    assert new_task.selected_tool is None
    assert new_task.attempts == 1

def test_reward_system():
    eval_success = {"complete": True, "quality_score": 1.0}
    reward = calculate_reward(eval_success, attempts=1, execution_time=1.0)
    assert reward > 0.8
    
    eval_fail = {"complete": False}
    fail_reward = calculate_reward(eval_fail, attempts=1, execution_time=1.0)
    assert fail_reward == -1.0

def test_experience_replay(tmp_path):
    fp = tmp_path / "exp.json"
    replay = ExperienceReplay(filepath=str(fp))
    replay.record({"task": "math"}, "calculator", {"status": "success"}, 0.9)
    replay.record({"task": "math"}, "python", {"status": "error"}, -1.0)
    
    rates = replay.get_tool_success_rates()
    assert rates["calculator"] == 0.9
    assert rates["python"] == -1.0
