import pytest
from backend.agent.state.models import Task, TaskStatus
from backend.agent.planner.graph_engine import TaskGraphEngine

def test_task_graph_no_dependencies():
    engine = TaskGraphEngine()
    t1 = Task(task_id="1", description="Task 1")
    engine.add_task(t1)
    
    ready_tasks = engine.get_ready_tasks()
    assert len(ready_tasks) == 1
    assert ready_tasks[0].task_id == "1"

def test_task_graph_with_dependencies():
    engine = TaskGraphEngine()
    t1 = Task(task_id="1", description="Collect Data")
    t2 = Task(task_id="2", description="Analyze Data", dependencies=["1"])
    
    engine.add_task(t1)
    engine.add_task(t2)
    
    # Initially only t1 should be ready
    ready = engine.get_ready_tasks()
    assert len(ready) == 1
    assert ready[0].task_id == "1"
    
    # Mark t1 as running
    engine.update_task_status("1", TaskStatus.RUNNING)
    assert len(engine.get_ready_tasks()) == 0
    
    # Mark t1 as success, t2 should now be ready
    engine.update_task_status("1", TaskStatus.SUCCESS)
    ready = engine.get_ready_tasks()
    assert len(ready) == 1
    assert ready[0].task_id == "2"

def test_task_graph_blocked_by_failure():
    engine = TaskGraphEngine()
    t1 = Task(task_id="1", description="Step 1")
    t2 = Task(task_id="2", description="Step 2", dependencies=["1"])
    
    engine.add_task(t1)
    engine.add_task(t2)
    
    engine.update_task_status("1", TaskStatus.FAILED)
    
    # Re-evaluating readiness should block t2
    engine.get_ready_tasks()
    assert engine.get_task("2").status == TaskStatus.BLOCKED
