from backend.agent.runtime.recovery import reconcile_latest_action
from backend.agent.state.models import AgentState, Task, TaskStatus


def test_recovery_uses_durable_observation_without_replaying():
    task = Task(task_id="task-1", description="run action", status=TaskStatus.RUNNING, attempts=1)
    state = AgentState(session_id="session-1", tasks={task.task_id: task})
    recorded = []

    result = reconcile_latest_action(
        state,
        {
            "action_id": 8,
            "task_id": task.task_id,
            "tool": "calculator",
            "attempt": 1,
            "observation": {
                "status": "success",
                "output": {"result": 4},
                "execution_time": 0.01,
                "evidence": {"attempt": 1},
            },
        },
        lambda action_id, observation: recorded.append((action_id, observation)),
    )

    assert result == {"recovered": True, "uncertain": False}
    assert state.pending_evaluation_task_id == task.task_id
    assert task.observation.output == {"result": 4}
    assert not recorded


def test_recovery_suppresses_replay_when_action_result_is_unknown():
    task = Task(task_id="task-2", description="run side effect", status=TaskStatus.READY)
    state = AgentState(session_id="session-2", tasks={task.task_id: task})
    recorded = []

    result = reconcile_latest_action(
        state,
        {
            "action_id": 11,
            "task_id": task.task_id,
            "tool": "python",
            "attempt": 1,
            "observation": None,
        },
        lambda action_id, observation: recorded.append((action_id, observation)),
    )

    assert result == {"recovered": True, "uncertain": True}
    assert task.observation.evidence["retry_suppressed"] is True
    assert task.observation.evidence["side_effect_status"] == "unknown"
    assert state.pending_evaluation_task_id == task.task_id
    assert recorded[0][0] == 11


def test_recovery_leaves_an_unapproved_action_for_the_user_to_decide():
    task = Task(task_id="task-3", description="save report", status=TaskStatus.AWAITING_APPROVAL)
    state = AgentState(session_id="session-3", tasks={task.task_id: task})
    recorded = []

    result = reconcile_latest_action(
        state,
        {"action_id": 12, "task_id": task.task_id, "tool": "report_writer", "attempt": 1, "observation": None},
        lambda action_id, observation: recorded.append((action_id, observation)),
    )

    assert result == {"recovered": False, "uncertain": False}
    assert task.status == TaskStatus.AWAITING_APPROVAL and task.observation is None
    assert not recorded


def test_database_reopen_recovers_unfinished_action_without_adding_another_action(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL
    from sqlalchemy.orm import sessionmaker

    import backend.database.db as database
    from backend.database.models import Base, DBAction, DBObservation

    database_path = tmp_path / "restart-recovery.db"
    first_engine = create_engine(
        URL.create("sqlite", database=str(database_path)),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(first_engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=first_engine))

    session_id = "restart-session"
    task = Task(task_id="restart-task", description="a potentially mutating action", status=TaskStatus.READY)
    state = AgentState(session_id=session_id, tasks={task.task_id: task})
    database.DatabaseRepository.create_or_update_session(session_id, "run action")
    database.DatabaseRepository.save_session_checkpoint(session_id, state.snapshot("before_action"))
    database.DatabaseRepository.append_session_event(
        session_id,
        {
            "event": "task_created",
            "task_id": task.task_id,
            "description": task.description,
            "status": "ready",
            "max_attempts": 3,
        },
    )
    database.DatabaseRepository.append_session_event(
        session_id,
        {
            "event": "tool_selected",
            "task_id": task.task_id,
            "description": task.description,
            "tool": "python",
            "attempt": 1,
            "input_args": {"code": "print('mutation')"},
        },
    )
    first_engine.dispose()

    restarted_engine = create_engine(
        URL.create("sqlite", database=str(database_path)),
        connect_args={"check_same_thread": False},
    )
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=restarted_engine))
    saved = database.DatabaseRepository.get_session_checkpoint(session_id)
    restored = AgentState(**saved["state"])
    latest = database.DatabaseRepository.get_latest_action_for_session(session_id)
    result = reconcile_latest_action(
        restored,
        latest,
        database.DatabaseRepository.record_recovered_uncertain_action,
    )

    assert result == {"recovered": True, "uncertain": True}
    with database.SessionLocal() as db:
        assert db.query(DBAction).filter(DBAction.task_id == task.task_id).count() == 1
        observation = db.query(DBObservation).one()
        assert observation.evidence["side_effect_status"] == "unknown"
    restarted_engine.dispose()
