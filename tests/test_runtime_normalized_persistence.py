import uuid

from backend.database.db import DatabaseRepository, SessionLocal
from backend.database.models import DBAction, DBEvaluation, DBExperience, DBObservation, DBTask


def test_runtime_events_populate_normalized_records_idempotently():
    session_id = f"normalized-{uuid.uuid4()}"
    task_id = f"task-{uuid.uuid4()}"
    DatabaseRepository.create_or_update_session(session_id, "Compute 2 + 2")
    DatabaseRepository.append_session_event(
        session_id,
        {
            "event": "task_created",
            "task_id": task_id,
            "description": "Compute 2 + 2",
            "status": "pending",
            "max_attempts": 3,
        },
    )
    DatabaseRepository.append_session_event(
        session_id,
        {
            "event": "tool_selected",
            "task_id": task_id,
            "description": "Compute 2 + 2",
            "tool": "calculator",
            "attempt": 1,
            "input_args": {"expression": "2 + 2"},
        },
    )
    DatabaseRepository.append_session_event(
        session_id,
        {
            "event": "task_executed",
            "task_id": task_id,
            "attempt": 1,
            "observation": {"status": "success", "output": {"result": 4}, "execution_time": 0.01},
        },
    )
    DatabaseRepository.append_session_event(
        session_id,
        {
            "event": "task_evaluated",
            "task_id": task_id,
            "evaluation": {"success_probability": 0.99, "quality_score": 1.0, "complete": True},
        },
    )
    experience_event = {
        "event": "experience_recorded",
        "runtime_key": f"{session_id}:{task_id}:1",
        "task_desc": "Compute 2 + 2",
        "tool_used": "calculator",
        "reward": 0.9,
        "observation": {"status": "success", "output": {"result": 4}},
    }
    DatabaseRepository.append_session_event(session_id, experience_event)
    DatabaseRepository.append_session_event(session_id, experience_event)

    with SessionLocal() as db:
        task = db.query(DBTask).filter(DBTask.id == task_id).one()
        action = db.query(DBAction).filter(DBAction.task_id == task_id).one()
        observation = db.query(DBObservation).filter(DBObservation.action_id == action.id).one()
        evaluation = db.query(DBEvaluation).filter(DBEvaluation.action_id == action.id).one()
        experience_count = (
            db.query(DBExperience).filter(DBExperience.runtime_key == experience_event["runtime_key"]).count()
        )
        assert task.session_id == session_id
        assert action.attempt == 1
        assert observation.output == {"result": 4}
        assert evaluation.complete is True
        assert experience_count == 1
