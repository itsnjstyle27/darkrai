import pytest
from backend.database.db import DatabaseRepository, SessionLocal
from backend.database.models import DBSessionState, DBExperience


def test_database_persistence_and_session_controls():
    session_id = "test-sess-db-456"
    goal_prompt = "Research laptops and compute prices"

    # Create session
    DatabaseRepository.create_or_update_session(
        session_id=session_id,
        goal_prompt=goal_prompt,
        status="running"
    )

    sess = DatabaseRepository.get_session(session_id)
    assert sess is not None
    assert sess["id"] == session_id
    assert sess["status"] == "running"
    assert sess["is_paused"] is False

    # Pause session
    DatabaseRepository.set_session_control(session_id, is_paused=True)
    sess_paused = DatabaseRepository.get_session(session_id)
    assert sess_paused["is_paused"] is True
    assert sess_paused["status"] == "paused"

    # Resume session
    DatabaseRepository.set_session_control(session_id, is_paused=False)
    sess_resumed = DatabaseRepository.get_session(session_id)
    assert sess_resumed["is_paused"] is False

    # Cancel session
    DatabaseRepository.set_session_control(session_id, is_cancelled=True)
    sess_cancelled = DatabaseRepository.get_session(session_id)
    assert sess_cancelled["is_cancelled"] is True
    assert sess_cancelled["status"] == "cancelled"

    # Human feedback hook (Section 3.9)
    DatabaseRepository.record_user_feedback(
        task_desc="Research laptops",
        tool_used="agent_runtime",
        feedback=1,
        reward=1.0
    )

    with SessionLocal() as db:
        fb = db.query(DBExperience).filter(DBExperience.task_desc == "Research laptops").first()
        assert fb is not None
        assert fb.user_feedback == 1
        assert fb.reward == 1.0
