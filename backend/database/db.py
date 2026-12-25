"""
Database connection, session management, and persistence layer.
Uses SQLite by default for seamless local operation, or PostgreSQL if configured.
"""

import logging
import os
from datetime import timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import case, create_engine, func, inspect, or_, text
from sqlalchemy.orm import Session, sessionmaker

from backend.config.paths import data_path
from backend.config.settings import settings, sqlalchemy_url
from backend.database.models import (
    Base,
    DBAction,
    DBDocument,
    DBEvaluation,
    DBExperience,
    DBModelVersion,
    DBObservation,
    DBPolicyDecision,
    DBSessionCheckpoint,
    DBSessionEvent,
    DBSessionState,
    DBStrategy,
    DBTask,
    utcnow,
)

logger = logging.getLogger(__name__)

# Determine database URL: check environment or use local SQLite database
DB_PATH = data_path("darkrai.db")
DATABASE_URL = os.getenv("DATABASE_URL") or settings.DATABASE_URL or f"sqlite:///{DB_PATH}"

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(sqlalchemy_url(DATABASE_URL), connect_args=connect_args, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Initializes tables in the persistent database."""
    try:
        Base.metadata.create_all(bind=engine)
        # create_all does not alter existing installations. Add the nullable
        # idempotency key safely so existing local databases keep their data.
        columns = {column["name"] for column in inspect(engine).get_columns("experiences")}
        if "runtime_key" not in columns:
            with engine.begin() as connection:
                connection.execute(text("ALTER TABLE experiences ADD COLUMN runtime_key VARCHAR"))
        action_columns = {column["name"] for column in inspect(engine).get_columns("actions")}
        if "attempt" not in action_columns:
            with engine.begin() as connection:
                connection.execute(text("ALTER TABLE actions ADD COLUMN attempt INTEGER NOT NULL DEFAULT 1"))
        strategy_columns = {column["name"] for column in inspect(engine).get_columns("strategies")}
        if "runtime_key" not in strategy_columns:
            with engine.begin() as connection:
                connection.execute(text("ALTER TABLE strategies ADD COLUMN runtime_key VARCHAR"))
        session_columns = {column["name"] for column in inspect(engine).get_columns("sessions")}
        if "conversation_id" not in session_columns:
            with engine.begin() as connection:
                connection.execute(text("ALTER TABLE sessions ADD COLUMN conversation_id VARCHAR"))
                connection.execute(text("CREATE INDEX ix_sessions_conversation_id ON sessions (conversation_id)"))
        with engine.begin() as connection:
            connection.execute(
                text("CREATE UNIQUE INDEX IF NOT EXISTS uq_experiences_runtime_key ON experiences (runtime_key)")
            )
            connection.execute(
                text("CREATE UNIQUE INDEX IF NOT EXISTS uq_strategies_runtime_key ON strategies (runtime_key)")
            )
        # engine.url renders with the password masked; DATABASE_URL would log it.
        logger.info(f"Database initialized successfully at {engine.url}")
    except Exception as e:
        logger.exception(f"Failed to initialize database at {engine.url}: {e}")
        raise


class DatabaseRepository:
    """Helper repository for managing agent persistence."""

    @staticmethod
    def create_or_update_session(
        session_id: str,
        goal_prompt: str,
        status: str = "running",
        final_state: dict = None,
        conversation_id: Optional[str] = None,
    ) -> DBSessionState:
        with SessionLocal() as db:
            session = db.query(DBSessionState).filter(DBSessionState.id == session_id).first()
            if not session:
                session = DBSessionState(
                    id=session_id,
                    conversation_id=conversation_id or session_id,
                    goal_prompt=goal_prompt,
                    status=status,
                    final_state=final_state,
                )
                db.add(session)
            else:
                session.status = status
                if final_state is not None:
                    session.final_state = final_state
            db.commit()
            db.refresh(session)
            return session

    @staticmethod
    def get_session(session_id: str) -> Optional[Dict[str, Any]]:
        with SessionLocal() as db:
            session = db.query(DBSessionState).filter(DBSessionState.id == session_id).first()
            if not session:
                return None
            checkpoint = db.query(DBSessionCheckpoint).filter(DBSessionCheckpoint.session_id == session_id).first()
            return {
                "id": session.id,
                "conversation_id": session.conversation_id or session.id,
                "goal_prompt": session.goal_prompt,
                "status": session.status,
                "is_paused": session.is_paused,
                "is_cancelled": session.is_cancelled,
                "final_state": session.final_state,
                "checkpoint": {
                    "state": checkpoint.state,
                    "failure_injection": checkpoint.failure_injection,
                    "version": checkpoint.version,
                    "updated_at": checkpoint.updated_at.isoformat() if checkpoint.updated_at else None,
                }
                if checkpoint
                else None,
                "created_at": session.created_at.isoformat() if session.created_at else None,
                "updated_at": session.updated_at.isoformat() if session.updated_at else None,
            }

    @staticmethod
    def list_sessions(limit: int = 50) -> List[Dict[str, Any]]:
        with SessionLocal() as db:
            rows = (
                db.query(DBSessionState, DBSessionCheckpoint.session_id)
                .outerjoin(DBSessionCheckpoint, DBSessionCheckpoint.session_id == DBSessionState.id)
                .order_by(DBSessionState.updated_at.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "id": session.id,
                    "conversation_id": session.conversation_id or session.id,
                    "goal_prompt": session.goal_prompt,
                    "status": session.status,
                    "is_paused": session.is_paused,
                    "is_cancelled": session.is_cancelled,
                    "has_checkpoint": checkpoint_session_id is not None,
                    "created_at": session.created_at.isoformat() if session.created_at else None,
                    "updated_at": session.updated_at.isoformat() if session.updated_at else None,
                }
                for session, checkpoint_session_id in rows
            ]

    @staticmethod
    def _in_conversation(conversation_id: str):
        # Sessions stored before conversations existed have no conversation id and stand alone.
        return or_(DBSessionState.conversation_id == conversation_id, DBSessionState.id == conversation_id)

    @staticmethod
    def list_conversations(limit: int = 30) -> List[Dict[str, Any]]:
        """Conversations, most recently used first, titled by their first question."""
        key = func.coalesce(DBSessionState.conversation_id, DBSessionState.id)
        with SessionLocal() as db:
            groups = (
                db.query(key, func.count(DBSessionState.id), func.max(DBSessionState.updated_at))
                .group_by(key)
                .order_by(func.max(DBSessionState.updated_at).desc())
                .limit(limit)
                .all()
            )
            firsts = db.query(DBSessionState.id, DBSessionState.goal_prompt).filter(
                DBSessionState.id.in_([group[0] for group in groups])
            )
            titles = {row.id: row.goal_prompt for row in firsts}
            return [
                {
                    "id": conversation_id,
                    "title": titles.get(conversation_id, ""),
                    "questions": count,
                    "updated_at": updated_at.isoformat() if updated_at else None,
                }
                for conversation_id, count, updated_at in groups
            ]

    @staticmethod
    def conversation_session_ids(conversation_id: str) -> List[str]:
        """The sessions of a conversation, oldest first."""
        with SessionLocal() as db:
            rows = (
                db.query(DBSessionState.id)
                .filter(DatabaseRepository._in_conversation(conversation_id))
                .order_by(DBSessionState.created_at)
                .all()
            )
            return [row[0] for row in rows]

    @staticmethod
    def conversation_context(conversation_id: str) -> Optional[Dict[str, Any]]:
        """What the next question may refer to: the context saved by the latest finished session."""
        with SessionLocal() as db:
            rows = (
                db.query(DBSessionState.final_state)
                .filter(DatabaseRepository._in_conversation(conversation_id), DBSessionState.final_state.isnot(None))
                .order_by(DBSessionState.created_at.desc())
                .limit(5)
                .all()
            )
            return next((state["conversation"] for (state,) in rows if state and state.get("conversation")), None)

    @staticmethod
    def set_session_control(session_id: str, is_paused: Optional[bool] = None, is_cancelled: Optional[bool] = None):
        with SessionLocal() as db:
            session = db.query(DBSessionState).filter(DBSessionState.id == session_id).first()
            if session:
                if is_paused is not None:
                    session.is_paused = is_paused
                    session.status = "paused" if is_paused else "running"
                if is_cancelled is not None:
                    session.is_cancelled = is_cancelled
                    session.status = "cancelled" if is_cancelled else session.status
                db.commit()

    @staticmethod
    def save_session_checkpoint(
        session_id: str,
        state: Dict[str, Any],
        failure_injection: bool = False,
        status: Optional[str] = None,
    ) -> bool:
        """Atomically persist the latest resumable state and session lifecycle flags."""
        with SessionLocal() as db:
            session = db.query(DBSessionState).filter(DBSessionState.id == session_id).with_for_update().first()
            if not session:
                return False
            checkpoint = db.query(DBSessionCheckpoint).filter(DBSessionCheckpoint.session_id == session_id).first()
            if checkpoint is None:
                checkpoint = DBSessionCheckpoint(
                    session_id=session_id,
                    state=state,
                    failure_injection=failure_injection,
                    version=1,
                )
                db.add(checkpoint)
            else:
                checkpoint.state = state
                checkpoint.failure_injection = failure_injection
                checkpoint.version += 1
            session.is_paused = bool(state.get("is_paused", False))
            session.is_cancelled = bool(state.get("is_cancelled", False))
            if status is not None:
                session.status = status
            elif session.status not in {"completed", "cancelled", "failed"}:
                session.status = "paused" if session.is_paused else "running"
            db.commit()
            return True

    @staticmethod
    def get_session_checkpoint(session_id: str) -> Optional[Dict[str, Any]]:
        with SessionLocal() as db:
            checkpoint = db.query(DBSessionCheckpoint).filter(DBSessionCheckpoint.session_id == session_id).first()
            if checkpoint is None:
                return None
            return {
                "state": checkpoint.state,
                "failure_injection": checkpoint.failure_injection,
                "version": checkpoint.version,
                "updated_at": checkpoint.updated_at.isoformat() if checkpoint.updated_at else None,
            }

    @staticmethod
    def mark_interrupted_sessions() -> int:
        """Mark sessions left running by a prior server process as recoverable."""
        with SessionLocal() as db:
            sessions = db.query(DBSessionState).filter(DBSessionState.status == "running").all()
            for session in sessions:
                session.status = "interrupted"
            db.commit()
            return len(sessions)

    @staticmethod
    def append_session_event(session_id: str, payload: Dict[str, Any]) -> int:
        """Persist an event and return its per-session sequence number."""
        with SessionLocal() as db:
            sequence = (
                db.query(func.max(DBSessionEvent.sequence)).filter(DBSessionEvent.session_id == session_id).scalar()
                or 0
            ) + 1
            db.add(DBSessionEvent(session_id=session_id, sequence=sequence, payload=payload))
            DatabaseRepository._persist_runtime_event(db, session_id, payload)
            db.commit()
            return sequence

    @staticmethod
    def _persist_runtime_event(db: Session, session_id: str, event: Dict[str, Any]) -> None:
        """Project the durable event stream into normalized task/action tables."""
        kind = event.get("event")
        task_id = event.get("task_id")

        def task_row() -> Optional[DBTask]:
            if not task_id:
                return None
            row = db.query(DBTask).filter(DBTask.id == task_id).first()
            if row is None:
                row = DBTask(
                    id=task_id,
                    session_id=session_id,
                    description=event.get("description") or "",
                )
                db.add(row)
                db.flush()
            return row

        if kind == "task_created":
            row = task_row()
            if row:
                row.description = event.get("description", row.description)
                row.status = event.get("status", "pending")
                row.max_attempts = int(event.get("max_attempts", row.max_attempts or 3))
            return

        if kind == "tool_selected":
            row = task_row()
            if row:
                row.description = event.get("description", row.description)
                row.selected_tool = event.get("tool")
                row.status = "running"
                row.attempts = int(event.get("attempt", row.attempts + 1))
                db.add(
                    DBAction(
                        task_id=row.id,
                        tool=event.get("tool", "unknown"),
                        attempt=int(event.get("attempt", row.attempts or 1)),
                        input_args=event.get("input_args"),
                    )
                )
                db.flush()
            metadata = event.get("metadata") or {}
            runtime_key = event.get("runtime_key")
            if runtime_key and metadata.get("policy") and "propensity" in metadata:
                exists = db.query(DBPolicyDecision.id).filter(DBPolicyDecision.runtime_key == runtime_key).first()
                if not exists:
                    db.add(
                        DBPolicyDecision(
                            runtime_key=runtime_key,
                            session_id=session_id,
                            task_id=task_id,
                            task_desc=event.get("description", ""),
                            policy=metadata["policy"],
                            chosen_tool=event.get("tool", "unknown"),
                            propensity=float(metadata["propensity"]),
                            distribution=event.get("distribution") or {},
                        )
                    )
            return

        if kind == "task_executed":
            row = task_row()
            if not row:
                return
            action = db.query(DBAction).filter(DBAction.task_id == row.id).order_by(DBAction.id.desc()).first()
            observation = event.get("observation") or {}
            if action:
                normalized_status = observation.get("status", event.get("status", "error"))
                existing = db.query(DBObservation).filter(DBObservation.action_id == action.id).first()
                if existing is None:
                    db.add(
                        DBObservation(
                            action_id=action.id,
                            status=normalized_status,
                            output=observation.get("output"),
                            error=observation.get("error"),
                            execution_time=float(observation.get("execution_time") or 0.0),
                            evidence=observation.get("evidence"),
                        )
                    )
                row.status = "running"  # Evaluation has not resolved the attempt yet.
                row.attempts = max(row.attempts or 0, int(event.get("attempt", 0)))
            return

        if kind == "task_evaluated":
            row = task_row()
            if not row:
                return
            action = db.query(DBAction).filter(DBAction.task_id == row.id).order_by(DBAction.id.desc()).first()
            evaluation = event.get("evaluation") or {}
            if action:
                judgment = db.query(DBEvaluation).filter(DBEvaluation.action_id == action.id).first()
                if judgment is None:
                    judgment = DBEvaluation(action_id=action.id)
                    db.add(judgment)
                judgment.success_probability = float(evaluation.get("success_probability", 0.0))
                judgment.quality_score = float(evaluation.get("quality_score", 0.0))
                judgment.complete = bool(evaluation.get("complete", False))
                judgment.failure_reason = evaluation.get("failure_reason")
            if event.get("runtime_key"):
                decision = (
                    db.query(DBPolicyDecision).filter(DBPolicyDecision.runtime_key == event["runtime_key"]).first()
                )
                if decision is not None:
                    decision.reward = 1.0 if evaluation.get("complete") else 0.0
            return

        if kind == "experience_recorded":
            runtime_key = event.get("runtime_key")
            if runtime_key and db.query(DBExperience.id).filter(DBExperience.runtime_key == runtime_key).first():
                return
            db.add(
                DBExperience(
                    task_desc=event.get("task_desc", ""),
                    tool_used=event.get("tool_used", "unknown"),
                    reward=float(event.get("reward", 0.0)),
                    observation_snapshot=event.get("observation"),
                    runtime_key=runtime_key,
                )
            )
            return

        if kind in {"task_resolved", "task_status_sync"}:
            row = task_row()
            if not row:
                return
            row.status = event.get("status", row.status)
            row.attempts = int(event.get("attempts", row.attempts or 0))
            action = db.query(DBAction).filter(DBAction.task_id == row.id).order_by(DBAction.id.desc()).first()
            if action:
                evaluation = (
                    db.query(DBEvaluation)
                    .filter(DBEvaluation.action_id == action.id)
                    .order_by(DBEvaluation.id.desc())
                    .first()
                )
                if evaluation:
                    evaluation.reward = float(event.get("reward", 0.0))
            return

        if kind == "strategy_stored":
            runtime_key = event.get("runtime_key")
            if runtime_key and db.query(DBStrategy.id).filter(DBStrategy.runtime_key == runtime_key).first():
                return
            db.add(
                DBStrategy(
                    task_type=event.get("task_type", "unknown"),
                    strategy=event.get("strategy", []),
                    success_rate=float(event.get("success_rate", 1.0)),
                    runtime_key=runtime_key,
                )
            )

    @staticmethod
    def get_latest_action_for_session(session_id: str) -> Optional[Dict[str, Any]]:
        """Return the newest persisted action and its observation for recovery."""
        with SessionLocal() as db:
            row = (
                db.query(DBAction, DBTask, DBObservation)
                .join(DBTask, DBTask.id == DBAction.task_id)
                .outerjoin(DBObservation, DBObservation.action_id == DBAction.id)
                .filter(DBTask.session_id == session_id)
                .order_by(DBAction.id.desc())
                .first()
            )
            if not row:
                return None
            action, task, observation = row
            return {
                "action_id": action.id,
                "task_id": task.id,
                "tool": action.tool,
                "attempt": action.attempt,
                "input_args": action.input_args,
                "observation": {
                    "status": observation.status,
                    "output": observation.output,
                    "error": observation.error,
                    "execution_time": observation.execution_time,
                    "evidence": observation.evidence,
                }
                if observation
                else None,
            }

    @staticmethod
    def record_recovered_uncertain_action(action_id: int, observation_data: Dict[str, Any]) -> None:
        """Close an action without replay when its side-effect status is unknown."""
        DatabaseRepository.record_action_observation(action_id, observation_data)

    @staticmethod
    def record_action_observation(action_id: int, observation_data: Dict[str, Any]) -> None:
        """Persist a recovered checkpoint observation for its matching action."""
        with SessionLocal() as db:
            existing = db.query(DBObservation).filter(DBObservation.action_id == action_id).first()
            if existing is None:
                db.add(
                    DBObservation(
                        action_id=action_id,
                        status=observation_data.get("status", "error"),
                        output=observation_data.get("output"),
                        error=observation_data.get("error"),
                        execution_time=float(observation_data.get("execution_time") or 0.0),
                        evidence=observation_data.get("evidence"),
                    )
                )
                db.commit()

    @staticmethod
    def learning_metrics() -> Dict[str, Any]:
        with SessionLocal() as db:
            total = db.query(func.count(DBExperience.id)).scalar() or 0
            average = db.query(func.avg(DBExperience.reward)).scalar()
            successes = db.query(func.sum(case((DBExperience.reward > 0, 1), else_=0))).scalar() or 0
            grouped = (
                db.query(
                    DBExperience.tool_used,
                    func.count(DBExperience.id),
                    func.sum(case((DBExperience.reward > 0, 1), else_=0)),
                )
                .group_by(DBExperience.tool_used)
                .all()
            )
            rates = {tool: round((positive or 0) / count, 3) for tool, count, positive in grouped if count}
            return {
                "success_rate": round(float(successes) / total, 3) if total else 0.0,
                "average_reward": round(float(average or 0.0), 3),
                "total_experiences": int(total),
                "tool_success_rates": rates,
            }

    @staticmethod
    def learning_history(days: int = 30) -> List[Dict[str, Any]]:
        cutoff = utcnow() - timedelta(days=days - 1)
        with SessionLocal() as db:
            rows = (
                db.query(DBExperience.created_at, DBExperience.reward)
                .filter(DBExperience.created_at >= cutoff)
                .order_by(DBExperience.created_at.asc())
                .all()
            )
        daily: Dict[str, List[float]] = {}
        for created_at, reward in rows:
            if created_at is None:
                continue
            key = created_at.date().isoformat()
            daily.setdefault(key, []).append(float(reward or 0.0))
        result = []
        for offset in range(days - 1, -1, -1):
            date_key = (utcnow() - timedelta(days=offset)).date().isoformat()
            rewards = daily.get(date_key, [])
            result.append(
                {
                    "date": date_key,
                    "experiences": len(rewards),
                    "average_reward": round(sum(rewards) / len(rewards), 3) if rewards else 0.0,
                    "success_rate": round(sum(reward > 0 for reward in rewards) / len(rewards), 3) if rewards else 0.0,
                }
            )
        return result

    @staticmethod
    def persistence_counts() -> Dict[str, int]:
        with SessionLocal() as db:
            return {
                "sessions": db.query(func.count(DBSessionState.id)).scalar() or 0,
                "tasks": db.query(func.count(DBTask.id)).scalar() or 0,
                "actions": db.query(func.count(DBAction.id)).scalar() or 0,
                "observations": db.query(func.count(DBObservation.id)).scalar() or 0,
                "evaluations": db.query(func.count(DBEvaluation.id)).scalar() or 0,
                "experiences": db.query(func.count(DBExperience.id)).scalar() or 0,
                "strategies": db.query(func.count(DBStrategy.id)).scalar() or 0,
            }

    @staticmethod
    def sync_model_registry(registry: Dict[str, List[Dict[str, Any]]]) -> None:
        """Mirror file-backed experiment registry entries into the normalized DB."""
        with SessionLocal() as db:
            for stage, versions in registry.items():
                for entry in versions:
                    model_name = entry.get("model_name", "unknown")
                    version = entry.get("version", "unknown")
                    row = (
                        db.query(DBModelVersion)
                        .filter(
                            DBModelVersion.model_name == model_name,
                            DBModelVersion.version == version,
                            DBModelVersion.stage == stage,
                        )
                        .first()
                    )
                    if row is None:
                        row = DBModelVersion(model_name=model_name, version=version, stage=stage)
                        db.add(row)
                    row.dataset_version = entry.get("dataset_version", "v1.0")
                    row.hyperparameters = entry.get("hyperparameters")
                    row.metrics = entry.get("metrics")
                    row.checkpoint_path = entry.get("checkpoint_path")
            db.commit()

    @staticmethod
    def list_session_events(session_id: str, after_sequence: int = 0, limit: int = 1000) -> List[Dict[str, Any]]:
        with SessionLocal() as db:
            records = (
                db.query(DBSessionEvent)
                .filter(DBSessionEvent.session_id == session_id, DBSessionEvent.sequence > after_sequence)
                .order_by(DBSessionEvent.sequence.asc())
                .limit(limit)
                .all()
            )
            return [{"sequence": record.sequence, "payload": record.payload} for record in records]

    @staticmethod
    def record_user_feedback(task_desc: str, tool_used: str, feedback: int, reward: float):
        """Store a user's thumbs up or down (+1/-1) as an experience."""
        with SessionLocal() as db:
            exp = DBExperience(task_desc=task_desc, tool_used=tool_used, reward=reward, user_feedback=feedback)
            db.add(exp)
            db.commit()

    # ── Uploaded documents and datasets ──────────────────────────────────
    @staticmethod
    def _document_dict(row: DBDocument) -> Dict[str, Any]:
        return {
            "id": row.id,
            "name": row.name,
            "kind": row.kind,
            "media_type": row.media_type,
            "size_bytes": row.size_bytes,
            "chunk_count": row.chunk_count,
            "meta": row.meta or {},
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }

    @staticmethod
    def add_document(record: Dict[str, Any]) -> Dict[str, Any]:
        with SessionLocal() as db:
            row = DBDocument(**record)
            db.add(row)
            db.commit()
            db.refresh(row)
            return DatabaseRepository._document_dict(row)

    @staticmethod
    def list_documents(kind: Optional[str] = None) -> List[Dict[str, Any]]:
        with SessionLocal() as db:
            query = db.query(DBDocument)
            if kind:
                query = query.filter(DBDocument.kind == kind)
            return [DatabaseRepository._document_dict(row) for row in query.order_by(DBDocument.created_at.desc())]

    @staticmethod
    def get_document(document_id: str) -> Optional[Dict[str, Any]]:
        with SessionLocal() as db:
            row = db.get(DBDocument, document_id)
            return DatabaseRepository._document_dict(row) if row else None

    @staticmethod
    def find_document(name: str, kind: str) -> Optional[Dict[str, Any]]:
        with SessionLocal() as db:
            row = db.query(DBDocument).filter(DBDocument.name == name, DBDocument.kind == kind).first()
            return DatabaseRepository._document_dict(row) if row else None

    @staticmethod
    def delete_document(document_id: str) -> bool:
        with SessionLocal() as db:
            row = db.get(DBDocument, document_id)
            if row is None:
                return False
            db.delete(row)
            db.commit()
            return True

    # ── Policy decision log (for off-policy evaluation) ─────────────────
    @staticmethod
    def list_policy_decisions(limit: int = 500) -> List[Dict[str, Any]]:
        with SessionLocal() as db:
            rows = db.query(DBPolicyDecision).order_by(DBPolicyDecision.id.desc()).limit(limit).all()
            return [
                {
                    "runtime_key": row.runtime_key,
                    "session_id": row.session_id,
                    "task_desc": row.task_desc,
                    "policy": row.policy,
                    "chosen_tool": row.chosen_tool,
                    "propensity": row.propensity,
                    "distribution": row.distribution,
                    "reward": row.reward,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]


# Auto-create tables on module import
init_db()
