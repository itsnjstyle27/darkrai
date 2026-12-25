"""Relational schema (SQLAlchemy 2.0 typed mappings).

The event log (`session_events`) is the source of truth for a run; the
normalized tables below are projections of it that make history, learning
metrics, and offline policy evaluation queryable.
"""

from datetime import UTC, datetime
from typing import Any, List, Optional

from sqlalchemy import JSON, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """Naive UTC timestamp (SQLite has no timezone type; all stored times are UTC)."""
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


class DBSessionState(Base):
    """Stores full agent sessions with state snapshots and lifecycle status."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    # The id of the conversation's first session; follow-up questions share it.
    conversation_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    goal_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    # running, interrupted, completed, paused, cancelled, failed
    status: Mapped[str] = mapped_column(String, default="running", index=True)
    is_paused: Mapped[bool] = mapped_column(default=False)
    is_cancelled: Mapped[bool] = mapped_column(default=False)
    final_state: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow, index=True)

    tasks: Mapped[List["DBTask"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class DBSessionCheckpoint(Base):
    """Latest resumable runtime state for an agent session."""

    __tablename__ = "session_checkpoints"

    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), primary_key=True)
    state: Mapped[Any] = mapped_column(JSON, nullable=False)
    failure_injection: Mapped[bool] = mapped_column(default=False, nullable=False)
    version: Mapped[int] = mapped_column(default=1, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class DBSessionEvent(Base):
    """Durable ordered event stream used to restore the dashboard after restarts."""

    __tablename__ = "session_events"
    __table_args__ = (UniqueConstraint("session_id", "sequence", name="uq_session_event_sequence"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True, nullable=False)
    sequence: Mapped[int] = mapped_column(nullable=False)
    payload: Mapped[Any] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(default=utcnow, nullable=False)


class DBTask(Base):
    """2.9 API + Persistent Database Schema for tasks."""

    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    session_id: Mapped[Optional[str]] = mapped_column(ForeignKey("sessions.id"), index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String, default="pending")
    selected_tool: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    attempts: Mapped[int] = mapped_column(default=0)
    max_attempts: Mapped[int] = mapped_column(default=3)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)

    session: Mapped[Optional[DBSessionState]] = relationship(back_populates="tasks")
    actions: Mapped[List["DBAction"]] = relationship(back_populates="task", cascade="all, delete-orphan")


class DBAction(Base):
    """Action execution history per task."""

    __tablename__ = "actions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_id: Mapped[Optional[str]] = mapped_column(ForeignKey("tasks.id"), index=True)
    tool: Mapped[str] = mapped_column(String, nullable=False)
    attempt: Mapped[int] = mapped_column(nullable=False, default=1)
    input_args: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    task: Mapped[Optional[DBTask]] = relationship(back_populates="actions")
    observation: Mapped[Optional["DBObservation"]] = relationship(back_populates="action", uselist=False)
    evaluation: Mapped[Optional["DBEvaluation"]] = relationship(back_populates="action", uselist=False)


class DBObservation(Base):
    """Normalized observation recorded per action."""

    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    action_id: Mapped[Optional[int]] = mapped_column(ForeignKey("actions.id"), index=True)
    status: Mapped[str] = mapped_column(String, nullable=False)  # success, error
    output: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    execution_time: Mapped[float] = mapped_column(default=0.0)
    evidence: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    action: Mapped[Optional[DBAction]] = relationship(back_populates="observation")


class DBEvaluation(Base):
    """Independent evaluator judgments."""

    __tablename__ = "evaluations"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    action_id: Mapped[Optional[int]] = mapped_column(ForeignKey("actions.id"), index=True)
    success_probability: Mapped[Optional[float]] = mapped_column()
    quality_score: Mapped[Optional[float]] = mapped_column()
    complete: Mapped[Optional[bool]] = mapped_column()
    failure_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reward: Mapped[Optional[float]] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    action: Mapped[Optional[DBAction]] = relationship(back_populates="evaluation")


class DBExperience(Base):
    """Reward-labelled experiences used for learning metrics."""

    __tablename__ = "experiences"
    # Idempotency key: replaying an event never double-counts an experience.
    __table_args__ = (Index("uq_experiences_runtime_key", "runtime_key", unique=True),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_desc: Mapped[str] = mapped_column(Text, nullable=False)
    tool_used: Mapped[str] = mapped_column(String, nullable=False)
    reward: Mapped[float] = mapped_column(nullable=False)
    observation_snapshot: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    user_feedback: Mapped[Optional[int]] = mapped_column(nullable=True)  # +1 (helpful) or -1 (unhelpful)
    runtime_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)


class DBStrategy(Base):
    """Persisted successful recovery strategies and task patterns."""

    __tablename__ = "strategies"
    __table_args__ = (Index("uq_strategies_runtime_key", "runtime_key", unique=True),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_type: Mapped[Optional[str]] = mapped_column(String, index=True)
    strategy: Mapped[Any] = mapped_column(JSON, nullable=False)  # List of tools
    success_rate: Mapped[float] = mapped_column(default=1.0)
    runtime_key: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class DBPolicyDecision(Base):
    """Logged bandit decisions: context, action, propensity, and eventual reward.

    Logging the probability the policy assigned to its chosen action is what
    makes off-policy evaluation (IPS / doubly-robust) possible later.
    """

    __tablename__ = "policy_decisions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    runtime_key: Mapped[str] = mapped_column(String, unique=True, index=True)
    session_id: Mapped[Optional[str]] = mapped_column(String, index=True)
    task_id: Mapped[Optional[str]] = mapped_column(String)
    task_desc: Mapped[str] = mapped_column(Text, nullable=False)
    policy: Mapped[str] = mapped_column(String, nullable=False)
    chosen_tool: Mapped[str] = mapped_column(String, nullable=False)
    propensity: Mapped[float] = mapped_column(nullable=False)
    distribution: Mapped[Any] = mapped_column(JSON, nullable=False)
    reward: Mapped[Optional[float]] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class DBDocument(Base):
    """Uploaded document metadata; chunk embeddings live in the vector store."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    kind: Mapped[str] = mapped_column(String, nullable=False)  # document | dataset
    media_type: Mapped[str] = mapped_column(String, nullable=False)
    size_bytes: Mapped[int] = mapped_column(nullable=False)
    chunk_count: Mapped[int] = mapped_column(default=0)
    meta: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class DBModelVersion(Base):
    """One registered version of a trained model."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model_name: Mapped[Optional[str]] = mapped_column(String, index=True)
    version: Mapped[str] = mapped_column(String, nullable=False)
    stage: Mapped[str] = mapped_column(String, default="goal_understanding")
    dataset_version: Mapped[str] = mapped_column(String, default="v1.0")
    hyperparameters: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    metrics: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    checkpoint_path: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
