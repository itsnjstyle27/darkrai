from sqlalchemy import Column, Integer, String, Float, JSON, DateTime, ForeignKey, Boolean, Text, UniqueConstraint
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime

Base = declarative_base()


class DBSessionState(Base):
    """Stores full agent sessions with state snapshots and lifecycle status."""
    __tablename__ = "sessions"

    id = Column(String, primary_key=True)
    goal_prompt = Column(Text, nullable=False)
    status = Column(String, default="running")  # running, interrupted, completed, paused, cancelled, failed
    is_paused = Column(Boolean, default=False)
    is_cancelled = Column(Boolean, default=False)
    final_state = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    tasks = relationship("DBTask", back_populates="session", cascade="all, delete-orphan")


class DBSessionCheckpoint(Base):
    """Latest resumable runtime state for an agent session."""
    __tablename__ = "session_checkpoints"

    session_id = Column(String, ForeignKey("sessions.id", ondelete="CASCADE"), primary_key=True)
    state = Column(JSON, nullable=False)
    failure_injection = Column(Boolean, default=False, nullable=False)
    version = Column(Integer, default=1, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class DBSessionEvent(Base):
    """Durable ordered event stream used to restore the dashboard after restarts."""
    __tablename__ = "session_events"
    __table_args__ = (UniqueConstraint("session_id", "sequence", name="uq_session_event_sequence"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, ForeignKey("sessions.id", ondelete="CASCADE"), index=True, nullable=False)
    sequence = Column(Integer, nullable=False)
    payload = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class DBTask(Base):
    """2.9 API + Persistent Database Schema for tasks."""
    __tablename__ = "tasks"

    id = Column(String, primary_key=True)
    session_id = Column(String, ForeignKey("sessions.id"), index=True)
    description = Column(Text, nullable=False)
    status = Column(String, default="pending")  # pending, ready, running, success, failed, retrying
    selected_tool = Column(String, nullable=True)
    attempts = Column(Integer, default=0)
    max_attempts = Column(Integer, default=3)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    session = relationship("DBSessionState", back_populates="tasks")
    actions = relationship("DBAction", back_populates="task", cascade="all, delete-orphan")


class DBAction(Base):
    """Action execution history per task."""
    __tablename__ = "actions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String, ForeignKey("tasks.id"), index=True)
    tool = Column(String, nullable=False)
    attempt = Column(Integer, nullable=False, default=1)
    input_args = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    task = relationship("DBTask", back_populates="actions")
    observation = relationship("DBObservation", back_populates="action", uselist=False)
    evaluation = relationship("DBEvaluation", back_populates="action", uselist=False)


class DBObservation(Base):
    """Normalized observation recorded per action."""
    __tablename__ = "observations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    action_id = Column(Integer, ForeignKey("actions.id"), index=True)
    status = Column(String, nullable=False)  # success, error
    output = Column(JSON, nullable=True)
    error = Column(Text, nullable=True)
    execution_time = Column(Float, default=0.0)
    evidence = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    action = relationship("DBAction", back_populates="observation")


class DBEvaluation(Base):
    """Independent ML evaluator judgments."""
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    action_id = Column(Integer, ForeignKey("actions.id"), index=True)
    success_probability = Column(Float)
    quality_score = Column(Float)
    complete = Column(Boolean)
    failure_reason = Column(Text, nullable=True)
    reward = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    action = relationship("DBAction", back_populates="evaluation")


class DBExperience(Base):
    """Stores RL experiences for Contextual Bandits and policy updates."""
    __tablename__ = "experiences"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_desc = Column(Text, nullable=False)
    tool_used = Column(String, nullable=False)
    reward = Column(Float, nullable=False)
    observation_snapshot = Column(JSON, nullable=True)
    user_feedback = Column(Integer, nullable=True)  # +1 (helpful) or -1 (unhelpful)
    runtime_key = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class DBStrategy(Base):
    """Persisted successful recovery strategies and task patterns."""
    __tablename__ = "strategies"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_type = Column(String, index=True)
    strategy = Column(JSON, nullable=False)  # List of tools
    success_rate = Column(Float, default=1.0)
    runtime_key = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class DBModelVersion(Base):
    """3.5 Model Registry schema."""
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String, index=True)
    version = Column(String, nullable=False)
    stage = Column(String, default="goal_understanding")  # goal_understanding, tool_selector, evaluator
    dataset_version = Column(String, default="v1.0")
    hyperparameters = Column(JSON, nullable=True)
    metrics = Column(JSON, nullable=True)  # exact_match, field_accuracy, etc.
    checkpoint_path = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

