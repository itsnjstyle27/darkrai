"""Request and response models for the public API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    goal_prompt: str = Field(min_length=1, max_length=4000, description="Natural-language goal")
    failure_injection: bool = Field(False, description="Fail each task's first attempt to demonstrate recovery")
    conversation_id: Optional[str] = Field(
        None, max_length=64, description="Continue this conversation, so that 'what about south?' is understood"
    )


class RunResponse(BaseModel):
    session_id: str
    conversation_id: str
    status: Literal["started"]
    goal: str
    failure_injection: bool


class FeedbackRequest(BaseModel):
    session_id: str
    feedback: Literal[-1, 1]
    task_desc: str = Field("General Goal", max_length=2000)
    tool_used: str
    comment: str = Field("", max_length=1000)


class ApprovalRequest(BaseModel):
    approved: bool
    note: str = Field("", max_length=500)


class ClarificationRequest(BaseModel):
    choice: Optional[str] = Field(
        None, max_length=200, description="One of the offered options, or null for none of them"
    )


class ControlResponse(BaseModel):
    session_id: str
    status: str
