"""Model Context Protocol server: use Darkrai from Claude Desktop, Cursor, or any MCP client.

Run over stdio:

    python -m backend.mcp_server

Exposes the full agent (``run_goal``) plus its individual tools. Runs started
here are persisted like API runs, so they appear on the dashboard's Sessions
page. An MCP client cannot answer Darkrai's in-run approval prompts, so
side-effecting tools are denied unless ``DARKRAI_MCP_APPROVAL_POLICY=auto``.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.services import AgentServices
from backend.config.settings import settings
from backend.database.db import DatabaseRepository
from backend.llm.synthesizer import summarize_output

logger = logging.getLogger(__name__)

server = MCPServer(
    name="darkrai",
    title="Darkrai agent runtime",
    version=settings.VERSION,
    instructions=(
        "Darkrai plans a goal into tasks, picks tools with a learned policy, runs them in a sandbox, "
        "and verifies every result. Use run_goal for multi-step requests; use the individual tools "
        "for a single calculation, Python snippet, or document lookup."
    ),
)


class TaskResult(BaseModel):
    description: str
    status: str
    tool: Optional[str]
    attempts: int
    result: Optional[str]
    error: Optional[str]


class GoalResult(BaseModel):
    session_id: str
    answer: Optional[str]
    tasks_succeeded: int
    tasks_total: int
    tasks: List[TaskResult]


class ToolCallResult(BaseModel):
    status: str
    output: Any = None
    error: Optional[str] = None


_services: Optional[AgentServices] = None
_services_lock = threading.Lock()


def services() -> AgentServices:
    global _services
    with _services_lock:
        if _services is None:
            # No human is watching an MCP call: side effects are denied and clarifying questions are
            # not waited on; the question is returned in the failure message for the client to act on.
            _services = AgentServices(
                approval_policy=os.getenv("DARKRAI_MCP_APPROVAL_POLICY", "deny"),
                clarification_policy=os.getenv("DARKRAI_MCP_CLARIFICATION_POLICY", "decline"),
            )
        return _services


@server.tool(
    annotations=ToolAnnotations(title="Run a goal", read_only_hint=False, destructive_hint=False, open_world_hint=True)
)
async def run_goal(goal: str) -> GoalResult:
    """Plan and execute a natural-language goal; returns the verified answer and per-task results."""
    session_id = str(uuid.uuid4())
    DatabaseRepository.create_or_update_session(session_id, goal, status="running")
    runtime = AgentRuntime(
        event_callback=lambda event: DatabaseRepository.append_session_event(session_id, event),
        services=services(),
    )
    try:
        state = await runtime.run(goal, session_id=session_id)
    except Exception:
        DatabaseRepository.create_or_update_session(session_id, goal, status="interrupted")
        raise
    DatabaseRepository.create_or_update_session(
        session_id, goal, status="completed", final_state=state.model_dump(mode="json", exclude={"snapshots"})
    )
    tasks = list(state.tasks.values())
    return GoalResult(
        session_id=session_id,
        answer=state.final_answer,
        tasks_succeeded=sum(task.status.value == "success" for task in tasks),
        tasks_total=len(tasks),
        tasks=[
            TaskResult(
                description=task.description,
                status=task.status.value,
                tool=task.selected_tool,
                attempts=task.attempts,
                result=summarize_output(task.observation.output)
                if task.observation and task.observation.output
                else None,
                error=task.observation.error if task.observation else None,
            )
            for task in tasks
        ],
    )


def _execute(tool_id: str, **arguments: Any) -> ToolCallResult:
    tool = services().registry.get_tool(tool_id)
    if tool is None:
        return ToolCallResult(status="error", error=f"Tool {tool_id} is not registered")
    result = tool.execute(**arguments)
    return ToolCallResult(status=result.status, output=result.output, error=result.error)


@server.tool(annotations=ToolAnnotations(title="Calculate", read_only_hint=True, idempotent_hint=True))
def calculate(expression: str) -> ToolCallResult:
    """Evaluate an arithmetic expression (+ - * / // ** and parentheses) safely."""
    return _execute("calculator", expression=expression)


@server.tool(annotations=ToolAnnotations(title="Run Python (sandboxed)", read_only_hint=True))
def run_python(code: str) -> ToolCallResult:
    """Run a short Python snippet in Darkrai's sandbox (stdlib allowlist, CPU/memory/time limits).

    Uploaded CSV datasets are available via load_dataset(name).
    """
    return _execute("python", code=code)


@server.tool(annotations=ToolAnnotations(title="Search documents", read_only_hint=True, idempotent_hint=True))
def search_documents(query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Semantic search over documents uploaded to Darkrai; returns passages with source and score."""
    return services().documents.search(query, top_k=max(1, min(top_k, 10)))


@server.tool(annotations=ToolAnnotations(title="List datasets", read_only_hint=True, idempotent_hint=True))
def list_datasets() -> List[Dict[str, Any]]:
    """Uploaded CSV datasets with their columns and row counts."""
    return [
        {"name": record["name"], "rows": record["meta"].get("rows"), "columns": record["meta"].get("columns", [])}
        for record in services().documents.list("dataset")
    ]


def main() -> None:
    logging.basicConfig(level=logging.WARNING)  # logs go to stderr; stdout carries the protocol
    server.run("stdio")


if __name__ == "__main__":
    main()
