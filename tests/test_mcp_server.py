"""The MCP server exposes the agent and its tools with correct annotations and results."""

import asyncio

from backend import mcp_server
from backend.database.db import DatabaseRepository


def test_tools_are_listed_with_safety_annotations():
    tools = {tool.name: tool for tool in asyncio.run(mcp_server.server.list_tools())}
    assert set(tools) == {"run_goal", "calculate", "run_python", "search_documents", "list_datasets"}
    assert tools["calculate"].annotations.read_only_hint is True
    assert tools["run_goal"].annotations.read_only_hint is False
    assert tools["run_goal"].input_schema["required"] == ["goal"]


def test_calculate_and_python_tools():
    result = asyncio.run(mcp_server.server.call_tool("calculate", {"expression": "(72 * 6) + 35"}))
    assert result.is_error is False and result.structured_content["output"] == {"result": 467}
    result = asyncio.run(mcp_server.server.call_tool("run_python", {"code": "print(sum(range(5)))"}))
    assert result.structured_content["output"]["stdout"] == "10\n"


def test_run_goal_returns_verified_answer_and_persists_session():
    result = asyncio.run(mcp_server.server.call_tool("run_goal", {"goal": "Calculate 50 multiplied by 3"}))
    payload = result.structured_content
    assert payload["tasks_succeeded"] == payload["tasks_total"] == 1
    assert payload["tasks"][0]["result"] == "150"
    assert DatabaseRepository.get_session(payload["session_id"])["status"] == "completed"
