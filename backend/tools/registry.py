from typing import Any, Dict, List, Optional

from backend.tools.base import BaseTool


class ToolRegistry:
    """Registry that holds all available tools for the Agent."""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        """Registers a new tool instance."""
        self._tools[tool.tool_id] = tool

    def tool_ids(self) -> List[str]:
        return list(self._tools)

    def get_tool(self, tool_id: str) -> Optional[BaseTool]:
        """Retrieves a tool by its unique identifier."""
        return self._tools.get(tool_id)

    def list_tools(self) -> List[Dict[str, Any]]:
        """Returns schemas for all registered tools, useful for ML Tool Selectors."""
        return [
            {
                "tool_id": t.tool_id,
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
                "output_schema": t.output_schema,
                "permissions": t.permissions,
                "requires_approval": t.requires_approval,
                "category": t.category,
                "usage_hint": t.usage_hint,
            }
            for t in self._tools.values()
        ]
