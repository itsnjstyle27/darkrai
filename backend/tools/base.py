import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ToolResult(BaseModel):
    status: str
    output: Any
    error: Optional[str] = None
    execution_time: float = 0.0

    @classmethod
    def failure(cls, error: str, started: float) -> "ToolResult":
        """An error result timed from ``started`` (a ``time.time()`` value)."""
        return cls(status="error", output=None, error=error, execution_time=time.time() - started)


class BaseTool(ABC):
    @property
    @abstractmethod
    def tool_id(self) -> str:
        """Unique identifier for the tool."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Description of what the tool does."""

    @property
    @abstractmethod
    def input_schema(self) -> Dict[str, Any]:
        """JSON schema for input arguments."""

    @property
    @abstractmethod
    def output_schema(self) -> Dict[str, Any]:
        """JSON schema for output."""

    @property
    def permissions(self) -> List[str]:
        """Capabilities the tool needs, checked against the runtime's grant list.

        Known values: ``network``, ``documents:read``, ``workspace:write``.
        """
        return []

    @property
    def requires_approval(self) -> bool:
        """Side-effecting tools pause the run until a human approves the call."""
        return False

    @property
    def category(self) -> str:
        """Display grouping: compute, knowledge, documents, or output."""
        return "compute"

    @property
    def usage_hint(self) -> str:
        """When to use the tool; shown to the planner. Defaults to the description."""
        return self.description

    def validate_input(self, **kwargs) -> bool:
        """Override to provide custom validation logic before execution."""
        return True

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """Executes the tool with the provided arguments."""
