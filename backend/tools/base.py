from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel

class ToolResult(BaseModel):
    status: str
    output: Any
    error: Optional[str] = None
    execution_time: float = 0.0

class BaseTool(ABC):
    @property
    @abstractmethod
    def tool_id(self) -> str:
        """Unique identifier for the tool."""
        pass
        
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass
        
    @property
    @abstractmethod
    def description(self) -> str:
        """Description of what the tool does."""
        pass
        
    @property
    @abstractmethod
    def input_schema(self) -> Dict[str, Any]:
        """JSON schema for input arguments."""
        pass
        
    @property
    @abstractmethod
    def output_schema(self) -> Dict[str, Any]:
        """JSON schema for output."""
        pass
        
    @property
    def permissions(self) -> List[str]:
        """List of required permissions (e.g., 'filesystem', 'network')."""
        return []
        
    @property
    def failure_types(self) -> List[str]:
        """Known failure modes for the evaluator to anticipate."""
        return ["timeout", "invalid_input", "execution_error"]

    def validate_input(self, **kwargs) -> bool:
        """Override to provide custom validation logic before execution."""
        return True
        
    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """Executes the tool with the provided arguments."""
        pass
