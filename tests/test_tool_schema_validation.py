from backend.tools.schema_validation import validate_json_schema


def test_schema_validation_checks_required_types_nested_values_and_bounds():
    schema = {
        "type": "object",
        "required": ["result"],
        "properties": {
            "result": {"type": "number", "minimum": 0},
            "items": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": False,
    }

    assert validate_json_schema({"result": 2, "items": ["ok"]}, schema) == []
    errors = validate_json_schema({"result": -1, "items": [1], "extra": True}, schema)
    assert any("minimum" in error for error in errors)
    assert any("type" in error.lower() and "string" in error.lower() for error in errors)
    assert any("additional propert" in error.lower() for error in errors)


def test_executor_rejects_schema_invalid_input_before_tool_invocation():
    from backend.agent.executor.executor import TaskExecutor
    from backend.agent.state.models import Task, TaskStatus
    from backend.tools.calculator import CalculatorTool
    from backend.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    task = Task(description="calculate", status=TaskStatus.READY, selected_tool="calculator")
    result = TaskExecutor(registry).execute_task(task, {"expression": 42})

    assert result.status == TaskStatus.FAILED
    assert result.observation.evidence["validation"] == "input_schema"
