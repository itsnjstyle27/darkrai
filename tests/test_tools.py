import pytest
from backend.tools.calculator import CalculatorTool
from backend.tools.registry import ToolRegistry
from backend.agent.executor.executor import TaskExecutor
from backend.agent.state.models import Task, TaskStatus

def test_calculator_tool_success():
    calc = CalculatorTool()
    assert calc.validate_input(expression="2 + 2 * 3") is True
    
    result = calc.execute(expression="2 + 2 * 3")
    assert result.status == "success"
    assert result.output["result"] == 8

def test_calculator_tool_invalid_input():
    calc = CalculatorTool()
    # Attempting to run python code should be blocked by validation
    assert calc.validate_input(expression="__import__('os').system('echo hello')") is False
    
    result = calc.execute(expression="__import__('os').system('echo hello')")
    assert result.status == "error"
    assert "invalid_input" in result.error

def test_tool_registry():
    registry = ToolRegistry()
    calc = CalculatorTool()
    registry.register(calc)
    
    retrieved = registry.get_tool("calculator")
    assert retrieved is not None
    assert retrieved.name == "Basic Calculator"
    
    tools = registry.list_tools()
    assert len(tools) == 1
    assert tools[0]["tool_id"] == "calculator"
    assert "expression" in tools[0]["input_schema"]["properties"]

def test_executor_with_tool():
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    executor = TaskExecutor(registry)

    task = Task(
        description="Calculate 10 / 2",
        status=TaskStatus.READY,
        selected_tool="calculator"
    )

    updated_task = executor.execute_task(task, {"expression": "10 / 2"})

    assert updated_task.status == TaskStatus.SUCCESS
    assert updated_task.observation is not None
    assert updated_task.observation.status == "success"
    assert updated_task.observation.output["result"] == 5.0

def test_python_executor_ast_sandbox_security():
    from backend.tools.python_executor import PythonExecutorTool
    py_tool = PythonExecutorTool()

    # 1. Allowed safe execution
    safe_res = py_tool.execute(code="x = sum([1, 2, 3, 4])\nprint(f'Total: {x}')")
    assert safe_res.status == "success"
    assert "Total: 10" in safe_res.output["stdout"]

    # 2. Block forbidden os module
    blocked_os = py_tool.execute(code="import os\nos.system('echo hacked')")
    assert blocked_os.status == "error"
    assert "Security violation" in blocked_os.error

    # 3. Block open() file access
    blocked_open = py_tool.execute(code="f = open('secret.txt', 'w')")
    assert blocked_open.status == "error"
    assert "forbidden" in blocked_open.error

    # 4. Block eval() / exec()
    blocked_eval = py_tool.execute(code="eval('1 + 1')")
    assert blocked_eval.status == "error"
    assert "forbidden" in blocked_eval.error

    # Private imported module references and format-field traversal can bypass
    # straightforward AST attribute checks, so both are rejected explicitly.
    blocked_private = py_tool.execute(code="import random\nrandom._os.system('echo blocked')")
    assert blocked_private.status == "error"
    assert "restricted" in blocked_private.error

    blocked_format = py_tool.execute(code="print('{0.__class__}'.format(1))")
    assert blocked_format.status == "error"
    assert "format" in blocked_format.error

