import pytest
from backend.agent.state.models import Task
from backend.tools.registry import ToolRegistry
from backend.tools.calculator import CalculatorTool
from backend.tools.python_executor import PythonExecutorTool
from ml.tool_selector.model import ToolSelectionModel

@pytest.fixture(scope="module")
def tool_selector():
    return ToolSelectionModel(model_name="all-MiniLM-L6-v2", device="cpu")

@pytest.fixture(scope="module")
def registry():
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    reg.register(PythonExecutorTool())
    return reg

def test_tool_selection_distribution(tool_selector, registry):
    # A task that clearly needs calculation
    task = Task(description="Calculate the mathematical average of laptop prices: 50000 and 60000")
    distribution = tool_selector.select_tool(task, registry)
    
    assert isinstance(distribution, dict)
    assert len(distribution) == 2
    assert "calculator" in distribution
    assert "python" in distribution
    
    # Probabilities should sum to approximately 1.0
    assert abs(sum(distribution.values()) - 1.0) < 1e-5
    
    # Both tools should have some non-zero probability due to Softmax
    assert distribution["calculator"] > 0.0
    assert distribution["python"] > 0.0
    
def test_tool_selection_python(tool_selector, registry):
    # A task that clearly needs a script
    task = Task(description="Write a python script to analyze the CSV data using pandas")
    distribution = tool_selector.select_tool(task, registry)
    
    # The python tool should be strongly preferred over the basic calculator
    assert distribution["python"] > distribution["calculator"]
