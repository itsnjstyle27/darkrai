import pytest

from backend.agent.executor.argument_builder import (
    ToolArgumentBuilder,
    build_calculator_expression,
    build_python_code,
)
from backend.agent.text_rules import words_to_numbers
from backend.tools.calculator import CalculatorTool, safe_arithmetic_eval
from backend.tools.python_executor import PythonExecutorTool


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Calculate the sum of 100 and 200", 300),
        ("Calculate 50 multiplied by 3", 150),
        ("Calculate (450 * 12) + (350 / 7) - 18 deterministically", 5432),
        ("Compute 72 times 6, then add 35", 467),
        ("Take 12.5 percent of 9600, then subtract 140", 1060),
        ("Divide 252 by 9, then multiply the quotient by 4", 112),
        ("Work out the total of eighteen multiplied by seven, then add four", 130),
        ("Find the quotient when nine hundred forty five is divided by seven", 135),
        ("Calculate the mathematical average of laptop prices: 50000 and 60000", 55000),
        ("What is 2 to the power of 10?", 1024),
        ("Calculate 40 + 2, then multiply the result by 3", 126),
        # A grouped operand (was: the model summed all three numbers to 17, verified).
        ("Add 5 to the multiplication of 6 and 6", 41),
        ("Add 5 to the product of 6 and 6", 41),
        ("Subtract 4 from the sum of 10 and 20", 26),
        # Remainders (was: 63 / 8 = 7.875, verified).
        ("What is the remainder of 63/8", 7),
        ("What is the remainder when 63 is divided by 8?", 7),
        ("What is 63 mod 8?", 7),
        ("Calculate 20 - 5, then subtract 3 from it.", 12),
    ],
)
def test_calculator_expressions_compute_the_requested_value(text, expected):
    expression = build_calculator_expression(text)
    assert expression is not None
    assert safe_arithmetic_eval(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "Research five laptops under 70000 rupees and calculate average price",
        "Determine the median round-trip time from these samples: 31, 12, 18, 7, 24",
        "Evaluate Fibonacci series up to 20th term and compute sum",
        "Calculate 50",
        # A follow-up step must be accounted for in full. Found by typing into the Docker
        # dashboard: each of these once returned only the first part, verified as a success.
        "Compute 72 times 6, then add 35 and find the median of 31, 12, 18, 7, 24",
        "Calculate 10 + 10, then add 35 and 40",
        "Calculate 200 + 300, then subtract 10%",
        "Calculate 8 * 2, then square root it",
        "Calculate 7 * 3, then times 3 and find the median",
        # Operations the compiler cannot express must decline, not become something else.
        "Is 63 divisible by 8?",
        "Round 7.875 to 2 decimal places",
        "What is the gcd of 12 and 18?",
        "What is the remainder of 63",
    ],
)
def test_calculator_declines_text_that_is_not_one_expression(text):
    # The old regex turned "Calculate 50 multiplied by 3" into "50" and reported success.
    assert build_calculator_expression(text) is None


def test_dependent_step_continues_upstream_result():
    assert safe_arithmetic_eval(build_calculator_expression("Then double it", [300.0])) == 600
    assert build_calculator_expression("then add 35", None) is None


def test_number_words_follow_english_composition():
    assert words_to_numbers("nine hundred forty five") == "945"
    assert words_to_numbers("five and six") == "5 and 6"
    assert words_to_numbers("one hundred and five") == "105"


@pytest.mark.parametrize(
    "text, stdout",
    [
        ("Determine the median round-trip time from these samples: 31, 12, 18, 7, 24", "18"),
        ("Which entries in this group are prime numbers? 31, 12, 11, 4, 7", "[7, 11, 31]"),
        (
            "Return the top three values from these model scores in descending order: 0.82, 0.94, 0.77, 0.91, 0.88",
            "[0.94, 0.91, 0.88]",
        ),
        ("List the values above 20 from 12, 25, 31, 8", "[25, 31]"),
        ("What is the factorial of 10?", "3628800"),
    ],
)
def test_python_templates_execute_in_sandbox(text, stdout):
    result = PythonExecutorTool().execute(code=build_python_code(text))
    assert result.status == "success", result.error
    assert result.output["stdout"].strip() == stdout


def test_python_declines_tasks_without_a_template():
    assert build_python_code("Research five laptops under 70000 rupees and create report") is None


# Regressions from the first hand-written evaluation (docs/EVALUATION.md): each
# template answered a different question than the one asked and reported success.
@pytest.mark.parametrize(
    "text, stdout",
    [
        # Filters narrow the list before aggregates run (was: counted every value).
        ("How many values are odd in 3, 8, 11, 14?", "2"),
        ("Add up the values above 10 in 4, 12, 20", "32"),
        # "population" selects pstdev (was: sample standard deviation).
        ("What is the population standard deviation of 1, 2, 3, 4?", "1.118033988749895"),
        # A follow-up step applies to the aggregate (was: silently dropped).
        ("Take the median of 5, 9, 1, then double it", "10"),
        # A range is not a two-item list (was: primes of [10, 30] -> "[]", accepted as success).
        ("List the primes between 40 and 60", "[41, 43, 47, 53, 59]"),
        ("How many odd numbers are there below 10?", "5"),
        ("Which values between 10 and 20 appear in 5, 12, 18, 25?", "[12, 18]"),
        ("Tell me whether 89 is prime", "True"),
    ],
)
def test_python_templates_honour_every_qualifier(text, stdout):
    result = PythonExecutorTool().execute(code=build_python_code(text))
    assert result.status == "success", result.error
    assert result.output["stdout"].strip() == stdout


@pytest.mark.parametrize(
    "text",
    [
        "List the values greater than or equal to 20 from 12, 25, 31",  # unused number: a dropped qualifier
        "Find the mean of 2, 4, 6, then explain why it matters",  # follow-up that cannot be computed
        "Sort 9, 2, 7, then double it",  # follow-up on a list result
    ],
)
def test_python_templates_decline_what_they_cannot_express(text):
    assert build_python_code(text) is None


def test_builder_reports_why_arguments_are_missing():
    proposal = ToolArgumentBuilder().build("python", "Summarise today's news")
    assert proposal.args is None
    assert "template" in proposal.note


def test_calculator_rejects_exponent_bombs_without_hanging():
    result = CalculatorTool().execute(expression="9 ** 9 ** 9")
    assert result.status == "error"
    assert "exponent" in result.error
    assert CalculatorTool().execute(expression="1 / 0").error == "division by zero"


def test_calculator_tool_computes_remainders():
    """The evaluator gained %, but the tool's own character check rejected it until this test."""
    assert CalculatorTool().execute(expression="(63 % 8)").output == {"result": 7}
    assert CalculatorTool().execute(expression="5 % 0").error == "division by zero"


def test_python_worker_shares_one_namespace_for_helpers():
    code = "def sq(x):\n    return x * x\nprint(sum(sq(v) for v in [1, 2, 3]))"
    result = PythonExecutorTool().execute(code=code)
    assert result.status == "success", result.error
    assert result.output["stdout"] == "14\n"
