"""Darkrai's maths model: templates, dataset conversion, and the deterministic checks."""

import pytest

from ml.mathwp.expression import AlignmentError, compose_steps, evaluate, masked_text, text_numbers, to_template
from ml.mathwp.model import OTHER, BaselineMath, build_vocabulary, to_labels
from ml.mathwp.solver import solve


def test_templates_are_aligned_to_the_numbers_in_reading_order():
    text = "Mark had 2 dolls. Roland gave him some more. Now Mark has 161 dolls. How many did Roland give him?"
    assert to_template("161 - 2", text_numbers(text)) == "n2 - n1"
    assert masked_text(text).startswith("mark had n1 dolls")
    # Commutative operands are sorted, so equal expressions share one template.
    assert to_template("3 * 4 + 5", [5, 3, 4]) == to_template("5 + 4 * 3", [5, 3, 4]) == "(n2 * n3) + n1"


def test_constants_percentages_and_unalignable_numbers():
    numbers = text_numbers("Natalia sold clips to 48 friends in April and half as many in May. How many in all?")
    assert to_template("48 + 48 / 2", numbers) == "(n1 / 2) + n1"
    assert to_template("0.15 * 2400", text_numbers("What is 15% of 2,400?")) == "(n1 / 100) * n2"
    with pytest.raises(AlignmentError):
        to_template("48 * 17", numbers)  # 17 is neither in the text nor an allowed constant


def test_gsm8k_calculator_steps_compose_into_one_expression():
    numbers = text_numbers("Natalia sold clips to 48 of her friends in April, and then she sold half as many in May.")
    expression = compose_steps([("48/2", 24), ("48+24", 72)], numbers)
    template = to_template(expression, numbers)
    assert template == "(n1 / 2) + n1" and evaluate(template, numbers) == 72


def test_vocabulary_maps_rare_templates_to_other():
    vocabulary = build_vocabulary(["n1 + n2"] * 3 + ["n1 - n2"] * 3 + ["n1 ** n2"], min_count=3)
    assert vocabulary[-1] == OTHER and "n1 ** n2" not in vocabulary
    assert to_labels(["n1 ** n2", "n1 + n2"], vocabulary) == [OTHER, "n1 + n2"]


def test_solver_declines_instead_of_guessing():
    problem = "A baker had 24 cakes and sold 9 of them. How many cakes are left?"
    assert solve(problem, "n1 - n2", 0.95).value == 15
    assert solve(problem, OTHER, 0.99).value is None
    assert "not confident" in solve(problem, "n1 - n2", 0.3).reason
    assert "negative" in solve(problem, "n2 - n1", 0.95).reason
    assert "whole number" in solve(problem, "n1 / n2", 0.95, whole_counts=True).reason
    assert (
        "leaves n3 unused"
        in solve("Ann had 24 cakes, sold 9 and baked 5 pies. How many cakes are left?", "n1 - n2", 0.95).reason
    )
    assert "needs more numbers" in solve(problem, "n1 + n2 + n3", 0.95).reason
    assert "remainder" in solve("What is the remainder when 63 is divided by 8?", "n1 / n2", 0.99).reason


def test_baseline_learns_templates_from_masked_text():
    texts = [
        masked_text(f"{name} had {a} apples and got {b} more. How many apples now?")
        for name in ("Ann", "Raj", "Li")
        for a, b in ((3, 4), (10, 2), (7, 7))
    ]
    texts += [
        masked_text(f"{name} had {a} apples and ate {b}. How many apples are left?")
        for name in ("Ann", "Raj", "Li")
        for a, b in ((9, 4), (10, 2), (8, 7))
    ]
    labels = ["n1 + n2"] * 9 + ["n1 - n2"] * 9
    model = BaselineMath().fit(texts, labels)
    predicted, _, _ = model.predict([masked_text("Bo had 12 apples and got 5 more. How many apples now?")])
    assert predicted == ["n1 + n2"]


def test_rate_answers_must_divide_the_right_units():
    """New phrasings broke the order the model learned: "In 32 hours ... 1792 km" became 32 / 1792."""
    speed = "In 32 hours a van travels 1792 km. What is its speed?"
    assert "distance over time" in solve(speed, "n1 / n2", 0.95).reason
    assert solve(speed, "n2 / n1", 0.95).value == 56
    mileage = "A car travels 360 km on 30 litres of fuel. How many km does it travel per litre?"
    assert "per litre" in solve(mileage, "n2 / n1", 0.95).reason
    assert solve(mileage, "n1 / n2", 0.95).value == 12


def test_impossible_readings_of_short_problems_are_declined():
    pages = "150 pages in 5 days, how many a day"
    assert "cannot be" in solve(pages, "n2 / n1", 0.95).reason
    assert solve(pages, "n1 / n2", 0.95).value == 30
    assert "asks for a total" in solve("5 boxes of 12, how many in total", "n2 / n1", 0.95).reason
    assert "amount for one" in solve("1200 for 3 nights, per night?", "n1 * n2", 0.95).reason
    assert "none is marked" in solve("salary went from 400 to 460", "n1 / 100 * n2", 0.95).reason


def test_every_arithmetic_frame_can_be_turned_into_training_problems():
    # A frame added to the language model without a template here used to stop the training with a KeyError.
    from ml.mathwp.train import synthetic_problems

    problems = synthetic_problems()
    assert len(problems) > 1000
    assert all(problem.template for problem in problems)
