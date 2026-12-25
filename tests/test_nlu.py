"""Darkrai language model: data generation, leakage guards, the frame compiler, and model mode end to end."""

import asyncio
import re
from pathlib import Path

import pytest

from backend.agent.executor.argument_builder import BuildContext
from backend.agent.executor.clarify import ClarificationNeeded
from backend.agent.executor.frame_compiler import FrameCompiler
from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.services import AgentServices
from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.memory.memory import MemorySystem
from backend.tools.python_executor import PythonExecutorTool
from backend.tools.reliability import ToolReliabilityTracker
from ml.nlu.baseline import BaselineNLU
from ml.nlu.generate import decontaminate, evaluation_prompts, generate_examples, load_handwritten, parse_annotated
from ml.nlu.predictor import NLUPredictor
from ml.nlu.schema import FRAMES, Frame, Span, words
from ml.policy.bandit import LinUCBPolicy

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
BUNDLED_NAMES = re.compile(r"\b(?:revenue|cgpa|attendance|semester|saanvi|aarav|ishaan)\b", re.IGNORECASE)


# ── Data ─────────────────────────────────────────────────────────────────────
def test_annotations_align_with_inference_tokenization():
    raw, tokens, tags = parse_annotated("What is <V>Priya</V>'s <T>fuel cost</T> by <G>depot</G>?")
    assert raw == "What is Priya's fuel cost by depot?"
    assert tokens == words("what is priya's fuel cost by depot?")
    assert list(zip(tokens, tags, strict=True))[2:7] == [
        ("priya", "B-VALUE"),
        ("'s", "O"),
        ("fuel", "B-TARGET"),
        ("cost", "I-TARGET"),
        ("by", "O"),
    ]


def test_generation_is_deterministic_and_covers_every_frame():
    first = generate_examples(seed=3, per_frame=4, split="train")
    second = generate_examples(seed=3, per_frame=4, split="train")
    assert [e.text for e in first] == [e.text for e in second]
    assert {e.frame for e in first} == set(FRAMES)


def test_training_data_never_names_the_bundled_datasets():
    """The model is evaluated on sales.csv/students.csv, so training uses other schemas only."""
    texts = [e.text + " " + e.context for e in generate_examples(seed=5, per_frame=20, split="train")]
    texts += [e.text for e in load_handwritten()]
    offenders = [text for text in texts if BUNDLED_NAMES.search(text)]
    assert offenders == []


def test_handwritten_training_examples_are_not_evaluation_prompts():
    """Regression guard: no hand-written training line may be a near-copy of a frozen evaluation prompt."""
    kept, dropped = decontaminate(load_handwritten(), evaluation_prompts())
    assert dropped == []


def test_decontamination_drops_same_question_with_other_numbers():
    examples = generate_examples(seed=1, per_frame=1, split="train")[:1]
    examples[0].text = "What is the range of 40, 2, 77 and 8?"  # set 1 asks the range of 14, 3, 27, 9, 21
    kept, dropped = decontaminate(examples, evaluation_prompts())
    assert kept == [] and dropped[0]["prompt"].startswith("What is the range of")
    examples[0].text = "What is the factorial of 9 squared?"
    kept, _ = decontaminate(examples, ["What is the square root of 1764?"])
    assert len(kept) == 1


# ── Frame compiler (hand-built frames; no model needed) ──────────────────────
@pytest.fixture
def context(tmp_path):
    store = DocumentStore(base_dir=str(tmp_path / "docs"))
    for path in sorted((EXAMPLES / "datasets").glob("*.csv")):
        store.ingest(path.name, path.read_bytes())
    return BuildContext(datasets={r["name"]: store.dataset_meta(r) for r in store.list("dataset")}), store


def frame(name, text, confidence=0.95, spans=(), alternatives=None):
    tokens = words(text.lower())
    built = [Span(slot, start, end, " ".join(tokens[start:end])) for slot, start, end in spans]
    return Frame(name, confidence, tokens, built, alternatives or [(name, confidence)])


def span_of(text, phrase, slot):
    tokens, target = words(text.lower()), words(phrase.lower())
    for start in range(len(tokens)):
        if tokens[start : start + len(target)] == target:
            return (slot, start, start + len(target))
    raise AssertionError(phrase)


@pytest.mark.parametrize(
    "name, text, expression",
    [
        ("arith.div", "120 sweets are shared between 8 kids. How many does each get?", "120 / 8"),
        ("arith.div_rev", "In 4 hours a boat travels 96 km. What is its speed?", "96 / 4"),
        ("arith.mul", "A crate holds 36 jars. How many jars are in 15 crates?", "36 * 15"),
        ("arith.pct_of", "What is 15% of 300?", "15 / 100 * 300"),
        ("arith.pct_decrease", "A 1,500 rupee jacket is 30% off. What does it cost?", "1500 * (1 - 30 / 100)"),
        ("arith.ratio_pct", "If 45 out of 60 passed, what percentage passed?", "45 / 60 * 100"),
        ("arith.sub", "Find the difference between 963 and 478", "963 - 478"),  # not a range
        ("arith.pct_change", "rent went from 8000 to 9200, percent increase?", "(9200 - 8000) / 8000 * 100"),
        ("arith.pct_change", "What percent did it fall by, from 80 to 60?", "(80 - 60) / 80 * 100"),  # 25, not -25
        ("arith.pct_base", "45 is 15% of what number?", "45 / (15 / 100)"),
    ],
)
def test_arithmetic_frames_compile_numbers_from_the_text(context, name, text, expression):
    proposal = FrameCompiler().compile(frame(name, text), "calculator", text, context[0])
    assert proposal.args == {"expression": expression}, proposal.note


@pytest.mark.parametrize(
    "fr, text, reason",
    [
        (
            frame(
                "arith.div",
                "120 sweets shared between 8 kids",
                0.55,
                alternatives=[("arith.div", 0.55), ("arith.div_rev", 0.40)],
            ),
            "120 sweets shared between 8 kids",
            "ambiguous",
        ),
        (frame("arith.sub", "What is 9 minus 4 minus 2?"), "What is 9 minus 4 minus 2?", "needs 2"),
        (frame("arith.mul", "What is 6 times 7?", 0.3), "What is 6 times 7?", "not confident"),
        (frame("oos", "Book a taxi"), "Book a taxi", "out of scope"),
    ],
)
def test_frames_decline_when_anything_is_unaccounted_for(context, fr, text, reason):
    proposal = FrameCompiler().compile(fr, "calculator", text, context[0])
    assert proposal.args is None and reason in proposal.note


@pytest.mark.parametrize(
    "name, text, reason",
    [
        # Regressions from debugging the fine-tuned model on sets 1 and 2:
        ("arith.sub", "Subtract 389 from 1000", "order"),  # model read 389 - 1000
        ("arith.pct_of", "How long does it take to charge Aurora from 10 to 90 percent?", "range"),  # read 90% of 10
        ("arith.add", "Give me the sum of the odd numbers in 7, 10, 13, 16, 19", "condition"),  # dropped "odd"
        # Post-hoc, after the blind set-3 run (prompts differ from set 3):
        ("arith.mul", "A van covers 240 km on 20 litres. How many km does it cover per litre?", "per unit"),
        ("arith.div_rev", "900 seeds are sown equally in 30 trays. How many seeds go in each tray?", "How many"),
        ("arith.mul", "1200 for 3 nights, per night?", "per unit"),
        ("arith.div", "5 boxes of 12, how many in total", "asks for a total"),
        # Read as 5 + 6 + 6 = 17 and verified; "multiplication of" contradicts a plain sum.
        ("arith.add", "Add 5 to the multiplication of 6 and 6", "language model read"),
        # Read as 5 + 3 + 4 = 12 at 100% confidence and verified (the answer is 17).
        ("arith.add", "John has 5 apples. He buys 3 bags with 4 apples each. How many apples now?", "different roles"),
        # No frame expresses a remainder: "63 mod 8" was read as 63 - 8 = 55 and verified.
        ("arith.sub", "What is 63 mod 8?", "no arithmetic frame"),
        ("arith.div", "What is the remainder of 63/8", "no arithmetic frame"),
    ],
)
def test_arithmetic_frames_respect_syntax_ranges_and_conditions(context, name, text, reason):
    proposal = FrameCompiler().compile(frame(name, text), "calculator", text, context[0])
    assert proposal.args is None and reason in proposal.note


def test_a_range_misread_as_a_list_declines(context):
    text = "Find all primes between 10 and 30"
    fr = frame("list.filter", text, spans=[span_of(text, "primes", "COND")])
    proposal = FrameCompiler().compile(fr, "python", text, context[0])
    assert proposal.args is None and "range" in proposal.note


def test_frame_must_suit_the_chosen_tool(context):
    fr = frame("data.sum", "total revenue in the sales dataset")
    proposal = FrameCompiler().compile(fr, "calculator", "total revenue in the sales dataset", context[0])
    assert proposal.args is None and "cannot answer" in proposal.note


def _run_dataset(context, name, text, spans):
    ctx, store = context
    fr = frame(name, text, spans=[span_of(text, phrase, slot) for slot, phrase in spans])
    proposal = FrameCompiler().compile(fr, "python", text, ctx)
    assert proposal.args is not None, proposal.note
    result = PythonExecutorTool(dataset_loader=store.dataset_text).execute(**proposal.args)
    assert result.status == "success", result.error
    return result.output["stdout"].strip()


def test_dataset_frames_link_spans_to_real_columns(context):
    text = "How many units of Spare Parts were sold in the sales data?"
    assert _run_dataset(context, "data.sum", text, [("TARGET", "units"), ("VALUE", "Spare Parts")]) == "140"
    text = "Which product brought in the least revenue?"
    assert (
        _run_dataset(context, "data.argmin_total", text, [("GROUP", "product"), ("TARGET", "revenue")])
        == "Service Plan: 900000"
    )
    text = "How many students in semester 5 have a cgpa above 8?"
    assert _run_dataset(context, "data.count", text, [("COND", "semester 5"), ("COND", "cgpa above 8")]) == "3"


def test_near_miss_links_become_questions_and_misses_decline(context):
    ctx, _ = context
    text = "What is the average revenu in the sales dataset?"
    with pytest.raises(ClarificationNeeded) as needed:
        FrameCompiler().compile(
            frame("data.mean", text, spans=[span_of(text, "revenu", "TARGET")]), "python", text, ctx
        )
    assert needed.value.clarification.options == ["revenue"]
    text = "What is the total revenue from the Central region in the sales dataset?"
    fr = frame("data.sum", text, spans=[span_of(text, "revenue", "TARGET"), span_of(text, "Central", "VALUE")])
    assert FrameCompiler().compile(fr, "python", text, ctx).args is None
    text = "What is the total revenue in 2025 in the sales dataset?"
    fr = frame("data.sum", text, spans=[span_of(text, "revenue", "TARGET")])
    assert "not used" in FrameCompiler().compile(fr, "python", text, ctx).note
    # An LLM planner's wording, read as data.sum (was: printed the total revenue as the answer).
    text = "Divide the total revenue by the number of orders in the sales dataset"
    fr = frame("data.sum", text, spans=[span_of(text, "revenue", "TARGET")])
    assert "arithmetic" in FrameCompiler().compile(fr, "python", text, ctx).note


# ── Model mode end to end (a small baseline trained in the test) ─────────────
@pytest.fixture(scope="module")
def small_model():
    examples = generate_examples(seed=11, per_frame=60, split="train")
    model = BaselineNLU().fit(
        [e.tokens for e in examples],
        [e.context for e in examples],
        [e.frame for e in examples],
        [e.tags for e in examples],
    )
    return NLUPredictor(model, "tfidf_logreg")


def test_model_mode_solves_a_word_problem_the_rules_cannot(tmp_path, small_model):
    services = AgentServices(
        experience=ExperienceReplay(filepath=str(tmp_path / "experience.json")),
        memory=MemorySystem(base_dir=str(tmp_path / "memory")),
        reliability=ToolReliabilityTracker(filepath=str(tmp_path / "reliability.json")),
        documents=DocumentStore(base_dir=str(tmp_path / "documents")),
        policy=LinUCBPolicy(persist=False),
        llm=None,
        nlu=small_model,
        language_mode="model",
    )
    prompt = "Maya buys 4 lamps at 250 rupees each. What is the total cost?"
    assert services.argument_builder.rule_based("calculator", prompt).args is None
    events = []
    asyncio.run(AgentRuntime(event_callback=events.append, services=services).run(prompt))
    complete = next(e for e in events if e["event"] == "complete")
    assert {"result": 1000} in complete["final_outputs"].values()
    selected = [e for e in events if e["event"] == "tool_selected" and e["input_args"]]
    assert selected[-1]["argument_source"] == "model"
