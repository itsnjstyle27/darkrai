"""Short, natural questions: how they are read, how they continue, and when they are turned down."""

from pathlib import Path

import pytest

from backend.agent.understanding import dialogue, smalltalk
from backend.agent.understanding.answers import build_answer, explain_failure
from backend.agent.understanding.casual import quick_list, quick_math, quick_rate, tidy
from backend.agent.understanding.router import split_questions, understand
from backend.agent.understanding.suggestions import follow_ups, suggest, table_questions
from backend.documents.store import DocumentStore

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "datasets"

EXPENSES = b"""Date,Category,Paid By,Amount
2026-03-01,Groceries,Ravi,1840
2026-03-02,Travel,Neha,620
2026-04-04,Rent,Ravi,18000
2026-04-05,Travel,Ravi,900
"""
MARKS = b"student,subject,marks\nAsha,Maths,81\nAsha,Physics,74\nRavi,Maths,66\nRavi,Physics,90\n"
STAFF = b"name,team,joined,salary\nMeera,Design,2025-01-10,61000\nRavi,Sales,2026-02-02,47000\nZoya,Sales,2024-05-06,45500\n"
BOOKINGS = b"""booking_id,guest,city,room_type,nights,price_per_night,check_in
B1,Anita Rao,Goa,Deluxe,3,4500,2026-01-12
B2,Farhan Ali,Jaipur,Standard,2,2200,2026-01-20
B3,Lucy Chen,Goa,Suite,5,9800,2026-02-02
B4,Anita Rao,Manali,Standard,4,2600,2026-02-14
"""
INVENTORY = b"""item,supplier,stock,unit_price
Pencils,Kraft Co,120,5
Notebooks,PaperWorld,40,45
Staplers,Kraft Co,15,150
"""


def _catalog(folder, files):
    """What the reader knows about these files; the test database is shared, so others are left out."""
    store = DocumentStore(base_dir=str(folder))
    names = [store.ingest(name, content)["name"] for name, content in files]
    return {name: meta for name, meta in store.catalog()[0].items() if name in names}


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    files = [(path.name, path.read_bytes()) for path in sorted(EXAMPLES.glob("*.csv"))]
    return _catalog(tmp_path_factory.mktemp("examples"), files)


@pytest.fixture(scope="module")
def expenses(tmp_path_factory):
    return _catalog(tmp_path_factory.mktemp("expenses"), [("expenses.csv", EXPENSES)])


# Spelling and short sums
@pytest.mark.parametrize(
    "text, expression",
    [
        ("15% of 2400", "15 / 100 * 2400"),
        ("hey can you pls tell me 15% off 2400?", None),
        ("15% off 2400", "2400 * (1 - 15 / 100)"),
        ("20% tip on 850", "20 / 100 * 850"),
        ("3 lakh / 12", "300000 / 12"),
        ("what's 12*8?", "12*8"),
        ("square root of 144", "144 ** 0.5"),
        ("half of 90 pls", "90 / 2"),
        ("what percent is 30 of 120", "30 / 120 * 100"),
        ("5 boxes of 12, how many in total", "5 * 12"),
        ("from 3 to 9", None),
        ("15 percent of revenue", None),
        ("2400", None),
    ],
)
def test_short_sums_are_read_whole_or_not_at_all(text, expression):
    assert quick_math(text) == expression


def test_tidy_changes_spelling_and_not_meaning():
    assert tidy("avg cgpa pls") == "average cgpa"
    assert tidy("sales in R region") == "sales in R region"  # a capital R is a value, not "are"
    assert tidy("Rs. 500 + 2k") == "500 + 2000"


def test_short_lists():
    assert quick_list("average of 12, 18, 25") == ("mean", [12.0, 18.0, 25.0])
    assert quick_list("marks 55 60 74, average?") == ("mean", [55.0, 60.0, 74.0])
    assert quick_list("sort from largest to smallest: 42, 7, 19") == ("sort_desc", [42.0, 7.0, 19.0])
    assert quick_list("average and median of 1, 2, 3") is None
    assert quick_list("sum of the odd numbers in 7, 10, 13") is None
    assert quick_list("average of numbers between 4 and 9") is None


@pytest.mark.parametrize(
    "text, expression",
    [
        ("150 pages in 5 days, how many a day", "150 / 5"),
        ("In 5 days I read 150 pages. How many pages per day?", "150 / 5"),
        ("1200 for 3 nights, per night?", "1200 / 3"),
        ("90 rupees for 6 pens, how much each", "90 / 6"),
        ("If 3 pens cost 45, how much is one pen", "45 / 3"),
        # Not one division, or not clearly one:
        ("3 packs of 12 pens, how many pens in a pack", None),
        ("20 pages a day for 5 days, how many pages", None),
        ("5 pens at 10 rupees each, total?", None),
        ("I read 150 pages in 5 days but skipped 1, how many a day", None),
        ("walked 10 km in 2 hours, how many km in a day", None),
        ("40 apples in 8 boxes, how many boxes", None),
    ],
)
def test_an_amount_for_one(text, expression):
    assert quick_rate(text) == expression


# Tables
@pytest.mark.parametrize(
    "text, reading",
    [
        ("revenue by region", "Total revenue for each region"),
        ("average revenu", "Average revenue"),
        ("which region sold the most", "Region with the highest total units"),
        ("best product by revenue", "Product with the highest total revenue"),
        ("2nd highest revenue region", "Region with the second highest total revenue"),
        ("revenue except south", "Total revenue where region is not South"),
        ("share of revenue from south", "Share of total revenue where region is South"),
        ("who has the highest cgpa", "Student with the highest cgpa"),
        ("top 3 students by cgpa", "Top 3 students by cgpa"),
        ("how many students in cse", "Number of students where branch is CSE"),
        ("students with attendance above 80", "List of students where attendance is above 80"),
        ("avg cgpa cse vs ece", "Average cgpa for each branch where branch is CSE or ECE"),
        ("tell me about diya", "Everything about Diya"),
        ("how many sales in south", "Number of sales where region is South"),
        ("where did we sell the most", "Region with the highest total units"),
        ("how many did we sell in south", "Total units where region is South"),
        ("list sales in south", "List of order ids where region is South"),
        ("orders by region", "Number of sales for each region"),
    ],
)
def test_short_table_questions(examples, text, reading):
    assert understand(text, examples).reading == reading


@pytest.mark.parametrize("text", ["sales by region", "total sales", "sales in south", "best product"])
def test_asks_when_two_numbers_fit(examples, text):
    """ "Sales" is money or units, never the number of rows, which would look like an answer and be wrong."""
    understanding = understand(text, examples)
    assert not understanding.exact
    assert understanding.clarification.options == ["units", "revenue"]


@pytest.mark.parametrize(
    "text, word",
    [
        ("total revenue for drones", "drones"),
        ("profit by region", "profit"),
        ("revenue last month", "last month"),
        ("units sold in march", "march"),
        ("growth in revenue", "growth"),
    ],
)
def test_says_which_word_it_could_not_place(examples, text, word):
    understanding = understand(text, examples)
    assert not understanding.exact and understanding.clarification is None
    assert word in understanding.reason


@pytest.mark.parametrize(
    "text, reading",
    [
        ("expenses by category", "Total amount for each category"),  # "by" is not the "Paid By" column
        ("expenses in march", "Total amount where date is in March"),
        ("travel expenses", "Total amount where category is Travel"),
        ("how many expenses", "Number of expenses"),
        ("amount paid by ravi", "Total amount where paid by is Ravi"),
    ],
)
def test_a_file_named_after_its_amounts(expenses, text, reading):
    assert understand(text, expenses).reading == reading


@pytest.mark.parametrize(
    "text, reading",
    [
        ("who stayed the longest", "Guest with the highest total nights"),
        ("how many nights did farhan stay", "Total nights where guest is Farhan Ali"),
        ("who came in january", "List of guests where check in is in January"),
        ("when did lucy check in", "Check ins where guest is Lucy Chen"),
        ("where did lucy stay", "Cities where guest is Lucy Chen"),
        ("what room type did anita book", "List of room types where guest is Anita Rao"),
        ("most popular city", "City with the highest number of bookings"),
        ("is farhan in goa", "Number of bookings where guest is Farhan Ali and city is Goa"),
        ("rooms above 4000 rupees", "Room types where price per night is above 4000"),
    ],
)
def test_questions_about_people_places_and_dates(tmp_path_factory, text, reading):
    datasets = _catalog(tmp_path_factory.mktemp("bookings"), [("bookings.csv", BOOKINGS)])
    assert understand(text, datasets).reading == reading


def test_questions_about_stock(tmp_path):
    datasets = _catalog(tmp_path, [("inventory.csv", INVENTORY)])
    assert understand("how many pencils", datasets).reading == "Stock where item is Pencils"
    # One row per item: every item's stock, not the average of them.
    assert understand("stock by item", datasets).reading == "Total stock for each item"
    assert understand("average stock per item", datasets).reading == "Average stock"
    assert understand("who supplies staplers", datasets).reading == "List of suppliers where item is Staplers"
    assert "value" in understand("total stock value", datasets).reason  # stock times price is not the stock


def test_a_file_and_column_with_the_same_name(tmp_path):
    datasets = _catalog(tmp_path, [("marks.csv", MARKS)])
    assert understand("marks by subject", datasets).reading == "Average marks for each subject"
    assert understand("who got the highest marks", datasets).reading == "Student with the highest average marks"


def test_picks_the_file_the_question_fits(examples, expenses, tmp_path):
    datasets = {**examples, **expenses, **_catalog(tmp_path, [("staff.csv", STAFF)])}
    assert understand("who earns the most", datasets).query.dataset == "staff"
    assert "No single file" in understand("total revenue and average cgpa", examples).reason


def test_numbers_in_the_question_are_not_looked_up_in_the_files(examples):
    for text in (
        "My exam marks were 78, 91, 66 and 90. What's my average?",
        "how many of these are even: 12, 7, 30, 15",
    ):
        assert not understand(text, examples).about_data
    # These numbers pick rows, so adding them up would be a wrong answer.
    assert "1001" in understand("total units for orders 1001, 1002, 1003", examples).reason
    # "Descending order" is not the table's order id, so the typed numbers are the ones to use.
    assert not understand("Return the top 3 of these scores in descending order: 96, 79, 46, 27", examples).about_data


def test_two_questions_in_one_are_both_kept(examples):
    assert split_questions("30 percent of 90 and total units by region", examples) == [
        "30 percent of 90",
        "total units by region",
    ]
    assert split_questions("sick leave days and total revenue", examples) == ["sick leave days", "total revenue"]
    assert len(split_questions("total revenue by region", examples)) < 2


# Follow-ups
def _converse(datasets, *texts):
    """The reading of each question, with every answer remembered for the next."""
    context, readings = None, []
    for text in texts:
        follow_up = dialogue.resolve(text, context, datasets)
        understanding = follow_up.understanding if follow_up else understand(text, datasets)
        context = dialogue.remember(follow_up.text if follow_up else text, understanding, {"stdout": "1"}, context)
        readings.append(understanding.reading)
    return readings


@pytest.mark.parametrize(
    "texts, last",
    [
        (["total revenue in north", "what about south?"], "Total revenue where region is South"),
        (["total revenue in north", "and the average?"], "Average revenue where region is North"),
        (["revenue by region", "by product"], "Total revenue for each product"),
        (["which region has the highest revenue", "and the lowest?"], "Region with the lowest total revenue"),
        (["how many students in cse", "who are they?"], "List of students where branch is CSE"),
        (["average cgpa for cse and ece", "and me?"], "Average cgpa where branch is ME"),
        (["total revenue in north", "and south?", "which product?"], None),
        (["average cgpa by branch", "tell me about diya"], "Everything about Diya"),
        (["total revenue in north", "average cgpa in cse"], "Average cgpa where branch is CSE"),
        # A new calculation that names no rows is about the rows of the last answer...
        (["total revenue from aurora", "how many units?"], "Total units where product is Aurora"),
        (["average cgpa in cse", "how many students?"], "Number of students where branch is CSE"),
        (["how many students in cse", "what is the average attendance"], "Average attendance where branch is CSE"),
        (["revenue in south", "how many products?"], "Number of different products where region is South"),
        # ... until it says otherwise, or asks for the same thing again.
        (["total revenue from aurora", "how many units?", "and overall?"], "Total units"),
        (["total revenue from aurora", "how many units in total"], "Total units"),
        (["total revenue from aurora", "total revenue"], "Total revenue"),
        (["units of aurora in south", "for all regions"], "Total units where product is Aurora"),
        (["total revenue from aurora", "how many units in north"], "Total units where region is North"),
        (["total revenue from aurora", "total revenue by region"], "Total revenue for each region"),
        (["average cgpa in cse", "total revenue"], "Total revenue"),
        # One person is not a group to average or count.
        (["diya attendance", "average cgpa"], "Average cgpa"),
        (["diya attendance", "what is their cgpa"], "Cgpa where student is Diya"),
    ],
)
def test_follow_ups(examples, texts, last):
    readings = _converse(examples, *texts)
    if last is None:
        assert readings[-1] == "Product with the highest total revenue where region is South"
    else:
        assert readings[-1] == last


@pytest.mark.parametrize(
    "first, printed, second, reading",
    [
        (
            "which product sold the most units",
            "Spare Parts: 140",
            "how many units?",
            "Total units where product is Spare Parts",
        ),
        (
            "which product sold the most units",
            "Spare Parts: 140",
            "what is its revenue",
            "Total revenue where product is Spare Parts",
        ),
        ("who has the highest cgpa", "Saanvi: 9.4", "what is their attendance", "Attendance where student is Saanvi"),
        ("who has the highest cgpa", "Saanvi: 9.4", "which branch?", "Branches where student is Saanvi"),
        ("which order has the highest revenue", "1005: 6512000", "how many units?", "Units where order id is 1005"),
        (
            "which region has the most orders",
            "East, North: 3",
            "its revenue",
            "Total revenue where region is East or North",
        ),
        ("who has the highest cgpa", "Saanvi: 9.4", "how many students?", None),
        ("who has the highest cgpa", "Saanvi: 9.4", "average cgpa", None),
        ("which product sold the most units", "Spare Parts: 140", "average revenue", None),
    ],
)
def test_the_name_an_answer_gave_can_be_asked_about(examples, first, printed, second, reading):
    context = dialogue.remember(first, understand(first, examples), {"stdout": printed})
    follow_up = dialogue.resolve(second, context, examples)
    assert (follow_up.understanding.reading if follow_up else None) == reading


def test_a_numbered_row_can_be_asked_about(examples):
    assert understand("revenue of order 1005", examples).reading == "Total revenue where order id is 1005"
    assert understand("units of order #1005", examples).reading == "Total units where order id is 1005"
    assert understand("which product is order 1005", examples).reading == "List of products where order id is 1005"
    assert understand("order 1005", examples).clarification.options == ["units", "revenue"]
    context = dialogue.remember(
        "revenue of order 1005", understand("revenue of order 1005", examples), {"stdout": "6512000"}
    )
    assert dialogue.resolve("units?", context, examples).understanding.reading == "Total units where order id is 1005"


def test_how_far_is_a_distance_and_never_a_fare(tmp_path):
    datasets = _catalog(tmp_path, [("rides.csv", b"ride,driver,distance,fare\nA,Dev,6,120\nB,Farah,14,340\n")])
    assert understand("how far did dev go", datasets).reading == "Total distance where driver is Dev"
    datasets = _catalog(tmp_path, [("trips.csv", b"trip,driver,fare\nA,Dev,120\nB,Farah,340\n")])
    assert not understand("how far did dev go", {"trips": datasets["trips"]}).exact


def test_overall_alone_does_not_add_up_an_average(examples):
    context = dialogue.remember("average cgpa", understand("average cgpa", examples), {"stdout": "8.27"})
    assert dialogue.resolve("overall?", context, examples) is None


def test_a_follow_up_with_an_unknown_word_is_not_guessed(examples):
    context = dialogue.remember("revenue by region", understand("revenue by region", examples), {"stdout": "1"})
    assert dialogue.resolve("what about drones?", context, examples) is None


@pytest.mark.parametrize(
    "text, expression",
    [("double it", "360 * 2"), ("plus 40", "360 + 40"), ("what about 20%?", "20 / 100 * 2400")],
)
def test_sums_continue_from_the_last_result(text, expression):
    context = dialogue.remember("15% of 2400", understand("15% of 2400", {}), {"result": 360})
    assert dialogue.resolve(text, context, {}).understanding.args["expression"] == expression


def test_pronouns_stay_with_the_same_document():
    matches = [{"document": "aurora.md", "text": "Aurora\nIt weighs 9 kg.", "score": 0.7}]
    context = dialogue.remember("how heavy is aurora", None, {"matches": matches})
    follow_up = dialogue.resolve("how long does it take to charge?", context, {})
    assert follow_up.understanding.args["document"] == "aurora.md"
    assert dialogue.resolve("office opening hours", context, {}) is None


# Small talk, answers and suggestions
def test_small_talk_is_only_small_talk(examples):
    assert "Hello" in smalltalk.reply("hi there!", examples, [])
    assert "sales" in smalltalk.reply("what files do i have?", examples, ["handbook.md"])
    assert smalltalk.reply("hi, total revenue?", examples, []) is None


def test_answers_are_sentences_with_their_parts(examples):
    def answer(text, stdout):
        return build_answer({"stdout": stdout}, understand(text, examples).details(), text)

    number = answer("total revenue in south", "7720000")
    assert number["headline"] == "7,720,000" and number["title"] == "Total revenue where region is South"
    assert number["source"] == {"document": "sales"}
    name = answer("which region has the highest revenue", "South: 7720000")
    assert name["headline"] == "South" and "7,720,000" in name["text"]
    assert build_answer({"result": 25.0}, None, "what percent is 30 of 120")["text"] == "25%"


def test_a_failure_says_what_to_do_next():
    assert explain_failure(None, "I could not find 'drones'.", True) == "I could not find 'drones'."
    assert "Upload a file" in explain_failure(None, "", False)
    assert "rather not guess" in explain_failure(None, "", True)
    assert "Which number?" in explain_failure("Needs clarification: Which number?", "", True)


def test_every_suggestion_can_be_answered(examples):
    for name, meta in examples.items():
        questions = table_questions(name, meta)
        assert questions and all(understand(q, {name: meta}).exact for q in questions)
    query = understand("total revenue in north", examples).query.to_dict()
    continued = follow_ups(query, examples)
    assert "What about East?" in continued and "And overall?" in continued
    assert all(dialogue.resolve(q, {"query": query}, examples) for q in continued)


def test_does_not_suggest_what_was_just_asked(examples):
    first = suggest(examples)[0]
    assert first not in suggest(examples, asked=first.lower())


def test_long_answers_say_that_they_are_cut_short(tmp_path):
    rows = "\n".join(f"Town {number},{number}" for number in range(1, 251))
    datasets = _catalog(tmp_path, [("towns.csv", f"town,visitors\n{rows}\n".encode())])
    groups = understand("visitors by town", datasets)
    printed = str({f"Town {number}": number for number in sorted(range(1, 251), key=str)})
    answer = build_answer({"stdout": printed}, {"query": groups.query.to_dict()})
    assert [row["label"] for row in answer["rows"]][:3] == ["Town 1", "Town 2", "Town 3"]
    assert answer["title"].endswith("(the first 200 of 250)")
    names = understand("which towns have more than 10 visitors", datasets)
    assert "names[:201]" in names.args["code"]
    listed = build_answer({"stdout": str([f"Town {n}" for n in range(11, 212)])}, {"query": names.query.to_dict()})
    assert listed["text"].startswith("More than 200 towns") and len(listed["items"]) == 200
