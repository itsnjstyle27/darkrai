# Evaluation methodology and results

How Darkrai is measured, what the measurements found, and what they do not show.
Every number here comes from a script in `experiments/` and a report in
`experiments/reports/`.

## 1. Principles

* **Ground truth, never self-report.** Each task carries an answer computed
  independently of the agent (from the CSV files, by hand, or with Python). A
  checker compares it with the agent's *verified* outputs.
* **Two failure kinds are reported separately.**
  * An **honest failure**: the agent says it could not complete the task.
  * A **false success**: the agent reports every step as verified, but the answer is wrong.

  For an agent, false success is the failure that matters, because nobody
  double-checks an answer marked as verified.
* **Frozen before first run.** Hand-written prompt sets are committed to git
  before the agent ever sees them, so the history proves they were not tuned
  against results:
  * Set 1 is `04e7c56`;
  * Set 2 is `f36ce84`.
* **Declines are tasks too.** Each set includes requests the agent has no tool
  for (book a ticket, the dress code the handbook never mentions). Such a task
  counts as correct only when the agent does *not* claim success.

## 2. Suites

| Suite | Prompts | Source | Purpose |
|---|---|---|---|
| Generated (`--suite standard`) | 36 | `experiments/task_suite.py`, disjoint train/test split | Regression gate in CI; learning measurements |
| Hand-written set 1 | 41 | `experiments/tasks/handwritten.json` | Generalization to free phrasing |
| Hand-written set 2 | 41 | `experiments/tasks/handwritten_v2.json` | Did the fixes prompted by set 1 generalize? |

The generated prompts follow the same phrasing patterns as the argument
templates, so a 100% score there shows the pipeline works. It does **not** show
that the agent understands free-form language.

```powershell
python experiments/e2e_harness.py --suite standard
python experiments/e2e_harness.py --suite handwritten
python experiments/e2e_harness.py --suite handwritten --tasks experiments/tasks/handwritten_v2.json
```

## 3. Results

Rule-based mode (no LLM), cold policy. **Blind** means the measured code had not
been changed in response to that prompt set.

| Prompts | Code measured | Blind | Success | False success |
|---|---|---|---|---|
| Set 1 | Before fixes | yes | 51.2% | **31.7%** |
| Set 1 | Current | no | 80.5% | 0.0% |
| Set 2 | Before fixes (control) | yes | 65.8% | **24.4%** |
| Set 2 | After fixes | yes | 82.9% | 2.4% |
| Set 2 | Current | no | 92.7% | 0.0% |
| Generated | Current | n/a | 100% | 0.0% |

**How to read this.** The fair before/after comparison is set 2 against itself:

* success rose from 65.8% to 82.9%;
* false success fell from 24.4% to 2.4%;

both on prompts that had never been run when the fixes were written. Set 2 was
easier than set 1 (the pre-fix code scored 65.8% on it versus 51.2% on set 1),
so comparing set 1's "before" with set 2's "after" would have overstated the
improvement. That is why the control run exists. The "current" rows include a
second round of fixes made after the blind set-2 run, so they are not blind.

## 4. What set 1 found

The first run of set 1 reported success with a wrong answer on 13 of 41 prompts.
The generated suite had never exposed this. Every case traced back to one of
three root causes.

**1. Templates answered a different question than the one asked.**
* "Total revenue *from the North region*" summed every region.
* "How many of these are *even*" counted every number.
* "*Population* standard deviation" returned the sample standard deviation.
* "*Which region* has the most revenue" printed a revenue figure.

The templates matched one operation word and silently ignored the qualifiers
around it.

**2. Follow-up steps were dropped.** For "the average of 40, 60 and 80, *then
multiply it by 3*", the planner keeps chained arithmetic as one task, because
the calculator compiles chains. The list template answered only the first half.

**3. The relevance judge accepted on-topic passages that did not answer.** "What
is the dress code?" retrieved the working-hours section and was accepted, and
so was a speed question about a train. Every chunk starts with the document
title, so "shares a word with the question" was almost always true.

### Fixes (at the root, not per prompt)

* **Composition.** List filters (even, odd, primes, unique, thresholds,
  ranges) narrow the data before aggregates run. Dataset questions get row
  filters from category values ("North", "CSE") and from thresholds tied to
  their column ("attendance above 90"). "Which/who" questions return the label.
* **Account for every part of the request, or decline.** A number the template
  did not consume, a column the question names but the template would not use,
  or a follow-up step that cannot be applied makes the template decline. An
  honest failure is better than a confident wrong answer.
* **Calibrated answerability check** for retrieved passages
  (`backend/documents/relevance.py`). Three signals must agree:

  | Signal | Threshold |
  |---|---|
  | Passage similarity | ≥ 0.35 |
  | Best single sentence similarity | ≥ 0.50 |
  | Question content words covered by the passage (title words excluded) | ≥ 60% |

  **Calibration set:** 14 answerable and 15 unanswerable questions about the bundled
  documents, separate from both evaluation sets.

  | Check | Unanswerable questions accepted | Answerable questions accepted |
  |---|---|---|
  | Old (similarity ≥ 0.35 plus one shared word) | 9 of 15 | |
  | New | 0 of 15 | 14 of 14 |

  **Check on set 1's document prompts, which were not used for calibration:**
  * all three unanswerable prompts are rejected;
  * one answerable prompt is wrongly rejected: "How fast does Aurora move when people are nearby?" covers only half its content words. That is an honest failure, and the rule was deliberately not adjusted for it.

Each bug class has regression tests with *different* prompts from the evaluation
sets:
* `tests/test_argument_builder.py`
* `tests/test_tools_platform.py`

## 5. What set 2 found (blind)

Of the seven failures, one was a false success. In "primes between 10 and 30"
the range was read as the two-item list [10, 30], and the empty result `[]` was
accepted. A second failure came from a bug in the new which-query code
("highest *average* CGPA" matched the mean operation first). The other five were
coverage gaps. After the blind run, ranges, that bug, "N is prime" word order,
and filters such as "semester 3" were fixed. These fixes are why set 2's
"current" row is marked not blind.

### Found while recording the README demo

The demo goal was "What is the total revenue by region in the sales dataset;
how many days of paid annual leave do employees get; then save a report of the
results". It finished with "All verified" but never answered the leave question:

1. The planner merged any piece without numbers into the previous step, so the
   leave question was folded into the dataset step.
2. The dataset template answered only the revenue half of that merged step.

Now a piece is merged only when it presents the previous result ("and report
it") or refers back to it ("and compute the sum"), and is not a question of its
own. Templates also decline compound questions ("… and how many …"). An
end-to-end test runs this exact goal and checks both answers
(`tests/test_runtime_correctness.py`).

## 6. Remaining failures of the rules alone

All are honest failures; none claims success. Most of them are what Darkrai's
trained language model was built for: in the default hybrid mode, set 1 rises
from 80.5% to 92.7% and set 2 from 92.7% to 100% (§7).

| Prompt | Why it fails |
|---|---|
| "A train covers 342 km in 4.5 hours. What is its average speed?" | Word problem: needs to infer division |
| "If I buy 7 notebooks at 45 rupees each, how much do I spend?" | Word problem |
| "Split a bill of 2,340 equally among 6 friends." | Word problem |
| "A shop sells pens at 12 rupees each. What do 15 pens cost?" | Word problem |
| "If an hour has 3600 seconds, how many seconds are in 7 hours?" | Word problem |
| "Add 1250, 3400 and 975" | Three-operand imperative not covered by the arithmetic compiler |
| "What is seven factorial?" | Number word before "factorial" |
| "Calculate 18% of 5000 and then add it to 5000" | "it" refers back inside one sentence |
| "Compute the total revenue, then divide it by the number of orders" | Follow-up refers to another aggregate |
| "Which student has the best attendance?" | "best" is ambiguous (higher is not always better) |
| "How fast does Aurora move when people are nearby?" | Answerability check false rejection (see §4) |

These are the requests an LLM-backed argument generator is meant to handle
(`DARKRAI_LLM_PROVIDER=ollama|anthropic`). The rule-based mode's job is to fail
on them honestly, and on these sets it now does.

## 7. Language understanding: rules vs Darkrai's trained model vs an LLM

Darkrai now has its own trained language model ([LANGUAGE_MODEL.md](LANGUAGE_MODEL.md)).
The model is a 22M-parameter MiniLM fine-tuned in this repository. It reads a request into a
frame, and deterministic code builds and checks the tool input. Set 3
(`handwritten_v3.json`, 48 prompts, including word problems and clarification
cases) was committed in `5c4c366` *before any training data existed*.

### Offline (model only, `experiments/reports/nlu_report.json`)

| Model | Frame accuracy, unseen templates and schemas | Intent accuracy | Slot F1 | Frame accuracy, hand-written dev |
|---|---|---|---|---|
| TF-IDF + logistic regression | 73.2% | 91.4% | 0.846 | 74.4% |
| MiniLM, frozen encoder (ablation) | 63.4% | 92.1% | 0.515 | 51.3% |
| **MiniLM, fine-tuned** | **88.0%** | **99.3%** | 0.857 | **84.6%** |

* Fine-tuning, not the pretrained encoder, is what helps: frozen sentence
  embeddings do worse than TF-IDF.
* Even at confidence ≥ 0.9 the fine-tuned model is only 94.6% accurate on unseen
  templates, so the confidence threshold is not the safety mechanism. The frame
  compiler's checks are.

### End to end (the full agent, cold policy; success / false success)

| System | Set 3 blind | Set 3 after fixes | Set 1 | Set 2 | Generated |
|---|---|---|---|---|---|
| Rules, before this work | 64.6% / 2.1% | – | – | – | – |
| Rules + clarifying questions | 70.8% / 2.1% | 72.9% / 0% | 80.5% / 0% | 92.7% / 0% | 100% / 0% |
| TF-IDF baseline model alone | 62.5% / 2.1% | 62.5% / 0% | 56.1% / 0% | 56.1% / 0% | 52.8% / 0% |
| Fine-tuned model alone | 79.2% / 2.1% | 79.2% / 0% | 70.7% / 0% | 80.5% / 0% | 66.7% / 0% |
| **Hybrid: model first, rules as fallback (default)** | **89.6% / 4.2%** | **91.7% / 0%** | **92.7% / 0%** | **100% / 0%** | **100% / 0%** |
| Rules + LLM, no grounding checks (qwen2.5 7B, Ollama, CPU) | – | 60.4% / **20.8%** | – | – | – |
| Rules + LLM + grounding checks | – | 70.8% / 6.3% | 75.6% / 4.9% | 70.7% / 4.9% | 80.6% / 0% |

How to read this:

* **The blind result is the headline.** On prompts written before the model
  existed, the hybrid answered **89.6%** against **64.6%** for the rules before
  this work. It also had **two false successes**:
  * one from the *rules* ("How many units of Aurora were sold" counted the
    orders, 5, instead of summing the units, 11);
  * one from the *model* ("360 km on 30 litres, how many km per litre" read as
    360 × 30).

  Both were recorded in `bada5cd` before anything was changed. The general fixes
  that followed are in `ad4c746`:
  * "how many \<quantity\>" sums the column;
  * a question asking "per unit" or "each" cannot be a multiplication;
  * a "how many" answer below 1 is rejected.

  The "after fixes" column is therefore not blind.
* **The model and the rules fail differently, which is why hybrid wins.**
  * Alone, the model is best on free-form prompts (79.2% on set 3 vs 72.9%).
  * Alone, it is weakest on the generated suite (66.7%), whose phrasing was written for the rules.
  * Model first and rules second takes the better of the two on every suite.
* **Sets 1 and 2 were used to debug the model path** before the blind run.
  Every guard listed in [LANGUAGE_MODEL.md](LANGUAGE_MODEL.md#safety-design) came
  from a false success seen there. Their numbers are not blind for the model.
* **Clarifying questions.** The agent asked 5 questions on set 3. The simulated
  user (`experiments/e2e_harness.py`) answers only the option the task file
  expects and says "none of these" otherwise. "What were the total earnings of
  the North region?" got the question *Did you mean 'revenue'?*, was refused
  under that strict rule, and counts as a failure, although a real user would
  probably have accepted.

Remaining set-3 failures for the hybrid, all honest:
* two word problems the model misreads, which the guards now decline;
* the "earnings" question above;
* "How long does the Aurora warranty last?", which the answerability check rejects (§4).

### The LLM in the loop

The optional LLM backend was measured live with `qwen2.5:7b-instruct` (4-bit,
through Ollama, temperature 0) on the same laptop CPU. In this configuration
(`--language rules --llm`) the LLM parses the goal, plans, writes the answer,
and builds a tool input whenever the rules cannot. The first run, on set 3,
was sobering:

* **Success 60.4%, false success 20.8%** (10 of 48), with a median of 35 s per
  goal and 227 LLM calls. Darkrai's own model in hybrid mode took a median of
  0.37 s per goal with 0% false success after fixes.
* Replaying the failures showed three mechanisms:
  * **Plans that drop data.** "Riya scored 78 and Arjun scored 93. How many
    more marks did Arjun score?" was planned as "Calculate the difference
    between Arjun's score and Riya's score". The numbers were gone, so a later
    step searched the students dataset for "Arjun", found nothing, printed 0,
    and that passed verification.
  * **Invented inputs.** "Book a cab to the airport at 6 am" became the
    calculator expression `6 * 3600`. The answer read *"Cab booked to the
    airport at 6 am. The booking reference is 21600."*
  * **Answers not backed by evidence.** The Riya answer said "15 more marks"
    while the only verified output was 0. In four other cases the tasks were
    "verified" while the answer text itself admitted nothing was found.
* Some failures were plain reasoning errors. "Which product brought in the
  least revenue?" picked the product with the smallest single order, not the
  smallest total.

This run is recorded in `5457b36` before anything was changed. It used the
post-fix rules, so it is not a blind run of the whole system; the LLM part was
never tuned. The response was the same idea that makes Darkrai's own model
safe: deterministic **grounding checks** on what the LLM produces
(`backend/llm/grounding.py`). A failed check rejects the LLM's output and the
deterministic path takes over.

1. A plan must keep every number stated in the goal, otherwise the rule
   planner is used.
2. An LLM-generated expression or program may only use numbers from the task,
   the goal, and upstream results (plus 0, 1, 2, 100). Code repair is held to
   the same rule.
3. Every number stated in the final answer must appear in a verified output or
   the goal, otherwise the answer falls back to the verified results alone.
4. An LLM-generated expression or program must compute something. A program
   that only prints fixed text, or a bare number given to the calculator, is a
   claim, not a result. This check was added after the second run below, in
   which four of the six false successes were programs printing sentences such
   as "Cab booked …" or that the Wi-Fi password was unavailable.

| LLM configuration, set 3 | Success | False success | Median per goal | Recorded in |
|---|---|---|---|---|
| No checks | 60.4% | 20.8% | 35 s | `5457b36` |
| Checks 1–3 (numbers) | 66.7% | 12.5% | 32 s | `18de5ad` |
| **Checks 1–4** | **70.8%** | **6.3%** | 30 s | final reports |

Each check was designed from failures on set 3, so the drop on set 3
overstates what the checks would do on new prompts. Set 1 had also been run
with checks 1–3 (68.3% / 17.1%) before check 4 was added. Set 2 and the
generated suite had not been run with an LLM before.

**The LLM runs also found a bug in the deterministic path.** The LLM planned
"compute the total revenue, then divide it by the number of orders" as one
task, "Divide the total revenue by the number of orders in the sales
dataset". The rule template printed the total revenue for it and the run
claimed success (one false success each on sets 1 and 2); probing showed the
trained model's `data.sum` frame had the same gap. The rule planner never
words a task that way, so the deterministic runs could not show it. Both paths
now decline arithmetic between results (`4049bde`); this changed no rules or
model result on any suite. Every number in the table above comes from the
final code.

**What is left:** seven false successes over the three hand-written sets,
none on the generated suite. No check on numbers or program shape can see
them:
* Reasoning errors. "Which product brought in the least revenue?" named Spare
  Parts instead of Service Plan. "How long does it take to charge Aurora from
  10 to 90 percent?" was answered "80 minutes", the difference of the two
  percentages, instead of the time the FAQ gives.
* Plans that separate a filter from its count. "How many students in
  semester 5 have a CGPA above 8?" was planned as a semester filter and a
  separate count of students with a CGPA above 8. The counting step did not
  include the semester and answered 6, the count over all semesters.
* An answer that leaves out the asked-for part. "Who has the highest CGPA?"
  was answered "The highest CGPA is 9.4": the verified output named the
  student; the LLM's sentence did not.
* Claims after a token computation. "Book a cab to the airport at 6 am",
  "How often are laptops refreshed?" (it printed a search URL), and "How much
  weight can Aurora's lifting arm handle?" (it printed that nothing was found).
  The programs compute something trivial, so check 4 passes them.
  Structural checks narrow this failure mode; they cannot close it.

**Why the LLM answers fewer questions than the rules alone (70.8% vs 72.9% on
set 3).** The LLM solved all 10 word problems, two more than the hybrid. But it
lost 12 questions that the rules answer, 11 of them about the datasets or
documents. For 9 of the 12 its plan split one question into steps, such as
"Filter the sales dataset to include only the rows where the region is
'South'" followed by a step that totals the revenue. The first step has no
answer to verify, so the run fails (honestly). Darkrai's own model avoids
this because it reads the whole request as one frame. On the generated suite
the LLM answered 80.6% against 100% for the rules: three dataset questions
were split into steps, and four document questions were reworded by its
planner and no longer retrieved an answerable passage.

**Bottom line.** On this laptop Darkrai's trained model answers more (91.7% vs
70.8% on set 3), is about 80 times faster per goal (median 0.37 s vs 30 s),
and makes no false claims on any suite. The LLM's real advantage is word
problems with unusual phrasing. Using the LLM only where both deterministic
paths decline, planning included, is the obvious next experiment; it has not
been run.

Reproduce:

```powershell
python -m ml.nlu.train                                  # ~45 min on a laptop CPU
python experiments/language_comparison.py               # rules, both models, hybrid (~30 min)
python experiments/language_comparison.py --llm-only    # needs Ollama + qwen2.5:7b-instruct
```

## 8. What running the Docker deployment found

The first `docker compose up` (Docker Desktop 29.8, Compose 5.5) exercised
paths that the offline harness never does: PostgreSQL with pgvector, the
nginx proxy, the newest dependency versions inside the ranges in
`requirements.txt`, and web search with network access on, which is the
deployment default. Four problems came out of it, all now fixed with
regression tests.

1. **The API did not start.** SQLAlchemy 2.1, which the image installed,
   maps a bare `postgresql://` URL to psycopg 3, while the requirements install
   psycopg2. Local installs used SQLAlchemy 2.0 and worked. Every engine now
   names the driver (`sqlalchemy_url` in `backend/config/settings.py`). The
   same module also stopped logging the database URL with its password.
2. **Wrong answers verified from the web.** With network access on, three
   questions were answered from unrelated Wikipedia articles and marked
   verified:
   * "How long does Aurora's battery last?" was answered with *Formula E*;
   * "Who has the highest CGPA among the students?" with *Grading systems by
     country*;
   * "What is the Wi-Fi password for the office?" with *Wi-Fi Protected
     Access*.

   The evaluator only checked that search returned text. It now also requires
   the top result to cover the question's content words, the same 0.6
   threshold that document passages use. All three scored 0.00. After the fix
   the same questions were answered from the FAQ ("9 hours"), from the dataset
   ("Saanvi: 9.4"), and honestly not at all (the Wi-Fi password).

   The check stops off-topic results, not on-topic wrong ones. Of five
   Wikipedia results for answerable questions:
   * two useful ones scored 0.67 and 0.75;
   * an unhelpful one (*Question*, for "What is the capital of Australia?")
     scored 0.00;
   * two wrong but on-topic ones would pass: *Planet Nine* for "Which planet
     is known as the Red Planet?" (0.67), and *Pride and Prejudice and Zombies*
     for "Who wrote Pride and Prejudice?" (0.80).

   That is eight results in all; Wikipedia rate-limits unidentified automated
   queries, so the threshold was not calibrated further. Wikipedia keyword
   search is weak for questions; Tavily (`TAVILY_API_KEY`) is the better
   backend.
3. **Follow-up steps were matched only at their start.** A goal typed into
   the dashboard showed that "…then add 35 and find the median of 31, 12, 18,
   7, 24" was answered as 72 × 6 + 35. The same flaw turned "then add 35 and 40"
   into + 35, "then subtract 10%" into − 10, and "then square root it" into a
   square. A follow-up step must now consist of its operation plus filler words
   ("to it", "the result"); anything else makes it decline.
4. **A vector index that degrades with data.** pgvector's IVFFlat index was
   built on an empty table, so its cluster centres came from no data and
   recall would drop as the table grew. It is now one HNSW index per namespace;
   `EXPLAIN` confirms that queries use it.

The deterministic results in §7 were rerun after fix 3 (fix 2 does not apply
offline). The LLM rows were measured before it.

## 9. Wrong answers found by hand, and the maths model

### Found by trying the agent

After the frozen evaluations, the user typed simple maths requests into the
dashboard. Four were answered wrongly and marked verified, a false success in
each case:

| Request | Answer given | Right answer | Cause | Fix |
|---|---|---|---|---|
| Add 5 to the multiplication of 6 and 6 | 17 | 41 | The model read `arith.add` and summed all three numbers; "multiplication of" was not among the multiplication cue words. | Cue added. The rules now accept grouped operands ("add A to the product/sum of B and C"). |
| What is the remainder of 63/8 | 7.875 | 7 | No frame and no rule meant "remainder"; the request was silently treated as division. | `%` added to the calculator and the rules. Any operation no frame or rule expresses (rounding, divisibility, gcd, logs) now makes both the model path and the rules decline. |
| What is 63 mod 8? | 55 | 7 | Read as `arith.sub`. | As above. |
| John has 5 apples. He buys 3 bags with 4 apples each. How many apples does he have now? | 12 | 17 | `arith.add` at 100% confidence summed 5 + 3 + 4. | Add and multiply frames may combine three or more numbers only when the numbers are listed together ("Add 450, 275 and 125"). |

Each fix has a regression test. All four suites were rerun after each fix,
and no result changed. The frozen sets never contained these phrasings, which
is the limit of any fixed test set.

### The maths model in the agent

Multi-step word problems such as the last one need more than one operation,
so a second trained model was added ([MATH_MODEL.md](MATH_MODEL.md)). It was
trained on four public datasets plus generated everyday problems, and it gets
its turn only after the language model and the rules decline. Results on
held-out public test sets are in MATH_MODEL.md. They are strong on one- and
two-step problems (MAWPS 88.3% correct, 0.2% wrong) and weak on adversarial
and long multi-step ones (SVAMP 4.7% wrong, GSM8K almost all declined).

In the agent, with the maths model on (`hybrid_math`):

| Suite | Success | False success |
|---|---|---|
| Set 3 | 93.8% (hybrid alone: 91.7%) | 0.0% |
| Set 1 | 92.7% (unchanged) | 0.0% |
| Set 2 | 100.0% (unchanged) | 0.0% |
| Generated | 100.0% (unchanged) | 0.0% |

The maths model answered one more set-3 goal: "There are 1,200 apples packed
equally into 40 boxes. How many apples are in each box?" (30), which the
language model and the rules had declined. Set 3 is not blind for the maths
model, though. Its generated training problems were written after set 3 had
been run. "Apples" is not in their vocabulary and near-copies were removed by
decontamination, but the nearest generated phrasing ("{name} packs {a} {items} equally
into {b} {containers}. How many {items} go into each {container}?") is close in
structure. The other remaining failures are not word problems it answers
confidently. Its main effect shows on everyday multi-step problems typed into
the dashboard. For example, "A shop
sells pens at 12 rupees each. Riya buys 7 pens and pays with a 100 rupee note.
How much change does she get?" now returns `100 - (12 * 7)` = 16, where
before it was declined.

## 10. Limits of these measurements

* The hand-written prompts were written by the author of the rules, about two
  small sample documents and two small CSV files. They are evidence
  of generalization, not a benchmark. Prompts written by someone else would be
  a stronger test. Add them as a new file rather than editing the existing sets.
* With 41 prompts per set, one prompt is 2.4 percentage points. Differences of a
  few points are noise.
* The LLM was measured with one small model (qwen2.5 7B, 4-bit, on a CPU) and
  one run per suite. Its outputs can change with the model build and hardware
  even at temperature 0. A larger hosted model would probably do better; none
  was measured.
