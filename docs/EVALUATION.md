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

## 6. Remaining failures on the current code

All are honest failures; none claims success.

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

## 7. Limits of these measurements

* The hand-written prompts were written by the author of the rules, about two
  small sample documents and two small CSV files. They are evidence
  of generalization, not a benchmark. Prompts written by someone else would be
  a stronger test. Add them as a new file rather than editing the existing sets.
* With 41 prompts per set, one prompt is 2.4 percentage points. Differences of a
  few points are noise.
* The LLM path has not been measured on these sets; run the harness with
  `--llm` once a provider is configured.
