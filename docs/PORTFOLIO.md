# Presenting Darkrai

Notes for resumes, interviews, and demos. Every number here comes from
`experiments/reports/`; re-run the experiments before quoting them if the code
changes.

## Resume bullets

Pick three or four; keep the numbers.

* Built **Darkrai**, a plan-and-execute agent runtime (Python, FastAPI, React/TypeScript, PostgreSQL/pgvector) with DAG task planning, schema-validated tool calls, an independent result verifier, human approval for side effects, and crash-safe resume that never replays an action with an unknown outcome.
* Designed a **contextual-bandit tool policy** (Bayesian LinUCB over task embeddings, input-feasibility, planner-hint, and reliability features, with an informative prior); raised first-attempt tool accuracy on unseen tasks from **46%** (semantic baseline) and **90%** (prior) to **100%** across 5 seeds, with ablations and 95% confidence intervals.
* Built an **evaluation harness** of procedurally generated tasks with ground-truth checkers that gates CI; it exposed two **reward-hacking** behaviours and a train/test leakage bug, all fixed with regression tests; the agent reaches **100%** end-to-end success on 36 held-out goals across 6 categories.
* Measured **false success** (the agent reports a verified answer that is wrong) on hand-written prompt sets frozen in git before their first run. This exposed a **24–32%** rate that the generated suite had missed. I traced it to three root causes and, on a blind set, cut it to **2.4%** while raising success from **66% to 83%**, confirmed against a control run of the old code.
* Trained the agent's **own language model**: a MiniLM encoder fine-tuned with a 51-way frame classifier and a BIO slot tagger on 8k generated and hand-written examples. Training used synthetic schemas only and was decontaminated against the evaluation prompts.
  * Offline, on unseen templates and schemas: **87% frame accuracy**, vs 72% for TF-IDF and 51% with the encoder frozen.
  * End to end, on prompts frozen before the model existed: success rose from **65% to 90%**, and to 92% with **0% false success** after fixes.
  * Deterministic checks validate every model output before any tool runs.
* Made the agent usable with **short, everyday questions** ("units in west", "and south?"): an exact word-by-word reader for tables, follow-ups that build on the previous question, a retrained model and a trained passage checker. On 99 blind questions, correct answers rose from **49.5% to 92.9%** and false success fell from **16.2% to 2.0%**. A second blind set aimed at the two weak spots it found (near misses and follow-ups) scored 88.7% with 7.5% false.
* Implemented **off-policy evaluation** (IPS, SNIPS, direct method, doubly robust) on propensity-logged decisions; DR and SNIPS estimated a new policy's value within 0.05 of ground truth from random logs.
* Integrated optional **LLM reasoning** (Claude via the Anthropic SDK, or local Ollama) for planning, structured tool arguments, code generation with error-driven self-repair, and cited answer synthesis, with deterministic fallbacks and prompt-injection delimiting; exposed the system as an **MCP server**.
* **Benchmarked my model against a 7B LLM** (qwen2.5, local Ollama) through the same agent on the same frozen prompts.
  * Unchecked, the LLM made a **wrong verified claim 21%** of the time.
  * I added **deterministic grounding checks** on its plans, tool inputs, and answers, which cut that to **6%**.
  * My 22M model still answered more (**92% vs 71%**) with **0%** false success, about **80 times faster** on a laptop CPU.

## Thirty-second pitch

"Darkrai is an agent runtime where every answer is backed by a verified tool
result. A planner breaks the goal into a task graph; a contextual bandit picks
a tool for each task and learns from verified outcomes; an independent
evaluator checks the evidence; failures trigger replanning. I measured the
learning properly — disjoint test tasks, five seeds, confidence intervals,
ablations. Then I wrote prompts in my own words and froze them in git before
running them. The agent claimed a verified answer that was wrong almost a third
of the time. I traced that to three root causes and got it to near zero on a
blind set. Then I trained my own small language model so the agent understands
word problems and paraphrases without calling an LLM. It reads the request, and
deterministic code checks everything it produces. Against a local 7B LLM on the
same prompts, it answered more, made no false claims, and was about 80 times
faster; the LLM needed grounding checks just to get its false claims down to 6%."

## Demo script (5 minutes)

1. **Files:** drag the files in `examples/` onto the start page. The suggested questions change to fit them.
2. **A conversation:** ask "revenue by region", then "and south?", then "which product?". Open *How I got this* on one answer to show the plan, the policy's probabilities, the exact input, the generated Python, and the verification checks.
3. **Documents:** ask "learning budget" and open the quoted passage.
4. **Asking instead of guessing:** ask "best product"; it asks whether you mean units or revenue.
5. **Safety:** ask "total revenue by region and save it as a report"; it waits for approval before writing the file.
6. **Recovery:** under *Options*, turn on *Show how it recovers from errors* and ask "15% of 2400"; the steps show the failed attempt and the replan, and the injected failure did not train the policy.
7. **Language model:** ask "A crate holds 36 jars. How many jars are in 15 crates?" The exact reader has no reading for it; the trained model reads it as a multiplication, and the steps show the frame and its confidence.
8. **Behind the scenes, Learning:** walk through the curves, the ablation, and the OPE card.
9. **Behind the scenes, Evaluation:** the hand-written table. Explain blind versus tuned-after runs, and why sets 4 and 5 show their first run next to today's.

## Likely interview questions

**Why not LangChain or LangGraph?** I needed every seam — tool choice, argument construction, verification, recovery — to be explicit, testable, and logged with probabilities. A framework would have hidden exactly the parts I wanted to measure. The cost is more code to maintain.

**How do you know the policy learned and didn't memorize?** Train and test tasks are generated separately with disjoint prompts (enforced by a test after I found leakage), results are averaged over five seeds with confidence intervals, and ablations isolate each feature: with embeddings only it still improves from 46% to 86%.

**What is the propensity for, and why did IPS do badly?** It is the probability the logging policy gave the chosen action; dividing by it reweights logged rewards to estimate another policy's value. With six tools and a deterministic target, only about one log in six matches, so the effective sample size was about 4 and IPS has high variance; SNIPS normalizes the weights and DR subtracts a reward model, which is why they were far closer.

**What was the reward hacking?** The report writer always "succeeds" if it writes bytes, so the policy learned to answer "then double it" with a saved report. Retrieval always returns some passage, so it also learned to answer dataset questions with an irrelevant handbook paragraph. Both were rewarded because the evaluator checked the tool did its job, not that the task's intent was met. The fixes are an intent check and a relevance check, each with a regression test. The first relevance check (a similarity threshold plus one shared word) later turned out to accept 9 of 15 on-topic questions the documents cannot answer. It is now a calibrated combination of passage similarity, best-sentence similarity, and question-term coverage.

**How do you know the agent isn't fooling itself?** I track *false success* separately from failure: the agent reports a verified answer that is wrong. Generated tasks never showed it, because their phrasing matches my templates. Prompts I wrote freely and committed to git before running exposed 32%. The causes:
* templates silently dropping qualifiers ("from the North region");
* follow-up steps being ignored;
* a relevance judge that accepted on-topic but non-answering passages.

The fix was a principle, not a pile of patches: a template must account for every number, column, and step in the request, or decline. I checked it on a second set written before its first run, against a control run of the old code. False success fell from 24% to 2.4% and success rose from 66% to 83%.

**What happens if the server crashes mid-tool-call?** The tool intent is written before execution. On resume, an action with a recorded result is reused; one without a result is marked *unknown* and not replayed, because it may have had a side effect.

**How do you defend against prompt injection?** Tool output reaches an LLM only inside untrusted-data delimiters with an instruction never to follow it, spoofed delimiters are neutralized, injection phrasing is flagged, side-effecting tools need human approval, and network fetching blocks private addresses. None of this is perfect, which is why the approval gate exists.

**Why frames and tags instead of having a model generate JSON or code?** My first attempt fine-tuned flan-t5 to emit JSON from 42 examples and never produced valid JSON: T5's vocabulary maps `{` to `<unk>`. Classifying the request into one of 51 frames and tagging which words name a column, a value, or a condition is a far easier learning problem. Numbers, column links, and code stay deterministic, so a misreading is caught before it runs instead of executing.

**How do you know the model didn't memorize the test?**
* The generated test split uses templates and schemas held out of training.
* No bundled dataset, column, or person name appears in training at all.
* Near-copies of every evaluation prompt are removed, and a unit test fails if one sneaks into the hand-written data.
* Set 3 was committed before any training data existed.
* The frozen-encoder ablation shows the gain comes from fine-tuning: 51% vs 87%.

**What happens when the model is wrong?** Six checks run before any tool:
* confidence;
* a margin against the opposite direction;
* consistency with explicit words like "subtract … from";
* exact links to real columns;
* every number and named value used;
* the frame suiting the tool.

The blind run still found one model false success ("360 km on 30 litres, km per litre" read as 360 × 30). I added a check that a "per unit" question can't be a multiplication, and recorded the blind number before the fix.

**Why is the model alone worse on the generated suite?** That suite's phrasing was written for the rules (66.7% model-only vs 100% rules), while on free-form set 3 the model wins (79.2% vs 72.9%). They fail on different things, so model first and rules second beats both everywhere.

**Why not just use an LLM?** I measured it. With qwen2.5 7B in the loop, the agent solved every word problem in set 3, but it made a wrong verified claim on 21% of prompts. Its plans dropped the goal's numbers. It invented inputs ("6 am" became `6 * 3600`), and it wrote programs that printed "Cab booked". Its plans also split simple data questions into steps that cannot be verified. Grounding checks over numbers and program shape cut false success to 6%, and the remaining cases are reasoning errors no structural check can see. The LLM stays optional: it is useful where my model and the rules both decline, but every output has to be checked.

**What would you do next?** Have someone else write a prompt set. Grow the frame inventory to two-step arithmetic. Move the Python sandbox into a container. Compare LinUCB against Thompson sampling under exploration.

## What not to claim

* That the trained model "understands language" in general. It reads 51 kinds of request, English only, trained on synthetic data, and it declines what falls outside them.
* That set 3's current 100% is blind. The blind number is 89.6%; the rest came after fixes made in response to it. Set 4's 92.9% and set 5's 88.7% are blind; their current 98.0% and 94.3% are not.
* That the hand-written sets are a benchmark. They are 229 prompts written by the author of the rules, about two small documents and three CSV files. They show generalization within that scope, and they show the false-success fixes held on unseen prompts.
* That the sandbox is hardened against hostile code.
* That the fine-tuned goal parser works — it did not, and the registry says so.
* That the grounding checks make an LLM safe. They cut false success from 21% to 6% on set 3, the set they were designed from; on sets 1 and 2 it is still about 5%. And it is one small local model, not LLMs in general.
