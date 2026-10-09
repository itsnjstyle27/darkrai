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
* Implemented **off-policy evaluation** (IPS, SNIPS, direct method, doubly robust) on propensity-logged decisions; DR and SNIPS estimated a new policy's value within 0.05 of ground truth from random logs.
* Integrated optional **LLM reasoning** (Claude via the Anthropic SDK, or local Ollama) for planning, structured tool arguments, code generation with error-driven self-repair, and cited answer synthesis, with deterministic fallbacks and prompt-injection delimiting; exposed the system as an **MCP server**.

## Thirty-second pitch

"Darkrai is an agent runtime where every answer is backed by a verified tool
result. A planner breaks the goal into a task graph; a contextual bandit picks
a tool for each task and learns from verified outcomes; an independent
evaluator checks the evidence; failures trigger replanning. I measured the
learning properly — disjoint test tasks, five seeds, confidence intervals,
ablations. Then I wrote prompts in my own words and froze them in git before
running them. The agent claimed a verified answer that was wrong almost a third
of the time. I traced that to three root causes and got it to near zero on a
blind set."

## Demo script (5 minutes)

1. **Run page:** "What is the total revenue by region in the sales dataset; how many days of paid annual leave do employees get; then save a report of the results". Show the three-node plan: a dataset question, a document question, and a report step that waits for your approval. Click each node to show the policy's probabilities, the exact input, and the verification checks.
2. **Documents:** upload `examples/documents/northwind_employee_handbook.md`; ask "How many days of paid annual leave do employees get?" and show the cited passage.
3. **Data:** upload `examples/datasets/sales.csv`; ask "What is the total revenue by region in the sales dataset?" and show the generated Python.
4. **Safety:** run "Calculate 2400 * 0.18 and save a report of the result"; the run pauses for approval. Approve it.
5. **Recovery:** enable *Failure injection* and rerun a math goal; show the replan and that the injected failure did not train the policy.
6. **Learning page:** walk through the curves, the ablation, and the OPE card.
7. **Evaluation page:** the hand-written table. Explain blind versus tuned-after runs, and why the set-2 control run matters.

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

**What would you do next?** Benchmark the LLM path on the same hand-written sets, with token and cost tracking, since the remaining failures are word problems an LLM should handle. Have someone else write a prompt set. Move the Python sandbox into a container. Compare LinUCB against Thompson sampling under exploration.

## What not to claim

* That the LLM path is benchmarked — it is tested with fakes only.
* That the hand-written sets are a benchmark. They are 82 prompts written by the author of the rules, about two small documents and two CSV files. They show generalization within that scope, and they show the false-success fixes held on unseen prompts.
* That the sandbox is hardened against hostile code.
* That the fine-tuned goal parser works — it did not, and the registry says so.
