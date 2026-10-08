# Presenting Darkrai

Notes for resumes, interviews, and demos. Every number here comes from
`experiments/reports/`; re-run the experiments before quoting them if the code
changes.

## Resume bullets

Pick three or four; keep the numbers.

* Built **Darkrai**, a plan-and-execute agent runtime (Python, FastAPI, React/TypeScript, PostgreSQL/pgvector) with DAG task planning, schema-validated tool calls, an independent result verifier, human approval for side effects, and crash-safe resume that never replays an action with an unknown outcome.
* Designed a **contextual-bandit tool policy** (Bayesian LinUCB over task embeddings, input-feasibility, planner-hint, and reliability features, with an informative prior); raised first-attempt tool accuracy on unseen tasks from **46%** (semantic baseline) and **90%** (prior) to **100%** across 5 seeds, with ablations and 95% confidence intervals.
* Built an **evaluation harness** of procedurally generated tasks with ground-truth checkers that gates CI; it exposed two **reward-hacking** behaviours and a train/test leakage bug, all fixed with regression tests; the agent reaches **100%** end-to-end success on 36 held-out goals across 6 categories.
* Implemented **off-policy evaluation** (IPS, SNIPS, direct method, doubly robust) on propensity-logged decisions; DR and SNIPS estimated a new policy's value within 0.05 of ground truth from random logs.
* Integrated optional **LLM reasoning** (Claude via the Anthropic SDK, or local Ollama) for planning, structured tool arguments, code generation with error-driven self-repair, and cited answer synthesis, with deterministic fallbacks and prompt-injection delimiting; exposed the system as an **MCP server**.

## Thirty-second pitch

"Darkrai is an agent runtime where every answer is backed by a verified tool
result. A planner breaks the goal into a task graph; a contextual bandit picks
a tool for each task and learns from verified outcomes; an independent
evaluator checks the evidence; failures trigger replanning. I measured the
learning properly — disjoint test tasks, five seeds, confidence intervals,
ablations — and the harness itself caught the agent reward-hacking twice,
which I fixed in the evaluator."

## Demo script (5 minutes)

1. **Run page:** "Compute 72 times 6, then add 35; find the median of 31, 12, 18, 7, 24". Show the two-node plan, then click each node: the policy's probabilities, why tools were excluded, the exact input, the verification checks.
2. **Documents:** upload `examples/documents/northwind_employee_handbook.md`; ask "How many days of paid annual leave do employees get?" and show the cited passage.
3. **Data:** upload `examples/datasets/sales.csv`; ask "What is the total revenue by region in the sales dataset?" and show the generated Python.
4. **Safety:** run "Calculate 2400 * 0.18 and save a report of the result"; the run pauses for approval. Approve it.
5. **Recovery:** enable *Failure injection* and rerun a math goal; show the replan and that the injected failure did not train the policy.
6. **Learning page:** walk through the curves, the ablation, and the OPE card.

## Likely interview questions

**Why not LangChain or LangGraph?** I needed every seam — tool choice, argument construction, verification, recovery — to be explicit, testable, and logged with probabilities. A framework would have hidden exactly the parts I wanted to measure. The cost is more code to maintain.

**How do you know the policy learned and didn't memorize?** Train and test tasks are generated separately with disjoint prompts (enforced by a test after I found leakage), results are averaged over five seeds with confidence intervals, and ablations isolate each feature: with embeddings only it still improves from 46% to 86%.

**What is the propensity for, and why did IPS do badly?** It is the probability the logging policy gave the chosen action; dividing by it reweights logged rewards to estimate another policy's value. With six tools and a deterministic target, only about one log in six matches, so the effective sample size was about 4 and IPS has high variance; SNIPS normalizes the weights and DR subtracts a reward model, which is why they were far closer.

**What was the reward hacking?** The report writer always "succeeds" if it writes bytes, so the policy learned to answer "then double it" with a saved report. Retrieval always returns some passage, so it also learned to answer dataset questions with an irrelevant handbook paragraph. Both were rewarded because the evaluator checked the tool did its job, not that the task's intent was met. The fixes are intent and relevance checks (a measured similarity threshold plus lexical overlap), each with a regression test.

**What happens if the server crashes mid-tool-call?** The tool intent is written before execution. On resume, an action with a recorded result is reused; one without a result is marked *unknown* and not replayed, because it may have had a side effect.

**How do you defend against prompt injection?** Tool output reaches an LLM only inside untrusted-data delimiters with an instruction never to follow it, spoofed delimiters are neutralized, injection phrasing is flagged, side-effecting tools need human approval, and network fetching blocks private addresses. None of this is perfect, which is why the approval gate exists.

**What would you do next?** Benchmark the LLM path against a live model with cost tracking; move the Python sandbox into a container; grow the task suite with human-written questions; and compare LinUCB against Thompson sampling under exploration.

## What not to claim

* That the LLM path is benchmarked — it is tested with fakes only.
* That results generalize beyond the generated suite and two sample documents.
* That the sandbox is hardened against hostile code.
* That the fine-tuned goal parser works — it did not, and the registry says so.
