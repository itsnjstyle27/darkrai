# Darkrai

**A plan-and-execute agent runtime that verifies every answer and learns which tool to use from experience.**

Darkrai turns a natural-language goal into a dependency graph of tasks, chooses a
tool for each task with a contextual-bandit policy, executes it inside safety
boundaries, has an independent evaluator verify the result, replans on failure,
and composes a final answer that cites the verified results. Every decision is
logged with its probability, so the policy's learning can be measured and new
policies can be evaluated offline.

It runs fully offline with deterministic components, and can optionally use an
LLM (Claude through the Anthropic SDK, or a local model through Ollama) for
planning, tool arguments, code generation with self-repair, and answers.

![A run: a dataset question, a document question, and an approval-gated report, each verified](docs/assets/screenshots/run-answer.png)

## Results

All numbers below are measured by scripts in `experiments/` and stored in
`experiments/reports/`. Success is judged by ground-truth checkers, never by
the agent itself. Methodology and caveats: [docs/EVALUATION.md](docs/EVALUATION.md).

![Learning curves](docs/assets/learning_curve.svg)

**Tool policy learning** (`experiments/learning_curve.py`, 5 seeds, 55 training
and 39 disjoint test tasks per seed, first-attempt accuracy on test tasks):

| Policy | Before training | After training (95% CI) |
|---|---|---|
| Random | 11.3% | 20.5% (14.1–26.9%) |
| Semantic similarity (zero-shot) | 46.2% | 46.2% |
| Legacy heuristic + memory | 33.9% | 65.6% (37.1–94.2%) |
| Contextual bandit, embeddings only (ablation) | 46.2% | 86.2% (82.5–89.8%) |
| **Contextual bandit (default)** | **89.7%** | **100.0%** (100–100%) |

**End-to-end agent** (`experiments/e2e_harness.py`, 36 generated goals across
arithmetic, list statistics, sequences, CSV-dataset questions, document
questions, and multi-step goals): **100% task success** with a fresh policy and
after 30 training goals, with no false successes and 97.2% first-attempt
success. Median latency is 0.35–0.5 s per goal on a laptop CPU, depending on
machine load; most of it is starting the sandboxed Python process.

**Hand-written prompts.** These are free-form prompts the argument templates
were not written against, including requests the agent should decline. Each set
was committed to git before its first run. A *false success* is a goal the agent
reported as fully verified although the answer was wrong.

| Prompts | Code measured | Blind | Success | False success |
|---|---|---|---|---|
| Set 1 (41) | Before fixes | yes | 51.2% | 31.7% |
| Set 2 (41) | Before fixes (control) | yes | 65.8% | 24.4% |
| Set 2 (41) | After fixes | yes | **82.9%** | **2.4%** |
| Set 1 / Set 2 | Current, tuned after seeing them | no | 80.5% / 92.7% | 0% / 0% |

The generated suite had hidden a serious problem. On free phrasing, the agent
often answered a different question than the one asked, and still reported
success:
* it dropped qualifiers such as "from the North region";
* it ignored "then …" steps;
* it accepted on-topic passages that did not answer the question.

The fix is a rule, not per-prompt patches. A template must account for every
number, column, and step in the request, or decline. Retrieved passages now pass
a calibrated answerability check. Every remaining failure on these sets is an
honest one, mostly word problems ("7 notebooks at 45 rupees each"), which is
what the optional LLM mode is for.

**Off-policy evaluation:** from uniformly random logs, doubly-robust and
self-normalized IPS estimate the trained policy's value within 0.04–0.05 of
its true value (0.986); plain IPS is off by 0.29. With only about 4 effective
samples per seed these estimates illustrate the method rather than measure it
precisely.

The evaluation harness also found:
* two reward-hacking behaviours: answering follow-up steps by saving reports, and accepting irrelevant retrieved passages;
* a train/test leakage bug in the first version of the experiment.

All of these are fixed and covered by regression tests.

## Screenshots

| Human approval before a side effect | Evaluation: blind vs. tuned results |
|---|---|
| ![Approval gate](docs/assets/screenshots/run-approval.png) | ![Evaluation page](docs/assets/screenshots/evaluation.png) |
| **Learning curves with 95% CIs** | **Documents, datasets, and retrieval** |
| ![Learning page](docs/assets/screenshots/learning.png) | ![Documents and data page](docs/assets/screenshots/data.png) |

## What it can do

* **Plan** goals into a task DAG; dependent steps receive upstream results ("calculate 100 + 200; then double it").
* **Use six tools:** calculator (plain-English arithmetic), sandboxed Python (with uploaded CSV datasets), document search over uploaded `.txt/.md/.pdf` files with cited passages, web search (Wikipedia or Tavily), SSRF-protected page fetching, and a report writer that requires human approval.
* **Verify** every attempt with an evidence-based evaluator; replan with a different tool on task-specific failures and retry the same tool on transient ones.
* **Learn** tool choice with a LinUCB contextual bandit whose posterior updates from verified outcomes; log propensities for off-policy evaluation.
* **Recover** from crashes using durable checkpoints and an action ledger that never replays an action whose outcome is unknown.
* **Pause, resume, cancel, approve, and rate** runs from the dashboard or API; stream live events over WebSocket.
* **Serve MCP** so Claude Desktop, Cursor, or any MCP client can run goals and tools.

## Quick start (local)

Requires Python 3.11+ and Node 20+.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
uvicorn backend.api.main:app --reload
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173, upload the sample files from `examples/` on the
**Documents & data** page, and try the example goals on the **Run** page.
Interactive API docs are at http://localhost:8000/docs.

## Docker

```bash
docker compose up --build
```

This starts PostgreSQL with pgvector, the API (migrations run on start), and
the dashboard behind nginx at http://localhost:8080. Add `--profile llm` to
also start Ollama.

Locally, the app creates its SQLite tables on first start. For a PostgreSQL
deployment, apply the schema with Alembic before starting the API
(`DATABASE_URL=... alembic upgrade head`); schema changes ship as new revisions
and a test fails if the models drift from the migrations.

## Configuration

Everything is optional; see `.env.example` for the full list.

| Variable | Effect |
|---|---|
| `DARKRAI_LLM_PROVIDER` | `none` (default), `ollama`, or `anthropic` |
| `DARKRAI_LLM_MODEL` | e.g. `qwen2.5:7b-instruct`; Anthropic default is `claude-opus-5-5` |
| `DARKRAI_TOOL_PERMISSIONS` | grants: `network`, `documents:read`, `workspace:write` (default all) |
| `DARKRAI_APPROVAL_POLICY` | `manual` (default), `auto`, or `deny` for side-effecting tools |
| `DARKRAI_POLICY` | `bandit` (default) or `heuristic` |
| `DARKRAI_API_KEY` | require `X-API-Key` on every API request |
| `DATABASE_URL`, `VECTOR_DATABASE_URL` | PostgreSQL / pgvector instead of SQLite and local JSON |
| `DARKRAI_HTTP_USER_AGENT`, `TAVILY_API_KEY` | web search settings (Wikimedia requires contact details in the User-Agent) |

## Use it from Claude Desktop (MCP)

```json
{
  "mcpServers": {
    "darkrai": {
      "command": "C:/path/to/DarkrAI/venv/Scripts/python.exe",
      "args": ["-m", "backend.mcp_server"],
      "cwd": "C:/path/to/DarkrAI"
    }
  }
}
```

Tools: `run_goal`, `calculate`, `run_python`, `search_documents`,
`list_datasets`. Side-effecting tools are denied over MCP unless
`DARKRAI_MCP_APPROVAL_POLICY=auto`.

## Reproduce the results

```powershell
pytest -m "not slow"                       # 151 fast tests (6 more load flan-t5)
python experiments/learning_curve.py       # ~7 min on a laptop CPU
python experiments/e2e_harness.py          # ~1 min; add --online for web tasks
python experiments/e2e_harness.py --suite handwritten                                              # set 1
python experiments/e2e_harness.py --suite handwritten --tasks experiments/tasks/handwritten_v2.json  # set 2
cd frontend; npm test                      # frontend unit tests (Node's built-in runner)
```

`scripts/capture_screenshots.py` regenerates the screenshots with headless Edge
or Chrome.

CI runs:
* backend: ruff lint and format checks, mypy, the tests with coverage, and a smoke run of the end-to-end harness as a regression gate;
* frontend: lint, unit tests, type check, and build.

## Project layout

```
backend/
  agent/        runtime, planner, replanner, executor, argument builder, state
  api/          FastAPI routers, schemas, auth and rate limiting
  database/     SQLAlchemy models, repository, Alembic migrations
  documents/    document and dataset store (chunking, embeddings)
  llm/          providers, structured generation, planner, codegen, guardrails
  tools/        calculator, Python sandbox, web, documents, report writer
  mcp_server.py MCP server
ml/
  policy/       contextual bandit and off-policy evaluation
  evaluator/    evidence-based evaluator (+ optional seq2seq checkpoint)
  goal_model/, planner_model/, training/   fine-tuning pipeline and registry
experiments/    task suite, learning curves, end-to-end harness, reports
frontend/       React + TypeScript dashboard
docs/           architecture, audit and roadmap, portfolio notes
```

## Honest limitations

* Without an LLM, tool inputs come from a rule-based compiler and vetted templates. Word problems and phrasings outside them fail explicitly rather than guessing (7–20% of the hand-written prompts).
* The LLM integrations are exercised by tests with fake providers; they have not been benchmarked against a live model in this repository. The hand-written sets are ready for that (`--llm`).
* Wikipedia search needs a User-Agent with your contact details; otherwise use Tavily.
* The Python sandbox is process-level isolation, suitable for a local demo, not for hostile multi-tenant code.
* Results come from generated tasks and 82 hand-written prompts, all written by the author of the rules, about two sample documents and two CSV files. They show the mechanisms work, that learning helps, and that the false-success fixes held on unseen prompts. They are not a broad benchmark.
* The fine-tuned flan-t5 goal parser never produced valid JSON on held-out data and is not used by default; its failed runs remain in the model registry.

More detail: [architecture](docs/ARCHITECTURE.md) · [evaluation](docs/EVALUATION.md) · [audit and roadmap](docs/AUDIT_AND_ROADMAP.md) · [portfolio notes](docs/PORTFOLIO.md)
