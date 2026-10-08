# Darkrai — ML Agent Runtime

Darkrai is a local agent prototype for structured goal parsing, dependency-aware task execution, tool selection, evaluation, memory, and failure recovery. The current demo deliberately supports a small tool set so its behavior can be inspected.

## What runs today

- A FastAPI service accepts goals, streams events over WebSocket, and stores checkpoints, ordered events, and normalized task/action/observation/evaluation/reward/strategy records. Local runs use SQLite; Compose connects the runtime to PostgreSQL.
- A React dashboard shows a live task trace, tool-selection metadata, reward history, memory search, reliability data, and measured benchmark reports.
- The selector combines sentence-embedding similarity with historical reward and retrieved semantic memories.
- Tool inputs come from a deterministic argument builder: a natural-language arithmetic compiler for the calculator ("72 times 6, then add 35" → `(72 * 6) + 35`) and vetted program templates for list statistics, filtering, sorting, primes, Fibonacci, and factorials. When no input can be derived, the attempt fails with an explicit reason instead of running a guessed input, so unsupported goals (for example web research) end as honest failures.
- Without fine-tuned checkpoints, goal parsing, planning, and evaluation use rule-based components (`ml/*/rule_based.py`). Base flan-t5 cannot emit JSON braces, so loading it by default only added latency before every call fell back. Set `DARKRAI_GOAL_MODEL_PATH`, `DARKRAI_PLANNER_MODEL_PATH`, or `DARKRAI_EVALUATOR_MODEL_PATH` to use a trained checkpoint; every event records which component (`model`, `model_fallback`, `rule_based`) produced it.
- The planner splits goals at explicit step boundaries and links a step that refers back ("then double it") to its predecessor; the dependent step receives the upstream result.
- Failure-injection attempts are excluded from replay, memory, and reliability profiles so the demo switch cannot bias later decisions. Each completed run is stored as an episodic memory entry.
- Tool arguments and outputs are checked against their declared JSON schemas, and tool results are normalized into typed observations with validation evidence.
- Goal parsing has a real Hugging Face seq2seq fine-tuning path, separate 50–100 example holdout support, strict/raw versus normalized schema metrics, and source-grounded field recovery. The latest candidate, `v1.5.0`, produced raw valid schema output for 0 of 9 held-out prompts and reached 8.33% exact field accuracy. It remains experimental and is loaded only when `DARKRAI_GOAL_MODEL_PATH` is set.
- Planner and evaluator fine-tuning now share a deterministic train/validation/holdout pipeline and can load registered checkpoints through `DARKRAI_PLANNER_MODEL_PATH` and `DARKRAI_EVALUATOR_MODEL_PATH`. They still need reviewed labeled datasets and measured candidate runs before promotion.
- The Python tool uses an import allowlist, output cap, wall-clock timeout, and CPU/memory limits (POSIX resource limits and Windows Job Objects). It remains a local-demo boundary without filesystem/network namespace isolation; do not treat it as a hardened hostile-code sandbox.
- Pause, resume, and cancellation requests reach the active runtime. Checkpoints and ordered events survive API restarts; unresolved tool intents are reconciled from the action ledger. If an action may have run but has no saved result, recovery records an unknown outcome and suppresses replay to avoid silently repeating a side effect.
- PostgreSQL stores normalized action history and the model registry in the Compose deployment; pgvector stores semantic and strategy embeddings. Local runs retain SQLite and JSON-file defaults unless connection URLs are configured.
- Learning dashboard metrics now come from durable reward records and include daily reward and experience-volume trends.

## Run locally

All runtime state (SQLite database, memory, replay, reliability profiles, snapshots) lives under `data/`, or under `DARKRAI_DATA_DIR` when set. Tests set it to a temporary directory automatically.

Backend, from the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.api.main:app --reload
```

Frontend, in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

By default, the frontend expects the API at `http://localhost:8000/api/v1`. Set `VITE_API_BASE_URL` before starting Vite to use a different API address.

## Fine-tune the goal parser

The trainer validates the dataset, makes deterministic train/validation/test splits, performs actual teacher-forced optimization, keeps the checkpoint with the lowest validation loss, measures exact and per-field accuracy on the held-out split, and records the run in the lightweight model registry.

```powershell
python -m ml.training.pipeline --epochs 40 --seed 42 --version v1.5.0
```

The default model is `google/flan-t5-small`; Transformers downloads it if it is not already cached. Point the runtime at the resulting checkpoint in the same PowerShell session before starting the API:

```powershell
$env:DARKRAI_GOAL_MODEL_PATH = 'ml/models/checkpoints/goal_model_v1.5.0'
uvicorn backend.api.main:app --reload
```

Inspect held-out metrics in `ml/models/registry.json` before loading any candidate. The latest `v1.5.0` run trained for 40 epochs on 42 examples, selected its best checkpoint at epoch 40 (validation loss 1.4328), and reduced unknown target tokens to zero. On the fixed 9-example test split, it still produced no raw valid JSON and no schema-valid outputs. Guarded recovery grounded 26 of 36 fields and exact field accuracy rose to 8.33%, but there were no exact four-field matches. For promotion evaluation, pass a separate independent corpus of 50–100 examples with `--heldout`; the trainer rejects overlaps with training/validation prompts. The fallback preserves the original user request when a generated field cannot be grounded in that request. Leave `DARKRAI_GOAL_MODEL_PATH` unset unless explicitly experimenting with a checkpoint.

Planner and evaluator training use `ml.training.structured_pipeline`. Prepare a labeled JSON dataset for the requested stage and run, for example:

```powershell
python -m ml.training.structured_pipeline --stage planner --dataset ml/datasets/planner_examples.json --version v1.0.0
python -m ml.training.structured_pipeline --stage evaluator --dataset ml/datasets/evaluator_examples.json --version v1.0.0
```

Planner rows contain `goal_objective` and a `tasks` array. Evaluator rows contain task/action/observation inputs and labeled success, quality, completion, and failure fields. Each run hashes its dataset, uses deterministic splits and training, selects the best validation-loss checkpoint, and records held-out JSON/schema and exact-match metrics. There are no reviewed planner/evaluator training datasets in the repository yet, so no model candidates are claimed.

## Run the baseline-vs-learned experiment

```powershell
python experiments/benchmark.py
```

The experiment executes the labeled training examples with the real registered tools, records the resulting observations and rewards, then evaluates zero-shot and experience-backed policies on a separate frozen task set. Evaluation tasks are not added to replay or memory. Success requires the expected tool, a successful observation, and a matching expected output. The report includes the config hash, probability distributions, measured outputs, summary statistics, and per-task changes; the dashboard reads `experiments/benchmark_report.json` from the API.

The checked-in report records a completed run with seed 42, three deterministic trials, six executed training examples, and seven frozen evaluation tasks across the calculator and Python tools. In that run, top-tool accuracy and end-to-end task success rose from 57.14% to 100%; average decision-plus-execution time rose from about 44 ms to 104 ms. All three trials used the same small task set, so the zero accuracy variance is not evidence of generalization. Selector retrieval settings were tuned against `experiments/development_config.json`; the report uses different task IDs and input values, and `experiments/development_report.json` preserves the development run. Treat the result as a reproducible demonstration of experience-backed selection, not an independent or statistically broad benchmark. The JSON report contains the task-level outputs, probabilities, and protocol details.

## Current limits

- Runtime tools are the calculator and restricted Python executor. Natural-language web research is not connected to a browser or search tool.
- Python inputs come only from the template library or a fenced code block in the goal; there is no code-generation model yet. See `docs/AUDIT_AND_ROADMAP.md` for the planned LLM argument generator.
- The historical-reward term in the selector is a global per-tool average, not a contextual estimate. A learned contextual bandit is the next learning upgrade in the roadmap.
- Local runs use JSON vector memory and SQLite. In Compose, `VECTOR_DATABASE_URL` selects pgvector semantic/strategy memory and `DATABASE_URL` selects PostgreSQL task/session persistence.
- Recovery now suppresses replay when a persisted tool intent has no durable result, records the outcome as unknown, and fails that attempt for manual reconciliation. This favors avoiding duplicate side effects and may leave an action unresolved even if it had not actually started. External mutating tools still need tool-level idempotency/transaction support for stronger guarantees.
- Recovery requires the API to restart against the same database. Sessions created before durable checkpoints were added cannot be resumed safely because their execution boundary is unknown.
- Goal-parser training is implemented, but the current small dataset has not produced a usable model candidate. Planner/evaluator pipelines exist but await labeled data and measured runs. Authentication, hardened OS-level filesystem/network isolation, and a broad independent benchmark remain incomplete.
- The model registry records measured training/evaluation runs, including the poor held-out results for current goal-parser candidates; placeholder metrics were removed.

## Docker

Docker Compose connects the frontend and FastAPI backend to PostgreSQL and pgvector; these are the runtime persistence/vector backends in that deployment. Local runtime defaults remain SQLite and JSON memory for development.
