# Darkrai architecture

Darkrai is a plan-and-execute agent runtime. Its design goal is that every
answer is backed by a verified tool result, every decision is explainable and
logged, and tool choice improves from verified experience.

## Components

```mermaid
flowchart LR
    subgraph Clients
        UI[React dashboard]
        MCP[MCP clients<br/>Claude Desktop, Cursor]
        CLI[Experiments / CI]
    end

    subgraph API[FastAPI service]
        R1[agent router<br/>runs, sessions, approvals, stream]
        R2[knowledge router<br/>documents, datasets]
        R3[insights router<br/>policy, learning, tools, system]
    end

    subgraph Runtime[AgentRuntime]
        GP[Goal parser]
        PL[Planner → task DAG]
        POL[Contextual-bandit policy]
        AB[Argument builder]
        EX[Executor<br/>schemas, permissions, sandbox]
        EV[Evaluator]
        RP[Replanner]
        SY[Answer synthesizer]
    end

    subgraph Tools
        T1[calculator]
        T2[python sandbox]
        T3[document_search]
        T4[web_search / web_fetch]
        T5[report_writer<br/>approval required]
    end

    subgraph Stores
        DB[(SQLite / PostgreSQL<br/>event log, sessions, decisions)]
        VEC[(Vector store<br/>memory, document chunks)]
        POLS[(Policy posterior)]
    end

    LLM[[Optional LLM<br/>Claude or Ollama]]

    UI --> API
    MCP --> Runtime
    CLI --> Runtime
    API --> Runtime
    GP --> PL --> POL --> AB --> EX --> EV
    EV -->|fail| RP --> POL
    EV -->|done| SY
    EX --> Tools
    Runtime --> DB
    Runtime --> VEC
    POL <--> POLS
    LLM -.-> GP & PL & AB & SY
```

Everything an LLM does has a deterministic fallback, so the system runs fully
offline and every event records which component actually produced it
(`rule_based`, `llm`, `llm_fallback`, `model`, `model_fallback`).

## Lifecycle of one task attempt

```mermaid
sequenceDiagram
    participant RT as Runtime
    participant P as Policy (LinUCB)
    participant B as Argument builder
    participant H as Human
    participant X as Executor + tool
    participant E as Evaluator
    participant L as Event log

    RT->>P: task + affordances + reliability + planner hint
    P-->>RT: tool, distribution, propensity
    RT->>L: tool_selected (with propensity)
    RT->>B: build input for tool
    B-->>RT: arguments (rules first, LLM fallback) or "cannot build"
    opt tool requires approval
        RT->>L: approval_required
        H-->>RT: approve / reject
    end
    RT->>X: execute (schema + permission checks, sandbox)
    X-->>RT: normalized observation
    opt Python error and LLM available
        RT->>B: repair with error (≤ 2 rounds)
    end
    RT->>E: evaluate observation evidence
    E-->>RT: verdict + checks
    RT->>P: update posterior with verified reward
    RT->>L: task_evaluated, policy_updated, task_resolved
```

## Key design decisions

| Decision | Why |
|---|---|
| Custom runtime, not an agent framework | Every step (selection, arguments, verification, recovery) must be inspectable, testable, and logged; frameworks hide those seams. |
| Durable event log as the source of truth | The dashboard, restart recovery, normalized tables, and off-policy evaluation are all projections of one ordered log. |
| Tool intent is recorded before execution | After a crash, an action with no recorded result is marked *unknown* and never replayed, so side effects are not duplicated. |
| Contextual bandit with an informative prior | Starts as good as the zero-shot heuristic, then learns from verified outcomes; Bayesian ridge regression is cheap, data-efficient, and has calibrated uncertainty for exploration. |
| Affordance features and feasibility masking | The policy knows whether a valid input can be built for each tool; without an LLM, infeasible tools are never tried. |
| Propensity logging | Recording the probability of each choice enables IPS/SNIPS/DM/DR evaluation of new policies from old logs. |
| Evidence-based evaluator separate from the actor | A tool reporting "success" is not enough: outputs must pass type, relevance, and intent checks. Two reward-hacking cases found by the harness are encoded as checks. Retrieved passages must pass a calibrated answerability check (passage similarity, best-sentence similarity, question-term coverage; `backend/documents/relevance.py`). |
| Rules first, LLM second for arguments | Deterministic inputs are exact, free, and testable; the LLM covers what rules cannot. The report writer is the exception (prose benefits most). |
| Account for the whole request, or decline | Each template must use every number, named column, and follow-up step in its task; otherwise it returns no input and the failure is honest. This removed the false successes that hand-written prompts exposed (see [EVALUATION.md](EVALUATION.md)). |
| Deny-by-default side effects | Side-effecting tools need explicit approval in the UI; MCP and CI deny or auto-approve explicitly by configuration. |

## Data model

The relational schema (managed by Alembic) stores sessions, checkpoints, the
ordered event log, normalized tasks/actions/observations/evaluations,
experiences, strategies, policy decisions (with propensities and rewards),
documents, and model versions. Embeddings live in a JSON vector store locally
or in pgvector in Docker.

## Safety model

* **Inputs:** every tool declares a JSON schema; arguments are validated before execution.
* **Permissions:** tools declare `network`, `documents:read`, or `workspace:write`; the executor enforces the deployment's grants (`DARKRAI_TOOL_PERMISSIONS`).
* **Sandbox:** Python runs in a separate process with an AST allowlist, restricted builtins, no files or network, CPU/memory limits (Job Objects on Windows, rlimits on POSIX), a wall-clock timeout, and capped output.
* **Network:** `web_fetch` blocks private, loopback, and link-local targets (re-checked on every redirect), limits size and content type, and flags prompt-injection phrasing.
* **Prompt injection:** tool output reaches an LLM only inside `<untrusted_data>` delimiters with an instruction never to follow it; delimiter spoofing is neutralized.
* **Approvals:** `report_writer` pauses the run until a human decides; rejections never train the policy.
* **API:** optional API-key auth, rate limiting on run creation, restricted CORS, and security headers.

These layers make the local demo safe to operate; they are not a substitute
for container- or VM-level isolation when running untrusted code at scale.
