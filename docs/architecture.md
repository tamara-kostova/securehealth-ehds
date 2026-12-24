# System B — Architecture

## Overview

System B implements the EHDS Chapter IV secondary-use workflow as five composable FastAPI microservices, each corresponding to a phase of the permit lifecycle. All services share a Postgres database, a common audit log, and Pydantic models defined in `/shared/`.

## Service Map

| Service | Port | Role |
|---------|------|------|
| Discovery API | 8003 | Public read-only catalogue and concept search |
| Permit Service | 8002 | Permit lifecycle management (EHDS Arts. 67–68) |
| SPE Provisioner | 8004 | Docker container launch and teardown |
| Output Airlock | 8005 | Disclosure control gateway |
| LLM Gateway | 8006 | Natural-language interface (Modes A and B) |

## Data Flow

```
Researcher
  │
  ├─[1]─► Discovery API (public)
  │          Concept search, suppressed counts
  │          ↑ called by LLM Gateway (Mode A)
  │
  ├─[2]─► Permit Service
  │          Application → review → grant
  │          Stores permits in Postgres (permits schema)
  │
  │       [On grant]
  │          │
  ├─[3]─►  SPE Provisioner
  │          Creates permit-scoped Postgres views
  │          Launches JupyterLab container
  │          DB reached over an internal Docker network
  │
  │       [Researcher analyses data in SPE]
  │          │
  ├─[4]─►  Output Airlock
  │          Automated disclosure checks
  │          Human reviewer queue
  │          Approved files available for download
  │
  └─[5]─►  LLM Gateway
             Mode A: calls Discovery API tools only
             Mode B: coding assistant inside SPE
```

## Shared Components

### `shared/audit.py`
`log_event(event_type, actor, resource_id, details)` — the single audit function. Every state transition, container event, notebook save, airlock decision, and LLM tool call writes through this function. All services import it directly.

The `audit.event` table is a hash chain: each row stores a SHA-256 hash of its own content and of the previous row's hash, so a changed, removed or inserted row breaks every later hash. `verify_chain()` (served as `GET /audit/verify` by the permit service) recomputes it. Writers take a Postgres advisory lock so rows are chained in one order. An event logged without a database session is written in a short transaction of its own. The chain cannot show rows removed from the end, or a rewrite of the whole table, unless the head hash is kept somewhere else; each event's stdout log line carries its hash for that.

### `shared/models.py`
Pydantic `Permit` model with `DataScope` sub-model. This is the canonical schema — frozen early and shared across all services.

### `shared/db.py`
SQLAlchemy engine and `get_db()` FastAPI dependency. Single connection pool, single DATABASE_URL.

## Key Design Decisions

### Database-level access control
On permit grant, the SPE Provisioner creates a Postgres schema `permit_<id>` containing views filtered to the permit's concepts, time window, and patient subset. A dedicated user `spe_<id>` has SELECT on this schema only, with `search_path` set so queries need no schema prefix. This enforces data minimisation in the database layer — a bug in application code cannot expose out-of-scope data.

### Single-function disclosure controls
`suppress()` in `shared/suppression.py` is the only implementation of small-cell suppression (`apps/discovery_api/suppression.py` only re-exports it). All count-returning endpoints import and call it. It is never duplicated. Similarly, `run_checks()` in `apps/output_airlock/checks.py` is the only disclosure check entry point.

### Tool-based LLM architecture
The LLM Gateway uses a tool-calling loop: the LLM can only call approved functions (`search_concept`, `estimate_count`, etc.) which call Phase 1 API endpoints. The LLM has no tool that returns row-level data. Concept IDs are only valid when returned by `search_concept` — the LLM cannot fabricate them and have them execute against real data.

### Supervisor mode
For questions that need several results joined, a stronger model plans at most three one-view steps (`/chat/spe/plan`), a domain agent does each step, and the stronger model writes the code that combines them (`/chat/spe/combine`). Step results may be patient-level, so they stay in a separate workspace inside the SPE and are never copied to the notebook; only the combining code's aggregate result is. That code, like all copilot code, may use patient-level tables on the way, but its answer and its printed output are checked, and such tables are thrown away (`spe_startup._refusal`). The supervisor sees view and column names, the small model's code and the type and column names of each step result, never a value (`apps/llm_gateway/supervisor.py`, `spe_startup.run_supervised`).

### Domain agents and skills through MCP
There is one agent per data domain, and the plan's view picks the agent (`apps/llm_gateway/agents.py`). Each step is a fresh conversation that holds the step's task, the domain's view and columns, and the names and shapes of earlier results. The agent finds skills through the MCP server in `skill_mcp.py`: it lists the skills of its domain and loads the one it wants, so the size of the library does not add to every prompt. The gateway fills in the domain, so an agent cannot reach another domain's skills. A skill's domain is worked out from the view it reads (`skills.skill_domain`), not stored. A general skill, one that takes its view and columns as arguments, is offered to the other domains too, with its example call rewritten for their view (`skills.for_domain`). A skill written for a step may return patients; it is marked `returns_patients` and offered to steps only.

### Docker network isolation
Each SPE container is connected to its own `--internal` Docker network, and the Postgres container joins that network under the alias `postgres`, so database traffic never crosses a routed network. The SPE container is attached to that network and to nothing else, so it has no route to the internet and cannot resolve outside names. Two connections still cross the boundary, and both go through a second container per permit (`apps/spe_provisioner/egress_proxy.py`), which is on the internal network and on the default `bridge`: it publishes the JupyterLab port on the host and forwards port 8006 to the LLM gateway. It forwards those two fixed addresses only, and holds no data and no database credentials.

## Postgres Schema Layout

```
postgres (port 5433)
├── cdm schema          — OMOP CDM tables (person, condition_occurrence, …)
├── permits schema      — Permit lifecycle (PermitDB)
├── airlock schema      — Airlock submissions (AirlockSubmissionDB)
├── permit_<id> schema  — Per-permit views (created on grant, dropped on expiry)
│   ├── conditions      view (filtered condition_occurrence)
│   ├── drugs           view (filtered drug_exposure)
│   ├── measurements    view (filtered measurement)
│   ├── visits          view (filtered visit_occurrence: visit type and dates)
│   └── persons         view (sex and year of birth of the permitted patients)
├── permit_<id>_cdm     — CDM-shaped views for OHDSI tools (pseudonymized permits only)
└── permit_<id>_results — the only schema the permit's user can write to
```

## LLM Provider Abstraction

```
LLMProvider (ABC)
├── AnthropicProvider   — Anthropic SDK, native tool-use format
├── OpenAIProvider      — OpenAI SDK
└── LocalProvider       — OpenAI SDK pointed at a local server (Ollama, vLLM, …)
```

All three providers expose the same `chat(messages, tools, system)` interface. Tool definitions are written in Anthropic format; `_to_openai_tool()` converts them for OpenAI and local servers. Switching providers requires only a change to `.env`. The worker and the supervisor can be two local models, on one server or two. Every call goes through `call_model()` in `model_calls.py`, which records its tokens and time.

## Environment Variables

| Variable | Used by | Purpose |
|----------|---------|---------|
| `DATABASE_URL` | All services | Postgres connection string |
| `LLM_PROVIDER` | LLM Gateway | `anthropic` / `openai` / `local` (`ollama` is the same) |
| `ANTHROPIC_API_KEY` | LLM Gateway | Anthropic API key |
| `OLLAMA_MODEL` | LLM Gateway | Ollama model name |
| `LOCAL_BASE_URL`, `LOCAL_API_KEY`, `LOCAL_MODEL`, `LOCAL_EXTRA_BODY` | LLM Gateway | Worker model on any OpenAI-compatible server (default: the `OLLAMA_*` values) |
| `SUPERVISOR_MODEL`, `SUPERVISOR_BASE_URL`, `SUPERVISOR_API_KEY`, `SUPERVISOR_EXTRA_BODY` | LLM Gateway | Local supervisor and skill-writing model (default: the worker) |
| `LLM_CONTEXT_LIMIT` | LLM Gateway | Largest prompt plus reply, in tokens, for a local model |
| `REVIEWER_PASSWORD` | Permit Service, Airlock | Reviewer login |
| `PROJECTION_SALT` | SPE Provisioner | HMAC salt for pseudo-IDs |
| `POSTGRES_CONTAINER_NAME` | SPE Provisioner | Docker container name for Postgres |
| `SPE_IMAGE` | SPE Provisioner | Docker image for JupyterLab SPE |
| `SUPERVISOR_PROVIDER` | LLM Gateway | Model that plans and combines supervised questions (default: `SKILL_SYNTH_PROVIDER`) |
