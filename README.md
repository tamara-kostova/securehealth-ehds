# SecureHealth Data Access Platform

A reference implementation of an EHDS (European Health Data Space) Chapter IV-compliant platform for secondary use of health data, with an LLM-assisted prompt interface validated against the OMOP CDM v5.4 standard.

## Architecture

Five backend services built in phases, plus a unified Next.js frontend:

| Phase | Service | Port | Description |
|-------|---------|------|-------------|
| 1 | `discovery_api` | 8003 | Public catalogue and concept search (FastAPI) |
| 2 | `permit_service` | 8002 | Data access permit workflow - EHDS Articles 67-68 (FastAPI) |
| 3 | `spe_provisioner` | 8004 | Permit-scoped JupyterLab environments (Docker) |
| 4 | `output_airlock` | 8005 | Disclosure checking before results leave the SPE (FastAPI) |
| 5 | `llm_gateway` | 8006 | LLM-assisted research assistant and in-SPE copilot (FastAPI) |
| - | `web` | 3001 | Unified Next.js 14 frontend (TypeScript + Tailwind) |

![Architecture: permit → SPE → airlock, with the LLM gateway outside the patient-level data boundary](docs/figures/architecture.png)

Only the database and the SPE read patient rows. The LLM gateway stays outside that boundary: the discovery assistant calls aggregate-only tools, and the SPE copilot returns code that runs inside the SPE. Outputs leave only through the airlock. The SPE reaches Postgres over an internal Docker network, but outbound internet from the SPE container is not blocked yet.

See [docs/architecture.md](docs/architecture.md) for the data flow, design decisions and schema layout, and [docs/ehds_mapping.md](docs/ehds_mapping.md) for the EHDS Article → implementation mapping.

## Stack

- Python 3.11+, FastAPI, SQLAlchemy, Pydantic
- Next.js 14, TypeScript, Tailwind CSS (unified web frontend)
- PostgreSQL 16, Docker
- LLM: Anthropic Claude / OpenAI / Ollama (configured via `LLM_PROVIDER` env var)
- Data: synthetic OMOP CDM v5.4 (Eunomia/Synthea) + ATHENA real vocabulary

## Quick Start (Docker Compose)

This is the recommended path. An alternative host-process path (`make start`, launches each service with `uvicorn`/`streamlit` directly instead of in containers) also exists via the `Makefile` - mainly useful if you need the standalone Streamlit UIs (applicant/reviewer/airlock) instead of the unified frontend.

### 1. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set at minimum:

```
POSTGRES_PASSWORD=<choose a password>
REVIEWER_PASSWORD=<choose a password for the reviewer UI>
PROJECTION_SALT=<random string used to pseudonymise person_id>

# LLM provider - pick one:
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
# or
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
# or (local, no API key needed)
LLM_PROVIDER=ollama
```

### 2. Start all services

```bash
docker compose up -d
```

This starts Postgres, all five backend APIs, and the Next.js frontend. The frontend is available at **http://localhost:3001**.

### 3. Load data (first run only)

```bash
# Generate and load synthetic OMOP data
python sql/synthea_to_omop.py --csv synthea/output/csv/

# Load ATHENA vocabulary (download from athena.ohdsi.org, unzip to synthea/vocab/)
python sql/load_vocab.py --vocab synthea/vocab/
python sql/load_vocab.py --remap
```

### 4. (Optional) Local Ollama LLM

```bash
docker compose --profile ollama up -d ollama
ollama pull llama3.2
# set LLM_PROVIDER=ollama in .env
```

### Useful commands

```bash
docker compose logs -f              # tail all logs
docker compose logs -f permit_service  # tail one service
docker compose down                 # stop everything
docker compose up -d --build        # rebuild images and restart
```

## Airlock Workflow

Output candidates from an SPE are checked automatically (small-cell suppression, ID-column heuristics), then approved or rejected by a human reviewer. There's no dedicated web UI for this yet - use the API directly:

```bash
# Submit a candidate output for release
curl -s -X POST http://localhost:8005/submissions \
  -F "permit_id=PERMIT-001" \
  -F "file=@output.csv" \
  -F "justification=Summary statistics for publication"

# Approve (requires REVIEWER_PASSWORD from .env)
curl -s -X POST http://localhost:8005/submissions/<submission_id>/approve \
  -H "Content-Type: application/json" \
  -d '{"password": "<REVIEWER_PASSWORD>"}'

# Reject
curl -s -X POST http://localhost:8005/submissions/<submission_id>/reject \
  -H "Content-Type: application/json" \
  -d '{"password": "<REVIEWER_PASSWORD>"}'
```

Submissions that fail the automated checks cannot be approved regardless of reviewer input.

## Skill Synthesis (Mode B copilot)

The in-SPE copilot can run on a small model (for example a local Ollama model) and get help from a more capable one. When the small model's code is unusable, or fails when the researcher runs it, the model set by `SKILL_SYNTH_PROVIDER` writes a reusable helper function, a *skill*. The small model then answers again with that function available.

How a skill is handled:

1. **Static check.** A new skill must be one function that only reads data and aggregates it. Imports outside a short allowlist, file or network access, `eval`/`exec`, export methods such as `to_csv`, write statements in SQL, and `SELECT` without aggregation or `LIMIT` are refused (`apps/llm_gateway/skill_safety.py`). A refused skill is logged and never stored.
2. **Candidate.** A skill that passes is stored as `candidate` and used for the request that triggered it. An existing skill is never overwritten.
3. **Validation in the SPE.** `run_assistant()` in the notebook runs the generated code against the permit's views and reports the outcome. The first successful run makes the skill `validated`; a failed run makes it `rejected`.
4. **Review (optional).** A reviewer can approve or reject a skill. With `SKILL_REQUIRE_APPROVAL=true`, only approved skills are reused.
5. **Reuse.** A validated or approved skill that matches a new question is given to the small model up front. Matching uses embeddings when `EMBEDDING_PROVIDER` is set, and keyword overlap otherwise.

In a notebook:

```python
result = run_assistant("Count conditions per year")   # ask, run, retry once on error
reply = ask_assistant("Count conditions per year")    # ask only, nothing is run
```

Reviewing skills:

```bash
curl -s "http://localhost:8006/skills?status=validated"
curl -s -X POST http://localhost:8006/skills/<id>/approve \
  -H "Content-Type: application/json" \
  -d '{"password": "<REVIEWER_PASSWORD>", "reviewer": "<name>"}'
```

### Measuring whether skills help

`evaluation/skill_eval.py` runs 30 analysis questions (`evaluation/questions.json`) three times on the same permit: with skills off, with skills on, and a second pass with skills on that reuses what the first pass stored. A question counts as solved when the generated code runs without an error and returns no person identifier. A solved question is then checked for correctness against `reference_sql` in `questions.json`, run as the permit's own user on the same views (`evaluation/correctness.py`). The answer may be a variable the code defined (a DataFrame, a Series or a single value; column names, column order and row order do not matter) or, for answers of up to three values, the code's printed output. Ties at a top-N cut-off are accepted either way. Run it with the permit's own database user, where a notebook would run:

```bash
PERMIT_ID=<id> DATABASE_URL=<SPE user URL> LLM_GATEWAY_URL=http://localhost:8006 \
  python -m evaluation.skill_eval --out evaluation/results
```

It writes per-question rows (`ok`, `correct`, `match_source`, attempts, skill use) and a summary with solved and correct rates, first-attempt counts, Wilson intervals and paired McNemar tests.

## OHDSI Tools Under a Permit

A pseudonymized permit also gets its data shaped as the OMOP CDM, so standard OHDSI packages run inside the SPE without modification:

| Schema | Contents | Access |
|---|---|---|
| `permit_<id>` | The simple views `conditions`, `drugs`, `measurements` (used by the copilot) | read |
| `permit_<id>_cdm` | `person`, `observation_period`, `condition_occurrence`, `drug_exposure`, `measurement` and the vocabulary tables, limited to the permit's domains, persons, concepts and time window | read |
| `permit_<id>_results` | Empty; for cohort tables and other intermediate results | read and write |

In the CDM views `person_id` is an integer pseudonym derived from the same salted hash as the text `pseudo_id`, and month/day of birth, location, provider, visit and source-value columns are NULL. `observation_period` is derived from the permitted events only. Anonymized permits have no CDM schema, because OHDSI tools need to link a person's records.

Build the SPE image that contains R and the OHDSI packages (DatabaseConnector, SqlRender, CirceR, CohortGenerator), and tell the provisioner to use it:

```bash
make build-spe-ohdsi
# in .env
SPE_IMAGE=system-b-spe-ohdsi:latest
```

In an R notebook in the SPE, generate a cohort from a definition exported from ATLAS (a Circe JSON expression; `examples/ohdsi/cohort_condition.json` is a small one):

```r
cohort <- spe_generate_cohort("cohort_condition.json", cohort_id = 1, name = "Viral sinusitis")
spe_cohort_counts()
```

`spe_connect()` returns a DatabaseConnector connection, and `spe_cdm_schema()` / `spe_results_schema()` give the schema names to pass to any other OHDSI package. Cohort counts are aggregates, but like every other output they leave the SPE only through the airlock.

## Web Frontend Routes

| Route | Description |
|-------|-------------|
| `/` | Home - platform overview |
| `/datasets` | Browse available OMOP datasets |
| `/concepts` | Search OMOP vocabulary concepts with suppressed counts |
| `/apply` | Submit a data access application (EHDS Article 67) |
| `/my-applications` | Track your own permit applications |
| `/register` | Public register of granted permits (EHDS Article 68) |
| `/spe` | Launch and manage SPE (JupyterLab) environments |
| `/chat` | LLM discovery assistant (Mode A - no permit required) |
| `/review` | Reviewer dashboard - start review, grant, refuse |

The web app proxies all API calls through Next.js rewrites (`/api/discovery/*` → port 8003, `/api/permits/*` → 8002, `/api/llm/*` → 8006, `/api/spe/*` → 8004).

## Local Development (without Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Start Postgres only
docker compose up -d postgres

# Run individual services from project root
uvicorn apps.discovery_api.main:app --reload --port 8003
uvicorn apps.permit_service.main:app --reload --port 8002

# Frontend
cd apps/web && npm install && npm run dev
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `POSTGRES_PASSWORD` | Yes | PostgreSQL password (used by all services) |
| `REVIEWER_PASSWORD` | Yes | Password for the reviewer UI |
| `PROJECTION_SALT` | Yes | Random string for pseudonymising `person_id` |
| `LLM_PROVIDER` | Yes | `anthropic`, `openai`, or `ollama` |
| `ANTHROPIC_API_KEY` | If using Anthropic | Anthropic API key |
| `OPENAI_API_KEY` | If using OpenAI | OpenAI API key |

Additional optional variables (service URLs, model names, `INTERNAL_API_KEY`, etc.) have working defaults and are documented directly in `.env.example`.

## Data

Uses synthetic patient data only - no real health records.

### OMOP clinical data (Synthea)

```bash
python sql/synthea_to_omop.py --csv synthea/output/csv/
```

### ATHENA vocabulary (real OMOP vocab)

Download vocabulary files from [athena.ohdsi.org](https://athena.ohdsi.org), unzip to `synthea/vocab/`, then:

```bash
python sql/load_vocab.py --vocab synthea/vocab/
python sql/load_vocab.py --remap   # fix concept_ids in clinical tables
```

The `--remap` step maps the SNOMED, RxNorm and LOINC codes stored by the Synthea ETL to OMOP standard concept IDs, following ATHENA's "Maps to" relationship for codes that are not standard themselves. A code with no standard concept becomes 0. Run it once after the vocabulary load; it refuses to run twice.

The vocabulary load uses PostgreSQL `COPY` and takes a few minutes for a standard bundle. Once ATHENA is loaded, re-running `synthea_to_omop.py` reloads the clinical tables and leaves the vocabulary in place; run `--remap` again afterwards.

## Tests

```bash
pytest tests/ -v
```

Key test files for thesis evaluation:

| File | What it proves |
|------|---------------|
| `test_suppression.py` | Small-cell suppression cannot be bypassed |
| `test_counts_endpoint.py` | Suppression is enforced at the API layer, not just in the function |
| `test_state_machine.py` | Only legal permit transitions are allowed; every transition is audited |
| `test_airlock_checks.py` | Airlock catches exfiltration attempts; blocked submissions cannot be approved |
| `test_llm_guardrails.py` | PII in prompt is rejected; concept IDs must come from tools |
| `test_projection.py` | Patient subquery is scoped to permitted domains; the CDM-shaped views apply the same filters and hide identifiers; the user can write only to the results schema; teardown drops every schema and the user |
| `test_skill_synthesis.py` | A failing primary model escalates to skill synthesis; stored skills are reused |
| `test_skill_pipeline.py` | Unsafe skills are refused; skills are validated by a real run before reuse; the notebook helper and the evaluation harness work |

## EHDS Compliance

See `docs/ehds_mapping.md` for the full Article → implementation mapping.

![Repo Card](https://gh-card.dev/repos/tamara-kostova/securehealth-ehds.svg)
