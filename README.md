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

1. **Static check.** A new skill must be one function that only reads data and aggregates it. Imports outside a short allowlist, file or network access, `eval`/`exec`, export methods such as `to_csv`, write statements in SQL, and `SELECT` without aggregation or `LIMIT` are refused (`apps/llm_gateway/skill_safety.py`). A refused skill is logged and never stored. The one exception to the aggregation rule is a skill written for a step of a supervised question, which may return patients (see *Skills that return patients*).
2. **Candidate.** A skill that passes is stored as `candidate` and used for the request that triggered it. An existing skill is never overwritten.
3. **Validation in the SPE.** `run_assistant()` in the notebook runs the new skill's own example call against the permit's views. If that works the skill becomes `validated`; if not, `rejected`. Later failures are counted against a skill only when the code actually called it, because the small model sometimes ignores the skill and writes its own code. When that happens it is asked once more, only for code that calls the skill.
4. **Review (optional).** A reviewer can approve or reject a skill. With `SKILL_REQUIRE_APPROVAL=true`, only approved skills are reused.
5. **Reuse.** A validated or approved skill that matches a new question is given to the small model up front. Matching uses embeddings when `EMBEDDING_PROVIDER` is set, and keyword overlap otherwise.
6. **Refinement.** When code that used a stored skill fails, the synthesis model revises that skill for the new question. The revision must keep the function name, must pass the static check again, and must still run the example call of the skill it revises. It is stored as a new candidate; once it has run successfully it takes the old skill's place, and the old one is kept with status `superseded` (never deleted or overwritten). A reviewer-approved skill is only replaced when a reviewer approves the revision. `SKILL_REFINE=false` switches this off.

In a notebook:

```python
result = run_assistant("Count conditions per year")   # ask, run, retry once on error
reply = ask_assistant("Count conditions per year")    # ask only, nothing is run
result = run_assistant("How many women born before 1960 had an inpatient visit?",
                       supervise=True)                # split into steps, then combine
```

### Supervisor mode

For a question that needs several results joined, `run_assistant(..., supervise=True)` lets a stronger model coordinate the small one (`docs/figures/domain_agents.svg`):

1. **Plan.** The supervisor (`SUPERVISOR_PROVIDER`, by default the skill-writing model) splits the question into at most three steps, one view each (`POST /chat/spe/plan`). It sees the question and the view and column names only.
2. **Steps.** Each step goes to the agent of its view's domain (conditions, drugs, measurements, visits or persons), with one retry. An agent has a context of its own: it is told of its own view only and looks up its domain's skills itself, through MCP (below). `domain_agents=False` uses the ordinary copilot for the steps instead. A step's result may list patients; it stays in a separate workspace in the SPE as `step1`, `step2`, `step3`.
3. **Combine.** The supervisor writes the code that joins the step variables (`POST /chat/spe/combine`). It is told each variable's type and column names, never a value; column names it cannot recognise as words from the question, the views or the code are hidden, and errors are masked as everywhere else. The code runs in the SPE under the rule for all copilot code: it may use tables with one row per patient on the way, but its answer and anything it prints must be aggregates. Only what this code defines is copied back to the notebook, and never a patient-level table.

A one-step plan, an unusable plan, a failed step or failing combining code falls back to the ordinary copilot on the whole question. Every supervisor call is audit-logged, and `use_skills=False` switches the supervisor off.

### Skills through MCP

The skill library is an MCP server (`apps/llm_gateway/skill_mcp.py`) with two tools: `list_skills(domain)` gives names and one-line descriptions, `load_skill(name, domain)` gives one skill's code and example call. A prompt so holds only the skills an agent asked for. The domain agents connect to it inside the gateway and cannot choose another domain; other MCP clients on the same machine can use `http://localhost:8006/mcp`. It serves only skills that may be reused, never data, and every call is audit-logged.

A skill belongs to the domain whose view it reads. A general skill, one that takes its view and columns as arguments, is offered to every domain whose view has those columns, with the example call rewritten for that view. A skill that reads several views belongs to no domain and is offered by the ordinary copilot only.

### Skills that return patients

Most steps need a list of patients, so a skill written for a step may return one row per patient. The other safety rules still hold, and it must name the columns it selects. Such a skill is marked `returns_patients` in the store and is offered to steps of supervised questions only: never to the ordinary copilot, and never to other MCP clients, unless they ask with `for_step`. The mark does not depend on the model that wrote the skill: the first test run in the SPE sees whether the skill returns patients and sets or clears it. After that test the mark can be set but no longer cleared. A skill written for a whole question is rejected if it returns patients.

### What counts as an answer

`run_assistant()` runs generated code in a workspace of its own. Tables with one row per patient may be used on the way and are then thrown away; the other variables are left in the notebook. The answer is `result` if the code assigned it, and otherwise what it assigned last. An answer that lists patients is refused, unless the code also printed a number it worked out, which then counts as the answer; the list is thrown away either way. Code that prints person identifiers is refused too, and that output is not shown. The same rule holds with and without the supervisor.

This is a guard against what generated code does by accident, not an access control. It recognises the views' text pseudonyms and the ID column names. A numeric column named `pseudo_id` is taken for a count, since the pseudonyms are text. It does not recognise an identifier that the code has shortened or converted, an integer `person_id` in a plain list, or rows that describe a patient without an ID column. What a researcher can read is set by the permit's views, and what leaves the SPE by the output airlock.

### Local models

With `LLM_PROVIDER`, `SKILL_SYNTH_PROVIDER` and `SUPERVISOR_PROVIDER` set to `local`, nothing leaves your own servers. Any server with an OpenAI-compatible API works (Ollama, vLLM, SGLang, llama.cpp). `LOCAL_BASE_URL`, `LOCAL_API_KEY` and `LOCAL_MODEL` describe the worker, and `SUPERVISOR_MODEL` (with its own address and key if needed) the supervisor, which then also writes the skills; see `.env.example`. `GET /health` shows which model has which role.

`LLM_CONTEXT_LIMIT` refuses a call whose prompt and reply need more tokens than that, counted by the model's server. The question then counts as failed.

Reviewing skills:

```bash
curl -s "http://localhost:8006/skills?status=validated"
curl -s -X POST http://localhost:8006/skills/<id>/approve \
  -H "Content-Type: application/json" \
  -d '{"password": "<REVIEWER_PASSWORD>", "reviewer": "<name>"}'
```

### Measuring whether skills help

The evaluation asks whether skills help on questions the copilot has not seen.

**Questions.** `evaluation/questions.json` holds 108 questions in 36 families. A family is one kind of analysis (patients with a diagnosis, counts per year, top 10 concepts, patients by sex or decade of birth, inpatient visits, patients in two views, and so on). Each family has one `library` question, one `heldout` rewording of it, and one `heldout` transfer to another view or parameter. Skills are built on the 36 library questions and measured on the 72 held-out ones.

**References.** Every question has `reference_sql`, run as the permit's own user on the same views the copilot sees. `evaluation/reference_pandas.py` computes every answer a second time in pandas, and `python -m evaluation.check_references` requires the two to agree. Run it after changing a question, the data or the permit.

**Correctness.** A question is *solved* when the generated code runs without an error and its answer has no person identifier (patient-level tables on the way are allowed, in every arm). It is *correct* when the answer also matches the reference (`evaluation/correctness.py`). The answer may be a variable the code defined (a DataFrame, a Series, a dictionary or a single value) or, for answers of up to three values, the code's printed output. Column names, column order and row order do not matter; integer values must match exactly and averages may be rounded. Ties at a top-N cut-off are accepted either way. For top-N questions the summary also reports whether a correct answer was sorted from highest to lowest.

**Arms.**

| Arm | Questions | What it does |
|---|---|---|
| `no_skills` | all 108 | Skills off: the baseline |
| `build` | 36 library | Skills on from an empty store. The synthesis model writes a skill for every question, also when the small model's own code ran, unless a stored skill already answered it. The library is saved afterwards |
| `build_steps` | 10 single steps | Extends the library that `build` saved in the same way with skills for steps, which may return patients (`evaluation/questions_steps.json`). Only the supervised arms are offered those |
| `reuse` | 72 held-out | Starts from the saved library and uses only stored skills; no new skill is written. Shows what the library is worth on new questions |
| `skills` | 72 held-out | As `reuse`, and a failure without a matching skill makes the synthesis model write one for that question |
| `refine` | 72 held-out | Starts from the same library; a stored skill is revised when code that used it fails |
| `refine_feedback` | 72 held-out | As `refine`, and an answer that runs but is wrong is reported to the copilot once. The evaluation knows this from the reference; in a real SPE the researcher would have to say so |
| `supervised` | held-out | As `reuse`, with the supervisor splitting each question into steps (supervisor mode). Compare with `reuse` |
| `supervised_mcp` | held-out | As `supervised`, but each step is done by its domain's agent, which looks skills up through MCP. Compare with `reuse` (one agent) and `supervised` |
| `supervised_skills` | held-out | As `skills`, with the supervisor. Compare with `skills` |

A skill for every library question means the library does not depend on how often the small model happens to fail, so set-ups with different models start from comparable libraries. The answers in `build` are judged before the skill is written, and the held-out arms never write one this way. `--skills-on-failure-only` restores the earlier behaviour. A skill that has the question's own codes written into it, instead of taking them as arguments, is written once more and then dropped. A written skill is otherwise only tested by running it (`POST /skills/write`, `spe_startup.write_skill`): one that runs can still give a wrong answer.

`evaluation/questions_multistep.json` holds 36 more questions that need two or three results combined (patients in two views, a condition per sex, a date after a first visit), each with a reference in SQL and in pandas. Run the supervised arms on them with `--questions evaluation/questions_multistep.json`; `check_references` takes the same option. Runs from before 24 December 2026 refused code that left any patient-level table in a variable, so their scores are not directly comparable with later ones.

```bash
python -m evaluation.setup_permit        # creates the evaluation permit, writes permit.env
set -a; . evaluation/results/permit.env; set +a
python -m evaluation.check_references
SKILL_STORE_URL=<the gateway's DATABASE_URL> LLM_GATEWAY_URL=http://localhost:8006 \
  python -m evaluation.skill_eval --out evaluation/results
```

The run empties the gateway's skill store (after copying it once to `llm_skills_backup_before_evaluation`) and resets it between arms, which is why it needs the gateway's database. It writes one row per question and arm, a summary with solved and correct rates, Wilson intervals, results by variant, paired McNemar tests between arms and how often each skill was used and right, and the skill store after each arm (`skills_after_<arm>.json`). An interrupted run resumes, unless the gateway now uses other models or limits than `setup.json` in the output folder says. Each row also has the tokens, model calls and seconds the answer took and the largest single call (prompt and reply), which `cost` in the summary averages per arm. The generated code and a preview of each answer are in `skill_eval_code.jsonl`, for checking verdicts by hand. A database statement of the generated code is ended after 60 seconds (`--statement-timeout`), and the process may use 3 GB of memory (`--memory-limit`).

`python -m evaluation.revalidate_skills` applies the validation rule to a library that is already saved, without calling a model, and saves the result under another name for `--library`.

## OHDSI Tools Under a Permit

A pseudonymized permit also gets its data shaped as the OMOP CDM, so standard OHDSI packages run inside the SPE without modification:

| Schema | Contents | Access |
|---|---|---|
| `permit_<id>` | The simple views used by the copilot, one per permitted domain: `conditions`, `drugs`, `measurements`, `visits` (visit type and dates) and `persons` (sex and year of birth) | read |
| `permit_<id>_cdm` | `person`, `observation_period`, `condition_occurrence`, `drug_exposure`, `measurement` and the vocabulary tables, limited to the permit's domains, persons, concepts and time window | read |
| `permit_<id>_results` | Empty; for cohort tables and other intermediate results | read and write |

In the CDM views `person_id` is an integer pseudonym derived from the same salted hash as the text `pseudo_id`, and month/day of birth, location, provider, visit and source-value columns are NULL. `observation_period` is derived from the permitted condition, drug and measurement events only. Visits have a simple view but no CDM table: the CDM views blank visit links. Anonymized permits have no CDM schema, because OHDSI tools need to link a person's records.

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

A permit can cover five domains: `Condition`, `Drug`, `Measurement`, `Visit` and `Person`. Any other domain is refused when the permit is created. `Person` exposes sex and year of birth of the permitted patients, nothing else.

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

The ETL maps Synthea's encounter classes to standard visit concepts (inpatient 9201, emergency and urgent care 9203, home 581476, nursing facility and hospice 42898160, everything else outpatient 9202).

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
| `test_domain_agents.py` | Worker and supervisor can be different local models; tokens are recorded and the context limit holds; an agent sees its own view and its own domain's reusable skills only |
| `test_supervisor.py` | Unusable plans are refused; the supervisor sees names, never values; step results that list patients never reach the notebook; every failure falls back to the ordinary copilot |

## EHDS Compliance

See `docs/ehds_mapping.md` for the full Article → implementation mapping.

![Repo Card](https://gh-card.dev/repos/tamara-kostova/securehealth-ehds.svg)
