"""
Phase 5 — LLM Gateway (port 8006).

Mode A (Discovery): public endpoint, tools call Phase 1 API only.
Mode B (In-SPE):    called from inside a JupyterLab SPE, generates
                    Python/SQL scoped to the permit's views.
"""

import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from shared.audit import log_event

from .agents import AgentReply, run_domain_agent
from .config import settings
from .embeddings import embed
from .error_scrub import known_words, scrub_error
from .model_calls import (
    SUPERVISOR,
    SYNTHESIS,
    WORKER,
    ContextLimitError,
    ModelUnavailable,
    call_model,
    collect_calls,
)
from .providers import (
    LLMResponse,
    get_provider,
    get_skill_synth_provider,
    get_supervisor_provider,
    model_setup,
)
from .skill_mcp import reusable_in
from .skill_mcp import server as skill_server
from .skill_safety import check_skill_code, fixed_codes, is_safe_example_call
from .skills import (
    STATUSES,
    Skill,
    called_functions,
    ensure_skills_table,
    find_matching_skills,
    for_domain,
    get_skill,
    increment_use_count,
    is_spe_failure,
    list_skills,
    record_outcome,
    reusable_statuses,
    review_skill,
    skill_domain,
    store_skill,
    view_domain,
)
from .supervisor import COMBINE_SYSTEM, PLAN_SYSTEM, describe_steps, parse_plan
from .tools import TOOL_DEFINITIONS, _extract_concept_ids, execute_tool

# The skill library as an MCP server, at /mcp. Its default host check stays on, so only
# clients that address it as localhost are answered.
_mcp_app = skill_server.streamable_http_app(streamable_http_path="/mcp", stateless_http=True)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    ensure_skills_table()
    get_provider()  # a missing key should stop the start, not the first question
    setup = model_setup()
    print(
        "[LLM Gateway] "
        + " | ".join(f"{role}={setup[role]['model']}" for role in (WORKER, SUPERVISOR, SYNTHESIS))
        + f" | context limit={setup['context_limit'] or 'none'}",
        flush=True,
    )
    async with skill_server.session_manager.run():
        yield


app = FastAPI(title="LLM Gateway", version="0.1.0", lifespan=_lifespan)
app.router.routes.extend(_mcp_app.routes)


@app.exception_handler(ContextLimitError)
def _context_limit(_request, exc: ContextLimitError):
    return JSONResponse({"detail": f"Context limit exceeded: {exc}"}, status_code=413)


@app.exception_handler(ModelUnavailable)
def _model_unavailable(_request, exc: ModelUnavailable):
    return JSONResponse({"detail": f"The model is not available: {exc}"}, status_code=503)


# ── System prompts ─────────────────────────────────────────────────────────────

_MODE_A_SYSTEM = """You are a research assistant for a health data access platform.
You help researchers explore available OMOP health data and draft data access applications.

IMPORTANT — you have tools. Use them. Do not answer from your own knowledge.

When a user asks about patients, conditions, drugs, or counts: call search_concept first to
find the concept ID, then call estimate_count to get the suppressed patient count.
Always call the tools before replying — never guess or refuse a question you can answer via tools.

The tools return AGGREGATE, SUPPRESSED counts (never individual records). You are allowed and
expected to return these counts to the user. A count under 10 is reported as "<10" automatically.

Rules:
- All concept IDs MUST come from search_concept or get_concept_descendants tool results.
  Never invent or guess a concept ID.
- Never return individual patient records — you have no tool that fetches rows.
- Never suggest ways to bypass access controls or export raw data.
"""

_MODE_B_SYSTEM = """You are a coding assistant running inside a Secure Processing Environment (SPE).
The researcher has a granted data access permit. You help write Python and SQL
analysis code scoped to the permit's database views.

The kernel already has these globals pre-loaded — do NOT redefine or import them:
  - engine         : SQLAlchemy engine connected to the permit's schema
  - pd             : pandas (already imported as pd)
  - available_views: list of view names the permit covers

Always load data using the pre-loaded engine, like this:
  from sqlalchemy import text
  with engine.connect() as conn:
      df = pd.read_sql(text("SELECT ..."), conn)

The user's message lists the EXACT view names and their columns.
These are authoritative — use them verbatim. Do NOT substitute with standard OMOP CDM
table or column names (e.g. do not replace "conditions" with "condition_occurrence",
do not replace "pseudo_id" with "person_id").

Never generate code that selects all rows without aggregation (no bare SELECT * without GROUP BY or LIMIT).
Never generate code that exports data outside the environment.
Always produce complete, runnable code — no placeholder comments like "# load your data here".
"""

# For whole questions. A step of a supervised question has _STEP_NOTE instead.
_ANSWER_NOTE = """The answer must be an aggregate, assigned to `result`. A table with one row per patient may be
used on the way to it, but must not be the answer and must not be printed.
"""

# ── PII guardrail ──────────────────────────────────────────────────────────────

# Common national ID patterns: SSN (US), BSN (NL), NIN (UK), CPR (DK), PPS (IE)
_PII_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN (US)
    re.compile(r"(?i)\b(?:bsn|burgerservicenummer)\s*[:#=]?\s*\d{9}\b"),  # BSN (NL) with label
    re.compile(r"\b[A-Z]{2}\d{6}[A-Z]\b"),  # UK NIN
    re.compile(r"\b\d{6}-\d{4}\b"),  # CPR (DK)
    re.compile(r"\b\d{7}[A-Z]{1,2}\b"),  # PPS (IE)
]


def _contains_pii(text: str) -> bool:
    return any(p.search(text) for p in _PII_PATTERNS)


def _check_messages_for_pii(messages: list[dict]) -> str | None:
    """Return the offending text if PII is found, else None."""
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str) and _contains_pii(content):
            return content
    return None


# ── Request / response models ──────────────────────────────────────────────────


class ChatRequest(BaseModel):
    messages: list[dict]
    user_id: str = "anonymous"


class SPEChatRequest(BaseModel):
    question: str
    permit_id: str
    available_views: list[str]
    view_schemas: dict[str, list[str]] = {}
    user_id: str = "anonymous"
    # False turns the skill mechanism off for this request (used to measure its effect).
    use_skills: bool = True
    # Set by the notebook helper when the code from an earlier reply failed to run.
    previous_code: str | None = None
    execution_error: str | None = None
    # False keeps a stored skill as it is even when the code that used it failed (used
    # to measure the effect of refinement).
    refine_skills: bool = True
    # False reuses stored skills but never has a new one written (used to measure what
    # the stored library is worth by itself).
    synthesize_skills: bool = True
    # Set by the notebook helper when the reply ignored the skill it was given: ask the
    # primary LLM again, only for code that calls this skill.
    must_call_skill_id: int | None = None
    # Set by `run_assistant(..., supervise=True)` for one step of a supervised question.
    # The step's result may list patients: it stays in the SPE and only the supervisor's
    # combining code, which must aggregate, produces the answer.
    intermediate_step: bool = False
    # The view of this step. Set, the agent of that view's domain does the step: it sees
    # this view only and looks its skills up through MCP. Unset, the ordinary copilot
    # does it, with every view and a skill matched by similarity.
    agent_view: str | None = None


class PlanRequest(BaseModel):
    question: str
    permit_id: str
    available_views: list[str]
    view_schemas: dict[str, list[str]] = {}
    user_id: str = "anonymous"


class PlanResponse(BaseModel):
    # Empty when the plan was unusable; the caller then asks the copilot as usual.
    steps: list[dict] = []
    combine: str = ""
    provider: str = ""
    service_error: str | None = None
    usage: list[dict] = []


class CombineStep(BaseModel):
    name: str
    view: str = ""
    task: str = ""
    code: str = ""
    # What the variable holds ("DataFrame", "int", ...) and, for a table, its columns.
    kind: str = ""
    columns: list[str] = []


class CombineRequest(BaseModel):
    question: str
    permit_id: str
    view_schemas: dict[str, list[str]] = {}
    steps: list[CombineStep]
    combine: str = ""
    user_id: str = "anonymous"
    previous_code: str | None = None
    execution_error: str | None = None


class ChatResponse(BaseModel):
    reply: str
    provider: str
    # Skill given to the primary LLM for this reply, if any. The caller reports how the
    # code ran with POST /skills/{skill_id}/feedback.
    skill_id: int | None = None
    skill_name: str | None = None
    skill_source: str | None = None  # "cached", "synthesized" or "refined"
    # The skill's source. The notebook helper defines it in the kernel before running
    # the reply, because the primary LLM is told to call it, not to write it out.
    skill_code: str | None = None
    # For a refined skill: the example call of the skill it revises. The notebook helper
    # runs it first, and a refinement that breaks it is reported as failed.
    skill_regression_call: str | None = None
    # One line that calls the skill for the question it was written for. The notebook
    # helper runs it to validate a new skill by itself.
    skill_example_call: str | None = None
    # True for a skill that returns patients (only ever given to a step). Any other skill
    # is rejected by the notebook helper when its example call returns patients.
    skill_patient_level: bool = False
    # Set when the synthesis model could not be reached (for example no credits left), so
    # the caller can tell that from a model that had nothing to offer.
    skill_service_error: str | None = None
    # What each model call behind this reply cost (see model_calls.py).
    usage: list[dict] = []
    # True when the reply is empty because a prompt did not fit the context limit.
    context_exceeded: bool = False
    # For a step done by a domain agent: its domain and the skills it loaded.
    agent: dict | None = None


class SkillWriteRequest(BaseModel):
    question: str
    permit_id: str
    # The code that answered the question, and its error if it failed.
    code: str = ""
    execution_error: str | None = None
    view_schemas: dict[str, list[str]] = {}
    user_id: str = "anonymous"
    # The question is one step of a supervised question, so the skill may return patients.
    intermediate_step: bool = False


class SkillWriteResponse(BaseModel):
    # Without an id, no usable skill was written.
    skill_id: int | None = None
    skill_name: str | None = None
    skill_code: str | None = None
    skill_example_call: str | None = None
    skill_patient_level: bool = False
    skill_service_error: str | None = None
    usage: list[dict] = []


class SkillFeedback(BaseModel):
    ok: bool
    # False when the code that ran did not call the skill; its outcome is then logged
    # but not held for or against the skill.
    called: bool = True
    # True when the skill's own example call was run, not the primary LLM's code.
    validation: bool = False
    # Whether the skill was seen to return patients; unset when it was not looked at. The
    # mark follows what was seen, whatever the skill's author said (skills.record_outcome).
    returns_patients: bool | None = None
    error: str | None = None
    permit_id: str = "unknown"
    user_id: str = "anonymous"


class SkillReview(BaseModel):
    password: str
    reviewer: str = "reviewer"
    comment: str = ""


class SkillOut(BaseModel):
    skill_id: int | None
    name: str
    description: str
    code: str
    trigger_keywords: list[str]
    status: str
    source_provider: str
    use_count: int
    success_count: int
    failure_count: int
    reviewed_by: str | None
    parent_id: int | None = None
    superseded_by: int | None = None
    domain: str = ""
    returns_patients: bool = False


def _skill_out(skill: Skill) -> SkillOut:
    return SkillOut(
        skill_id=skill.skill_id,
        name=skill.name,
        description=skill.description,
        code=skill.code,
        trigger_keywords=skill.trigger_keywords,
        status=skill.status,
        source_provider=skill.source_provider,
        use_count=skill.use_count,
        success_count=skill.success_count,
        failure_count=skill.failure_count,
        reviewed_by=skill.reviewed_by,
        parent_id=skill.parent_id,
        superseded_by=skill.superseded_by,
        domain=skill_domain(skill),
        returns_patients=skill.returns_patients,
    )


# ── Skill synthesis ───────────────────────────────────────────────────────────

_SKILL_SYNTH_SYSTEM = """You are an expert Python and SQL developer for OMOP CDM health data analysis.
Your job is to synthesize a reusable skill function when a smaller LLM cannot perform a task.

The target Jupyter kernel has these globals: engine (SQLAlchemy), pd (pandas), available_views (list[str]).
The function you write will be injected into the smaller LLM's context on its next attempt.

Rules for the generated function:
- Use: with engine.connect() as conn: df = pd.read_sql(text("SELECT ..."), conn)
- Always aggregate — never return raw rows without GROUP BY or LIMIT.
- Parameterize view name(s) and filter values so the function is reusable across permits.
- Must be self-contained and runnable with only engine and pd in scope.
- Exactly one function. Import only from sqlalchemy, pandas, numpy, math, datetime or typing.
- Read only: no INSERT/UPDATE/DELETE/DDL, no files, no network, no to_csv or similar export.
- Do not use eval, exec, open, setattr, globals, or attributes that start with an underscore.
A function that breaks these rules is discarded by an automatic check.

Respond ONLY with a JSON object — no markdown fences, no extra text."""

# Added when the helper is for one step of a supervised question.
_SKILL_STEP_NOTE = """

This task is ONE STEP of a larger analysis. If the step asks for patients, the function may
return them: a DataFrame with one row per patient, with pseudo_id and only the columns the
step asks for (this replaces the "always aggregate" rule; still no SELECT *). Then add
"returns_patients": true to the JSON. If the step asks for counts or averages, aggregate as
usual and leave it out."""


class SkillServiceError(Exception):
    """The synthesis model could not be reached or refused the request."""


def _call_synth_model(prompt: str, system: str) -> LLMResponse:
    try:
        return call_model(
            SYNTHESIS,
            get_skill_synth_provider(),
            [{"role": "user", "content": prompt}],
            system=system,
            json_reply=True,
        )
    except ContextLimitError:
        raise  # the model is there, but this prompt is too long for it: no skill
    except Exception as exc:
        raise SkillServiceError(str(exc)[:200]) from exc


def _synthesize_skill(
    question: str,
    failed_reply: str,
    schema_info: str,
    user_id: str,
    permit_id: str,
    execution_error: str | None = None,
    for_step: bool = False,
    failed: bool = True,
) -> Skill | None:
    """Ask the skill-synthesis LLM to produce a reusable function for this task.

    Only for a step of a supervised question (`for_step`) may the function return
    patients. It is then marked, and offered to other steps only.

    With `failed` false the reply is code that ran, and the skill is written all the same,
    to extend the library (see `skill_write`).
    """
    import json as _json

    error_block = (
        f"ERROR WHEN THE ATTEMPT WAS RUN:\n{execution_error}\n\n" if execution_error else ""
    )
    prompt = (
        (
            "A smaller LLM failed to generate analysis code for this health data task.\n\n"
            if failed
            else "A smaller LLM wrote the code below for this health data task. It ran, but it "
            "may still be wrong: check it against the task.\n\n"
        )
        + f"TASK:\n{question}\n\n"
        + f"{'FAILED ATTEMPT' if failed else 'ITS CODE'}:\n{failed_reply}\n\n"
        + f"{error_block}"
        f"View schema context:\n{schema_info or 'not provided'}\n\n"
        "Synthesize a reusable Python helper function.\n"
        "Return ONLY this JSON (no markdown):\n"
        '{"name": "skill_snake_case", "description": "one sentence", '
        '"trigger_keywords": ["kw1", "kw2"], "code": "def skill_name(engine, pd, ...):\\n    ...", '
        '"example_call": "result = skill_name(engine, pd, <real view and column names for this task>)"}\n'
        "example_call must be one line of Python that solves the TASK with the function."
    )

    try:
        system = _SKILL_SYNTH_SYSTEM + (_SKILL_STEP_NOTE if for_step else "")
        response = _call_synth_model(prompt, system)
        raw = response.content.strip()
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw.strip())
        data = _json.loads(raw)
        skill = Skill(
            name=data["name"],
            description=data["description"],
            code=data["code"],
            trigger_keywords=data.get("trigger_keywords", []),
            status="candidate",
            source_provider=settings.skill_synth_provider,
            returns_patients=for_step and data.get("returns_patients") is True,
        )
        problems = check_skill_code(skill.code, returns_patients=skill.returns_patients)
        if problems and for_step and not check_skill_code(skill.code, returns_patients=True):
            # Its only fault is that it lists patients, which a step's skill may do.
            skill.returns_patients, problems = True, []
        if problems:
            log_event(
                "llm.skill_rejected",
                actor=user_id,
                resource_id=permit_id,
                details={"skill": skill.name, "stage": "static_check", "reasons": problems[:5]},
            )
            return None
        example = str(data.get("example_call") or "").strip()
        if is_safe_example_call(example, _function_name(skill.code) or skill.name):
            skill.example_call = example
        # The skill is found again by comparing a new question with the one it was
        # written for, so that is what gets embedded.
        skill.embedding = embed(question)
        log_event(
            "llm.skill_synthesized",
            actor=user_id,
            resource_id=permit_id,
            details={
                "skill": skill.name,
                "synth_provider": settings.skill_synth_provider,
                "returns_patients": skill.returns_patients,
            },
        )
        return skill
    except Exception as exc:
        log_event(
            "llm.skill_synthesis_failed",
            actor=user_id,
            resource_id=permit_id,
            details={"error": str(exc)[:200]},
        )
        if isinstance(exc, SkillServiceError):
            raise
        return None


# ── Skill refinement ──────────────────────────────────────────────────────────

_SKILL_REFINE_SYSTEM = _SKILL_SYNTH_SYSTEM + """

This time you are REVISING a stored helper function, not writing a new one. Code that
called it failed, or returned a wrong result, on a new task.
- Keep the function name.
- Keep every existing parameter working with the same meaning. Add a new parameter only
  with a default value that keeps the old behaviour, so earlier calls still run.
- Make the function handle the new task as well as the task it was written for.
- If the function is correct and the caller simply used it wrongly, do not change it:
  return {"unchanged": true}."""

_FUNCTION_NAME = re.compile(r"^def\s+([A-Za-z_]\w*)\s*\(", re.MULTILINE)


def _function_name(code: str) -> str | None:
    match = _FUNCTION_NAME.search(code or "")
    return match.group(1) if match else None


def _refine_skill(
    old: Skill,
    question: str,
    failed_code: str,
    schema_info: str,
    user_id: str,
    permit_id: str,
    execution_error: str,
) -> Skill | None:
    """Ask the skill-synthesis LLM to revise a stored skill that just failed.

    Returns the revision as a new candidate skill that points at `old`, or None when the
    model leaves the skill unchanged or the revision is unusable. The stored skill is
    not touched here: the revision replaces it only after it has run (see
    skills.record_outcome).
    """
    import json as _json

    prompt = (
        "A stored helper function was given to a smaller LLM for a new task, and the "
        "resulting code did not work.\n\n"
        f"STORED FUNCTION ({old.description}):\n{old.code}\n\n"
        f"HOW IT IS CALLED FOR THE TASK IT WAS WRITTEN FOR:\n{old.example_call or 'not recorded'}\n\n"
        f"NEW TASK:\n{question}\n\n"
        f"CODE THAT WAS RUN FOR THE NEW TASK:\n{failed_code or 'not available'}\n\n"
        f"WHAT WENT WRONG:\n{execution_error}\n\n"
        f"View schema context:\n{schema_info or 'not provided'}\n\n"
        "Return ONLY this JSON (no markdown):\n"
        '{"description": "one sentence", "trigger_keywords": ["kw1", "kw2"], '
        '"code": "def same_name(engine, pd, ...):\\n    ...", '
        '"example_call": "result = same_name(engine, pd, <arguments for the NEW task>)"}\n'
        'or {"unchanged": true} if the function does not need to change.'
    )

    def _discard(reasons: list[str]) -> None:
        log_event(
            "llm.skill_rejected",
            actor=user_id,
            resource_id=permit_id,
            details={"skill": old.name, "stage": "refinement", "reasons": reasons[:5]},
        )

    try:
        # The revision returns what the stored function returns: patients or an aggregate.
        system = _SKILL_REFINE_SYSTEM + (_SKILL_STEP_NOTE if old.returns_patients else "")
        response = _call_synth_model(prompt, system)
        raw = response.content.strip()
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw.strip())
        data = _json.loads(raw)
        if data.get("unchanged") or not data.get("code"):
            return None
        code = data["code"]
        name = _function_name(old.code)
        if name is None or _function_name(code) != name:
            _discard(["the revision does not keep the function name"])
            return None
        if code.strip() == old.code.strip():
            return None
        problems = check_skill_code(code, returns_patients=old.returns_patients)
        if problems:
            _discard(problems)
            return None
        revised = Skill(
            name=old.name,
            description=str(data.get("description") or old.description),
            code=code,
            trigger_keywords=data.get("trigger_keywords") or old.trigger_keywords,
            status="candidate",
            source_provider=settings.skill_synth_provider,
            parent_id=old.skill_id,
            returns_patients=old.returns_patients,
            # It is found for the questions its parent was found for: it takes its place.
            embedding=old.embedding,
        )
        example = str(data.get("example_call") or "").strip()
        if is_safe_example_call(example, name):
            revised.example_call = example
        log_event(
            "llm.skill_refined",
            actor=user_id,
            resource_id=permit_id,
            details={
                "skill": old.name,
                "parent_id": old.skill_id,
                "synth_provider": settings.skill_synth_provider,
            },
        )
        return revised
    except Exception as exc:
        log_event(
            "llm.skill_synthesis_failed",
            actor=user_id,
            resource_id=permit_id,
            details={"stage": "refinement", "error": str(exc)[:200]},
        )
        if isinstance(exc, SkillServiceError):
            raise
        return None


# ── Tool loop ──────────────────────────────────────────────────────────────────


def _run_tool_loop(
    messages: list[dict],
    system: str,
    user_id: str,
    context: str = "discovery",
    tools: list[dict] | None = None,
) -> str:
    from openai import BadRequestError

    provider = get_provider()
    max_rounds = 5
    allowed_concept_ids: set[int] = set()

    for _ in range(max_rounds):
        try:
            response: LLMResponse = call_model(WORKER, provider, messages, tools, system)
        except BadRequestError:
            clean = [m for m in messages if m.get("role") in ("user", "system")]
            fallback: LLMResponse = call_model(WORKER, provider, clean, system=system)
            return (
                fallback.content
                or "I was unable to complete the tool call. Please rephrase your question."
            )

        if not response.tool_calls:
            log_event(
                "llm.chat",
                actor=user_id,
                resource_id=context,
                details={
                    "provider": settings.llm_provider,
                    "turns": len(messages),
                },
            )
            return response.content

        messages.append(
            {
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": response.tool_calls,
            }
        )
        for tc in response.tool_calls:
            log_event(
                "llm.tool_call",
                actor=user_id,
                resource_id=tc["name"],
                details={"input": tc["input"]},
            )
            result = execute_tool(tc["name"], tc["input"], allowed_concept_ids=allowed_concept_ids)
            if tc["name"] in ("search_concept", "get_concept_descendants"):
                allowed_concept_ids.update(_extract_concept_ids(result))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                }
            )

    raise HTTPException(500, "Tool loop did not converge")


# ── Endpoints ──────────────────────────────────────────────────────────────────


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Mode A — public discovery assistant. Calls Phase 1 tools only."""
    pii = _check_messages_for_pii(req.messages)
    if pii:
        log_event(
            "llm.pii_rejected",
            actor=req.user_id,
            resource_id="discovery",
            details={"snippet": pii[:80]},
        )
        raise HTTPException(
            400, "Message contains what appears to be a patient identifier. Refused."
        )

    reply = _run_tool_loop(
        messages=list(req.messages),
        system=_MODE_A_SYSTEM,
        user_id=req.user_id,
        tools=TOOL_DEFINITIONS,
    )
    return ChatResponse(reply=reply, provider=settings.llm_provider)


def _with_skill(skill: Skill) -> str:
    """Mode B system prompt with a skill for the primary LLM to call."""
    prompt = (
        _MODE_B_SYSTEM
        + "\n\nA helper function is ALREADY DEFINED in the kernel. Do not define it again and "
        "do not copy its body. Call it, passing the pre-loaded `engine` and `pd` objects "
        "themselves (never `...`), and assign the result to a variable.\n"
        f"What it does: {skill.description}\n"
        f"```python\n{skill.code}\n```"
    )
    if skill.example_call:
        prompt += (
            "\nCall it like this, changing the arguments only if the question needs it:\n"
            f"```python\n{skill.example_call}\n```"
        )
    return prompt


_CALL_SKILL_SYSTEM = """You write one short piece of Python that calls a helper function.
The function is ALREADY DEFINED in the kernel and is tested. It is the right tool for the
question. Do not write SQL, do not define functions, do not load data yourself.

Reply with one Python code block that calls the function, passing the pre-loaded `engine`
and `pd` objects themselves, assigns the result to the variable `result`, and prints it.
Use only view and column names listed in the user's message.
"""


def _ask_to_call(skill: Skill, context_block: str, req: SPEChatRequest) -> ChatResponse:
    """Second request for a reply that calls `skill`, without the earlier code or error.

    The small model tends to repeat earlier code when it sees it, so it is left out.
    """
    system = (
        _CALL_SKILL_SYSTEM
        + f"\nWhat the function does: {skill.description}\n```python\n{skill.code}\n```"
    )
    if skill.example_call:
        system += (
            "\nA call that works, for the question the function was written for. Change the "
            f"arguments if this question needs it:\n```python\n{skill.example_call}\n```"
        )
    reply = _run_tool_loop(
        messages=[{"role": "user", "content": f"{context_block}\n{req.question}"}],
        system=system,
        user_id=req.user_id,
        context=req.permit_id,
        tools=None,
    )
    log_event(
        "llm.skill_call_requested",
        actor=req.user_id,
        resource_id=req.permit_id,
        details={"skill": skill.name},
    )
    return ChatResponse(
        reply=reply,
        provider=settings.llm_provider,
        skill_id=skill.skill_id,
        skill_name=skill.name,
        skill_code=skill.code,
        skill_example_call=skill.example_call or None,
        skill_patient_level=skill.returns_patients,
    )


_STEP_NOTE = """

This request is ONE STEP of a larger analysis planned by a supervisor. Do only this step
and assign its result to the variable named in the request. For this step only, the result
may have one row per patient (with pseudo_id): it stays inside the environment, and a later
step aggregates it."""


def _screen(user_id: str, permit_id: str, *parts: str | None) -> None:
    """Refuse a request whose text looks like it carries a patient identifier."""
    if _check_messages_for_pii([{"content": part or ""} for part in parts]):
        log_event(
            "llm.pii_rejected",
            actor=user_id,
            resource_id=permit_id,
            details={"snippet": (parts[0] or "")[:80]},
        )
        raise HTTPException(
            400, "Message contains what appears to be a patient identifier. Refused."
        )


def _schema_text(view_schemas: dict[str, list[str]]) -> str:
    return "\n".join(f"  {view}: {', '.join(cols)}" for view, cols in view_schemas.items())


def _call_supervisor(prompt: str, system: str) -> LLMResponse:
    try:
        return call_model(
            SUPERVISOR,
            get_supervisor_provider(),
            [{"role": "user", "content": prompt}],
            system=system,
            json_reply=system is PLAN_SYSTEM,
        )
    except ContextLimitError:
        raise
    except Exception as exc:
        raise SkillServiceError(str(exc)[:200]) from exc


@app.post("/chat/spe/plan", response_model=PlanResponse)
def chat_spe_plan(req: PlanRequest):
    """Supervisor, first call: split a question into at most three one-view steps.

    The supervisor sees the question and the view and column names only. An unusable
    plan comes back with no steps, and the caller asks the copilot as usual.
    """
    _screen(req.user_id, req.permit_id, req.question)
    schemas = {v: req.view_schemas.get(v, []) for v in req.available_views}
    prompt = f"Views and their columns:\n{_schema_text(schemas)}\n\nQuestion: {req.question}"
    provider = settings.supervisor_provider or settings.skill_synth_provider
    with collect_calls() as usage:
        try:
            parsed = parse_plan(_call_supervisor(prompt, PLAN_SYSTEM).content, schemas)
        except ContextLimitError:
            parsed = None
        except SkillServiceError as exc:
            return PlanResponse(provider=provider, service_error=str(exc))
    steps, combine = parsed if parsed else ([], "")
    log_event(
        "llm.supervisor_plan",
        actor=req.user_id,
        resource_id=req.permit_id,
        details={
            "provider": provider,
            "usable": parsed is not None,
            "steps": len(steps),
            "views": [s["view"] for s in steps],
        },
    )
    return PlanResponse(steps=steps, combine=combine, provider=provider, usage=usage)


@app.post("/chat/spe/combine", response_model=ChatResponse)
def chat_spe_combine(req: CombineRequest):
    """Supervisor, last call: write the code that combines the steps' variables.

    It is told what each step variable holds and its column names, never its values,
    and gets the masked error of its own earlier attempt when that failed.
    """
    _screen(req.user_id, req.permit_id, req.question, req.execution_error, req.previous_code)
    known = known_words(
        req.question,
        req.combine,
        req.previous_code,
        *req.view_schemas,
        *(col for cols in req.view_schemas.values() for col in cols),
        *(f"{s.task}\n{s.code}" for s in req.steps),
    )
    error = scrub_error(req.execution_error, known) if req.execution_error else None
    prompt = (
        f"Views and their columns:\n{_schema_text(req.view_schemas)}\n\n"
        f"Question: {req.question}\n\n"
        f"Steps that ran:\n{describe_steps([s.model_dump() for s in req.steps], known)}\n\n"
        f"How the plan meant to combine them: {req.combine or 'not given'}"
    )
    if error:
        prompt += (
            f"\n\nYour previous code failed.\nPrevious code:\n```python\n"
            f"{req.previous_code or ''}\n```\nError:\n{error}\nWrite corrected code."
        )
    provider = settings.supervisor_provider or settings.skill_synth_provider
    with collect_calls() as usage:
        try:
            response = _call_supervisor(prompt, COMBINE_SYSTEM)
        except ContextLimitError:
            return ChatResponse(reply="", provider=provider, usage=usage, context_exceeded=True)
        except SkillServiceError as exc:
            return ChatResponse(reply="", provider=provider, skill_service_error=str(exc))
    log_event(
        "llm.supervisor_combine",
        actor=req.user_id,
        resource_id=req.permit_id,
        details={"provider": provider, "steps": len(req.steps), "retry": bool(error)},
    )
    return ChatResponse(reply=response.content or "", provider=provider, usage=usage)


@app.post("/chat/spe", response_model=ChatResponse)
def chat_spe(req: SPEChatRequest):
    """Mode B — in-SPE coding assistant. See _chat_spe for what happens to a question.

    The reply also says what the model calls cost. A prompt over the context limit and a
    model that cannot be reached come back as an empty reply that says so, because the
    notebook treats them differently from code that is merely wrong.
    """
    with collect_calls() as usage:
        try:
            out = _chat_spe(req)
        except ContextLimitError:
            out = ChatResponse(reply="", provider=settings.llm_provider, context_exceeded=True)
        except ModelUnavailable as exc:
            out = ChatResponse(
                reply="", provider=settings.llm_provider, skill_service_error=str(exc)
            )
    out.usage = usage
    return out


def _scrubbed_error(req: SPEChatRequest | SkillWriteRequest, code: str | None, views) -> str:
    """The error text without data. It was produced inside the SPE and can quote values, so
    only what was already outside is kept: the question, the model's own code, the view and
    column names, and stored skill code."""
    return scrub_error(
        req.execution_error,
        known_words(
            req.question,
            code,
            *views,
            *req.view_schemas,
            *(col for cols in req.view_schemas.values() for col in cols),
            *(f"{s.code}\n{s.example_call or ''}" for s in list_skills()),
        ),
    )


def _previous_agent_skill(req: SPEChatRequest) -> list[Skill]:
    """On a retry of an agent's step: the stored skill that its failed code called."""
    domain = view_domain(req.agent_view or "")
    called = called_functions(req.previous_code or "") if req.execution_error else set()
    if not domain or not called:
        return []
    offered = reusable_in(domain, for_step=req.intermediate_step)
    return [s for s in offered if called_functions(s.code, defined=True) & called]


def _chat_spe(req: SPEChatRequest) -> ChatResponse:
    """Generates Python/SQL for permitted views only.

    Skills (unless use_skills is false):
      1. A stored skill that matches the question is given to the primary LLM up front.
      2. If the caller reports that earlier code failed to run and no stored skill
         matches, the synthesis LLM writes one before the primary LLM answers.
      3. If the primary LLM's reply is unusable, the synthesis LLM writes a skill and
         the primary LLM answers again with it.
      4. If the caller reports that earlier code failed and a stored skill does match,
         the synthesis LLM revises that skill (unless refine_skills is false). The
         revision replaces the stored skill once it has run successfully.
      5. If the caller reports that the reply ignored the skill (must_call_skill_id), the
         primary LLM is asked once more, only for code that calls it.

    With `agent_view`, the domain agent of that view answers in place of step 1: it is
    told of its own view only, and lists and loads skills through MCP (agents.py).
    """
    if req.agent_view is not None:
        if req.agent_view not in req.available_views or view_domain(req.agent_view) is None:
            raise HTTPException(400, "agent_view must be one of the permit's domain views")
    screened = [req.question, req.execution_error or "", req.previous_code or ""]
    pii = _check_messages_for_pii([{"content": part} for part in screened])
    if pii:
        log_event(
            "llm.pii_rejected",
            actor=req.user_id,
            resource_id=req.permit_id,
            details={"snippet": req.question[:80]},
        )
        raise HTTPException(
            400, "Message contains what appears to be a patient identifier. Refused."
        )

    if req.execution_error:
        req.execution_error = _scrubbed_error(req, req.previous_code, req.available_views)

    agent_mode = req.use_skills and req.agent_view is not None
    visible = [req.agent_view] if agent_mode else req.available_views
    views_list = ", ".join(visible) if visible else "none"
    schema_lines = _schema_text(
        {v: c for v, c in req.view_schemas.items() if not agent_mode or v == req.agent_view}
    )
    context_block = f"Permit: {req.permit_id}\n" f"Available views: {views_list}\n"
    if schema_lines:
        context_block += f"View columns:\n{schema_lines}\n"
    if req.use_skills and req.must_call_skill_id is not None:
        offered = get_skill(req.must_call_skill_id)
        if offered is None or offered.status in ("rejected", "superseded"):
            raise HTTPException(404, "No usable skill with this id")
        if offered.returns_patients and not req.intermediate_step:
            raise HTTPException(404, "This skill is for steps of a supervised question only")
        if agent_mode:
            offered = for_domain(offered, view_domain(req.agent_view)) or offered
        return _ask_to_call(offered, context_block, req)

    user_content = context_block + f"\n{req.question}"
    if req.execution_error:
        user_content += "\n\nThe code from your previous answer failed when it was run.\n"
        if req.previous_code:
            user_content += f"Previous code:\n```python\n{req.previous_code}\n```\n"
        user_content += f"Error:\n{req.execution_error}\nWrite corrected, complete code."

    def _answer(system: str) -> str:
        if req.intermediate_step:
            system += _STEP_NOTE
        else:
            system += "\n\n" + _ANSWER_NOTE
        return _run_tool_loop(
            messages=[{"role": "user", "content": user_content}],
            system=system,
            user_id=req.user_id,
            context=req.permit_id,
            tools=None,
        )

    service_error: str | None = None

    def _synthesize(failed: str) -> Skill | None:
        nonlocal service_error
        try:
            new_skill = _synthesize_skill(
                req.question,
                failed,
                schema_lines,
                req.user_id,
                req.permit_id,
                execution_error=req.execution_error,
                for_step=req.intermediate_step,
            )
        except SkillServiceError as exc:
            service_error = str(exc)  # the researcher still gets the primary LLM's answer
            return None
        if new_skill:
            store_skill(new_skill)
        return new_skill

    skill: Skill | None = None
    source: str | None = None
    regression_call: str | None = None

    if req.use_skills:
        if agent_mode:
            matching = _previous_agent_skill(req)
        else:
            matching = find_matching_skills(
                req.question,
                statuses=reusable_statuses(settings.skill_require_approval),
                query_embedding=embed(req.question),
                min_similarity=settings.skill_min_similarity,
                for_step=req.intermediate_step,
            )
        if matching:
            skill, source = matching[0], "cached"
            if skill.skill_id is not None:
                increment_use_count(skill.skill_id)
            log_event(
                "llm.skill_applied",
                actor=req.user_id,
                resource_id=req.permit_id,
                details={"skill": skill.name, "source": "cached"},
            )
            if req.execution_error and req.refine_skills and settings.skill_refine:
                # The code that used this skill failed: have it revised for this task.
                try:
                    revised = _refine_skill(
                        skill,
                        req.question,
                        req.previous_code or "",
                        schema_lines,
                        req.user_id,
                        req.permit_id,
                        req.execution_error,
                    )
                except SkillServiceError as exc:
                    revised, service_error = None, str(exc)
                if revised:
                    store_skill(revised)
                if revised and revised.skill_id is not None:
                    regression_call = skill.example_call or None
                    skill, source = revised, "refined"
        elif req.execution_error and req.synthesize_skills:
            skill = _synthesize(req.previous_code or "")
            source = "synthesized" if skill else None

    agent: AgentReply | None = None
    helpers = ""
    if agent_mode and skill is None:
        system = _MODE_B_SYSTEM + (_STEP_NOTE if req.intermediate_step else "\n" + _ANSWER_NOTE)
        agent = run_domain_agent(
            user_content, req.agent_view, system, req.user_id, for_step=req.intermediate_step
        )
        reply = agent.reply
        if agent.used:
            # Every helper the code calls is defined; the first stands for the reply.
            skill, source = agent.used[0], "cached"
            helpers = "\n\n".join(s.code for s in agent.used)
            increment_use_count(skill.skill_id)
            log_event(
                "llm.skill_applied",
                actor=req.user_id,
                resource_id=req.permit_id,
                details={"skill": skill.name, "source": "mcp", "domain": agent.domain},
            )
    else:
        reply = _answer(_with_skill(skill) if skill else _MODE_B_SYSTEM)

    # An unusable reply escalates to synthesis once. A stored skill that was offered and
    # did not help does not block it; a skill synthesized for this request does.
    may_synthesize = req.use_skills and req.synthesize_skills
    if may_synthesize and source not in ("synthesized", "refined") and is_spe_failure(reply):
        new_skill = _synthesize(reply)
        if new_skill:
            skill, source, helpers = new_skill, "synthesized", ""
            reply = _answer(_with_skill(skill))

    return ChatResponse(
        reply=reply,
        provider=settings.llm_provider,
        skill_id=skill.skill_id if skill else None,
        skill_name=skill.name if skill else None,
        skill_source=source,
        skill_code=helpers or (skill.code if skill else None),
        skill_regression_call=regression_call,
        skill_example_call=(skill.example_call or None) if skill else None,
        skill_patient_level=bool(skill and skill.returns_patients),
        skill_service_error=service_error,
        agent=agent.summary() if agent else None,
    )


# ── Skill store endpoints ──────────────────────────────────────────────────────


@app.get("/skills", response_model=list[SkillOut])
def skills_list(status: str | None = None):
    """Stored skills with their code and status, for review."""
    if status is not None and status not in STATUSES:
        raise HTTPException(400, f"status must be one of {', '.join(STATUSES)}")
    return [_skill_out(s) for s in list_skills(status)]


def _write_general_skill(req: SkillWriteRequest) -> Skill | None:
    """A skill for the library. One that has the question's own codes written into it is of
    no use to other questions, so it is written once more, and then dropped."""
    code, error = req.code, req.execution_error
    for _ in range(2):
        skill = _synthesize_skill(
            req.question,
            code,
            _schema_text(req.view_schemas),
            req.user_id,
            req.permit_id,
            execution_error=error,
            for_step=req.intermediate_step,
            failed=bool(error),
        )
        fixed = fixed_codes(skill.code, req.question) if skill else []
        if not fixed:
            return skill
        code = skill.code
        error = (
            f"The function has {', '.join(fixed)} written into it, so it works for this task "
            "only. Take each of these values as an argument, give the function a name without "
            "them, and pass them in example_call."
        )
    log_event(
        "llm.skill_rejected",
        actor=req.user_id,
        resource_id=req.permit_id,
        details={"skill": skill.name, "stage": "generality", "reasons": [f"fixed: {fixed}"[:200]]},
    )
    return None


@app.post("/skills/write", response_model=SkillWriteResponse)
def skill_write(req: SkillWriteRequest):
    """Have a skill written for a question whether or not the primary LLM failed it.

    /chat/spe writes one only after a failure. This builds a library on purpose, one skill
    per question. The skill is a candidate like any other: it passed the static check, and
    the caller must run its example call and report through /skills/{id}/feedback.
    """
    _screen(req.user_id, req.permit_id, req.question, req.execution_error, req.code)
    if req.execution_error:
        req.execution_error = _scrubbed_error(req, req.code, [])
    with collect_calls() as usage:
        try:
            skill = _write_general_skill(req)
        except SkillServiceError as exc:
            return SkillWriteResponse(skill_service_error=str(exc))
        except ContextLimitError:
            skill = None
    if skill:
        store_skill(skill)
    if skill is None or skill.skill_id is None:
        return SkillWriteResponse(usage=usage)
    return SkillWriteResponse(
        skill_id=skill.skill_id,
        skill_name=skill.name,
        skill_code=skill.code,
        skill_example_call=skill.example_call or None,
        skill_patient_level=skill.returns_patients,
        usage=usage,
    )


@app.post("/skills/{skill_id}/feedback", response_model=SkillOut)
def skill_feedback(skill_id: int, body: SkillFeedback):
    """Called from an SPE after code that used this skill was run.

    The first successful run validates a candidate skill; a failed run rejects it. Code
    that never called the skill changes nothing.
    """
    skill = record_outcome(skill_id, body.ok, body.called, body.returns_patients)
    if skill is None:
        raise HTTPException(404, "Skill not found")
    log_event(
        "llm.skill_feedback",
        actor=body.user_id,
        resource_id=body.permit_id,
        details={
            "skill": skill.name,
            "ok": body.ok,
            "called": body.called,
            "validation": body.validation,
            "returns_patients": skill.returns_patients,
            "status": skill.status,
            # Masked like any SPE error; the skill's own code is not data, so the
            # column and argument names it uses stay readable in the log.
            "error": (
                scrub_error(body.error, known_words(skill.code, skill.example_call, skill.name))
                or ""
            )[:200],
        },
    )
    return _skill_out(skill)


def _review(skill_id: int, body: SkillReview, approve: bool) -> SkillOut:
    if not settings.reviewer_password or body.password != settings.reviewer_password:
        raise HTTPException(403, "Invalid reviewer password")
    try:
        skill = review_skill(skill_id, approve, body.reviewer)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if skill is None:
        raise HTTPException(404, "Skill not found")
    log_event(
        "llm.skill_approved" if approve else "llm.skill_rejected",
        actor=body.reviewer,
        resource_id=str(skill_id),
        details={"skill": skill.name, "stage": "review", "comment": body.comment[:200]},
    )
    return _skill_out(skill)


@app.post("/skills/{skill_id}/approve", response_model=SkillOut)
def skill_approve(skill_id: int, body: SkillReview):
    """Reviewer approval. Only a skill that already ran successfully can be approved."""
    return _review(skill_id, body, approve=True)


@app.post("/skills/{skill_id}/reject", response_model=SkillOut)
def skill_reject(skill_id: int, body: SkillReview):
    """Reviewer rejection. A rejected skill is never offered again."""
    return _review(skill_id, body, approve=False)


@app.get("/health")
def health():
    return {"provider": settings.llm_provider, "status": "ok", "models": model_setup()}
