"""
IPython kernel startup for SPE containers.
Runs automatically on every kernel start — no cell execution needed.
Provides: engine, pd, available_views, ask_assistant(), run_assistant()
"""

import ast
import contextlib
import io
import os
import re
import sys

import pandas as pd
import requests
from sqlalchemy import create_engine, text

PERMIT_ID = os.environ.get("PERMIT_ID", "unknown")
LLM_GATEWAY_URL = os.environ.get("LLM_GATEWAY_URL", "http://host.docker.internal:8006")

# Seconds to wait for one gateway reply. A large local model may need longer.
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT") or 180)

engine = create_engine(os.environ["DATABASE_URL"], future=True)

try:
    with engine.connect() as _conn:
        _rows = _conn.execute(
            text(
                "SELECT table_name FROM information_schema.views "
                "WHERE table_schema = current_schema()"
            )
        ).fetchall()
        available_views = [r[0] for r in _rows]
        view_schemas: dict[str, list[str]] = {}
        for _view in available_views:
            _cols = _conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() AND table_name = :v "
                    "ORDER BY ordinal_position"
                ),
                {"v": _view},
            ).fetchall()
            view_schemas[_view] = [r[0] for r in _cols]
    print(f"SPE ready — Permit: {PERMIT_ID}")
    print(f"Available views: {available_views}")
except Exception as _e:
    available_views = []
    view_schemas = {}
    print(f"WARNING: DB not reachable yet: {_e}")


_FENCE = "`" * 3
_CODE_BLOCK = re.compile(_FENCE + r"(?:python)?\s*\n(.*?)" + _FENCE, re.DOTALL)
_ID_COLUMNS = ("pseudo_id", "person_id")

# Details of the last gateway reply (which skill it used, if any).
last_assistant_response: dict = {}


def _post_chat(
    question: str,
    use_skills: bool,
    previous_code=None,
    execution_error=None,
    refine_skills: bool = True,
    synthesize_skills: bool = True,
    must_call_skill_id: int | None = None,
    intermediate_step: bool = False,
    agent_view: str | None = None,
):
    """One call to the gateway. Returns (reply_text, response_json)."""
    try:
        resp = requests.post(
            f"{LLM_GATEWAY_URL}/chat/spe",
            json={
                "question": question,
                "permit_id": PERMIT_ID,
                "available_views": available_views,
                "view_schemas": view_schemas,
                "user_id": PERMIT_ID,
                "use_skills": use_skills,
                "previous_code": previous_code,
                "execution_error": execution_error,
                "refine_skills": refine_skills,
                "synthesize_skills": synthesize_skills,
                "must_call_skill_id": must_call_skill_id,
                "intermediate_step": intermediate_step,
                "agent_view": agent_view,
            },
            timeout=LLM_TIMEOUT,
        )
        if not resp.ok:
            return f"Error {resp.status_code}: {resp.json().get('detail', resp.text)}", {}
        data = resp.json()
        return data["reply"], data
    except requests.exceptions.ConnectionError:
        return (
            "Error: Cannot reach LLM gateway. Make sure it is running on the host (port 8006).",
            {},
        )


def ask_assistant(question: str, use_skills: bool = True) -> str:
    """Ask the in-SPE LLM copilot. Queries are scoped to this permit's views only."""
    global last_assistant_response
    reply, last_assistant_response = _post_chat(question, use_skills)
    skill_code = last_assistant_response.get("skill_code")
    if skill_code:
        # The reply calls this helper; show it first so pasted code runs as it stands.
        reply = f"{_FENCE}python\n{skill_code.strip()}\n{_FENCE}\n\n{reply}"
    return reply


def extract_code(reply: str) -> str:
    """The Python code in a reply: its fenced blocks, or the whole reply if it has none."""
    blocks = _CODE_BLOCK.findall(reply or "")
    return "\n\n".join(b.strip() for b in blocks) if blocks else (reply or "").strip()


def _row_level_frames(namespace: dict, before: dict) -> list[str]:
    """Names of DataFrames the code created or reassigned that carry a person identifier.

    `before` maps each name to the identity of its value before the code ran, so a name
    that already existed (for example from a failed first attempt) is checked again when
    the code assigns a new value to it.
    """
    flagged = []
    for name, value in namespace.items():
        if name.startswith("_") or not isinstance(value, pd.DataFrame):
            continue
        if before.get(name) == id(value):
            continue
        if any(col in value.columns for col in _ID_COLUMNS):
            flagged.append(name)
    return flagged


class _Tee(io.StringIO):
    """Keeps a copy of what is printed while still showing it."""

    def __init__(self, shown):
        super().__init__()
        self._shown = shown

    def write(self, text_: str) -> int:
        self._shown.write(text_)
        return super().write(text_)


def _run_answer(code: str, namespace: dict, **options) -> tuple[str | None, str, list[str]]:
    """execute_code, and what this code printed and which names it assigned.

    Earlier attempts leave their output and variables behind, also when they were refused.
    The evaluation must not take those for the answer.
    """
    before = dict(namespace)  # holds the values, so that no id is used twice
    shown = _Tee(sys.stdout)
    with contextlib.redirect_stdout(shown):
        error = execute_code(code, namespace, **options)
    names = [n for n, v in namespace.items() if n not in before or before[n] is not v]
    return error, shown.getvalue(), names


def execute_code(code: str, namespace: dict, allow_patient_level: bool = False) -> str | None:
    """Run code in `namespace`. Returns None on success, otherwise a short error text.

    A result that keeps a person identifier column counts as a failure: the copilot is
    meant to produce aggregates. This applies to every table the code assigns, including
    one stored under a name that already existed. Only one step of a supervised question
    may keep one (`allow_patient_level`); it stays in the SPE and a later step aggregates it.
    """
    before = {name: id(value) for name, value in namespace.items()}
    try:
        exec(compile(code, "<assistant>", "exec"), namespace)  # noqa: S102
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"[:500]
    if allow_patient_level:
        return None
    flagged = _row_level_frames(namespace, before)
    if flagged:
        return (
            f"Result {flagged[0]} contains a person identifier column; "
            "aggregate instead of returning one row per person."
        )
    return None


def calls_skill(code: str, skill_code: str) -> bool:
    """Whether `code` calls the function that `skill_code` defines, and not its own copy."""
    try:
        names = [n.name for n in ast.parse(skill_code).body if isinstance(n, ast.FunctionDef)]
        nodes = list(ast.walk(ast.parse(code)))
    except SyntaxError:
        return False
    redefined = {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    called = {n.func.id for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return any(name in called and name not in redefined for name in names)


def _validate_skill(data: dict, namespace: dict) -> str | None:
    """Run a new skill's own example call. Returns what is wrong with the skill, or None.

    Everything runs on a copy of the namespace, so the results are not left behind.
    """
    if data.get("skill_regression_call"):
        # A revised skill must still do what the skill it replaces did.
        broken = execute_code(data["skill_regression_call"], dict(namespace))
        if broken:
            return f"The revised helper no longer runs its original example call: {broken}"
    if data.get("skill_example_call"):
        broken = execute_code(data["skill_example_call"], dict(namespace))
        if broken:
            return f"The helper does not run its own example call: {broken}"
    return None


def _send_skill_feedback(
    skill_id, ok: bool, error: str | None, called: bool = True, validation: bool = False
) -> None:
    if skill_id is None:
        return
    try:
        requests.post(
            f"{LLM_GATEWAY_URL}/skills/{skill_id}/feedback",
            json={
                "ok": ok,
                "error": error,
                "called": called,
                "validation": validation,
                "permit_id": PERMIT_ID,
                "user_id": PERMIT_ID,
            },
            timeout=15,
        )
    except requests.exceptions.RequestException:
        pass


def run_assistant(
    question: str,
    use_skills: bool = True,
    max_retries: int = 1,
    namespace: dict | None = None,
    refine_skills: bool = True,
    synthesize_skills: bool = True,
    previous_code: str | None = None,
    problem: str | None = None,
    supervise: bool = False,
    intermediate_step: bool = False,
    domain_agents: bool = True,
    agent_view: str | None = None,
) -> dict:
    """Ask the copilot, run the code it returns, and retry once if the code fails.

    When the code fails, the error is sent back to the gateway, which can then have a
    more capable model write a helper skill, or revise the stored skill the code used
    (unless `refine_skills` is false). With `synthesize_skills` false only skills that are
    already stored are used.

    A new skill is validated by running its own example call, so it is kept or rejected
    for what it does and not for what the small model makes of it. When the reply ignores
    the skill it was given, the copilot is asked once more to call it; if it still does
    not, its own code is run. A failure counts against a skill only if the code called it.

    To report that an earlier answer ran but was wrong, pass its code as `previous_code`
    and what was wrong as `problem`; the first request then goes out as a retry.

    With `supervise`, a stronger model first splits the question into steps, each step is
    asked as above, and the stronger model writes the code that combines their results
    (see run_supervised). `intermediate_step` marks one such step, and `agent_view` has
    the agent of that view's domain do it (`domain_agents` false: the ordinary copilot).

    Returns a dict with: ok, attempts, reply, code, error, skill_id, skill_source,
    skill_called, asked_again, skill_service_error, usage (one entry per model call),
    context_exceeded, agent (the domain agent's skills, for a step), and printed and
    answer_names (what the code that counted printed and assigned). The variables the code defines are left in the notebook namespace.
    """
    global last_assistant_response
    if namespace is None:
        try:
            namespace = get_ipython().user_ns  # noqa: F821
        except NameError:
            namespace = globals()
    if supervise and use_skills and problem is None:
        return run_supervised(
            question,
            max_retries=max_retries,
            namespace=namespace,
            refine_skills=refine_skills,
            synthesize_skills=synthesize_skills,
            domain_agents=domain_agents,
        )

    error = problem
    reply, code, data = "", "", {}
    attempts = 0
    skill_called, asked_again = None, False
    service_error = None
    usage: list[dict] = []
    for _ in range(max_retries + 1):
        attempts += 1
        reply, data = _post_chat(
            question,
            use_skills,
            previous_code,
            error,
            refine_skills,
            synthesize_skills,
            intermediate_step=intermediate_step,
            agent_view=agent_view,
        )
        last_assistant_response = data
        usage += data.get("usage") or []
        exceeded = bool(data.get("context_exceeded"))
        if exceeded:
            reply = "The request does not fit the model's context limit."
        if not data or exceeded:
            # A retry sends more text, not less, so there is no point in one.
            return {
                "ok": False,
                "attempts": attempts,
                "reply": reply,
                "code": "",
                "error": reply,
                "skill_id": None,
                "skill_source": None,
                "skill_called": None,
                "asked_again": asked_again,
                "skill_service_error": service_error,
                "usage": usage,
                "context_exceeded": exceeded,
            }
        service_error = data.get("skill_service_error") or service_error
        code = extract_code(reply)
        skill_id, skill_code = data.get("skill_id"), data.get("skill_code")
        skill_problem = None
        if skill_code:
            # Define the helper the reply is told to call. It passed the gateway's
            # static check before it was stored.
            skill_problem = execute_code(skill_code, namespace)
            is_new = data.get("skill_source") in ("synthesized", "refined")
            if skill_problem is None and is_new:
                skill_problem = _validate_skill(data, namespace)
                if skill_problem is None and data.get("skill_example_call"):
                    _send_skill_feedback(skill_id, True, None, validation=True)
            if skill_problem:
                _send_skill_feedback(skill_id, False, skill_problem, validation=True)
            elif not calls_skill(code, skill_code):
                asked_again = True
                second, second_data = _post_chat(
                    question,
                    use_skills,
                    must_call_skill_id=skill_id,
                    intermediate_step=intermediate_step,
                    agent_view=agent_view,
                )
                usage += second_data.get("usage") or []
                if calls_skill(extract_code(second), skill_code):
                    reply, code = second, extract_code(second)

        skill_called = calls_skill(code, skill_code) if skill_code else None
        printed, names = "", []
        if skill_problem and skill_called:
            error = skill_problem
        elif not code.strip():
            # Running nothing succeeds, so an empty reply has to be caught here.
            error = "The reply contained no code."
        else:
            error, printed, names = _run_answer(
                code, namespace, allow_patient_level=intermediate_step
            )
        if not skill_problem:
            _send_skill_feedback(skill_id, error is None, error, called=skill_called is not False)
        if error is None:
            break
        previous_code = code

    ok = error is None
    print(
        f"{'OK' if ok else 'FAILED'} after {attempts} attempt(s)"
        + (f" using skill '{data.get('skill_name')}'" if data.get("skill_name") else "")
        + ("" if ok else f": {error}")
    )
    return {
        "ok": ok,
        "attempts": attempts,
        "reply": reply,
        "code": code,
        "error": error,
        "skill_id": data.get("skill_id"),
        "skill_source": data.get("skill_source"),
        "skill_called": skill_called,
        "asked_again": asked_again,
        "skill_service_error": service_error,
        "usage": usage,
        "context_exceeded": False,
        "agent": data.get("agent"),
        "printed": printed,
        "answer_names": names,
    }


# ── Supervisor ───────────────────────────────────────────────────────────────


def _post_json(path: str, body: dict, timeout: int = LLM_TIMEOUT) -> dict:
    """POST to the gateway. Returns the JSON reply, or {"error": ...} when it fails."""
    try:
        resp = requests.post(f"{LLM_GATEWAY_URL}{path}", json=body, timeout=timeout)
    except requests.exceptions.RequestException as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return {"error": f"Error {resp.status_code}: {detail}"[:300]}
    return resp.json()


def _snapshot(namespace: dict) -> dict:
    return {name: id(value) for name, value in namespace.items()}


def _step_value(namespace: dict, before: dict, name: str):
    """The result of one step: its own variable, else `result`, else the last new value."""
    changed = [
        key
        for key, value in namespace.items()
        if before.get(key) != id(value) and not key.startswith("_") and not callable(value)
    ]
    for key in (name, "result"):
        if key in changed:
            return namespace[key]
    for key in reversed(changed):
        if type(namespace[key]).__name__ not in ("module", "Engine", "Connection"):
            return namespace[key]
    return None


def _describe(value) -> tuple[str, list[str]]:
    """What a step variable holds, as the supervisor is told: its type and column names."""
    if isinstance(value, pd.DataFrame):
        return f"DataFrame, {len(value.columns)} columns", [str(c) for c in value.columns]
    if isinstance(value, pd.Series):
        index = value.index.name or "index"
        return "Series", [str(index), str(value.name or "value")]
    return type(value).__name__, []


def run_supervised(
    question: str,
    max_retries: int = 1,
    namespace: dict | None = None,
    refine_skills: bool = True,
    synthesize_skills: bool = True,
    domain_agents: bool = True,
) -> dict:
    """Answer a question in steps: the supervisor plans, an agent does each step, and the
    supervisor writes the code that combines them.

    A step is done by the agent of its view's domain, which looks up that domain's skills
    itself. With `domain_agents` false the ordinary copilot does it, with every view and
    a skill matched by similarity.

    The steps run in a copy of the namespace, so their variables (which may list
    patients) never reach the notebook. Only what the combining code defines is copied
    back, and that code is held to the usual rule: no person identifier in a result.

    A plan with one step, an unusable plan, a failed step or failed combining code falls
    back to the ordinary copilot on the whole question; `supervisor["fallback"]` says
    why, so the evaluation can count it.
    """
    if namespace is None:
        try:
            namespace = get_ipython().user_ns  # noqa: F821
        except NameError:
            namespace = globals()
    record = {"steps": 0, "steps_with_skill": 0, "fallback": None, "step_error": None}
    record["agents"] = []
    usage: list[dict] = []

    def fallback(reason: str, attempts: int = 0, service_error=None) -> dict:
        record["fallback"] = reason
        result = run_assistant(
            question,
            use_skills=True,
            max_retries=max_retries,
            namespace=namespace,
            refine_skills=refine_skills,
            synthesize_skills=synthesize_skills,
        )
        result["attempts"] = result.get("attempts", 0) + attempts
        result["supervisor"] = record
        result["usage"] = usage + (result.get("usage") or [])
        result["skill_service_error"] = result.get("skill_service_error") or service_error
        return result

    plan = _post_json(
        "/chat/spe/plan",
        {
            "question": question,
            "permit_id": PERMIT_ID,
            "available_views": available_views,
            "view_schemas": view_schemas,
            "user_id": PERMIT_ID,
        },
    )
    usage += plan.get("usage") or []
    if plan.get("service_error"):
        return fallback("supervisor unavailable", service_error=plan["service_error"])
    steps = plan.get("steps") or []
    record["steps"] = len(steps)
    if plan.get("error") or not steps:
        return fallback("no usable plan")
    if len(steps) == 1:
        return fallback("one step")

    work = dict(namespace)
    attempts = 0
    done = []
    first_skill = None
    for step in steps:
        work.pop("result", None)
        before = _snapshot(work)
        outcome = run_assistant(
            _step_question(step, done),
            use_skills=True,
            max_retries=max_retries,
            namespace=work,
            refine_skills=refine_skills,
            synthesize_skills=synthesize_skills,
            intermediate_step=True,
            agent_view=step["view"] if domain_agents else None,
        )
        attempts += outcome.get("attempts", 0)
        usage += outcome.get("usage") or []
        if outcome.get("agent"):
            record["agents"].append(outcome["agent"])
        if outcome.get("skill_service_error"):
            return fallback("skill model unavailable", attempts, outcome["skill_service_error"])
        if outcome.get("skill_called"):
            record["steps_with_skill"] += 1
            first_skill = first_skill or (outcome.get("skill_id"), outcome.get("skill_source"))
        value = _step_value(work, before, step["name"]) if outcome.get("ok") else None
        if value is None:
            record["step_error"] = outcome.get("error") or "the step left no result"
            record["step_code"] = (outcome.get("code") or "")[:1500]
            return fallback(f"{step['name']} failed", attempts)
        work[step["name"]] = value
        kind, columns = _describe(value)
        done.append({**step, "code": outcome.get("code", ""), "kind": kind, "columns": columns})

    code, error = "", None
    work.pop("result", None)
    before_final = _snapshot(work)
    for _ in range(max_retries + 1):
        attempts += 1
        reply = _post_json(
            "/chat/spe/combine",
            {
                "question": question,
                "permit_id": PERMIT_ID,
                "view_schemas": view_schemas,
                "steps": done,
                "combine": plan.get("combine", ""),
                "user_id": PERMIT_ID,
                "previous_code": code or None,
                "execution_error": error,
            },
        )
        usage += reply.get("usage") or []
        if reply.get("skill_service_error"):
            return fallback("supervisor unavailable", attempts, reply["skill_service_error"])
        if reply.get("error") or reply.get("context_exceeded"):
            return fallback("combine failed", attempts)
        code = extract_code(reply.get("reply", ""))
        # Clear what a failed attempt defined, so the check below sees every name again.
        for name in [n for n in work if n not in before_final]:
            del work[name]
        error, printed = "The reply contained no code.", ""
        if code.strip():
            error, printed, _ = _run_answer(code, work)
        if error is None:
            break
    if error is not None:
        record["step_error"], record["step_code"] = error, code[:1500]
        return fallback("combine failed", attempts)

    # Only what the combining code defined goes back to the notebook, and never a table
    # that still has a person identifier (execute_code checks new names only, and the
    # code may have reused a step's name).
    step_names = {s["name"] for s in done}
    names = []
    for name, value in work.items():
        if name.startswith("_") or name in step_names or before_final.get(name) == id(value):
            continue
        if isinstance(value, pd.DataFrame) and any(c in value.columns for c in _ID_COLUMNS):
            continue
        namespace[name] = value
        names.append(name)
    program = "\n\n".join(
        [f"# {s['name']}: {s['task']}\n{s['code']}" for s in done] + [f"# combine\n{code}"]
    )
    print(f"OK after {attempts} attempt(s), supervised in {len(done)} steps")
    skill_id, skill_source = first_skill or (None, None)
    return {
        "ok": True,
        "attempts": attempts,
        "reply": reply.get("reply", ""),
        "code": program,
        "error": None,
        "skill_id": skill_id,
        "skill_source": skill_source,
        "skill_called": record["steps_with_skill"] > 0,
        "asked_again": False,
        "skill_service_error": None,
        "supervisor": record,
        "usage": usage,
        "context_exceeded": False,
        "printed": printed,
        "answer_names": names,
    }


def _known_columns(columns: list[str], code: str) -> list[str]:
    """Column names that are safe to name in a question: plain names that the step's
    own code or a view uses. Anything else (a pivot can turn values into column names)
    is replaced, as the gateway does for the supervisor (supervisor.safe_columns)."""
    names = {c for cols in view_schemas.values() for c in cols}
    out = []
    for column in columns[:30]:
        column = str(column)
        plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", column) is not None
        out.append(column if plain and (column in names or column in code) else "<column>")
    return out


def _step_question(step: dict, earlier: list[dict] | None = None) -> str:
    """The question the copilot gets for one step.

    Earlier steps are named with their type and column names, so the step can use their
    variables instead of guessing names. The gateway cannot be imported in the SPE image,
    so the wording lives here.
    """
    text_ = f"{step['task']}\nUse the view {step['view']}."
    if earlier:
        lines, example = [], ""
        for prev in earlier:
            shape = prev.get("kind") or "a value"
            columns = _known_columns(prev.get("columns") or [], prev.get("code") or "")
            if columns:
                shape += " with columns " + ", ".join(columns)
            lines.append(f"- {prev['name']}: {shape} ({prev.get('task', '')})")
            # The example has to fit the type: a list has no columns to index.
            if prev.get("kind") in ("list", "set", "tuple", "Series"):
                example = f", for example df[df['pseudo_id'].isin({prev['name']})]"
            elif "pseudo_id" in columns:
                example = f", for example df.merge({prev['name']}, on='pseudo_id')"
        text_ += (
            "\nEarlier steps already ran. Their results are in these Python variables; use "
            "them and do not load that data again:\n" + "\n".join(lines) + "\nThey are not "
            "database tables: SQL cannot read them. Load this step's own data with SQL and "
            f"combine it with them in pandas{example}. Never pass a list of patients to SQL."
        )
    if step.get("result"):
        text_ += f"\nThe result should be: {step['result']}."
    return text_ + f"\nAssign the result to a variable named {step['name']}."
