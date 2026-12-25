"""
IPython kernel startup for SPE containers.
Runs automatically on every kernel start — no cell execution needed.
Provides: engine, pd, available_views, ask_assistant(), run_assistant()
"""

import ast
import contextlib
import io
import itertools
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
# The projection's pseudonyms are md5 digests.
_PSEUDONYM = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", re.IGNORECASE)
_NOT_DATA = ("module", "Engine", "Connection", "TextClause", "Select")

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


def _shows_identifier(text_: str) -> bool:
    return _PSEUDONYM.search(text_) is not None


def _is_data(value) -> bool:
    """Whether a value can be an answer, as opposed to a function, module or connection."""
    return not callable(value) and type(value).__name__ not in _NOT_DATA


def _is_id_column(name, column) -> bool:
    """Whether a column named `name` identifies patients.

    The views' pseudo_id is text. A numeric column of that name holds counts, as in
    df.groupby("sex")["pseudo_id"].nunique().reset_index(). An all-empty one is the
    pseudo_id of an anonymised permit, still one row per patient. person_id is an integer
    in the CDM views, so it cannot be told from a count and always counts as an ID.
    """
    if name not in _ID_COLUMNS:
        return False
    counts = pd.api.types.is_numeric_dtype(column) and bool(column.notna().any())
    return name != "pseudo_id" or not counts


def _holds_patients(value) -> bool:
    """Whether a value has one entry per patient, or names patients.

    A table is judged by its ID columns (see _is_id_column) and index names, and anything
    else by its first entries, where a pseudonym shows.
    """
    if isinstance(value, pd.DataFrame):
        if any(name in _ID_COLUMNS for name in value.index.names):
            return True
        if any(_is_id_column(name, value.iloc[:, i]) for i, name in enumerate(value.columns)):
            return True
        texts = [value[c] for c in value.columns.unique() if value.columns.tolist().count(c) == 1]
        return any(_holds_patients(c) for c in texts if not pd.api.types.is_numeric_dtype(c))
    if isinstance(value, (pd.Series, pd.Index)):
        if isinstance(value, pd.Series):
            # A count per group may be named after the ID column; an index may not.
            if any(name in _ID_COLUMNS for name in value.index.names):
                return True
            # The ID column itself, taken out of a table, still has the table's row numbers.
            if _is_id_column(value.name, value) and isinstance(value.index, pd.RangeIndex):
                return True
            if _holds_patients(value.index):
                return True
        first = value.dropna()[:20] if not isinstance(value, pd.MultiIndex) else value[:20]
        return any(_shows_identifier(str(v)) for v in first)
    if isinstance(value, dict):
        return any(_holds_patients(v) for v in itertools.islice(value.values(), 20)) or any(
            _shows_identifier(str(k)) for k in itertools.islice(value, 20)
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_holds_patients(v) for v in itertools.islice(value, 20))
    if type(value).__name__ in ("DataFrameGroupBy", "SeriesGroupBy"):
        return True
    if type(value).__name__ == "ndarray":
        return any(_shows_identifier(str(v)) for v in value.ravel()[:20])
    return isinstance(value, str) and _shows_identifier(value)


def _assigned_names(code: str) -> list[str]:
    """Names the code itself assigns, in order, without loop and `with` variables."""
    found = []

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                parts = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
                for part in parts:
                    # `df["x"] = ...` changes df, so df counts as assigned, and x does not.
                    while isinstance(part, (ast.Subscript, ast.Attribute, ast.Starred)):
                        part = part.value
                    if isinstance(part, ast.Name):
                        found.append(part.id)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(code))
    return found


def _printed_a_number(code: str, printed: str) -> bool:
    """Whether the output has a number that the code worked out. A digit that the code
    only wrote in its own text, as in print("Step 1 done"), is not an answer."""
    literals = {
        node.value
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    for literal in sorted(literals, key=len, reverse=True):
        if len(literal) > 1 and re.search(r"\d", literal):
            printed = printed.replace(literal, " ")
    return re.search(r"\d", printed) is not None


def _refusal(code: str, namespace: dict, before: dict, printed: str) -> str | None:
    """Why what the code produced is not an answer, or None when it is one.

    Patient-level tables may be used on the way. What counts is the answer: `result` if
    the code assigned it, and otherwise what it assigned last. A number the code printed
    is an answer too. Identifiers may not be printed in any case.

    This catches what generated code does by accident. It recognises the views' text
    pseudonyms and the ID column names, not an identifier that the code has shortened or
    turned into something else, and not rows that describe a patient without an ID. What
    a researcher can read is set by the permit's views, and what leaves by the airlock.
    """
    changed = {n for n, v in namespace.items() if n not in before or before[n] is not v}
    names = [
        n
        for n in _assigned_names(code)
        if n in changed and not n.startswith("_") and _is_data(namespace[n])
    ]
    if not names:
        return None
    answer = "result" if "result" in names else names[-1]
    if not _holds_patients(namespace[answer]):
        return None
    if _printed_a_number(code, printed) and not any(c in printed for c in _ID_COLUMNS):
        return None
    return (
        f"Result {answer} contains a person identifier column; "
        "aggregate instead of returning one row per person."
    )


_IDS_SHOWN = "The printed output contains person identifiers; print only the aggregate."


def _execute(code: str, namespace: dict, allow_patient_level: bool) -> tuple[str | None, str]:
    """Run code in `namespace`. Returns (error or None, what it printed).

    What the code prints, to stdout or stderr, is held back until it has been checked, and
    is not shown when it contains person identifiers.
    """
    before = dict(namespace)  # holds the values, so an old and a new one cannot be mixed up
    output, warned = io.StringIO(), io.StringIO()
    # In a notebook, display() does not go through stdout, where it could be checked.
    had_display = "display" in namespace
    if not had_display:
        namespace["display"] = print
    ipython = sys.modules.get("IPython.display")
    ipython_display = getattr(ipython, "display", None)
    if ipython_display is not None:
        ipython.display = print
    error = None
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(warned):
            exec(compile(code, "<assistant>", "exec"), namespace)  # noqa: S102
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        # Also when the code is interrupted, or the evaluation's time limit ends it.
        if ipython_display is not None:
            ipython.display = ipython_display
        if not had_display and namespace.get("display") is print:
            del namespace["display"]
    printed = output.getvalue()
    hidden = _shows_identifier(printed) or _shows_identifier(warned.getvalue())
    if error is None and not allow_patient_level:
        error = _IDS_SHOWN if hidden else _refusal(code, namespace, before, printed)
    if hidden:
        print("[output not shown: it contains person identifiers]")
    else:
        print(printed, end="")
        print(warned.getvalue(), end="", file=sys.stderr)
    return error, printed


def execute_code(code: str, namespace: dict, allow_patient_level: bool = False) -> str | None:
    """Run code in `namespace`. Returns None on success, otherwise a short error text.

    An answer with one row per person counts as a failure: the copilot is meant to
    produce aggregates (see _refusal). Only one step of a supervised question may give
    one (`allow_patient_level`); it stays in the SPE and a later step aggregates it.
    """
    return _execute(code, namespace, allow_patient_level)[0]


def _run_answer(
    code: str, namespace: dict, allow_patient_level: bool = False
) -> tuple[str | None, str, list[str]]:
    """Run code in a workspace of its own and keep what may be kept.

    Returns (error or None, what it printed, the names it left in `namespace`). A failed
    or refused attempt leaves no variable behind, and neither does a patient-level table
    that was only used on the way to the answer. The workspace is a shallow copy: code that
    changes an existing object in place, such as df["x"] = 1, changes the notebook's own.
    """
    work = dict(namespace)
    error, printed = _execute(code, work, allow_patient_level)
    if error is not None:
        return error, printed, []
    names = []
    for name, value in work.items():
        if name in namespace and namespace[name] is value:
            continue
        if name == "__builtins__" or (not allow_patient_level and _holds_patients(value)):
            continue
        names.append(name)
    for name in names:
        namespace[name] = work[name]
    return None, printed, names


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


def _validate_skill(data: dict, namespace: dict, for_step: bool = False) -> str | None:
    """Run a new skill's own example call. Returns what is wrong with the skill, or None.

    Everything runs on a copy of the namespace, so the results are not left behind.

    A skill written for a step may return patients. Whether it does is seen here and noted
    in `data` ("skill_patient_level": true or false), because the model that wrote it may
    have said nothing, or the wrong thing. Any other skill is refused when it returns
    patients.
    """
    allowed = for_step or bool(data.get("skill_patient_level"))
    if data.get("skill_regression_call"):
        # A revised skill must still do what the skill it replaces did.
        broken = execute_code(data["skill_regression_call"], dict(namespace), allowed)
        if broken:
            return f"The revised helper no longer runs its original example call: {broken}"
    if data.get("skill_example_call"):
        work = dict(namespace)
        broken = execute_code(data["skill_example_call"], work, allowed)
        if broken:
            return f"The helper does not run its own example call: {broken}"
        made = [v for n, v in work.items() if n not in namespace or namespace[n] is not v]
        data["skill_patient_level"] = any(_holds_patients(value) for value in made)
    return None


def _send_skill_feedback(
    skill_id,
    ok: bool,
    error: str | None,
    called: bool = True,
    validation: bool = False,
    returns_patients: bool | None = None,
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
                "returns_patients": returns_patients,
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
    answer_names (what the code that counted printed and assigned).

    The code runs in a workspace of its own. The variables it defines are then left in the
    notebook, except tables with one row per patient, which it may use on the way to an
    aggregate but which are thrown away.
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
                skill_problem = _validate_skill(data, namespace, intermediate_step)
                if skill_problem is None and data.get("skill_example_call"):
                    _send_skill_feedback(
                        skill_id,
                        True,
                        None,
                        validation=True,
                        returns_patients=bool(data.get("skill_patient_level")),
                    )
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
            # A new skill without an example call is first seen at work here.
            unseen = skill_code and is_new and not data.get("skill_example_call")
            _send_skill_feedback(
                skill_id,
                error is None,
                error,
                called=skill_called is not False,
                returns_patients=(
                    True if unseen and any(_holds_patients(namespace[n]) for n in names) else None
                ),
            )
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


def write_skill(
    question: str,
    result: dict,
    namespace: dict,
    agent_view: str | None = None,
    attempts: int = 2,
) -> dict:
    """Have a skill written for a question that run_assistant has answered, also when the
    answer was fine. This is how a library is built on purpose; it changes no answer.

    `agent_view` is the view of a step, whose skill may return patients. The skill is
    tested by running its own example call. If that fails it is rejected, and one more is
    written with the error. Returns {"status", "skill_id", "skill_service_error", "usage"},
    where status is "validated", "rejected" or "none" (nothing usable was written), and
    "error" when the gateway refused the request.
    """
    code, error = result.get("code") or "", result.get("error")
    schemas = {agent_view: view_schemas.get(agent_view, [])} if agent_view else view_schemas
    out = {"status": "none", "skill_id": None, "skill_service_error": None, "usage": []}
    for _ in range(attempts):
        data = _post_json(
            "/skills/write",
            {
                "question": question,
                "permit_id": PERMIT_ID,
                "code": code,
                "execution_error": error,
                "view_schemas": schemas,
                "user_id": PERMIT_ID,
                "intermediate_step": agent_view is not None,
            },
        )
        out["usage"] += data.get("usage") or []
        out["skill_service_error"] = data.get("skill_service_error")
        if out["skill_service_error"]:
            return out
        if data.get("error"):
            # The gateway refused or did not answer this request. That is this question's
            # problem, not a model that is down, so it must not stop a run.
            out["error"] = data["error"]
            return out
        if data.get("skill_id") is None:
            continue
        out["skill_id"] = data["skill_id"]
        work = dict(namespace)
        problem = execute_code(data["skill_code"], work)
        if problem is None and not data.get("skill_example_call"):
            problem = "The skill has no example call to test it with."
        problem = problem or _validate_skill(data, work, for_step=agent_view is not None)
        _send_skill_feedback(
            data["skill_id"],
            problem is None,
            problem,
            validation=True,
            returns_patients=None if problem else bool(data.get("skill_patient_level")),
        )
        out["status"] = "rejected" if problem else "validated"
        if problem is None:
            break
        code, error = f"{data['skill_code']}\n\n{data.get('skill_example_call') or ''}", problem
    return out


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
    back, under the same rule as any other copilot code: it may use patient-level tables
    on the way, but the answer and the printed output must be aggregates.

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
        error, printed, made = "The reply contained no code.", "", []
        if code.strip():
            error, printed, made = _run_answer(code, work)
        if error is None:
            break
    if error is not None:
        record["step_error"], record["step_code"] = error, code[:1500]
        return fallback("combine failed", attempts)

    # Only what the combining code defined goes back to the notebook, without the steps'
    # own variables. _run_answer has already left out every patient-level value.
    step_names = {s["name"] for s in done}
    names = [n for n in made if not n.startswith("_") and n not in step_names]
    for name in names:
        namespace[name] = work[name]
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
