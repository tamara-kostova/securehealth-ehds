"""
IPython kernel startup for SPE containers.
Runs automatically on every kernel start — no cell execution needed.
Provides: engine, pd, available_views, ask_assistant(), run_assistant()
"""

import os
import re

import pandas as pd
import requests
from sqlalchemy import create_engine, text

PERMIT_ID = os.environ.get("PERMIT_ID", "unknown")
LLM_GATEWAY_URL = os.environ.get("LLM_GATEWAY_URL", "http://host.docker.internal:8006")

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
            },
            timeout=180,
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


def _row_level_frames(namespace: dict, before: set) -> list[str]:
    """Names of DataFrames created by the code that still carry a person identifier."""
    flagged = []
    for name, value in namespace.items():
        if name in before or name.startswith("_") or not isinstance(value, pd.DataFrame):
            continue
        if any(col in value.columns for col in _ID_COLUMNS):
            flagged.append(name)
    return flagged


def execute_code(code: str, namespace: dict) -> str | None:
    """Run code in `namespace`. Returns None on success, otherwise a short error text.

    A result that keeps a person identifier column counts as a failure: the copilot is
    meant to produce aggregates.
    """
    before = set(namespace)
    try:
        exec(compile(code, "<assistant>", "exec"), namespace)  # noqa: S102
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"[:500]
    flagged = _row_level_frames(namespace, before)
    if flagged:
        return (
            f"Result {flagged[0]} contains a person identifier column; "
            "aggregate instead of returning one row per person."
        )
    return None


def _send_skill_feedback(skill_id, ok: bool, error: str | None) -> None:
    if skill_id is None:
        return
    try:
        requests.post(
            f"{LLM_GATEWAY_URL}/skills/{skill_id}/feedback",
            json={"ok": ok, "error": error, "permit_id": PERMIT_ID, "user_id": PERMIT_ID},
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
    previous_code: str | None = None,
    problem: str | None = None,
) -> dict:
    """Ask the copilot, run the code it returns, and retry once if the code fails.

    When the code fails, the error is sent back to the gateway, which can then have a
    more capable model write a helper skill, or revise the stored skill the code used
    (unless `refine_skills` is false). Each run of code that used a skill is reported to
    the gateway, so a skill is only kept once it has actually worked here.

    To report that an earlier answer ran but was wrong, pass its code as `previous_code`
    and what was wrong as `problem`; the first request then goes out as a retry.

    Returns a dict with: ok, attempts, reply, code, error, skill_id, skill_source.
    The variables the code defines are left in the notebook namespace.
    """
    global last_assistant_response
    if namespace is None:
        try:
            namespace = get_ipython().user_ns  # noqa: F821
        except NameError:
            namespace = globals()

    error = problem
    reply, code, data = "", "", {}
    attempts = 0
    for _ in range(max_retries + 1):
        attempts += 1
        reply, data = _post_chat(question, use_skills, previous_code, error, refine_skills)
        last_assistant_response = data
        if not data:
            return {
                "ok": False,
                "attempts": attempts,
                "reply": reply,
                "code": "",
                "error": reply,
                "skill_id": None,
                "skill_source": None,
            }
        code = extract_code(reply)
        error = None
        if data.get("skill_code"):
            # Define the helper the reply is told to call. It passed the gateway's
            # static check before it was stored.
            error = execute_code(data["skill_code"], namespace)
        if error is None and data.get("skill_regression_call"):
            # A revised skill must still do what the skill it replaces did. Run the old
            # example call on a copy of the namespace, so its result is not kept.
            broken = execute_code(data["skill_regression_call"], dict(namespace))
            if broken:
                error = f"The revised helper no longer runs its original example call: {broken}"
        if error is None:
            error = execute_code(code, namespace)
        _send_skill_feedback(data.get("skill_id"), error is None, error)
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
    }
