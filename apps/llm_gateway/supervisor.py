"""
Supervisor for the SPE copilot: split a question into steps, then combine their results.

A question such as "how many women born before 1960 had an inpatient visit?" needs two
results joined. The supervisor (a capable model, `SUPERVISOR_PROVIDER`) plans at most
three steps, one view each. Every step goes through the ordinary copilot path, with the
small model and the stored skills, and its result stays in the SPE as a variable
(`step1`, `step2`, ...). The supervisor then writes the code that combines them.

The supervisor sees the question, the view and column names, the code the small model
wrote and the column names of each step's result. It never sees a value: column names
it cannot recognise are replaced, and error text is masked as everywhere else
(error_scrub.py). The code it writes runs in the SPE like any other copilot code.

This module holds the prompts and the checks; the endpoints are in main.py and the
notebook side is `run_assistant(..., supervise=True)` in spe_startup.py, which also
words each step's question (`_step_question`: spe_startup runs in the SPE image and
cannot import the gateway).
"""

import json
import re

MAX_STEPS = 3
STEP_NAME = re.compile(r"^step[1-3]$")

PLAN_SYSTEM = """You plan health data analyses for a smaller coding model.
The data is a set of database views. You see only view and column names, never rows.

Split the question into steps that the smaller model can do one at a time:
- At most 3 steps. Each step reads ONE view and produces ONE result.
- Name the steps step1, step2, step3, in order.
- Prefer steps whose result is a count or a small table. Use a list of patients
  (one row per pseudo_id) only when a later step must be restricted to those patients.
- Say exactly what the step's result looks like, including its column names.
- If one query on one view answers the question, return a single step. A question that
  needs columns of two views needs a step for each of them.
- Use only the view and column names you are given, and the codes written in the question.

Reply with JSON only, no markdown:
{"steps": [{"name": "step1", "view": "<view>", "task": "<what to compute>",
            "result": "<shape and column names of the result>"}],
 "combine": "<how the step results give the answer>"}"""

COMBINE_SYSTEM = """You write the last piece of an analysis inside a secure environment.
Earlier steps have already run. Their results are in variables named step1, step2,
step3; you are told what each one holds and its column names, never its values.

Write Python that combines those variables into the answer to the question:
- `pd` (pandas) and `engine` are loaded. The step variables already hold the data: use
  them and do not run the steps again. Query a view only if a step result is missing
  something.
- The answer must be an aggregate: a number, or a small table of counts or averages.
  Never leave one row per patient in a variable, not even on the way to the answer, and
  do not print patient identifiers. Go from the step variables to the aggregate in one
  expression, for example:
    result = len(set(step1["pseudo_id"]) & set(step2["pseudo_id"]))   # DataFrames
    result = len(set(step1) & set(step2))                             # lists
    result = step1.merge(step2, on="pseudo_id").groupby("<column>").size().reset_index(name="n")
- Assign the answer to the variable `result` and print it.

Reply with one Python code block and nothing else."""


def parse_plan(raw: str, view_schemas: dict[str, list[str]]) -> tuple[list[dict], str] | None:
    """The steps and the combining note of a plan, or None when the plan is unusable."""
    # A small model may think aloud and correct itself, so its last usable plan counts.
    for plan in reversed(_json_objects(raw or "")):
        checked = _check_plan(plan, view_schemas)
        if checked:
            return checked
    return None


def _json_objects(text: str) -> list[dict]:
    """The outermost JSON objects in a text, in order. Anything around them is skipped."""
    decoder, found, position = json.JSONDecoder(), [], 0
    while (position := text.find("{", position)) != -1:
        try:
            value, position = decoder.raw_decode(text, position)
            found.append(value)
        except json.JSONDecodeError:
            position += 1
    return found


def _check_plan(plan: dict, view_schemas: dict[str, list[str]]) -> tuple[list[dict], str] | None:
    steps = plan.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        return None
    clean = []
    for position, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            return None
        name, view = str(step.get("name", "")).strip(), str(step.get("view", "")).strip()
        task = str(step.get("task", "")).strip()
        if name != f"step{position}" or not STEP_NAME.match(name):
            return None
        if view not in view_schemas or not task:
            return None
        clean.append(
            {
                "name": name,
                "view": view,
                "task": task[:400],
                "result": str(step.get("result", "")).strip()[:300],
            }
        )
    return clean, str(plan.get("combine", "")).strip()[:400]


def safe_columns(columns: list[str], known: set[str]) -> list[str]:
    """Column names of a step result, with any name not seen outside the SPE replaced.

    A pivot can turn data values into column names (years, concept IDs), so a name is
    kept only if all its words already appear in the question, the views or the code.
    """
    out = []
    for column in columns[:30]:
        words = re.findall(r"[A-Za-z0-9_]+", str(column))
        if words and all(w.lower() in known and not w.isdigit() for w in words):
            out.append(str(column))
        else:
            out.append("<column>")
    return out


def describe_steps(steps: list[dict], known: set[str]) -> str:
    """The supervisor's view of the steps that ran: task, code and result shape."""
    parts = []
    for step in steps:
        kind = step.get("kind") or "unknown"
        shape = kind
        if step.get("columns"):
            shape += " with columns " + ", ".join(safe_columns(step["columns"], known))
        parts.append(
            f"{step['name']} (view {step.get('view', '?')}): {step.get('task', '')}\n"
            f"It holds: {shape}.\n"
            f"Code that produced it:\n```python\n{(step.get('code') or '')[:1500]}\n```"
        )
    return "\n\n".join(parts)
