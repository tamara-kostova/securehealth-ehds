"""Supervisor mode: the plan, the steps in the SPE, and the combining code."""

import importlib
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from apps.llm_gateway.main import app
from apps.llm_gateway.supervisor import describe_steps, parse_plan, safe_columns

client = TestClient(app)
SCHEMAS = {
    "persons": ["pseudo_id", "gender_concept_id", "year_of_birth"],
    "visits": ["pseudo_id", "visit_concept_id", "visit_start_date"],
}
FENCE = "`" * 3


def _plan(*steps, combine="count the overlap"):
    return json.dumps({"steps": list(steps), "combine": combine})


def _step(n, view="persons", task="women born before 1960"):
    return {"name": f"step{n}", "view": view, "task": task, "result": "pseudo_id per patient"}


# ── Plan parsing ─────────────────────────────────────────────────────────────


def test_a_valid_plan_is_parsed():
    steps, combine = parse_plan(_plan(_step(1), _step(2, "visits", "inpatient")), SCHEMAS)
    assert [s["name"] for s in steps] == ["step1", "step2"]
    assert steps[1]["view"] == "visits" and combine == "count the overlap"


def test_a_plan_inside_fences_or_text_is_found():
    raw = f"Here is the plan:\n{FENCE}json\n{_plan(_step(1))}\n{FENCE}"
    assert parse_plan(raw, SCHEMAS) is not None


def test_the_last_usable_plan_counts_when_the_model_corrects_itself():
    first = _plan(_step(1), combine="cannot be combined")
    second = _plan(_step(1), _step(2, "visits", "inpatient"))
    raw = f"{FENCE}json\n{first}\n{FENCE}\nBetter:\n{FENCE}json\n{second}\n{FENCE}"
    assert len(parse_plan(raw, SCHEMAS)[0]) == 2
    # An unusable correction does not discard the usable plan before it.
    assert len(parse_plan(second + _plan(), SCHEMAS)[0]) == 2


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        _plan(),  # no steps
        _plan(_step(1), _step(2), _step(3), _step(4)),  # more than three
        _plan(_step(1, view="drugs")),  # a view the permit does not have
        _plan({**_step(1), "name": "patients"}),  # not named step1
        _plan(_step(2)),  # out of order
        _plan({**_step(1), "task": ""}),
        json.dumps(["step1"]),
    ],
)
def test_an_unusable_plan_is_refused(raw):
    assert parse_plan(raw, SCHEMAS) is None


def test_column_names_made_from_data_values_are_hidden():
    known = {"gender_concept_id", "n", "pseudo_id"}
    assert safe_columns(["gender_concept_id", "n", "1987", "Viral sinusitis"], known) == [
        "gender_concept_id",
        "n",
        "<column>",
        "<column>",
    ]


def test_the_supervisor_is_told_shapes_not_values():
    text_ = describe_steps(
        [{"name": "step1", "view": "persons", "task": "t", "code": "x = 1", "kind": "int"}],
        set(),
    )
    assert "step1" in text_ and "It holds: int." in text_


# ── Gateway endpoints ────────────────────────────────────────────────────────


def _supervisor(*contents):
    mock = MagicMock()
    mock.chat.side_effect = [MagicMock(content=c, tool_calls=[]) for c in contents]
    return mock


def _plan_request(question="How many women born before 1960 had an inpatient visit?"):
    return {
        "question": question,
        "permit_id": "p-1",
        "available_views": list(SCHEMAS),
        "view_schemas": SCHEMAS,
    }


def test_plan_endpoint_returns_the_steps_and_sends_only_names():
    sup = _supervisor(_plan(_step(1), _step(2, "visits", "inpatient")))
    with (
        patch("apps.llm_gateway.main.get_supervisor_provider", return_value=sup),
        patch("apps.llm_gateway.main.log_event") as log,
    ):
        resp = client.post("/chat/spe/plan", json=_plan_request())
    assert resp.status_code == 200
    assert [s["name"] for s in resp.json()["steps"]] == ["step1", "step2"]
    prompt = sup.chat.call_args.kwargs["messages"][0]["content"]
    assert "visits: pseudo_id, visit_concept_id, visit_start_date" in prompt
    assert log.call_args.args[0] == "llm.supervisor_plan"


def test_an_unusable_plan_comes_back_empty():
    sup = _supervisor("I cannot plan this.")
    with (
        patch("apps.llm_gateway.main.get_supervisor_provider", return_value=sup),
        patch("apps.llm_gateway.main.log_event"),
    ):
        resp = client.post("/chat/spe/plan", json=_plan_request())
    assert resp.json()["steps"] == [] and resp.json()["service_error"] is None


def test_an_unreachable_supervisor_is_reported_not_hidden():
    sup = MagicMock()
    sup.chat.side_effect = RuntimeError("insufficient_quota")
    with patch("apps.llm_gateway.main.get_supervisor_provider", return_value=sup):
        resp = client.post("/chat/spe/plan", json=_plan_request())
    assert "insufficient_quota" in resp.json()["service_error"]


def test_a_question_with_a_patient_identifier_is_refused_before_planning():
    sup = _supervisor(_plan(_step(1)))
    with (
        patch("apps.llm_gateway.main.get_supervisor_provider", return_value=sup),
        patch("apps.llm_gateway.main.log_event"),
    ):
        resp = client.post("/chat/spe/plan", json=_plan_request("Visits of patient 123-45-6789?"))
    assert resp.status_code == 400
    sup.chat.assert_not_called()


def test_combine_masks_the_error_and_hides_unknown_column_names():
    sup = _supervisor(f"{FENCE}python\nresult = len(step1)\n{FENCE}")
    body = {
        "question": "How many women had an inpatient visit?",
        "permit_id": "p-1",
        "view_schemas": SCHEMAS,
        "steps": [
            {
                "name": "step1",
                "view": "persons",
                "task": "women",
                "code": "step1 = pd.read_sql('SELECT pseudo_id FROM persons', engine)",
                "kind": "DataFrame, 2 columns",
                "columns": ["pseudo_id", "Viral sinusitis"],
            }
        ],
        "previous_code": "result = int(step1['pseudo_id'][0])",
        "execution_error": "ValueError: invalid literal for int(): '3fa9c2e17b04'",
    }
    with (
        patch("apps.llm_gateway.main.get_supervisor_provider", return_value=sup),
        patch("apps.llm_gateway.main.log_event") as log,
    ):
        resp = client.post("/chat/spe/combine", json=body)
    assert resp.status_code == 200 and "result = len(step1)" in resp.json()["reply"]
    prompt = sup.chat.call_args.kwargs["messages"][0]["content"]
    assert "3fa9" not in prompt and "sinusitis" not in prompt
    assert "pseudo_id, <column>" in prompt
    assert log.call_args.args[0] == "llm.supervisor_combine"


def test_a_step_request_tells_the_small_model_it_is_one_step():
    primary = MagicMock()
    primary.chat.return_value = MagicMock(
        content=f"{FENCE}python\nstep1 = 1\n{FENCE}", tool_calls=[]
    )
    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[]),
        patch("apps.llm_gateway.main.embed", return_value=None),
        patch("apps.llm_gateway.main.log_event"),
    ):
        client.post(
            "/chat/spe",
            json={**_plan_request("women"), "intermediate_step": True},
        )
        client.post("/chat/spe", json=_plan_request("women"))
    first, second = (c.kwargs["system"] for c in primary.chat.call_args_list)
    assert "ONE STEP of a larger analysis" in first
    assert "ONE STEP" not in second


# ── Notebook side (spe_startup.run_supervised) ───────────────────────────────


@pytest.fixture(scope="module")
def spe():
    os.environ["DATABASE_URL"] = "sqlite://"
    os.environ["PERMIT_ID"] = "p-test"
    module = importlib.import_module("spe_startup")
    module.engine = create_engine("sqlite://", future=True)
    with module.engine.begin() as conn:
        conn.execute(text("CREATE TABLE persons (pseudo_id TEXT, gender_concept_id INT)"))
        conn.execute(text("CREATE TABLE visits (pseudo_id TEXT, visit_concept_id INT)"))
        conn.execute(text("INSERT INTO persons VALUES ('a', 8532), ('b', 8532), ('c', 8507)"))
        conn.execute(text("INSERT INTO visits VALUES ('a', 9201), ('c', 9201), ('b', 9202)"))
    module.available_views = ["persons", "visits"]
    module.view_schemas = {
        "persons": ["pseudo_id", "gender_concept_id"],
        "visits": ["pseudo_id", "visit_concept_id"],
    }
    return module


def _code(body: str) -> str:
    return f"{FENCE}python\n{body}\n{FENCE}"


WOMEN = (
    "with engine.connect() as conn:\n"
    "    step1 = pd.read_sql(text('SELECT pseudo_id FROM persons "
    "WHERE gender_concept_id = 8532'), conn)"
)
INPATIENT = (
    "with engine.connect() as conn:\n"
    "    step2 = pd.read_sql(text('SELECT DISTINCT pseudo_id FROM visits "
    "WHERE visit_concept_id = 9201'), conn)"
)
COMBINE = "result = len(set(step1.pseudo_id) & set(step2.pseudo_id))\nprint(result)"
TWO_STEPS = {
    "steps": [
        {"name": "step1", "view": "persons", "task": "women", "result": "pseudo_id"},
        {"name": "step2", "view": "visits", "task": "inpatient", "result": "pseudo_id"},
    ],
    "combine": "overlap",
}


def _gateway(routes: dict):
    """requests.post stand-in. `routes` maps a URL ending to a list of replies."""
    calls = []

    def post(url, json=None, timeout=None):
        calls.append((url.rsplit("8006", 1)[-1], json))
        resp = MagicMock(ok=True)
        for ending, replies in routes.items():
            if url.endswith(ending):
                resp.json.return_value = replies.pop(0) if isinstance(replies, list) else replies
                return resp
        resp.json.return_value = {}
        return resp

    return post, calls


def _ns(spe):
    return {"engine": spe.engine, "pd": pd, "text": text}


def test_a_supervised_question_runs_in_steps_and_keeps_only_the_answer(spe):
    post, calls = _gateway(
        {
            "/chat/spe/plan": TWO_STEPS,
            "/chat/spe/combine": [{"reply": _code(COMBINE)}],
            "/chat/spe": [{"reply": _code(WOMEN)}, {"reply": _code(INPATIENT)}],
        }
    )
    namespace = _ns(spe)
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant(
            "women with an inpatient visit", namespace=namespace, supervise=True
        )

    assert result["ok"] is True and result["supervisor"]["fallback"] is None
    assert result["supervisor"]["steps"] == 2
    assert namespace["result"] == 1
    # The patient lists of the steps never reach the notebook.
    assert "step1" not in namespace and "step2" not in namespace
    steps = [body for url, body in calls if url == "/chat/spe"]
    assert all(body["intermediate_step"] for body in steps)
    assert "Assign the result to a variable named step2" in steps[1]["question"]
    combine = next(body for url, body in calls if url == "/chat/spe/combine")
    assert combine["steps"][0]["columns"] == ["pseudo_id"]
    assert "a" not in json.dumps(combine["steps"][0]["columns"]).replace("pseudo_id", "")


def test_a_one_step_plan_runs_as_the_ordinary_copilot(spe):
    post, calls = _gateway(
        {
            "/chat/spe/plan": {"steps": TWO_STEPS["steps"][:1], "combine": ""},
            "/chat/spe": [{"reply": _code("result = 3")}],
        }
    )
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count", namespace=_ns(spe), supervise=True)
    assert result["ok"] and result["supervisor"]["fallback"] == "one step"
    assert [url for url, _ in calls] == ["/chat/spe/plan", "/chat/spe"]
    assert calls[1][1]["intermediate_step"] is False


def test_a_failed_step_falls_back_to_the_whole_question(spe):
    post, calls = _gateway(
        {
            "/chat/spe/plan": TWO_STEPS,
            "/chat/spe": [
                {"reply": _code("step1 = undefined_name")},
                {"reply": _code("step1 = undefined_name")},
                {"reply": _code("result = 1")},
            ],
        }
    )
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("women with a visit", namespace=_ns(spe), supervise=True)
    assert result["supervisor"]["fallback"] == "step1 failed"
    assert result["ok"] is True and result["attempts"] == 3
    assert calls[-1][1]["question"] == "women with a visit"


def test_combining_code_that_keeps_patients_is_refused(spe):
    leak = "result = step1"
    post, _ = _gateway(
        {
            "/chat/spe/plan": TWO_STEPS,
            "/chat/spe/combine": [{"reply": _code(leak)}, {"reply": _code(leak)}],
            "/chat/spe": [
                {"reply": _code(WOMEN)},
                {"reply": _code(INPATIENT)},
                {"reply": _code("result = 0")},
            ],
        }
    )
    namespace = _ns(spe)
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("women with a visit", namespace=namespace, supervise=True)
    assert result["supervisor"]["fallback"] == "combine failed"
    assert namespace["result"] == 0  # the fallback's answer, not the patient list


def test_an_unreachable_supervisor_is_passed_on(spe):
    post, _ = _gateway(
        {
            "/chat/spe/plan": {"steps": [], "service_error": "insufficient_quota"},
            "/chat/spe": [{"reply": _code("result = 1")}],
        }
    )
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count", namespace=_ns(spe), supervise=True)
    assert result["skill_service_error"] == "insufficient_quota"


def test_supervise_is_off_when_skills_are_off(spe):
    post, calls = _gateway({"/chat/spe": [{"reply": _code("result = 1")}]})
    with patch.object(spe.requests, "post", side_effect=post):
        spe.run_assistant("count", use_skills=False, namespace=_ns(spe), supervise=True)
    assert [url for url, _ in calls] == ["/chat/spe"]


# ── Evaluation ───────────────────────────────────────────────────────────────


def test_supervised_arms_run_held_out_questions_from_the_library():
    from evaluation.skill_eval import ARM_SETTINGS, LIBRARY_ARMS, arm_questions

    questions = [{"id": "a", "role": "library"}, {"id": "b", "role": "heldout"}]
    for arm in ("supervised", "supervised_skills"):
        assert ARM_SETTINGS[arm]["supervise"] and arm in LIBRARY_ARMS
        assert [q["id"] for q in arm_questions(arm, questions)] == ["b"]
    assert ARM_SETTINGS["supervised"]["synthesize"] is False


def test_supervised_rows_record_steps_and_fallbacks(tmp_path):
    from evaluation.skill_eval import load_rows, run_arm, summarise

    answers = iter(
        [
            {
                "ok": True,
                "attempts": 3,
                "supervisor": {"steps": 2, "steps_with_skill": 1, "fallback": None},
            },
            {
                "ok": True,
                "attempts": 1,
                "supervisor": {"steps": 1, "steps_with_skill": 0, "fallback": "one step"},
            },
        ]
    )
    rows_path = tmp_path / "rows.csv"
    rows = run_arm(
        "supervised",
        [
            {"id": "q1", "role": "heldout", "question": "a"},
            {"id": "q2", "role": "heldout", "question": "b"},
        ],
        lambda q, s: next(answers),
        rows_path=rows_path,
        judge=lambda item, result, out: "variable",
    )
    assert [r["steps"] for r in rows] == [2, 1]
    assert load_rows(rows_path)[1]["supervisor_fallback"] == "one step"
    entry = summarise(rows)["arms"]["supervised"]["supervisor"]
    assert entry["answered_in_steps"] == 1 and entry["steps_with_skill"] == 1
    assert entry["fell_back"] == {"one step": 1}


def test_the_multistep_questions_have_both_references():
    from evaluation.reference_pandas import MULTISTEP

    questions = json.loads(Path("evaluation/questions_multistep.json").read_text())
    assert len(questions) == 36 and {q["id"] for q in questions} == set(MULTISTEP)
    assert all(q["role"] == "heldout" and q["variant"] == "multistep" for q in questions)
    assert all(q["reference_sql"].lstrip().upper().startswith("SELECT") for q in questions)


def test_a_later_step_is_told_the_earlier_steps_variables(spe):
    post, calls = _gateway(
        {
            "/chat/spe/plan": TWO_STEPS,
            "/chat/spe/combine": [{"reply": _code(COMBINE)}],
            "/chat/spe": [{"reply": _code(WOMEN)}, {"reply": _code(INPATIENT)}],
        }
    )
    with patch.object(spe.requests, "post", side_effect=post):
        spe.run_assistant("women with an inpatient visit", namespace=_ns(spe), supervise=True)
    first, second = (body["question"] for url, body in calls if url == "/chat/spe")
    assert "Earlier steps" not in first
    assert "- step1: DataFrame, 1 columns with columns pseudo_id (women)" in second


def test_column_names_not_known_from_the_code_or_views_are_hidden_from_a_step(spe):
    question = spe._step_question(
        {"name": "step2", "view": "visits", "task": "t"},
        [
            {
                "name": "step1",
                "task": "pivot",
                "kind": "DataFrame",
                "code": "step1 = df.pivot(columns='year', values='n')",
                "columns": ["year", "1987", "Viral sinusitis", "pseudo_id"],
            }
        ],
    )
    assert "with columns year, <column>, <column>, pseudo_id" in question


@pytest.mark.parametrize(
    "kind, columns, expected",
    [
        ("list", [], "isin(step1)]"),
        ("DataFrame", ["pseudo_id"], "df.merge(step1, on='pseudo_id')"),
        ("int", [], "in pandas. Never"),
    ],
)
def test_the_example_in_a_step_fits_the_type_of_the_earlier_result(kind, columns, expected):
    import spe_startup

    step = {"name": "step2", "view": "visits", "task": "t"}
    earlier = [{"name": "step1", "kind": kind, "columns": columns, "code": "pseudo_id"}]
    question = spe_startup._step_question(step, earlier)
    assert expected in question and "step1['pseudo_id']" not in question
