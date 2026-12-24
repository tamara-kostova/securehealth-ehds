"""
Patient-level data on the way to an answer, and skills that return patients.

The copilot's code may use tables with one row per patient, but its answer and what it
prints must be aggregates, and the tables themselves are thrown away. A skill may return
patients only when it was written for a step of a supervised question, and only such
steps are offered it.
"""

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from apps.llm_gateway import skill_mcp
from apps.llm_gateway.main import _synthesize_skill, app
from apps.llm_gateway.skill_safety import check_skill_code
from apps.llm_gateway.skills import Skill, find_matching_skills, record_outcome

client = TestClient(app)
A, B = "0123456789abcdef" * 2, "fedcba9876543210" * 2
PATIENTS = f"p = pd.DataFrame({{'pseudo_id': ['{A}', '{B}'], 'sex': [1, 2]}})\n"


@pytest.fixture(scope="module")
def spe():
    import importlib
    import os

    os.environ["DATABASE_URL"] = "sqlite://"
    return importlib.import_module("spe_startup")


# ── What may be the answer ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "code",
    [
        "result = len(p)",
        "n = len(p)\nprint(n)",
        "print(len(p))",  # the aggregate is only printed
        "by_sex = p.groupby('sex')['pseudo_id'].nunique()",  # counts named after the ID column
        "result = p.groupby('sex').size().reset_index(name='n')\nq = p[p.sex == 1]",
        "ids = p.pseudo_id.tolist()\nresult = len(ids)",
        # Counts in a column that kept the name of what was counted.
        "result = p.groupby('sex')['pseudo_id'].nunique().reset_index()",
        "result = p.groupby('sex').agg({'pseudo_id': 'count'}).reset_index(drop=True)",
    ],
)
def test_patient_tables_may_be_used_on_the_way(spe, code):
    ns = {"pd": pd}
    error, _, names = spe._run_answer(PATIENTS + code, ns)
    assert error is None
    assert not {"p", "q", "ids"} & set(ns) and "p" not in names


@pytest.mark.parametrize(
    "code",
    [
        "",
        "result = p",
        "result = p.pseudo_id.tolist()",
        "result = set(p.pseudo_id)",
        "result = p.set_index('pseudo_id')",
        "result = p.groupby('pseudo_id').size()",
        "result = p.rename(columns={'pseudo_id': 'who'})",
        "result = {'patients': p}",
        "result = p.pseudo_id.to_numpy()",
        "result = p.pseudo_id.iloc[0]",
        "n = 2\nresult = p",
        "q = p\ncol = 'x'\nq[col] = 1",
        "result = p\nprint('Done')",
        "result = p\nprint('Step 1 done')",  # a digit of its own text is not an answer
        "result = p\nprint(f'Q1 2024: done')",
        "result = p.pseudo_id",
        "result = p.assign(pseudo_id=None)",  # an anonymised permit: still a row per patient
        "result = p.assign(pseudo_id=float('nan'))",
        "result = pd.DataFrame({'person_id': [11, 12], 'n': [1, 2]})",
        "result = p.pseudo_id.str.upper().tolist()",
        "q = pd.DataFrame({'person_id': [11, 12]})\nresult = q.person_id",
        "result = p\nprint(p.assign(pseudo_id=None))",  # an anonymised permit has no IDs
    ],
)
def test_patients_are_not_an_answer(spe, code):
    ns = {"pd": pd}
    error, _, names = spe._run_answer(PATIENTS + code, ns)
    assert "person identifier" in error
    assert names == [] and set(ns) == {"pd"}


@pytest.mark.parametrize(
    "call",
    [
        "print(p)",
        "display(p)",
        "print(p.pseudo_id.tolist())",
        "print(p.pseudo_id.str.upper().tolist())",
        "import sys\nprint(p, file=sys.stderr)",
        "from IPython.display import display\ndisplay(p)",
    ],
)
def test_identifiers_are_neither_printed_nor_shown(spe, capsys, call):
    error, _, _ = spe._run_answer(PATIENTS + f"result = len(p)\n{call}", {"pd": pd})
    assert "printed output" in error
    shown = capsys.readouterr()
    assert A not in (shown.out + shown.err).lower()


@pytest.fixture(autouse=True)
def notebook_display(monkeypatch):
    """IPython is not installed for the tests, so a stand-in whose display() writes past
    stdout, as the real one does in a notebook."""
    import sys
    import types

    module = types.ModuleType("IPython.display")
    module.display = lambda *values: sys.__stdout__.write(" ".join(map(str, values)))
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", module)
    yield module
    assert module.display is not print  # put back after every run


def test_an_interrupted_run_leaves_display_alone(spe, notebook_display):
    from evaluation.skill_eval import _Timeout

    def stop():
        raise _Timeout()

    ns = {"pd": pd, "stop": stop}
    with pytest.raises(_Timeout):  # an `except Exception` must not swallow the time limit
        spe.execute_code("try:\n    stop()\nexcept Exception:\n    pass", ns)
    assert "display" not in ns and notebook_display.display is not print


def test_a_step_may_give_patients_but_does_not_show_them(spe, capsys):
    ns = {"pd": pd}
    code = PATIENTS + "step1 = p\nprint(p)"
    error, _, _ = spe._run_answer(code, ns, allow_patient_level=True)
    assert error is None and len(ns["step1"]) == 2
    assert A not in capsys.readouterr().out


def test_a_refused_answer_does_not_replace_what_the_notebook_had(spe):
    ns = {"pd": pd, "p": "mine", "result": 7}
    assert spe._run_answer(PATIENTS + "result = p", ns)[0]
    assert ns["p"] == "mine" and ns["result"] == 7
    assert spe._run_answer(PATIENTS + "result = len(p)", ns)[0] is None
    assert ns["p"] == "mine" and ns["result"] == 2


def test_whether_a_new_skill_returns_patients_is_seen_not_believed(spe):
    ns = {"pd": pd}
    exec(f"def f(engine, pd):\n    {PATIENTS}    return p", ns)
    data = {"skill_example_call": "result = f(None, pd)"}
    assert "person identifier" in spe._validate_skill(data, ns)
    assert spe._validate_skill(data, ns, for_step=True) is None
    assert data["skill_patient_level"] is True
    counts = {"skill_example_call": "result = len(f(None, pd))"}
    assert spe._validate_skill(counts, ns, for_step=True) is None
    assert counts["skill_patient_level"] is False


def test_a_new_skill_without_an_example_is_marked_at_its_first_run(spe):
    code = f"def f(engine, pd):\n    {PATIENTS}    return p"
    reply = {
        "reply": "step1 = f(None, pd)",
        "skill_id": 3,
        "skill_code": code,
        "skill_source": "synthesized",
    }
    sent = []

    def post(url, json=None, timeout=None):
        sent.append((url, json))
        return MagicMock(ok=True, json=lambda: reply)

    with patch.object(spe.requests, "post", side_effect=post):
        spe.run_assistant("q", namespace={"pd": pd}, intermediate_step=True)
    feedback = [body for url, body in sent if url.endswith("/feedback")]
    assert [f["returns_patients"] for f in feedback] == [True]


# ── Skills that return patients ──────────────────────────────────────────────

LISTS = (
    "from sqlalchemy import text\n"
    "def patients_with(engine, pd, view, column, concept):\n"
    "    with engine.connect() as conn:\n"
    "        return pd.read_sql(text(f'SELECT DISTINCT pseudo_id FROM {view} "
    "WHERE {column} = :c'), conn, params={'c': concept})\n"
)
CALL = "result = patients_with(engine, pd, 'visits', 'visit_concept_id', 9201)"
PATIENT_SKILL = Skill(
    name="patients_with",
    description="Patients with a concept",
    code=LISTS,
    trigger_keywords=["patients", "inpatient"],
    skill_id=7,
    status="validated",
    example_call=CALL,
    returns_patients=True,
)


def test_the_safety_check_lifts_only_the_aggregation_rule():
    assert any("aggregate" in p for p in check_skill_code(LISTS))
    assert check_skill_code(LISTS, returns_patients=True) == []
    star = LISTS.replace("DISTINCT pseudo_id", "DISTINCT *")
    assert any("name its columns" in p for p in check_skill_code(star, returns_patients=True))
    export = LISTS.replace("params={'c': concept})", "params={'c': concept}).to_csv('x')")
    assert any("to_csv" in p for p in check_skill_code(export, returns_patients=True))


@pytest.mark.parametrize("for_step, stored", [(True, True), (False, False)])
def test_only_a_step_can_have_such_a_skill_written(for_step, stored):
    reply = json.dumps(
        {
            "name": "patients_with",
            "description": "d",
            "code": LISTS,
            "example_call": CALL,
            "returns_patients": True,
        }
    )
    model = MagicMock(return_value=MagicMock(content=reply))
    with (
        patch("apps.llm_gateway.main._call_synth_model", model),
        patch("apps.llm_gateway.main.log_event"),
        patch("apps.llm_gateway.main.embed", return_value=None),
    ):
        skill = _synthesize_skill("q", "x", "", "u", "p", for_step=for_step)
    assert (skill is not None and skill.returns_patients) is stored
    assert ("returns_patients" in model.call_args.args[1]) is for_step


def test_a_step_skill_that_lists_patients_is_marked_when_its_author_forgot():
    reply = json.dumps({"name": "f", "description": "d", "code": LISTS, "example_call": CALL})
    with (
        patch("apps.llm_gateway.main._call_synth_model", return_value=MagicMock(content=reply)),
        patch("apps.llm_gateway.main.log_event"),
        patch("apps.llm_gateway.main.embed", return_value=None),
    ):
        assert _synthesize_skill("q", "x", "", "u", "p", for_step=True).returns_patients
        assert _synthesize_skill("q", "x", "", "u", "p") is None


COUNTS = LISTS.replace("DISTINCT pseudo_id", "COUNT(DISTINCT pseudo_id) AS n")


@pytest.mark.parametrize(
    "marked, status, code, seen, expected",
    [
        (False, "candidate", LISTS, True, True),
        (False, "validated", LISTS, True, True),  # a later report can still set it
        (True, "candidate", COUNTS, False, False),  # mis-marked by its author: corrected
        (True, "candidate", LISTS, False, True),  # the code itself does not aggregate
        (True, "validated", COUNTS, False, True),  # in use: no longer cleared
        (True, "candidate", COUNTS, None, True),  # not looked at
    ],
)
def test_the_mark_follows_the_first_test_and_is_never_cleared_later(
    marked, status, code, seen, expected
):
    skill = Skill(
        name="f", description="", code=code, skill_id=1, status=status, returns_patients=marked
    )
    with (
        patch("apps.llm_gateway.skills.engine") as engine,
        patch("apps.llm_gateway.skills.get_skill", return_value=skill),
    ):
        assert record_outcome(1, True, returns_patients=seen).returns_patients is expected
    stored = engine.begin.return_value.__enter__.return_value.execute.call_args.args[1]
    assert stored["patients"] is expected


def test_the_library_offers_it_to_steps_only():
    with patch.object(skill_mcp, "list_skills", return_value=[PATIENT_SKILL]):
        assert skill_mcp.reusable_in("Visit") == []
        assert [s.name for s in skill_mcp.reusable_in("Visit", for_step=True)] == ["patients_with"]
        with patch.object(skill_mcp, "log_event"):
            assert json.loads(skill_mcp.list_skills_tool("Visit")) == []
            listed = json.loads(skill_mcp.list_skills_tool("Visit", for_step=True))
            assert listed[0]["returns"] == "one row per patient"
            assert "error" in json.loads(skill_mcp.load_skill_tool("patients_with", "Visit"))


def test_matching_by_similarity_leaves_it_out_for_whole_questions():
    engine = MagicMock()
    with (
        patch("apps.llm_gateway.skills.engine", engine),
        patch("apps.llm_gateway.skills._to_skill", side_effect=lambda row: row),
    ):
        rows = engine.connect.return_value.__enter__.return_value.execute.return_value
        rows.fetchall.return_value = [PATIENT_SKILL]
        assert find_matching_skills("inpatient patients") == []
        assert find_matching_skills("inpatient patients", for_step=True) == [PATIENT_SKILL]


def test_the_ordinary_copilot_cannot_ask_for_it_by_id():
    body = {
        "question": "q",
        "permit_id": "p",
        "available_views": ["visits"],
        "must_call_skill_id": 7,
    }
    with patch("apps.llm_gateway.main.get_skill", return_value=PATIENT_SKILL):
        assert client.post("/chat/spe", json=body).status_code == 404


# ── Evaluation ───────────────────────────────────────────────────────────────


def test_every_step_task_has_two_references_and_no_code_from_the_test_questions():
    import re
    from pathlib import Path

    from evaluation.reference_pandas import STEPS
    from evaluation.skill_eval import ARM_SETTINGS, arm_questions

    steps = json.loads(Path("evaluation/questions_steps.json").read_text())
    assert {s["id"] for s in steps} == set(STEPS)
    tested = Path("evaluation/questions_multistep.json").read_text()
    for step in steps:
        # The visit types and sexes are few, so only clinical concepts have to be new.
        if step["view"] in ("conditions", "drugs", "measurements"):
            assert not [c for c in re.findall(r"\d{5,}", step["question"]) if c in tested]
    running = [arm for arm in ARM_SETTINGS if arm_questions(arm, steps)]
    assert running == ["build_steps"]


# ── A skill for every library question ───────────────────────────────────────


@pytest.mark.parametrize(
    "error, said", [(None, "It ran, but it"), ("KeyError: 'x'", "failed to generate")]
)
def test_a_skill_can_be_written_for_code_that_ran(error, said):
    reply = json.dumps({"name": "f", "description": "d", "code": LISTS, "example_call": CALL})
    model = MagicMock(return_value=MagicMock(content=reply))

    def store(skill):
        skill.skill_id = 9
        return skill

    body = {"question": "q", "permit_id": "p", "code": "step1 = 1", "execution_error": error}
    with (
        patch("apps.llm_gateway.main._call_synth_model", model),
        patch("apps.llm_gateway.main.log_event"),
        patch("apps.llm_gateway.main.list_skills", return_value=[]),
        patch("apps.llm_gateway.main.embed", return_value=None),
        patch("apps.llm_gateway.main.store_skill", side_effect=store),
    ):
        step = client.post("/skills/write", json={**body, "intermediate_step": True}).json()
        whole = client.post("/skills/write", json=body).json()
    assert step["skill_id"] == 9 and step["skill_patient_level"] is True
    assert whole["skill_id"] is None  # it lists patients, which only a step's skill may do
    assert said in model.call_args.args[0] and "step1 = 1" in model.call_args.args[0]


def test_a_written_skill_is_tested_and_a_broken_one_written_again(spe):
    good = f"def f(engine, pd):\n    {PATIENTS}    return p"
    replies = [
        {"skill_id": 1, "skill_code": "def f(engine, pd):\n    return nope"},
        {"skill_id": 2, "skill_code": good},
    ]
    sent = []

    def post(url, json=None, timeout=None):
        sent.append((url.rsplit("/", 2)[1:], json))
        written = url.endswith("/write")
        reply = {**replies.pop(0), "skill_example_call": "r = f(None, pd)"} if written else {}
        return MagicMock(ok=True, json=lambda: reply)

    ns = {"pd": pd}
    with patch.object(spe.requests, "post", side_effect=post):
        out = spe.write_skill("q", {"code": "x = 1", "error": None}, ns, agent_view="visits")
    assert out["status"] == "validated" and out["skill_id"] == 2 and set(ns) == {"pd"}
    first, bad, second, fine = (body for _, body in sent)
    assert first["execution_error"] is None and "nope" in second["execution_error"]
    assert bad["ok"] is False and fine["ok"] is True and fine["returns_patients"] is True


def test_every_library_question_gets_a_skill_unless_one_answered_it():
    from evaluation.skill_eval import run_arm

    answers = {
        "ran": {"ok": True},
        "failed": {"ok": False},
        "ignored": {"ok": True, "skill_id": 4, "skill_called": False},
        "used": {"ok": True, "skill_id": 4, "skill_called": True},
    }
    questions = [{"id": k, "question": k, "role": "library"} for k in answers]
    asked = []

    def write(item, result):
        asked.append(item["id"])
        return {"status": "validated", "usage": []}

    rows = run_arm(
        "build",
        questions,
        lambda question, use_skills: {"attempts": 1, **answers[question]},
        judge=lambda *a: "",
        write_skill=write,
    )
    assert asked == ["ran", "failed", "ignored"]
    assert [r["skill_written"] for r in rows] == ["validated"] * 3 + [""]
    assert not any(r["correct"] for r in rows)


def test_a_library_skill_takes_its_codes_as_arguments():
    from apps.llm_gateway.skill_safety import fixed_codes

    question = "Find the patients with condition 4281516."
    fixed = LISTS.replace("= :c", "= 4281516")
    assert fixed_codes(fixed, question) == ["4281516"]
    assert fixed_codes(LISTS, question) == []
    assert fixed_codes(LISTS.replace("concept)", "concept=4281516)", 1), question) == []

    def reply(code):
        data = {"name": "f", "description": "d", "code": code, "example_call": CALL}
        return MagicMock(content=json.dumps(data))

    def store(skill):
        skill.skill_id = 9
        return skill

    body = {"question": question, "permit_id": "p", "intermediate_step": True}
    for second, stored in ((LISTS, 9), (fixed, None)):
        model = MagicMock(side_effect=[reply(fixed), reply(second)])
        with (
            patch("apps.llm_gateway.main._call_synth_model", model),
            patch("apps.llm_gateway.main.log_event"),
            patch("apps.llm_gateway.main.embed", return_value=None),
            patch("apps.llm_gateway.main.store_skill", side_effect=store),
        ):
            assert client.post("/skills/write", json=body).json()["skill_id"] == stored
        assert "as an argument" in model.call_args.args[0]


def test_a_refused_request_does_not_pass_for_a_model_that_is_down(spe):
    refused = MagicMock(ok=False, text="", json=lambda: {"detail": "patient identifier"})
    with patch.object(spe.requests, "post", return_value=refused):
        out = spe.write_skill("q", {"code": "x = 1"}, {"pd": pd})
    assert out["skill_service_error"] is None and out["status"] == "none"
    assert "patient identifier" in out["error"]
