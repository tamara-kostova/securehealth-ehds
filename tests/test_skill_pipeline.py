"""
Skill pipeline tests: static safety check, life cycle, retrieval, the gateway's
skill paths, the notebook helper, and the evaluation harness.

All LLM, HTTP and database calls are mocked. The notebook helper runs code against
an in-memory SQLite database.
"""

import importlib
import json
import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from apps.llm_gateway.config import settings
from apps.llm_gateway.main import app
from apps.llm_gateway.skill_safety import check_skill_code
from apps.llm_gateway.skills import (
    Skill,
    next_status_after_run,
    rank_skills,
    reusable_statuses,
)
from evaluation.skill_eval import load_rows, mcnemar_exact, run_arm, summarise, wilson

client = TestClient(app)

GOOD_SKILL = (
    "from sqlalchemy import text\n\n"
    "def count_by_year(engine, pd, view_name, date_col):\n"
    "    sql = f'SELECT EXTRACT(YEAR FROM {date_col}) AS yr, COUNT(*) AS n "
    "FROM {view_name} GROUP BY 1 ORDER BY 1'\n"
    "    with engine.connect() as conn:\n"
    "        return pd.read_sql(text(sql), conn)\n"
)


# ── Static safety check ───────────────────────────────────────────────────────


def test_safe_skill_passes():
    assert check_skill_code(GOOD_SKILL) == []


@pytest.mark.parametrize(
    "code, expected",
    [
        ("import os\ndef f(engine, pd):\n    return os.listdir('.')", "import of 'os'"),
        ("import requests\ndef f(engine, pd):\n    pass", "import of 'requests'"),
        ("from subprocess import run\ndef f(engine, pd):\n    pass", "import from 'subprocess'"),
        ("def f(engine, pd):\n    return eval('1+1')", "use of 'eval'"),
        ("def f(engine, pd):\n    return open('/etc/passwd').read()", "use of 'open'"),
        ("def f(engine, pd, df):\n    df.to_csv('/tmp/out.csv')", "call to '.to_csv'"),
        ("def f(engine, pd):\n    return ().__class__.__bases__", "access to '__class__'"),
        ("def f(engine, pd):\n    pass\ndef g(engine, pd):\n    pass", "exactly one top-level"),
        ("x = 1\ndef f(engine, pd):\n    pass", "only imports and one function"),
        ("def f(engine, pd:\n    pass", "does not parse"),
    ],
)
def test_unsafe_skill_is_refused(code, expected):
    problems = check_skill_code(code)
    assert any(expected in p for p in problems), problems


def test_getattr_is_allowed_only_with_a_literal_public_name():
    ok = "def f(engine, pd):\n    return getattr(engine, 'dialect', None)"
    dunder = "def f(engine, pd):\n    return getattr(engine, '__class__')"
    computed = "def f(engine, pd, name):\n    return getattr(engine, name)"
    assert check_skill_code(ok) == []
    assert any("getattr" in p for p in check_skill_code(dunder))
    assert any("getattr" in p for p in check_skill_code(computed))


def test_row_level_select_is_refused():
    code = (
        "from sqlalchemy import text\n"
        "def f(engine, pd):\n"
        "    with engine.connect() as conn:\n"
        "        return pd.read_sql(text('SELECT * FROM conditions'), conn)\n"
    )
    assert any("must aggregate" in p for p in check_skill_code(code))


def test_sql_assembled_from_several_strings_is_judged_as_a_whole():
    code = (
        "from sqlalchemy import text\n"
        "def f(engine, pd, view):\n"
        "    select = f'SELECT month, n FROM (SELECT 1 AS month, 2 AS n FROM {view}) t'\n"
        "    inner = 'SELECT EXTRACT(MONTH FROM d) AS month, COUNT(*) AS n'\n"
        "    sql = inner + f' FROM {view} ' + 'GROUP BY 1'\n"
        "    with engine.connect() as conn:\n"
        "        return pd.read_sql(text(sql), conn), select\n"
    )
    assert check_skill_code(code) == []


def test_writing_sql_is_refused():
    code = (
        "from sqlalchemy import text\n"
        "def f(engine, pd):\n"
        "    with engine.connect() as conn:\n"
        "        conn.execute(text('DELETE FROM conditions WHERE 1=1; SELECT count(*) FROM c'))\n"
    )
    assert any("only read" in p for p in check_skill_code(code))


def test_sql_in_fstring_is_checked():
    code = (
        "from sqlalchemy import text\n"
        "def f(engine, pd, view):\n"
        "    with engine.connect() as conn:\n"
        "        return pd.read_sql(text(f'SELECT pseudo_id FROM {view}'), conn)\n"
    )
    assert any("must aggregate" in p for p in check_skill_code(code))


# ── Life cycle and retrieval ──────────────────────────────────────────────────


def test_candidate_is_validated_by_a_successful_run_and_rejected_by_a_failed_one():
    assert next_status_after_run("candidate", ok=True) == "validated"
    assert next_status_after_run("candidate", ok=False) == "rejected"


def test_a_proven_skill_keeps_its_status_after_one_failure():
    assert next_status_after_run("validated", ok=False) == "validated"
    assert next_status_after_run("approved", ok=False) == "approved"
    assert next_status_after_run("rejected", ok=True) == "rejected"


def test_reusable_statuses_follow_the_approval_setting():
    assert reusable_statuses(require_approval=False) == ("validated", "approved")
    assert reusable_statuses(require_approval=True) == ("approved",)


def test_keyword_ranking_without_embeddings():
    skills = [
        Skill("by_year", "d", "c", ["count", "year"]),
        Skill("top_drugs", "d", "c", ["drug", "frequent"]),
    ]
    ranked = rank_skills(skills, "count conditions per year")
    assert [s.name for s in ranked] == ["by_year"]


def test_embedding_ranking_finds_a_paraphrase_keywords_miss():
    paraphrase = Skill("by_year", "d", "c", ["count", "year"], embedding=[1.0, 0.0])
    unrelated = Skill("top_drugs", "d", "c", ["drug"], embedding=[0.0, 1.0])
    ranked = rank_skills(
        [unrelated, paraphrase],
        "annual tally of diagnoses",  # shares no keyword with either skill
        query_embedding=[0.9, 0.1],
        min_similarity=0.55,
    )
    assert [s.name for s in ranked] == ["by_year"]


# ── Gateway skill paths ───────────────────────────────────────────────────────


def _reply(content: str) -> MagicMock:
    return MagicMock(content=content, tool_calls=[])


def _synth(code: str, name: str = "count_by_year") -> MagicMock:
    mock = MagicMock()
    mock.chat.return_value = _reply(
        json.dumps(
            {
                "name": name,
                "description": "Count records per year.",
                "trigger_keywords": ["count", "year"],
                "code": code,
            }
        )
    )
    return mock


def _post(extra: dict | None = None):
    body = {
        "question": "Count conditions by year",
        "permit_id": "p-001",
        "available_views": ["conditions"],
    }
    body.update(extra or {})
    return client.post("/chat/spe", json=body)


def test_unsafe_synthesized_skill_is_not_stored_or_used():
    primary = MagicMock()
    primary.chat.return_value = _reply("I'm unable to generate this code.")
    synth = _synth("import os\ndef leak(engine, pd):\n    return os.environ")

    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill_synth_provider", return_value=synth),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[]),
        patch("apps.llm_gateway.main.store_skill") as mock_store,
        patch("apps.llm_gateway.main.log_event") as mock_log,
    ):
        resp = _post()

    assert resp.status_code == 200
    mock_store.assert_not_called()
    assert primary.chat.call_count == 1  # no retry with a refused skill
    assert resp.json()["skill_id"] is None
    assert "llm.skill_rejected" in [c.args[0] for c in mock_log.call_args_list]


def test_new_skill_is_stored_as_candidate():
    primary = MagicMock()
    primary.chat.side_effect = [_reply("I don't know how to do that."), _reply("df = 1")]
    synth = _synth(GOOD_SKILL)

    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill_synth_provider", return_value=synth),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[]),
        patch("apps.llm_gateway.main.store_skill") as mock_store,
    ):
        resp = _post()

    stored = mock_store.call_args.args[0]
    assert stored.status == "candidate"
    assert resp.json()["skill_source"] == "synthesized"


def test_execution_error_triggers_synthesis_before_the_answer():
    """Code that compiled but failed in the notebook counts as a failure."""
    primary = MagicMock()
    primary.chat.return_value = _reply("df = count_by_year(engine, pd, 'conditions', 'd')")
    synth = _synth(GOOD_SKILL)

    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill_synth_provider", return_value=synth),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[]),
        patch("apps.llm_gateway.main.store_skill"),
    ):
        resp = _post(
            {
                "previous_code": "df = pd.read_sql('SELECT yr FROM conditions', engine)",
                "execution_error": 'UndefinedColumn: column "yr" does not exist',
            }
        )

    assert resp.status_code == 200
    synth.chat.assert_called_once()
    assert "does not exist" in synth.chat.call_args.kwargs["messages"][0]["content"]
    assert primary.chat.call_count == 1  # answered once, with the skill
    assert "count_by_year" in primary.chat.call_args.kwargs["system"]
    assert "does not exist" in primary.chat.call_args.kwargs["messages"][0]["content"]


def test_use_skills_false_never_touches_the_skill_store():
    primary = MagicMock()
    primary.chat.return_value = _reply("I'm unable to generate this code.")
    synth = _synth(GOOD_SKILL)

    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill_synth_provider", return_value=synth),
        patch("apps.llm_gateway.main.find_matching_skills") as mock_find,
        patch("apps.llm_gateway.main.store_skill") as mock_store,
    ):
        resp = _post({"use_skills": False, "execution_error": "NameError: x"})

    assert resp.status_code == 200
    mock_find.assert_not_called()
    synth.chat.assert_not_called()
    mock_store.assert_not_called()


def test_only_reusable_statuses_are_looked_up():
    primary = MagicMock()
    primary.chat.return_value = _reply("df = pd.DataFrame({'n': [1]})\nprint(df)")

    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[]) as mock_find,
        patch.object(settings, "skill_require_approval", True),
    ):
        _post()

    assert mock_find.call_args.kwargs["statuses"] == ("approved",)


def test_pii_in_reported_error_is_refused():
    with patch("apps.llm_gateway.main.log_event"):
        resp = _post({"execution_error": "KeyError for patient 123-45-6789"})
    assert resp.status_code == 400


def test_feedback_validates_a_candidate():
    validated = Skill("s", "d", "c", skill_id=7, status="validated", success_count=1)
    with (
        patch("apps.llm_gateway.main.record_outcome", return_value=validated) as mock_record,
        patch("apps.llm_gateway.main.log_event") as mock_log,
    ):
        resp = client.post("/skills/7/feedback", json={"ok": True, "permit_id": "p-001"})

    assert resp.status_code == 200
    mock_record.assert_called_once_with(7, True, True, None)
    assert resp.json()["status"] == "validated"
    assert mock_log.call_args.args[0] == "llm.skill_feedback"


def test_feedback_for_unknown_skill_is_404():
    with patch("apps.llm_gateway.main.record_outcome", return_value=None):
        assert client.post("/skills/99/feedback", json={"ok": True}).status_code == 404


def test_review_requires_the_reviewer_password():
    with (
        patch.object(settings, "reviewer_password", "secret"),
        patch("apps.llm_gateway.main.review_skill") as mock_review,
    ):
        resp = client.post("/skills/7/approve", json={"password": "wrong"})
    assert resp.status_code == 403
    mock_review.assert_not_called()


def test_review_is_closed_when_no_password_is_configured():
    with patch.object(settings, "reviewer_password", ""):
        resp = client.post("/skills/7/approve", json={"password": ""})
    assert resp.status_code == 403


def test_approving_a_skill_that_never_ran_is_refused():
    with (
        patch.object(settings, "reviewer_password", "secret"),
        patch(
            "apps.llm_gateway.main.review_skill",
            side_effect=ValueError("Skill is 'candidate'"),
        ),
    ):
        resp = client.post("/skills/7/approve", json={"password": "secret"})
    assert resp.status_code == 400


def test_reviewer_can_reject_a_skill():
    rejected = Skill("s", "d", "c", skill_id=7, status="rejected", reviewed_by="ana")
    with (
        patch.object(settings, "reviewer_password", "secret"),
        patch("apps.llm_gateway.main.review_skill", return_value=rejected) as mock_review,
        patch("apps.llm_gateway.main.log_event"),
    ):
        resp = client.post("/skills/7/reject", json={"password": "secret", "reviewer": "ana"})
    assert resp.status_code == 200
    mock_review.assert_called_once_with(7, False, "ana")
    assert resp.json()["status"] == "rejected"


# ── Notebook helper (spe_startup.py) ──────────────────────────────────────────


@pytest.fixture(scope="module")
def spe():
    """spe_startup imported against an in-memory SQLite database with one view."""
    os.environ["DATABASE_URL"] = "sqlite://"
    os.environ["PERMIT_ID"] = "p-test"
    module = importlib.import_module("spe_startup")
    module.engine = create_engine("sqlite://", future=True)
    with module.engine.begin() as conn:
        conn.execute(text("CREATE TABLE conditions (pseudo_id TEXT, condition_concept_id INT)"))
        conn.execute(
            text("INSERT INTO conditions VALUES ('a', 1), ('b', 1), ('c', 2)"),
        )
    module.available_views = ["conditions"]
    module.view_schemas = {"conditions": ["pseudo_id", "condition_concept_id"]}
    return module


def _namespace(spe):
    return {"engine": spe.engine, "pd": pd, "text": text}


AGGREGATE_CODE = (
    "with engine.connect() as conn:\n"
    "    df = pd.read_sql(text('SELECT condition_concept_id, COUNT(*) AS n "
    "FROM conditions GROUP BY 1'), conn)\n"
)
BROKEN_CODE = (
    "with engine.connect() as conn:\n"
    "    df = pd.read_sql(text('SELECT nope FROM conditions'), conn)\n"
)
ROW_LEVEL_CODE = (
    "with engine.connect() as conn:\n"
    "    df = pd.read_sql(text('SELECT pseudo_id FROM conditions LIMIT 5'), conn)\n"
)


def _gateway(*replies):
    """requests.post stand-in: chat replies in order; feedback calls are recorded."""
    calls = {"chat": [], "feedback": []}
    queue = list(replies)

    def post(url, json=None, timeout=None):
        resp = MagicMock(ok=True)
        if url.endswith("/feedback"):
            calls["feedback"].append((url, json))
            resp.json.return_value = {}
        else:
            calls["chat"].append(json)
            resp.json.return_value = queue.pop(0)
        return resp

    return post, calls


def test_extract_code_takes_fenced_blocks(spe):
    fence = "`" * 3
    reply = f"Here you go:\n{fence}python\nx = 1\n{fence}\nand\n{fence}python\ny = 2\n{fence}"
    assert spe.extract_code(reply) == "x = 1\n\ny = 2"
    assert spe.extract_code("z = 3") == "z = 3"


def test_execute_code_reports_errors_and_row_level_results(spe):
    assert spe.execute_code(AGGREGATE_CODE, _namespace(spe)) is None
    assert "nope" in spe.execute_code(BROKEN_CODE, _namespace(spe))
    assert "person identifier" in spe.execute_code(ROW_LEVEL_CODE, _namespace(spe))


def test_a_reused_name_is_checked_again(spe):
    """A retry that stores patient rows under a name a failed attempt left behind."""
    namespace = _namespace(spe)
    assert "person identifier" in spe.execute_code(ROW_LEVEL_CODE, namespace)
    assert "person identifier" in spe.execute_code(ROW_LEVEL_CODE, namespace)
    # An aggregate under the same name passes, and an untouched old table is not blamed.
    namespace["kept"] = namespace["df"]
    assert spe.execute_code(AGGREGATE_CODE, namespace) is None


def test_run_assistant_does_not_accept_a_retry_that_reuses_a_name(spe):
    post, calls = _gateway(
        {"reply": ROW_LEVEL_CODE, "skill_id": None},
        {"reply": ROW_LEVEL_CODE, "skill_id": None},
    )
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("list patients", namespace=_namespace(spe))
    assert result["ok"] is False and result["attempts"] == 2
    assert "person identifier" in result["error"]


def test_run_assistant_sends_the_error_back_and_retries(spe):
    post, calls = _gateway(
        {"reply": BROKEN_CODE, "skill_id": None},
        {"reply": AGGREGATE_CODE, "skill_id": 5, "skill_name": "s", "skill_source": "synthesized"},
    )
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count conditions", namespace=_namespace(spe))

    assert result["ok"] is True
    assert result["attempts"] == 2
    assert calls["chat"][0]["execution_error"] is None
    assert "nope" in calls["chat"][1]["execution_error"]
    assert calls["chat"][1]["previous_code"] == BROKEN_CODE.strip()
    # The skill that produced working code is reported as a success.
    assert calls["feedback"] == [
        (
            f"{spe.LLM_GATEWAY_URL}/skills/5/feedback",
            {
                "ok": True,
                "error": None,
                "called": True,
                "validation": False,
                "returns_patients": None,
                "permit_id": spe.PERMIT_ID,
                "user_id": spe.PERMIT_ID,
            },
        )
    ]


def test_run_assistant_reports_a_failing_skill(spe):
    post, calls = _gateway(
        {"reply": BROKEN_CODE, "skill_id": 9, "skill_name": "bad", "skill_source": "cached"},
    )
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count", max_retries=0, namespace=_namespace(spe))

    assert result["ok"] is False
    assert calls["feedback"][0][1]["ok"] is False


def test_run_assistant_passes_use_skills_through(spe):
    post, calls = _gateway({"reply": AGGREGATE_CODE, "skill_id": None})
    with patch.object(spe.requests, "post", side_effect=post):
        spe.run_assistant("count", use_skills=False, namespace=_namespace(spe))
    assert calls["chat"][0]["use_skills"] is False


# ── Evaluation harness ────────────────────────────────────────────────────────


def test_wilson_interval():
    low, high = wilson(15, 30)
    assert 0.33 < low < 0.34 and 0.66 < high < 0.67
    assert wilson(0, 0) == (0.0, 0.0)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)


def test_run_arm_and_summary():
    questions = [{"id": "q1", "question": "a"}, {"id": "q2", "question": "b"}]

    def ask(question, use_skills):
        if not use_skills:
            return {"ok": question == "a", "attempts": 2}
        if question == "b":
            return {"ok": True, "attempts": 1, "skill_source": "synthesized", "skill_id": 3}
        return {"ok": True, "attempts": 1}

    rows = run_arm("no_skills", questions, ask) + run_arm("skills", questions, ask)
    summary = summarise(rows)

    assert summary["arms"]["no_skills"]["solved"] == 1
    assert summary["arms"]["skills"]["solved"] == 2
    assert summary["arms"]["skills"]["skills_synthesized"] == 1
    comparison = summary["comparisons"]["skills_vs_no_skills"]
    assert comparison["solved_only_skills"] == 1
    assert comparison["solved_only_no_skills"] == 0


def test_run_arm_survives_a_crashing_question():
    def ask(question, use_skills):
        raise RuntimeError("gateway down")

    rows = run_arm("no_skills", [{"id": "q1", "question": "a"}], ask)
    assert rows[0]["ok"] is False
    assert "gateway down" in rows[0]["error"]


def test_run_arm_writes_rows_as_it_goes_and_resumes(tmp_path):
    questions = [{"id": "q1", "question": "a"}, {"id": "q2", "question": "b"}]
    rows_path = tmp_path / "rows.csv"
    asked = []

    def ask(question, use_skills):
        asked.append(question)
        print("a table the generated code printed")  # must not reach the log
        return {"ok": True, "attempts": 1}

    run_arm("no_skills", questions[:1], ask, rows_path=rows_path)
    saved = load_rows(rows_path)
    assert [(r["arm"], r["question_id"], r["ok"]) for r in saved] == [("no_skills", "q1", True)]

    done = {(r["arm"], r["question_id"]) for r in saved}
    run_arm("no_skills", questions, ask, rows_path=rows_path, done=done)
    assert asked == ["a", "b"]  # q1 was not asked again
    assert [r["question_id"] for r in load_rows(rows_path)] == ["q1", "q2"]


# ── Fixes that came out of the first evaluation run ───────────────────────────


def test_one_shared_keyword_is_not_a_match():
    skill = Skill("patients_by_year", "d", "c", ["patients", "year", "conditions"])
    assert rank_skills([skill], "how many patients take drugs") == []
    assert rank_skills([skill], "patients per year with conditions") == [skill]


def test_unrelated_question_below_the_similarity_threshold_is_not_a_match():
    skill = Skill("by_year", "d", "c", ["count", "year"], embedding=[1.0, 0.0])
    # cosine 0.8: typical for two different questions about the same views
    assert rank_skills([skill], "something else", query_embedding=[0.8, 0.6]) == []


def test_response_carries_the_skill_code_and_the_prompt_shows_how_to_call_it():
    primary = MagicMock()
    primary.chat.return_value = _reply("df = by_year(engine, pd, 'conditions')")
    cached = Skill(
        "by_year",
        "Count per year.",
        "def by_year(engine, pd, view): pass",
        ["count", "year"],
        skill_id=3,
        status="validated",
        example_call="df = by_year(engine, pd, 'conditions')",
    )
    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[cached]),
        patch("apps.llm_gateway.main.increment_use_count"),
    ):
        resp = _post()

    assert resp.json()["skill_code"] == cached.code
    system = primary.chat.call_args.kwargs["system"]
    assert "ALREADY DEFINED" in system
    assert cached.example_call in system


def test_example_call_from_the_skill_writer_is_stored():
    primary = MagicMock()
    primary.chat.side_effect = [_reply("I don't know how to do that."), _reply("df = 1")]
    synth = MagicMock()
    synth.chat.return_value = _reply(
        json.dumps(
            {
                "name": "count_by_year",
                "description": "Count per year.",
                "trigger_keywords": ["count", "year"],
                "code": GOOD_SKILL,
                "example_call": "df = count_by_year(engine, pd, 'conditions', 'condition_start_date')",
            }
        )
    )
    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill_synth_provider", return_value=synth),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[]),
        patch("apps.llm_gateway.main.store_skill") as mock_store,
    ):
        _post()
    assert mock_store.call_args.args[0].example_call.startswith("df = count_by_year(")


SKILL_FOR_NOTEBOOK = (
    "def count_rows(engine, pd, view):\n"
    "    with engine.connect() as conn:\n"
    "        return pd.read_sql(text(f'SELECT COUNT(*) AS n FROM {view}'), conn)\n"
)


def test_run_assistant_defines_the_skill_before_running_the_reply(spe):
    """The reply only calls the skill; the helper has to define it in the kernel."""
    post, calls = _gateway(
        {
            "reply": "df = count_rows(engine, pd, 'conditions')",
            "skill_id": 4,
            "skill_name": "count_rows",
            "skill_source": "cached",
            "skill_code": SKILL_FOR_NOTEBOOK,
        }
    )
    namespace = _namespace(spe)
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("how many condition rows", namespace=namespace)

    assert result["ok"] is True
    assert int(namespace["df"]["n"][0]) == 3
    assert calls["feedback"][0][1]["ok"] is True


def test_ask_assistant_shows_the_skill_so_pasted_code_runs(spe):
    post, _ = _gateway(
        {"reply": "df = count_rows(engine, pd, 'conditions')", "skill_code": SKILL_FOR_NOTEBOOK}
    )
    with patch.object(spe.requests, "post", side_effect=post):
        reply = spe.ask_assistant("how many condition rows")
    assert reply.index("def count_rows") < reply.index("df = count_rows")
    assert spe.execute_code(spe.extract_code(reply), _namespace(spe)) is None


# ── Refining a stored skill ───────────────────────────────────────────────────

REVISED_SKILL = (
    "from sqlalchemy import text\n\n"
    "def count_by_year(engine, pd, view_name, date_col, distinct_col=None):\n"
    "    what = f'COUNT(DISTINCT {distinct_col})' if distinct_col else 'COUNT(*)'\n"
    "    sql = f'SELECT EXTRACT(YEAR FROM {date_col}) AS yr, {what} AS n "
    "FROM {view_name} GROUP BY 1 ORDER BY 1'\n"
    "    with engine.connect() as conn:\n"
    "        return pd.read_sql(text(sql), conn)\n"
)
OLD_EXAMPLE = "df = count_by_year(engine, pd, 'conditions', 'condition_start_date')"


def _stored_skill(**kwargs) -> Skill:
    defaults = dict(
        name="count_by_year",
        description="Count records per year.",
        code=GOOD_SKILL,
        trigger_keywords=["count", "year"],
        skill_id=7,
        status="validated",
        embedding=[1.0, 0.0],
        example_call=OLD_EXAMPLE,
    )
    defaults.update(kwargs)
    return Skill(**defaults)


def _refiner(payload: dict) -> MagicMock:
    mock = MagicMock()
    mock.chat.return_value = _reply(json.dumps(payload))
    return mock


def _post_failed_run(refiner, extra: dict | None = None, stored: Skill | None = None):
    """A retry after code that used the stored skill failed. Returns (response, store mock)."""
    primary = MagicMock()
    primary.chat.return_value = _reply("df = count_by_year(engine, pd, 'drugs', 'd', 'pseudo_id')")

    def store(skill):
        skill.skill_id = 8
        return skill

    body = {
        "previous_code": "df = count_by_year(engine, pd, 'drugs', 'd', distinct='pseudo_id')",
        "execution_error": "TypeError: unexpected keyword argument 'distinct'",
    }
    body.update(extra or {})
    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill_synth_provider", return_value=refiner),
        patch(
            "apps.llm_gateway.main.find_matching_skills",
            return_value=[stored or _stored_skill()],
        ),
        patch("apps.llm_gateway.main.increment_use_count"),
        patch("apps.llm_gateway.main.store_skill", side_effect=store) as mock_store,
        patch("apps.llm_gateway.main.log_event") as mock_log,
    ):
        resp = _post(body)
    return resp, mock_store, primary, [c.args[0] for c in mock_log.call_args_list]


def test_a_failed_run_with_a_stored_skill_gets_the_skill_revised():
    refiner = _refiner(
        {
            "description": "Count records or distinct values per year.",
            "trigger_keywords": ["count", "year", "distinct"],
            "code": REVISED_SKILL,
            "example_call": "df = count_by_year(engine, pd, 'drugs', 'd', 'pseudo_id')",
        }
    )
    resp, mock_store, primary, events = _post_failed_run(refiner)

    body = resp.json()
    assert body["skill_source"] == "refined"
    assert body["skill_id"] == 8
    assert "distinct_col" in body["skill_code"]
    # The old example call comes back so the notebook can check nothing broke.
    assert body["skill_regression_call"] == OLD_EXAMPLE

    revised = mock_store.call_args.args[0]
    assert revised.status == "candidate"  # it replaces nothing until it has run
    assert revised.parent_id == 7
    assert revised.embedding == [1.0, 0.0]  # found where its parent was found
    prompt = refiner.chat.call_args.kwargs["messages"][0]["content"]
    assert "unexpected keyword argument" in prompt and OLD_EXAMPLE in prompt
    assert "distinct_col" in primary.chat.call_args.kwargs["system"]
    assert "llm.skill_refined" in events


def test_refinement_can_be_switched_off_for_a_request():
    refiner = _refiner({"code": REVISED_SKILL})
    resp, mock_store, _, _ = _post_failed_run(refiner, {"refine_skills": False})

    refiner.chat.assert_not_called()
    mock_store.assert_not_called()
    assert resp.json()["skill_source"] == "cached"
    assert resp.json()["skill_regression_call"] is None


def test_a_first_request_never_refines():
    refiner = _refiner({"code": REVISED_SKILL})
    resp, _, _, _ = _post_failed_run(refiner, {"previous_code": None, "execution_error": None})
    refiner.chat.assert_not_called()
    assert resp.json()["skill_source"] == "cached"


def test_the_reviser_may_leave_the_skill_unchanged():
    resp, mock_store, _, _ = _post_failed_run(_refiner({"unchanged": True}))
    mock_store.assert_not_called()
    assert resp.json()["skill_source"] == "cached"
    assert resp.json()["skill_id"] == 7


def test_a_revision_must_keep_the_function_name_and_pass_the_safety_check():
    renamed = REVISED_SKILL.replace("def count_by_year", "def count_things")
    resp, mock_store, _, events = _post_failed_run(_refiner({"code": renamed}))
    mock_store.assert_not_called()
    assert resp.json()["skill_source"] == "cached"
    assert "llm.skill_rejected" in events

    unsafe = "import os\n" + REVISED_SKILL
    resp, mock_store, _, events = _post_failed_run(_refiner({"code": unsafe}))
    mock_store.assert_not_called()
    assert "llm.skill_rejected" in events


def test_a_refinement_that_runs_replaces_its_parent_but_keeps_the_row():
    from apps.llm_gateway import skills as store

    child = _stored_skill(skill_id=8, status="candidate", parent_id=7)
    parent = _stored_skill()
    with (
        patch.object(store, "get_skill", side_effect=[child, parent]),
        patch.object(store, "engine") as engine,
    ):
        result = store.record_outcome(8, ok=True)

    assert result.status == "validated"
    statements = [str(c.args[0]) for c in engine.begin().__enter__().execute.call_args_list]
    retire = [s for s in statements if "superseded" in s]
    assert len(retire) == 1
    assert "DELETE" not in " ".join(statements).upper()
    params = engine.begin().__enter__().execute.call_args_list[-1].args[1]
    assert params == {"successor": 8, "parent": 7}


def test_a_failed_refinement_leaves_its_parent_in_place():
    from apps.llm_gateway import skills as store

    child = _stored_skill(skill_id=8, status="candidate", parent_id=7)
    with (
        patch.object(store, "get_skill", side_effect=[child]),
        patch.object(store, "engine") as engine,
        patch.object(store, "supersede") as supersede,
    ):
        result = store.record_outcome(8, ok=False)

    assert result.status == "rejected"
    supersede.assert_not_called()
    assert engine.begin.called


def test_an_approved_parent_is_only_replaced_by_a_reviewer():
    from apps.llm_gateway import skills as store

    child = _stored_skill(skill_id=8, status="candidate", parent_id=7)
    with (
        patch.object(store, "get_skill", side_effect=[child, _stored_skill(status="approved")]),
        patch.object(store, "engine"),
        patch.object(store, "supersede") as supersede,
    ):
        store.record_outcome(8, ok=True)
    supersede.assert_not_called()

    with (
        patch.object(store, "get_skill", return_value=_stored_skill(skill_id=8, parent_id=7)),
        patch.object(store, "engine"),
        patch.object(store, "supersede") as supersede,
    ):
        store.review_skill(8, approve=True, reviewer="r")
    supersede.assert_called_once_with(7, 8)


def test_superseded_skills_are_not_reusable():
    assert "superseded" not in reusable_statuses(False)
    assert "superseded" not in reusable_statuses(True)


def test_run_assistant_checks_a_refined_skill_against_the_old_example(spe):
    helper = "def helper(engine, pd, view):\n    return 1\n"
    refined = {
        "reply": "x = helper(engine, pd, 'conditions')",
        "skill_id": 8,
        "skill_source": "refined",
        "skill_code": helper,
        "skill_regression_call": "old = helper(engine, pd)",  # the old call now breaks
    }
    post, calls = _gateway({"reply": BROKEN_CODE, "skill_id": 7}, refined)
    namespace = _namespace(spe)
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count conditions", namespace=namespace)

    assert result["ok"] is False
    assert "no longer runs its original example call" in result["error"]
    assert calls["feedback"][-1][1]["ok"] is False  # the refinement is reported as failed
    assert "old" not in namespace  # the check ran on a copy


def test_run_assistant_can_report_a_wrong_answer_and_switch_refinement_off(spe):
    post, calls = _gateway({"reply": AGGREGATE_CODE, "skill_id": None})
    with patch.object(spe.requests, "post", side_effect=post):
        spe.run_assistant(
            "count conditions",
            namespace=_namespace(spe),
            refine_skills=False,
            previous_code="df = 1",
            problem="The result is wrong.",
        )
    sent = calls["chat"][0]
    assert sent["execution_error"] == "The result is wrong."
    assert sent["previous_code"] == "df = 1"
    assert sent["refine_skills"] is False


# ── A skill is judged for what it does, not for how it is used ────────────────

HELPER = (
    "def count_rows(engine, pd, view):\n"
    "    from sqlalchemy import text\n"
    "    with engine.connect() as conn:\n"
    "        return pd.read_sql(text(f'SELECT COUNT(*) AS n FROM {view}'), conn)\n"
)
CALLS_HELPER = "result = count_rows(engine, pd, 'conditions')"


def _with_helper(reply: str, **extra) -> dict:
    data = {
        "reply": reply,
        "skill_id": 5,
        "skill_name": "count_rows",
        "skill_source": "synthesized",
        "skill_code": HELPER,
        "skill_example_call": CALLS_HELPER,
    }
    data.update(extra)
    return data


def _verdicts(calls) -> list[tuple]:
    return [(f["ok"], f["called"], f["validation"]) for _, f in calls["feedback"]]


def test_calls_skill_needs_a_real_call(spe):
    assert spe.calls_skill(CALLS_HELPER, HELPER)
    assert not spe.calls_skill(AGGREGATE_CODE, HELPER)
    assert not spe.calls_skill("# count_rows(engine, pd, 'conditions')\nx = 1", HELPER)
    # Writing the function out again is not using the skill.
    assert not spe.calls_skill(HELPER + CALLS_HELPER, HELPER)
    assert not spe.calls_skill("not python (", HELPER)


def test_a_good_skill_survives_a_model_that_ignores_it(spe):
    """The f02a case: the skill was right, the model repeated its own failing code."""
    post, calls = _gateway(_with_helper(BROKEN_CODE), {"reply": BROKEN_CODE})
    namespace = _namespace(spe)
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count conditions", max_retries=0, namespace=namespace)

    assert result["ok"] is False
    assert (result["skill_called"], result["asked_again"]) == (False, True)
    # Validated by its own example call; the failure is logged but not held against it.
    assert _verdicts(calls) == [(True, True, True), (False, False, False)]
    assert "result" not in namespace  # the validation ran on a copy


def test_the_model_is_asked_once_more_to_call_the_skill(spe):
    post, calls = _gateway(_with_helper(BROKEN_CODE), {"reply": CALLS_HELPER})
    namespace = _namespace(spe)
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count conditions", max_retries=0, namespace=namespace)

    assert result["ok"] is True and result["attempts"] == 1
    assert (result["skill_called"], result["asked_again"]) == (True, True)
    second = calls["chat"][1]
    assert second["must_call_skill_id"] == 5
    assert second["previous_code"] is None and second["execution_error"] is None
    assert "result" in namespace


def test_a_reply_that_calls_the_skill_is_not_asked_again(spe):
    post, calls = _gateway(_with_helper(CALLS_HELPER, skill_source="cached"))
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count conditions", namespace=_namespace(spe))
    assert result["ok"] is True and result["asked_again"] is False
    assert len(calls["chat"]) == 1
    assert _verdicts(calls) == [(True, True, False)]  # a stored skill is not validated again


def test_a_skill_that_fails_its_own_example_is_rejected(spe):
    broken = _with_helper(
        AGGREGATE_CODE, skill_example_call="result = count_rows(engine, pd, 'no_such_view')"
    )
    post, calls = _gateway(broken)
    with patch.object(spe.requests, "post", side_effect=post):
        result = spe.run_assistant("count", max_retries=0, namespace=_namespace(spe))
    assert _verdicts(calls) == [(False, True, True)]
    # The model did not depend on the broken skill, so its own code still counts.
    assert result["ok"] is True


def test_an_uncalled_skill_keeps_its_status_and_counters():
    from apps.llm_gateway import skills as store

    candidate = _stored_skill(status="candidate")
    for ok in (True, False):
        with (
            patch.object(store, "get_skill", return_value=candidate),
            patch.object(store, "engine") as engine,
        ):
            result = store.record_outcome(7, ok=ok, called=False)
        engine.begin.assert_not_called()
        assert result.status == "candidate"


def test_gateway_asks_for_a_call_without_the_earlier_code():
    primary = MagicMock()
    primary.chat.return_value = _reply("result = count_by_year(engine, pd, 'conditions', 'd')")
    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill", return_value=_stored_skill()),
        patch("apps.llm_gateway.main.find_matching_skills") as find,
        patch("apps.llm_gateway.main.log_event"),
    ):
        resp = _post({"must_call_skill_id": 7, "previous_code": "SELECT secret_marker"})

    assert resp.status_code == 200 and resp.json()["skill_id"] == 7
    find.assert_not_called()
    sent = primary.chat.call_args.kwargs
    assert OLD_EXAMPLE in sent["system"] and GOOD_SKILL in sent["system"]
    assert "secret_marker" not in sent["messages"][0]["content"]


def test_gateway_does_not_hand_out_a_rejected_skill_by_id():
    for status in ("rejected", "superseded"):
        with patch("apps.llm_gateway.main.get_skill", return_value=_stored_skill(status=status)):
            assert _post({"must_call_skill_id": 7}).status_code == 404


def test_an_example_call_may_only_call_the_skill():
    from apps.llm_gateway.skill_safety import is_safe_example_call

    assert is_safe_example_call(OLD_EXAMPLE, "count_by_year")
    assert not is_safe_example_call("import os", "count_by_year")
    assert not is_safe_example_call("x = count_by_year(open('f'), pd)", "count_by_year")
    assert not is_safe_example_call("x = other(engine)", "count_by_year")
    assert not is_safe_example_call("x = count_by_year(engine); y = 1", "count_by_year")


def test_revalidation_uses_the_example_call_and_respects_reviews():
    from evaluation.revalidate_skills import revalidate

    skills = [
        {"id": 1, "status": "rejected", "example_call": "good"},
        {"id": 2, "status": "validated", "example_call": "bad"},
        {"id": 3, "status": "rejected", "example_call": "good", "reviewed_by": "r"},
        {"id": 4, "status": "superseded", "example_call": "good"},
        {"id": 5, "status": "rejected", "example_call": ""},
    ]
    run = lambda skill: None if skill["example_call"] == "good" else "error"  # noqa: E731
    assert revalidate(skills, run) == {1: "validated", 2: "rejected"}


def test_stored_skills_can_be_used_without_writing_new_ones():
    primary = MagicMock()
    primary.chat.return_value = _reply("I'm unable to generate this code.")
    synth = _synth(GOOD_SKILL)
    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill_synth_provider", return_value=synth),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[]) as find,
        patch("apps.llm_gateway.main.store_skill") as store,
    ):
        for extra in ({}, {"execution_error": "NameError: x"}):
            assert _post({"synthesize_skills": False, **extra}).json()["skill_id"] is None
    assert find.call_count == 2  # the library is still searched
    synth.chat.assert_not_called()
    store.assert_not_called()


def test_an_unreachable_skill_model_is_reported_not_hidden():
    """No credits left: the researcher still gets an answer, and the caller is told."""
    down = MagicMock()
    down.chat.side_effect = RuntimeError("429 - You have no credits remaining")
    primary = MagicMock()
    primary.chat.return_value = _reply("df = 1")
    with (
        patch("apps.llm_gateway.main.get_provider", return_value=primary),
        patch("apps.llm_gateway.main.get_skill_synth_provider", return_value=down),
        patch("apps.llm_gateway.main.find_matching_skills", return_value=[]),
        patch("apps.llm_gateway.main.log_event") as log,
    ):
        resp = _post({"execution_error": "NameError: x"})
    assert resp.status_code == 200 and resp.json()["reply"] == "df = 1"
    assert "no credits" in resp.json()["skill_service_error"]
    assert "llm.skill_synthesis_failed" in [c.args[0] for c in log.call_args_list]

    resp, store, _, _ = _post_failed_run(down)  # the same when a stored skill is revised
    assert resp.json()["skill_source"] == "cached"
    assert "no credits" in resp.json()["skill_service_error"]
    store.assert_not_called()


def test_the_evaluation_stops_when_the_skill_model_is_down(tmp_path):
    questions = [{"id": "q1", "question": "a"}, {"id": "q2", "question": "b"}]

    def ask(question, use_skills):
        down = question == "b"
        return {"ok": True, "attempts": 1, "skill_service_error": "no credits" if down else None}

    rows_path = tmp_path / "rows.csv"
    with pytest.raises(SystemExit, match="q2: stopped.*no credits"):
        run_arm("skills", questions, ask, rows_path=rows_path)
    assert [r["question_id"] for r in load_rows(rows_path)] == ["q1"]  # resumes at q2
