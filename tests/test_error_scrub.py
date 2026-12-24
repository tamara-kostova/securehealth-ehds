"""Data values must not leave the SPE inside an error message."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from apps.llm_gateway.error_scrub import known_words, scrub_error

CODE = (
    "df = pd.read_sql('SELECT condition_name, COUNT(*) AS n FROM conditions "
    "WHERE condition_start_date >= :start GROUP BY condition_name', engine, "
    "params={'start': '2019-01-01'})\nresult = df['condition_year'].min()"
)
KNOWN = known_words("How many patients had a condition in 2019?", CODE, "conditions", "pseudo_id")


@pytest.mark.parametrize(
    "error",
    [
        "ValueError: could not convert string to float: 'Viral sinusitis (disorder)'",
        "ValueError: could not convert string to float: Viral sinusitis (disorder)",
        'DataError: invalid input syntax for type integer: "Viral sinusitis (disorder)"',
        "KeyError: 'Viral sinusitis (disorder)'",
        "ValueError: time data Viral sinusitis (disorder) doesn't match format '%Y'",
        "DateParseError: Unknown datetime string format, unable to parse: Viral sinusitis "
        "(disorder), at position 0",
        "IntegrityError: duplicate key\nDETAIL:  Key (name)=(Viral sinusitis (disorder)) exists.",
        "StatementError: bad value [parameters: {'p0': 'Viral sinusitis (disorder)'}]",
    ],
)
def test_data_values_are_removed(error):
    scrubbed = scrub_error(error, KNOWN)
    assert "sinusitis" not in scrubbed
    assert scrubbed.split(":")[0] == error.split(":")[0]  # the exception type stays


@pytest.mark.parametrize(
    "error,gone",
    [
        ("KeyError: 1987", "1987"),
        ("ValueError: Length of values (5) does not match length of index (1143)", "1143"),
        ("IntegrityError: x\nDETAIL:  Key (pseudo_id)=(3fa9c2e17b04) already exists.", "3fa9"),
        ("ValueError: cannot convert 3fa9c2e17b04 to int", "3fa9"),
        ("MemoryError: Unable to allocate 68.5 GiB for an array with shape (95901, 95901)", "95"),
    ],
)
def test_numbers_and_identifiers_from_the_data_are_removed(error, gone):
    assert gone not in scrub_error(error, KNOWN)


@pytest.mark.parametrize(
    "error",
    [
        "KeyError: 'condition_year'",
        "KeyError: 'COUNT(*)'",
        "AttributeError: 'DataFrame' object has no attribute 'min'",
        "TypeError: '<' not supported between instances of 'str' and 'int'",
        "TypeError: text() takes 1 positional argument but 2 were given",
        "SyntaxError: positional argument follows keyword argument (<assistant>, line 13)",
        'ProgrammingError: column "condition_name" does not exist\nLINE 12: SELECT x',
        "ValueError: You are trying to merge on datetime64[us] and datetime64[us, UTC] columns",
        "ValueError: unconverted data remains when parsing with format '2019-01-01'",
        "Result df contains a person identifier column; aggregate instead of returning one "
        "row per person.",
    ],
)
def test_what_the_model_needs_is_kept(error):
    assert scrub_error(error, KNOWN) == error


def test_apostrophes_are_not_read_as_quotes():
    error = "ValueError: this doesn't work and it can't be 'Viral sinusitis'"
    assert scrub_error(error, KNOWN) == "ValueError: this doesn't work and it can't be '<value>'"


def test_nothing_is_known_by_default():
    assert scrub_error("KeyError: 'condition_year'") == "KeyError: '<value>'"
    assert scrub_error(None) is None
    assert scrub_error("") == ""


def test_long_errors_are_cut():
    assert len(scrub_error("ValueError: " + "x " * 1000, KNOWN)) <= 500


def test_skill_feedback_keeps_the_skills_own_names_in_the_audit_log():
    from apps.llm_gateway import main
    from apps.llm_gateway.skills import Skill

    skill = Skill(
        name="skill_earliest_year",
        description="d",
        trigger_keywords=[],
        code="def skill_earliest_year(engine, pd, view):\n    return df['earliest_year']",
        example_call="result = skill_earliest_year(engine, pd, 'conditions')",
        skill_id=7,
        status="rejected",
    )

    def feedback(error):
        with (
            patch.object(main, "record_outcome", return_value=skill),
            patch.object(main, "log_event") as log,
        ):
            resp = TestClient(main.app).post(
                "/skills/7/feedback", json={"ok": False, "error": error}
            )
        assert resp.status_code == 200
        return log.call_args.kwargs["details"]["error"]

    assert feedback("KeyError: 'earliest_year'") == "KeyError: 'earliest_year'"
    assert "sinusitis" not in feedback("ValueError: could not convert: 'Viral sinusitis'")


def test_chat_spe_scrubs_the_error_before_any_model_sees_it():
    from apps.llm_gateway import main

    seen = {}

    def fake_loop(messages, **_):
        seen["primary"] = messages[0]["content"]
        return "```python\nresult = 1\n```"

    def fake_synthesize(
        question, failed, schema, user, permit, execution_error=None, for_step=False
    ):
        seen["synth"] = execution_error
        return None

    with (
        patch.object(main, "_run_tool_loop", side_effect=fake_loop),
        patch.object(main, "_synthesize_skill", side_effect=fake_synthesize),
        patch.object(main, "find_matching_skills", return_value=[]),
        patch.object(main, "list_skills", return_value=[]),
        patch.object(main, "embed", return_value=None),
        patch.object(main, "log_event"),
    ):
        resp = TestClient(main.app).post(
            "/chat/spe",
            json={
                "question": "How many patients had a condition in 2019?",
                "permit_id": "p1",
                "available_views": ["conditions"],
                "view_schemas": {"conditions": ["pseudo_id", "condition_name"]},
                "previous_code": "x = float(df['condition_name'][0])",
                "execution_error": "ValueError: could not convert string to float: "
                "'Viral sinusitis (disorder)'",
            },
        )
    assert resp.status_code == 200
    for text in seen.values():
        assert "sinusitis" not in text
    assert "could not convert string to float: <value>" in seen["primary"]
    assert seen["synth"] == "ValueError: could not convert string to float: <value>"
