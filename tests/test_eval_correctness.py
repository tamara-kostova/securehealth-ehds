"""
Correctness check for the skill evaluation: does the copilot's answer match the reference?

Pure pandas, no database: reference tables are built by hand in the shapes the reference
queries return.
"""

import csv
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.correctness import (
    candidate_values,
    expand_top_n,
    frame_matches,
    judge,
    normalize,
    printed_matches,
    values_equal,
)
from evaluation.skill_eval import FIELDS, load_rows, run_arm, summarise

PER_YEAR = pd.DataFrame({"year": [2019, 2020, 2021], "n": [12, 30, 7]})
TOTAL = pd.DataFrame({"n": [39752]})
AVERAGE = pd.DataFrame({"avg": [34.77865]})
DATE_RANGE = pd.DataFrame({"earliest": [dt.date(1918, 12, 1)], "latest": [dt.date(2026, 12, 8)]})


# ── Values ────────────────────────────────────────────────────────────────────


def test_normalize_puts_numbers_dates_and_text_in_one_form():
    assert normalize(np.int64(7)) == 7.0
    assert normalize(pd.Timestamp("2020-03-04 10:00")) == "2020-03-04"
    assert normalize(dt.date(2020, 3, 4)) == "2020-03-04"
    assert normalize(" Drugs ") == "drugs"
    assert normalize(float("nan")) is None
    assert normalize(None) is None


def test_integer_references_must_match_exactly_and_others_allow_rounding():
    assert values_equal(39752.0, 39752.0)
    assert not values_equal(39751.0, 39752.0)
    assert values_equal(34.78, 34.77865)  # rounded to two decimals
    assert values_equal(34.8, 34.77865)  # one decimal is within 0.05
    assert not values_equal(35.0, 34.77865)


# ── Tables ────────────────────────────────────────────────────────────────────


def test_column_names_order_and_extra_columns_do_not_matter():
    answer = pd.DataFrame({"records": [7, 30, 12], "yr": [2021, 2020, 2019], "pct": [1, 2, 3]})
    assert frame_matches(answer, PER_YEAR)


def test_rows_must_agree_not_only_columns():
    # Same values per column, but the counts are paired with the wrong years.
    answer = pd.DataFrame({"year": [2019, 2020, 2021], "n": [30, 12, 7]})
    assert not frame_matches(answer, PER_YEAR)


def test_one_wrong_cell_or_an_extra_row_fails():
    wrong = PER_YEAR.copy()
    wrong.loc[0, "n"] = 13
    assert not frame_matches(wrong, PER_YEAR)
    extra = pd.concat([PER_YEAR, pd.DataFrame({"year": [2022], "n": [1]})])
    assert not frame_matches(extra, PER_YEAR)


def test_a_grouped_series_matches_through_its_index():
    series = pd.Series([12, 30, 7], index=pd.Index([2019, 2020, 2021], name="year"))
    assert judge([PER_YEAR], {"per_year": series}, set(), "") == "variable"


def test_a_grouped_frame_with_the_key_in_its_index_matches():
    frame = PER_YEAR.set_index("year")
    assert judge([PER_YEAR], {"df": frame}, set(), "") == "variable"


def test_single_values_and_separate_variables_match():
    assert judge([TOTAL], {"total": 39752}, set(), "") == "variable"
    assert judge([AVERAGE], {"avg": np.float64(34.78)}, set(), "") == "variable"
    namespace = {"first": pd.Timestamp("1918-12-01"), "last": dt.date(2026, 12, 8)}
    assert judge([DATE_RANGE], namespace, set(), "") == "variable"


def test_any_of_several_references_is_accepted():
    other = pd.DataFrame({"n": [100]})
    assert judge([other, TOTAL], {"total": 39752}, set(), "") == "variable"


# ── What counts as an answer ──────────────────────────────────────────────────


def test_given_names_functions_and_modules_are_not_answers():
    namespace = {"engine": 39752, "helper": lambda: 39752, "math": math, "_hidden": 39752}
    assert candidate_values(namespace, {"engine"}) == []
    assert judge([TOTAL], namespace, {"engine"}, "") == ""


def test_short_answers_may_be_printed():
    assert judge([TOTAL], {}, set(), "Total condition records: 39,752") == "output"
    printed = "Earliest: 1918-12-01\nLatest: 2026-12-08"
    assert judge([DATE_RANGE], {}, set(), printed) == "output"
    assert judge([TOTAL], {}, set(), "Total: 39751") == ""


def test_long_tables_are_not_judged_from_printed_output():
    printed = PER_YEAR.to_string()
    assert not printed_matches(printed, PER_YEAR)
    assert judge([PER_YEAR], {}, set(), printed) == ""


# ── Ties at a top-n cut-off ───────────────────────────────────────────────────


def test_tied_rows_at_the_cut_off_give_one_reference_per_choice():
    ranked = pd.DataFrame({"concept": [1, 2, 3, 4], "n": [50, 40, 30, 30]})  # RANK() <= 3
    choices = expand_top_n(ranked, 3, "n")
    assert len(choices) == 2
    for tied in (3, 4):
        answer = pd.Series([50, 40, 30], index=pd.Index([1, 2, tied], name="concept"))
        assert judge(choices, {"top": answer}, set(), "") == "variable"
    missing_top = pd.Series([40, 30, 30], index=pd.Index([2, 3, 4], name="concept"))
    assert judge(choices, {"top": missing_top}, set(), "") == ""


def test_the_ranking_column_can_be_dropped_after_expanding():
    ranked = pd.DataFrame({"concept": [1, 2], "n": [5, 4], "first": ["2020-01-01", "2020-02-01"]})
    (choice,) = expand_top_n(ranked, 2, "n", drop_by=True)
    assert list(choice.columns) == ["concept", "first"]


# ── The harness ───────────────────────────────────────────────────────────────


def test_run_arm_judges_only_solved_questions_and_summarises_correctness():
    questions = [{"id": "q1", "question": "a"}, {"id": "q2", "question": "b"}]

    def ask(question, use_skills):
        if question == "a":
            print("39752")
            return {"ok": True, "attempts": 1}
        return {"ok": False, "attempts": 2}

    judged = []

    def judge_fn(item, result, stdout):
        judged.append(item["id"])
        return "output" if "39752" in stdout else ""

    rows = run_arm("no_skills", questions, ask, judge=judge_fn)
    assert judged == ["q1"]
    assert [(r["correct"], r["match_source"]) for r in rows] == [(True, "output"), (False, "")]

    arm = summarise(rows)["arms"]["no_skills"]
    assert arm["correct"] == 1
    assert arm["solved_first_attempt"] == 1
    assert arm["correct_ci95"][0] < 0.5 < arm["correct_ci95"][1]


def test_rows_from_before_the_correctness_check_still_load(tmp_path):
    old = tmp_path / "rows.csv"
    with open(old, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["arm", "question_id", "ok", "attempts", "skill_source", "skill_id"]
        )
        writer.writeheader()
        writer.writerow({"arm": "no_skills", "question_id": "q1", "ok": "True", "attempts": "1"})
    (row,) = load_rows(old)
    assert row["correct"] is None
    assert "correct" not in summarise([row])["arms"]["no_skills"]
    assert "correct" in FIELDS


def test_every_question_has_a_reference():
    questions = json.loads(Path("evaluation/questions.json").read_text())
    assert len(questions) == 30
    for item in questions:
        sqls = item["reference_sql"]
        sqls = [sqls] if isinstance(sqls, str) else sqls
        assert sqls and all(sql.lstrip().upper().startswith("SELECT") for sql in sqls)
