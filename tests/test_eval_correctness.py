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


def test_what_a_refused_attempt_left_behind_is_not_the_answer():
    seen = []

    def ask(question, use_skills):
        print("330")  # printed by an attempt that was then refused
        return {
            "ok": True,
            "attempts": 2,
            "printed": "0\n",
            "answer_names": ["result"],
            "before": {"engine"},
            "namespace": {"engine": None, "refused": 330, "result": 0},
        }

    run_arm(
        "no_skills",
        [{"id": "q1", "question": "a"}],
        ask,
        judge=lambda item, result, stdout: seen.append((stdout, set(result["namespace"]))) or "",
    )
    assert seen == [("0\n", {"engine", "result"})]


def test_the_question_bank_is_families_of_library_reworded_and_transfer():
    from evaluation.reference_pandas import FAMILIES

    questions = json.loads(Path("evaluation/questions.json").read_text())
    assert len({q["id"] for q in questions}) == len(questions) == 108
    by_family = {}
    for item in questions:
        sqls = item["reference_sql"]
        sqls = [sqls] if isinstance(sqls, str) else sqls
        assert sqls and all(sql.lstrip().upper().startswith("SELECT") for sql in sqls)
        by_family.setdefault(item["family"], []).append((item["role"], item["variant"]))
    assert len(by_family) == 36
    for family, members in by_family.items():
        assert sorted(members) == [
            ("heldout", "reworded"),
            ("heldout", "transfer"),
            ("library", "seed"),
        ], family
    # Every family has its second, independent reference in pandas.
    assert set(by_family) == set(FAMILIES)


def test_arms_run_the_questions_of_their_role():
    from evaluation.skill_eval import arm_questions

    questions = [
        {"id": "a", "role": "library"},
        {"id": "b", "role": "heldout"},
        {"id": "c"},  # no role: runs everywhere
    ]
    ids = lambda arm: [q["id"] for q in arm_questions(arm, questions)]  # noqa: E731
    assert ids("no_skills") == ["a", "b", "c"]
    assert ids("build") == ["a", "c"]
    assert ids("reuse") == ids("skills") == ids("refine") == ids("refine_feedback") == ["b", "c"]


def test_a_wrong_answer_is_reported_once_in_the_feedback_arm_only():
    questions = [{"id": "q1", "question": "a", "role": "heldout"}]

    def ask(question, use_skills):
        return {"ok": True, "attempts": 1, "answer": 1, "skill_id": 4, "skill_source": "cached"}

    reported = []

    def report_wrong(item, result):
        reported.append(result["answer"])
        return {"ok": True, "attempts": 1, "answer": 2, "skill_id": 9, "skill_source": "refined"}

    def judge_fn(item, result, stdout):
        return "variable" if result["answer"] == 2 else ""

    (plain,) = run_arm("refine", questions, ask, judge=judge_fn, report_wrong=report_wrong)
    assert plain["correct"] is False and plain["feedback"] is False and reported == []

    (row,) = run_arm("refine_feedback", questions, ask, judge=judge_fn, report_wrong=report_wrong)
    assert reported == [1]
    assert row["correct"] is True and row["feedback"] is True
    assert row["attempts"] == 2
    assert (row["skill_id"], row["skill_source"]) == (9, "refined")


def test_ranking_order_is_reported_next_to_correctness():
    from evaluation.correctness import ranked_in_order

    reference = pd.DataFrame({"concept": [1, 2, 3], "n": [50, 40, 30]})
    sorted_answer = pd.Series([50, 40, 30], index=pd.Index([1, 2, 3], name="concept"))
    shuffled = pd.Series([40, 50, 30], index=pd.Index([2, 1, 3], name="concept"))
    assert judge([reference], {"top": shuffled}, set(), "") == "variable"  # still correct
    assert ranked_in_order([reference], {"top": sorted_answer}, set(), "n")
    assert not ranked_in_order([reference], {"top": shuffled}, set(), "n")

    rows = run_arm(
        "skills",
        [{"id": "q", "question": "a", "role": "heldout"}],
        lambda question, use_skills: {"ok": True, "attempts": 1},
        judge=lambda item, result, stdout: ("variable", False),
    )
    ranking = summarise(rows)["arms"]["skills"]["ranking_questions"]
    assert ranking == {"n": 1, "correct": 1, "correct_and_in_rank_order": 0}


def test_summary_compares_arms_on_shared_questions_and_counts_skill_use():
    def row(arm, qid, correct, skill_id="", source="", variant="reworded"):
        return {
            "arm": arm,
            "question_id": qid,
            "variant": variant,
            "ok": True,
            "correct": correct,
            "attempts": 1,
            "skill_source": source,
            "skill_id": skill_id,
        }

    rows = [
        row("no_skills", "lib", True, variant="seed"),
        row("no_skills", "h1", False),
        row("no_skills", "h2", False, variant="transfer"),
        row("skills", "h1", True, 3, "cached"),
        row("skills", "h2", False, 3, "cached", variant="transfer"),
        row("refine", "h1", True, 3, "cached"),
        row("refine", "h2", True, 5, "refined", variant="transfer"),
    ]
    summary = summarise(rows)

    versus = summary["comparisons"]["skills_vs_no_skills"]
    assert versus["n_paired"] == 2  # the library question is not part of it
    assert versus["correct_only_skills"] == 1 and versus["correct_only_no_skills"] == 0
    assert summary["comparisons"]["refine_vs_skills"]["correct_only_refine"] == 1
    assert summary["arms"]["refine"]["skills_refined"] == 1
    assert summary["arms"]["skills"]["by_variant"]["transfer"]["correct"] == 0
    assert summary["skill_use"]["skills"] == [
        {"skill_id": "3", "uses": 2, "solved": 2, "sources": ["cached"], "correct": 1}
    ]


def test_the_generated_code_is_recorded_for_a_hand_check(tmp_path):
    def ask(question, use_skills):
        print("7")
        namespace = {"engine": object(), "df": PER_YEAR, "total": 7}
        return {
            "ok": True,
            "attempts": 1,
            "code": "total = 7",
            "namespace": namespace,
            "before": {"engine"},
        }

    run_arm("skills", [{"id": "q", "question": "a"}], ask, rows_path=tmp_path / "rows.csv")
    (line,) = (tmp_path / "skill_eval_code.jsonl").read_text().splitlines()
    entry = json.loads(line)
    assert entry["code"] == "total = 7"
    assert set(entry["answer"]) == {"df", "total"}
    assert entry["printed"] == "7\n"


def test_a_list_or_set_of_patients_is_compared_as_one_column():
    reference = pd.DataFrame({"pseudo_id": ["a", "b", "c"]})
    assert judge([reference], {"step1": ["c", "a", "b"]}, set(), "") == "variable"
    assert judge([reference], {"step1": {"a", "b", "c"}}, set(), "") == "variable"
    assert judge([reference], {"step1": ["a", "b"]}, set(), "") == ""


def test_answers_inside_a_dictionary_are_found():
    """The f11a case: the skill returned {"median": ..., "patient_count": ...}."""
    record = {"median": 11.0, "patient_count": 1115, "view_name": "drugs"}
    assert judge([pd.DataFrame({"m": [11.0]})], {"result": record}, set(), "") == "variable"
    assert judge([pd.DataFrame({"m": [12.0]})], {"result": record}, set(), "") == ""
    mapping = {2019: 12, 2020: 30, 2021: 7}
    assert judge([PER_YEAR], {"result": mapping}, set(), "") == "variable"
    assert judge([PER_YEAR], {"result": {"table": PER_YEAR}}, set(), "") == "variable"
    assert judge([PER_YEAR], {"result": {"a": [1, 2]}}, set(), "") == ""


def test_summary_shows_whether_offered_skills_were_called():
    def ask(question, use_skills):
        called = question == "a"
        return {"ok": True, "attempts": 1, "skill_id": 1, "skill_source": "cached"} | {
            "skill_called": called,
            "asked_again": not called,
        }

    questions = [{"id": "q1", "question": "a"}, {"id": "q2", "question": "b"}]
    rows = run_arm("skills", questions, ask, judge=lambda i, r, o: "variable")
    assert summarise(rows)["arms"]["skills"]["skill_offered"] == {
        "n": 2,
        "asked_again": 1,
        "called": 1,
        "called_and_correct": 1,
        "ignored": 1,
        "ignored_and_correct": 1,
    }
