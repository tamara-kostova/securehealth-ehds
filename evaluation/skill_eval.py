"""
Do skills help the small model on questions it has not seen? A paired evaluation.

The script plays the part of a researcher's notebook. For every question it asks the
copilot for code, runs the code against the permit's views, and lets the copilot retry
once with the error message.

The questions (questions.json) come in families of three that ask for the same kind of
analysis: one `library` question, one `heldout` rewording of it, and one `heldout`
transfer to another view or parameter. Skills are built on the library questions only
and measured on the held-out ones, so a result shows whether a skill helps on a new
question and not only whether it is found again for the same one.

    no_skills        skills off, every question (the baseline)
    build            skills on, library questions. The stronger model writes a skill for
                     every one of them, also when the small model's own code ran, unless a
                     stored skill already answered it. The answers are judged as they were
                     before that. The skill store is emptied first and saved afterwards.
                     With --skills-on-failure-only a skill is written only after a failure.
    build_steps      ten single steps, such as "find the patients with condition X", each
                     given to the agent of its domain (questions_steps.json). As in build,
                     a skill is written for each, and it may return patients. They
                     are added to the library that build saved (--library does not apply;
                     running the arm again replaces them), and only steps of supervised questions are
                     ever offered them, so the other arms are not affected.
    reuse            held-out questions, starting from the saved library. Only stored
                     skills are used and no new one is written, so this arm shows what
                     the library is worth on questions it was not built from.
    skills           the same, and a failure without a matching skill makes the stronger
                     model write one for that question. A stored skill is used as it is.
    refine           the same, starting from the same saved library, but a stored skill
                     is revised when the code that used it fails.
    refine_feedback  as refine, and when an answer runs but is wrong the copilot is told
                     so once. The evaluation knows this from the reference answer; in a
                     real SPE it would have to come from the researcher.
    supervised_mcp   as supervised, but each step is done by the agent of its data domain,
                     which sees that domain's view only and looks its skills up through
                     MCP. Comparing it with reuse shows what the split into agents is
                     worth, and `cost` in the summary what it does to the context size.
    supervised       held-out questions, from the saved library, stored skills only: a
                     stronger model splits each question into steps, the copilot does
                     each step, and the stronger model combines them (run_supervised in
                     spe_startup.py). A one-step plan runs as `reuse` would.
    supervised_skills  the same, and a failing step may have a new skill written, as in
                     `skills`. Compare it with `skills`, and `supervised` with `reuse`.

A question counts as solved when the generated code runs without an error and its
answer does not carry a person identifier. In every arm alike, the code may use
patient-level tables on the way to the answer. A database statement that runs longer than
--statement-timeout (60 seconds) is ended by the database and counts as an error, and so
does code that needs more memory than --memory-limit (3 GB). A solved question is also checked for
correctness: each question has `reference_sql`, run as the permit's user on the same
views, and the answer the code produced (a variable it defined, or for short answers its
printed output) must match it (see evaluation/correctness.py, and check_references.py
for how the references themselves are checked).

Run it where a notebook would run, with the permit's own database user. The arms that
reset the skill store also need the gateway's database:

    set -a; . evaluation/results/permit.env; set +a
    SKILL_STORE_URL=<the gateway's DATABASE_URL> LLM_GATEWAY_URL=http://localhost:8006 \\
        python -m evaluation.skill_eval --out evaluation/results

The gateway must be running with a small primary model (for example LLM_PROVIDER=ollama)
and a capable SKILL_SYNTH_PROVIDER. Rows are written as they are produced; running the
command again resumes an interrupted run (delete the results to start over). The skills
that were in the store before the first run are kept in a backup table.
"""

import argparse
import contextlib
import csv
import io
import json
import math
import os
import resource
import signal
import time
from pathlib import Path

LIBRARY, HELDOUT, STEP = "library", "heldout", "step"

# For each arm: which questions it runs and how the copilot is called.
ARM_SETTINGS = {
    "no_skills": {"roles": (LIBRARY, HELDOUT), "use_skills": False, "refine": False},
    "build": {"roles": (LIBRARY,), "use_skills": True, "refine": False},
    "build_steps": {"roles": (STEP,), "use_skills": True, "refine": False, "single_steps": True},
    "reuse": {"roles": (HELDOUT,), "use_skills": True, "refine": False, "synthesize": False},
    "skills": {"roles": (HELDOUT,), "use_skills": True, "refine": False},
    "refine": {"roles": (HELDOUT,), "use_skills": True, "refine": True},
    "refine_feedback": {
        "roles": (HELDOUT,),
        "use_skills": True,
        "refine": True,
        "feedback": True,
    },
    "supervised": {
        "roles": (HELDOUT,),
        "use_skills": True,
        "refine": False,
        "synthesize": False,
        "supervise": True,
    },
    "supervised_mcp": {
        "roles": (HELDOUT,),
        "use_skills": True,
        "refine": False,
        "synthesize": False,
        "supervise": True,
        "domain_agents": True,
    },
    "supervised_skills": {
        "roles": (HELDOUT,),
        "use_skills": True,
        "refine": False,
        "supervise": True,
    },
}
ARMS = tuple(ARM_SETTINGS)
# Arms that start from the library saved after `build`.
LIBRARY_ARMS = (
    "build_steps",
    "reuse",
    "skills",
    "refine",
    "refine_feedback",
    "supervised",
    "supervised_mcp",
    "supervised_skills",
)
LIBRARY_SNAPSHOT = "after_build"
# The library as `build` left it. `build_steps` always starts from this one, so that
# running it again replaces its skills instead of adding them a second time.
BEFORE_STEPS_SNAPSHOT = "before_steps"
# Paired comparisons reported in the summary, on the questions both arms ran.
COMPARISONS = (
    ("build", "no_skills"),
    ("reuse", "no_skills"),
    ("skills", "no_skills"),
    ("skills", "reuse"),
    ("refine", "no_skills"),
    ("refine", "skills"),
    ("refine_feedback", "skills"),
    ("supervised", "no_skills"),
    ("supervised", "reuse"),
    ("supervised_mcp", "reuse"),
    ("supervised_mcp", "supervised"),
    ("supervised_skills", "no_skills"),
    ("supervised_skills", "skills"),
)
WRONG_RESULT = (
    "The code ran without an error, but its result is wrong: it does not answer the "
    "question as asked. Check what is being counted and how the rows are grouped."
)


def settings_of(arm: str) -> dict:
    return ARM_SETTINGS.get(arm, {})


def arm_questions(arm: str, questions: list[dict]) -> list[dict]:
    """The questions an arm runs. A question without a role runs in every arm."""
    roles = ARM_SETTINGS.get(arm, {}).get("roles")
    if not roles:
        return list(questions)
    return [q for q in questions if q.get("role") is None or q["role"] in roles]


# ── Statistics ────────────────────────────────────────────────────────────────


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _judged(rows) -> bool:
    """True when every row was checked for correctness (older rows were not)."""
    rows = list(rows)
    return bool(rows) and all(r.get("correct") is not None for r in rows)


def _counts(rows: list[dict]) -> dict:
    """Solved and correct counts with intervals for one group of rows."""
    n = len(rows)
    solved = sum(1 for r in rows if r["ok"])
    low, high = wilson(solved, n)
    out = {
        "n": n,
        "solved": solved,
        "rate": round(solved / n, 3) if n else 0.0,
        "ci95": [round(low, 3), round(high, 3)],
        "solved_first_attempt": sum(1 for r in rows if r["ok"] and r["attempts"] == 1),
    }
    if _judged(rows):
        correct = sum(1 for r in rows if r["correct"])
        c_low, c_high = wilson(correct, n)
        out.update(
            {
                "correct": correct,
                "correct_rate": round(correct / n, 3) if n else 0.0,
                "correct_ci95": [round(c_low, 3), round(c_high, 3)],
                "correct_first_attempt": sum(
                    1 for r in rows if r["correct"] and r["attempts"] == 1
                ),
            }
        )
    return out


def _skill_use(rows: list[dict]) -> list[dict]:
    """For each skill offered in an arm: how often, and how often the answer was right."""
    by_skill: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("skill_id") not in (None, ""):
            by_skill.setdefault(str(row["skill_id"]), []).append(row)
    out = []
    for skill_id, used in sorted(by_skill.items(), key=lambda kv: -len(kv[1])):
        entry = {
            "skill_id": skill_id,
            "uses": len(used),
            "solved": sum(1 for r in used if r["ok"]),
            "sources": sorted({r["skill_source"] for r in used if r["skill_source"]}),
        }
        if _judged(used):
            entry["correct"] = sum(1 for r in used if r["correct"])
        out.append(entry)
    return out


def summarise(rows: list[dict]) -> dict:
    """Solved and correct rates per arm, and paired comparisons between arms."""
    by_arm: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], {})[row["question_id"]] = row

    summary: dict = {"arms": {}, "comparisons": {}, "skill_use": {}}
    for arm, results in by_arm.items():
        arm_rows = list(results.values())
        n = len(arm_rows)
        entry = _counts(arm_rows)
        entry.update(
            {
                "mean_attempts": round(sum(r["attempts"] for r in arm_rows) / n, 2) if n else 0,
                "skills_synthesized": sum(
                    1 for r in arm_rows if r["skill_source"] == "synthesized"
                ),
                "skills_reused": sum(1 for r in arm_rows if r["skill_source"] == "cached"),
                "skills_refined": sum(1 for r in arm_rows if r["skill_source"] == "refined"),
            }
        )
        written = [r["skill_written"] for r in arm_rows if r.get("skill_written")]
        if written:
            entry["skills_written_on_purpose"] = {s: written.count(s) for s in sorted(set(written))}
        offered = [r for r in arm_rows if r.get("skill_called") is not None]
        if offered:
            # Did the small model use the skill it was given, and did that decide it?
            used = [r for r in offered if r["skill_called"]]
            ignored = [r for r in offered if not r["skill_called"]]
            entry["skill_offered"] = {
                "n": len(offered),
                "asked_again": sum(1 for r in offered if r.get("asked_again")),
                "called": len(used),
                "called_and_correct": sum(1 for r in used if r["correct"]),
                "ignored": len(ignored),
                "ignored_and_correct": sum(1 for r in ignored if r["correct"]),
            }
        measured = [r for r in arm_rows if r.get("model_calls")]
        if measured:
            entry["cost"] = {
                "n": len(measured),
                "mean_tokens": round(
                    sum(r["prompt_tokens"] + r["completion_tokens"] for r in measured)
                    / len(measured)
                ),
                "mean_model_calls": round(
                    sum(r["model_calls"] for r in measured) / len(measured), 2
                ),
                "mean_seconds": round(sum(r["seconds"] for r in measured) / len(measured), 1),
                "largest_worker_call": max(r["largest_worker_call"] for r in measured),
                "largest_supervisor_call": max(r["largest_supervisor_call"] for r in measured),
                "questions_over_context_limit": sum(1 for r in measured if r["context_exceeded"]),
                "questions_with_a_cut_off_reply": sum(1 for r in measured if r["replies_cut_off"]),
            }
        variants = sorted({r.get("variant") or "" for r in arm_rows} - {""})
        if variants:
            entry["by_variant"] = {
                v: _counts([r for r in arm_rows if r.get("variant") == v]) for v in variants
            }
        if settings_of(arm).get("supervise"):
            # How often the supervisor's plan was used, and how its steps went.
            planned = [r for r in arm_rows if not r.get("supervisor_fallback")]
            reasons: dict[str, int] = {}
            for r in arm_rows:
                if r.get("supervisor_fallback"):
                    reason = r["supervisor_fallback"]
                    reason = (
                        "a step failed"
                        if reason.endswith(" failed") and "step" in reason
                        else reason
                    )
                    reasons[reason] = reasons.get(reason, 0) + 1
            entry["supervisor"] = {
                "answered_in_steps": len(planned),
                "answered_in_steps_and_correct": sum(1 for r in planned if r["correct"]),
                "steps": sum(int(r.get("steps") or 0) for r in planned),
                "steps_with_skill": sum(int(r.get("steps_with_skill") or 0) for r in planned),
                "fell_back": reasons,
                "skills_loaded": sum(int(r.get("skills_loaded") or 0) for r in arm_rows),
                "agents_without_tools": sum(
                    int(r.get("agents_without_tools") or 0) for r in arm_rows
                ),
            }
        ranked = [r for r in arm_rows if r.get("in_order") is not None]
        if ranked:
            entry["ranking_questions"] = {
                "n": len(ranked),
                "correct": sum(1 for r in ranked if r["correct"]),
                "correct_and_in_rank_order": sum(1 for r in ranked if r["in_order"]),
            }
        summary["arms"][arm] = entry
        use = _skill_use(arm_rows)
        if use:
            summary["skill_use"][arm] = use

    for arm, base_arm in COMPARISONS:
        other, base = by_arm.get(arm, {}), by_arm.get(base_arm, {})
        shared = sorted(set(base) & set(other))
        if not shared:
            continue
        only_arm = sum(1 for q in shared if other[q]["ok"] and not base[q]["ok"])
        only_base = sum(1 for q in shared if base[q]["ok"] and not other[q]["ok"])
        comparison = {
            "n_paired": len(shared),
            f"solved_only_{arm}": only_arm,
            f"solved_only_{base_arm}": only_base,
            "mcnemar_exact_p": round(mcnemar_exact(only_arm, only_base), 4),
        }
        if _judged(base[q] for q in shared) and _judged(other[q] for q in shared):
            c_arm = sum(1 for q in shared if other[q]["correct"] and not base[q]["correct"])
            c_base = sum(1 for q in shared if base[q]["correct"] and not other[q]["correct"])
            comparison.update(
                {
                    f"correct_{arm}": sum(1 for q in shared if other[q]["correct"]),
                    f"correct_{base_arm}": sum(1 for q in shared if base[q]["correct"]),
                    f"correct_only_{arm}": c_arm,
                    f"correct_only_{base_arm}": c_base,
                    "correct_mcnemar_exact_p": round(mcnemar_exact(c_arm, c_base), 4),
                }
            )
        summary["comparisons"][f"{arm}_vs_{base_arm}"] = comparison
    return summary


# ── Running ───────────────────────────────────────────────────────────────────


class _Timeout(BaseException):
    """Not an Exception, so that the `except Exception` around generated code (in
    spe_startup, or in the code itself) cannot take the time limit for an ordinary error
    and go on without one."""


def _raise_timeout(signum, frame):
    raise _Timeout()


FIELDS = [
    "arm",
    "question_id",
    "family",
    "role",
    "variant",
    "ok",
    "correct",
    "match_source",
    "in_order",
    "attempts",
    "feedback",
    "skill_source",
    "skill_id",
    "skill_called",
    "asked_again",
    "steps",
    "steps_with_skill",
    "supervisor_fallback",
    "skill_written",
    "skills_loaded",
    "agents_without_tools",
    "model_calls",
    "prompt_tokens",
    "completion_tokens",
    "largest_worker_call",
    "largest_supervisor_call",
    "context_exceeded",
    "replies_cut_off",
    "seconds",
    "error",
]
COUNT_FIELDS = (
    "skills_loaded",
    "agents_without_tools",
    "model_calls",
    "prompt_tokens",
    "completion_tokens",
    "largest_worker_call",
    "largest_supervisor_call",
    "context_exceeded",
    "replies_cut_off",
)


def model_cost(result: dict) -> dict:
    """What the model calls behind one answer cost. The size of a call is its prompt and
    reply together, which is what has to fit in a model's context."""
    calls = result.get("usage") or []
    agents = (result.get("supervisor") or {}).get("agents") or []

    def largest(*roles: str) -> int:
        sizes = [c["prompt_tokens"] + c["completion_tokens"] for c in calls if c["role"] in roles]
        return max(sizes, default=0)

    return {
        "skills_loaded": sum(len(a["skills_loaded"]) for a in agents),
        "agents_without_tools": sum(1 for a in agents if not a["tools"]),
        "model_calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "largest_worker_call": largest("worker"),
        "largest_supervisor_call": largest("supervisor", "synthesis"),
        "context_exceeded": sum(1 for c in calls if c["context_exceeded"]),
        "replies_cut_off": sum(1 for c in calls if c["cut_off"]),
    }


def _optional_bool(value):
    return None if value in (None, "") else value == "True"


def load_rows(path: Path) -> list[dict]:
    """Rows already written by an earlier, interrupted run."""
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["ok"] = row["ok"] == "True"
        row["attempts"] = int(row["attempts"] or 0)
        # Rows written before correctness was checked have no "correct" value.
        row["correct"] = _optional_bool(row.get("correct"))
        row["in_order"] = _optional_bool(row.get("in_order"))
        row["feedback"] = row.get("feedback") == "True"
        row["skill_called"] = _optional_bool(row.get("skill_called"))
        row["asked_again"] = row.get("asked_again") == "True"
        row["match_source"] = row.get("match_source") or ""
        row["steps"] = int(row.get("steps") or 0)
        row["steps_with_skill"] = int(row.get("steps_with_skill") or 0)
        row["supervisor_fallback"] = row.get("supervisor_fallback") or ""
        # Rows written before the cost was recorded have no model calls.
        for key in COUNT_FIELDS:
            row[key] = int(row.get(key) or 0)
        row["seconds"] = float(row.get("seconds") or 0)
    return rows


def _stop_if_skill_model_is_down(arm: str, item: dict, result: dict) -> None:
    """End the run, without a row for this question, when no skill could be written.

    Otherwise the arm would quietly be measured without the model it is about. Running
    the command again resumes at this question.
    """
    problem = result.get("skill_service_error")
    if problem:
        raise SystemExit(
            f"[{arm}] {item['id']}: stopped, the skill-writing model is not available: {problem}"
        )


def _guarded(call, timeout_s: int, printed: io.StringIO) -> dict:
    """Run one copilot call with a time limit, keeping what the generated code prints."""
    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(timeout_s)
    try:
        # The generated code often prints whole tables; keep them out of the log, but
        # keep them for the judge, which may find a short answer there.
        with contextlib.redirect_stdout(printed):
            return call()
    except _Timeout:
        return {"ok": False, "attempts": 0, "error": f"timed out after {timeout_s}s"}
    except Exception as exc:  # a crash in one question must not stop the run
        return {"ok": False, "attempts": 0, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        signal.alarm(0)


def needs_skill(result: dict) -> bool:
    """Whether a library question still needs a skill written for it: not when its answer
    ran and called one, whether stored earlier or written for this question."""
    return not (result.get("ok") and result.get("skill_id") and result.get("skill_called"))


def answer_preview(result: dict, limit: int = 400) -> dict[str, str]:
    """The tables and single values the generated code left behind, shortened for reading."""
    before = result.get("before", set())
    preview = {}
    for name, value in result.get("namespace", {}).items():
        if name in before or name.startswith("_") or callable(value):
            continue
        kind = type(value).__name__
        if kind in ("DataFrame", "Series"):
            preview[name] = f"{kind}{value.shape}\n{value.head(5).to_string()}"[:limit]
        elif isinstance(value, (int, float, str, list, tuple, dict)) or hasattr(value, "item"):
            preview[name] = repr(value)[:limit]
    return preview


def _record_code(path: Path, row: dict, result: dict, printed: str, first_code: str | None):
    """Append what was run for one question, so a verdict can be checked by hand."""
    entry = {
        "arm": row["arm"],
        "question_id": row["question_id"],
        "ok": row["ok"],
        "correct": row["correct"],
        "skill_id": row["skill_id"],
        "code": result.get("code"),
        "code_before_feedback": first_code,
        "answer": answer_preview(result),
        "printed": printed[:600],
        "error": result.get("error"),
        "supervisor": result.get("supervisor"),
        "usage": result.get("usage"),
    }
    with open(path, "a") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


def run_arm(
    arm: str,
    questions: list[dict],
    ask,
    timeout_s: int = 300,
    rows_path: Path | None = None,
    done: set | None = None,
    judge=None,
    report_wrong=None,
    write_skill=None,
) -> list[dict]:
    """Run one arm on the questions that belong to it (see ARM_SETTINGS).

    `ask(question, use_skills)` must return the dict that spe_startup.run_assistant
    returns. It is a parameter so the loop can be tested without a gateway.

    With `rows_path`, each row is appended to that CSV as soon as it is known, and
    questions listed in `done` (as (arm, question_id)) are skipped, so an interrupted
    run can be resumed. The generated code and a preview of its answer go to
    skill_eval_code.jsonl next to it.

    With `judge(item, result, stdout)`, a solved question is checked for correctness:
    the judge returns where it found a correct answer ("variable" or "output"), or ""
    when it found none. It may return a pair (where, in_order) for questions that ask
    for a ranking. Without a judge, `correct` is left empty.

    With `report_wrong(item, result)`, in an arm whose settings say `feedback`, an
    answer that ran but was judged wrong is reported to the copilot once, and the new
    answer is the one that counts.

    With `write_skill(item, result)`, a skill is then written for the question, unless a
    skill answered it (needs_skill). The verdict is not affected.
    """
    settings = ARM_SETTINGS.get(arm, {})
    use_skills = settings.get("use_skills", arm != "no_skills")
    rows = []
    for item in arm_questions(arm, questions):
        if done and (arm, item["id"]) in done:
            continue
        printed = io.StringIO()
        started = time.monotonic()
        result = _guarded(lambda item=item: ask(item["question"], use_skills), timeout_s, printed)
        _stop_if_skill_model_is_down(arm, item, result)
        ok = bool(result.get("ok"))
        attempts = int(result.get("attempts") or 0)

        def _judge(result, printed):
            if not result.get("ok"):
                return "", None
            try:
                # Only what the code that counted printed and assigned is its answer. An
                # attempt that was refused may have printed the right number before.
                output = result.get("printed", printed.getvalue())
                if "answer_names" in result and "namespace" in result:
                    kept = {*result.get("before", ()), *result["answer_names"]}
                    result["namespace"] = {
                        k: v for k, v in result["namespace"].items() if k in kept
                    }
                verdict = judge(item, result, output)
            except Exception as exc:  # a judging bug must not stop the run
                print(f"[{arm}] {item['id']}: judge failed: {exc}", flush=True)
                return "", None
            return verdict if isinstance(verdict, tuple) else (verdict, None)

        correct, match_source, in_order, feedback = None, "", None, False
        first_code = None
        if judge is not None:
            match_source, in_order = _judge(result, printed)
            if ok and not match_source and settings.get("feedback") and report_wrong:
                feedback = True
                first_usage = result.get("usage") or []
                first_code = result.get("code")
                printed = io.StringIO()
                first_skill = (result.get("skill_id"), result.get("skill_source"))
                result = _guarded(
                    lambda item=item, result=result: report_wrong(item, result),
                    timeout_s,
                    printed,
                )
                _stop_if_skill_model_is_down(arm, item, result)
                ok = bool(result.get("ok"))
                attempts += int(result.get("attempts") or 0)
                result["usage"] = first_usage + (result.get("usage") or [])
                if result.get("skill_id") is None:
                    result["skill_id"], result["skill_source"] = first_skill
                match_source, in_order = _judge(result, printed)
            correct = bool(match_source)
        skill_written = ""
        if write_skill is not None and needs_skill(result):
            written = _guarded(
                lambda item=item, result=result: write_skill(item, result),
                timeout_s,
                io.StringIO(),
            )
            _stop_if_skill_model_is_down(arm, item, written)
            skill_written = written.get("status") or "none"
            result["usage"] = (result.get("usage") or []) + (written.get("usage") or [])
        row = {
            "arm": arm,
            "question_id": item["id"],
            "family": item.get("family", ""),
            "role": item.get("role", ""),
            "variant": item.get("variant", ""),
            "ok": ok,
            "correct": correct,
            "match_source": match_source,
            "in_order": in_order,
            "attempts": attempts,
            "feedback": feedback,
            "skill_source": result.get("skill_source") or "",
            "skill_id": result.get("skill_id") or "",
            "skill_called": result.get("skill_called"),
            "asked_again": bool(result.get("asked_again")),
            "steps": (result.get("supervisor") or {}).get("steps", 0),
            "steps_with_skill": (result.get("supervisor") or {}).get("steps_with_skill", 0),
            "supervisor_fallback": (result.get("supervisor") or {}).get("fallback") or "",
            "skill_written": skill_written,
            **model_cost(result),
            "seconds": round(time.monotonic() - started, 1),
            "error": (result.get("error") or "")[:300],
        }
        rows.append(row)
        if rows_path is not None:
            new_file = not rows_path.exists()
            rows_path.parent.mkdir(parents=True, exist_ok=True)
            # A resumed file keeps the columns it was started with.
            fields = FIELDS if new_file else rows_path.read_text().splitlines()[0].split(",")
            with open(rows_path, "a", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                if new_file:
                    writer.writeheader()
                writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
            _record_code(
                rows_path.with_name("skill_eval_code.jsonl"),
                row,
                result,
                printed.getvalue(),
                first_code,
            )
        status = "ok" if row["ok"] else "FAILED"
        if row["ok"] and correct is not None:
            status += ", correct" if correct else ", WRONG"
        if skill_written:
            status += f", skill {skill_written}"
        if feedback:
            status += " (after being told the first answer was wrong)"
        print(f"[{arm}] {item['id']}: {status}", flush=True)
    return rows


def check_setup(out_dir: Path, setup: dict) -> None:
    """Record which models and limits a run uses, and refuse to resume it with others."""
    path = out_dir / "setup.json"
    if path.exists():
        earlier = json.loads(path.read_text())
        if earlier != setup:
            raise SystemExit(
                f"{path} was written by a run with another set-up. Use another --out.\n"
                f"then: {json.dumps(earlier)}\nnow:  {json.dumps(setup)}"
            )
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(setup, indent=2))


def write_summary(rows: list[dict], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarise(rows)
    (out_dir / "skill_eval_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions", default=str(Path(__file__).with_name("questions.json")))
    parser.add_argument("--out", default="evaluation/results")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=300, help="seconds per question")
    parser.add_argument(
        "--statement-timeout",
        type=int,
        default=60,
        help="seconds one database statement of the generated code may run",
    )
    parser.add_argument(
        "--store-url",
        default=os.environ.get("SKILL_STORE_URL"),
        help="the gateway's database, to empty, save and restore the skill store "
        "(default: $SKILL_STORE_URL)",
    )
    parser.add_argument(
        "--library",
        default=LIBRARY_SNAPSHOT,
        help="saved skill library the held-out arms start from (default: the one `build` "
        "saves; revalidate_skills.py can make another)",
    )
    parser.add_argument(
        "--memory-limit",
        type=float,
        default=3.0,
        help="GB of memory this process, and so the generated code, may use",
    )
    parser.add_argument(
        "--skills-on-failure-only",
        action="store_true",
        help="in build and build_steps, write a skill only when the small model fails "
        "(as in runs before 24 December 2026), not for every library question",
    )
    args = parser.parse_args()

    # Generated code sometimes loads whole views and joins them in pandas. Without a limit
    # that can take down the machine; with one it fails with a MemoryError like other code.
    limit = int(args.memory_limit * 1024**3)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))

    # Importing spe_startup connects to DATABASE_URL and reads the permit's views,
    # exactly as a notebook kernel does.
    import pandas as pd
    import requests
    from sqlalchemy import event, text

    import spe_startup as spe
    from evaluation import skill_store
    from evaluation.correctness import judge as judge_answer
    from evaluation.correctness import ranked_in_order, reference_frames

    if not spe.available_views:
        raise SystemExit("No views visible. Set DATABASE_URL to the permit's SPE user.")
    needs_store = [a for a in args.arms if a == "build" or a in LIBRARY_ARMS]
    if needs_store and not args.store_url:
        raise SystemExit(
            f"The arms {', '.join(needs_store)} reset the skill store. Give the gateway's "
            "database with --store-url or SKILL_STORE_URL."
        )

    # Generated code sometimes joins every view to every other and never finishes. The
    # per-question alarm cannot interrupt a query that is waiting on the database, so the
    # database ends it, and the code fails like any other code that raises an error.
    @event.listens_for(spe.engine, "connect")
    def _limit_statements(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute(f"SET statement_timeout = {int(args.statement_timeout) * 1000}")
        cursor.close()
        dbapi_connection.commit()

    spe.engine.dispose()  # connections opened before the listener was added

    def new_namespace() -> dict:
        return {
            "engine": spe.engine,
            "pd": pd,
            "text": text,
            "available_views": list(spe.available_views),
        }

    questions = json.loads(Path(args.questions).read_text())
    # The steps extend the library, so they belong to a run that has library questions.
    if "build_steps" in args.arms and any(q.get("role") == LIBRARY for q in questions):
        questions += json.loads(Path(__file__).with_name("questions_steps.json").read_text())
    steps = {q["question"]: q for q in questions if q.get("role") == STEP}

    def ask_step(question: str, use_skills: bool) -> dict:
        """One step as run_supervised would ask it, without a supervisor."""
        item = steps[question]
        namespace = new_namespace()
        before = set(namespace)
        step = {
            "name": "step1",
            "view": item["view"],
            "task": question,
            "result": item["result"],
        }
        result = spe.run_assistant(
            spe._step_question(step),
            use_skills=use_skills,
            max_retries=args.max_retries,
            namespace=namespace,
            refine_skills=False,
            intermediate_step=True,
            agent_view=item["view"],
        )
        return {**result, "namespace": namespace, "before": before}

    def make_ask(
        refine: bool, synthesize: bool, supervise: bool = False, domain_agents: bool = False
    ):
        def ask(question: str, use_skills: bool) -> dict:
            namespace = new_namespace()
            before = set(namespace)
            result = spe.run_assistant(
                question,
                use_skills=use_skills,
                max_retries=args.max_retries,
                namespace=namespace,
                refine_skills=refine,
                synthesize_skills=synthesize,
                supervise=supervise,
                domain_agents=domain_agents,
            )
            return {**result, "namespace": namespace, "before": before}

        return ask

    def write_skill(item: dict, result: dict) -> dict:
        # A skill written for this question when its code failed may already be in the
        # library, though the answer did not call it. A second one would be a duplicate.
        if result.get("skill_source") in ("synthesized", "refined") and result.get("skill_id"):
            stored = requests.get(f"{spe.LLM_GATEWAY_URL}/skills", timeout=30).json()
            status = {s["skill_id"]: s["status"] for s in stored}.get(result["skill_id"])
            if status in ("validated", "approved"):
                return {"status": "already written"}
        question, view = item["question"], None
        if item.get("role") == STEP:
            view = item["view"]
            question = spe._step_question(
                {"name": "step1", "view": view, "task": question, "result": item["result"]}
            )
        return spe.write_skill(question, result, new_namespace(), agent_view=view)

    def report_wrong(item: dict, result: dict) -> dict:
        # A fresh namespace, so the wrong answer's variables are not judged again.
        namespace = new_namespace()
        before = set(namespace)
        again = spe.run_assistant(
            item["question"],
            use_skills=True,
            max_retries=0,
            namespace=namespace,
            refine_skills=True,
            previous_code=result.get("code"),
            problem=WRONG_RESULT,
        )
        return {**again, "namespace": namespace, "before": before}

    # The reference answers, computed once with the permit's own user and views.
    with spe.engine.connect() as conn:
        references = {item["id"]: reference_frames(conn, item) for item in questions}

    def judge(item: dict, result: dict, stdout: str):
        refs = references.get(item["id"])
        if not refs:
            return ""
        namespace, before = result.get("namespace", {}), result.get("before", set())
        where = judge_answer(refs, namespace, before, stdout)
        top_n = item.get("top_n")
        if not top_n or top_n.get("drop_by"):
            return where
        in_order = bool(where) and ranked_in_order(refs, namespace, before, top_n["by"])
        return where, in_order

    out_dir = Path(args.out)
    health = requests.get(f"{spe.LLM_GATEWAY_URL}/health", timeout=15)
    health.raise_for_status()
    every_task = not args.skills_on_failure_only
    check_setup(out_dir, {**health.json()["models"], "skill_for_every_library_task": every_task})
    rows_path = out_dir / "skill_eval_rows.csv"
    rows = load_rows(rows_path)  # resume: rows from an interrupted run are kept
    done = {(r["arm"], r["question_id"]) for r in rows}
    if done:
        print(f"Resuming: {len(done)} question runs already recorded in {rows_path}")
    for arm in args.arms:
        todo = [q for q in arm_questions(arm, questions) if (arm, q["id"]) not in done]
        if not todo:
            continue
        started = any(a == arm for a, _ in done)
        if arm == "build" and not started:
            skill_store.backup_once(args.store_url)
            skill_store.clear(args.store_url)
            print("[build] skill store emptied (earlier skills are in the backup table)")
        if arm == "build_steps" and not started:
            if not skill_store.has_snapshot(args.store_url, BEFORE_STEPS_SNAPSHOT):
                # A library saved before this arm existed has no step skills in it yet.
                skill_store.restore(args.store_url, LIBRARY_SNAPSHOT)
                skill_store.snapshot(args.store_url, BEFORE_STEPS_SNAPSHOT)
            count = skill_store.restore(args.store_url, BEFORE_STEPS_SNAPSHOT)
            print(f"[build_steps] skill store reset to the library of build ({count} skills)")
        elif arm in LIBRARY_ARMS and not started:
            count = skill_store.restore(args.store_url, args.library)
            print(f"[{arm}] skill store reset to the library '{args.library}' ({count} skills)")
        rows += run_arm(
            arm,
            questions,
            (
                ask_step
                if ARM_SETTINGS[arm].get("single_steps")
                else make_ask(
                    ARM_SETTINGS[arm]["refine"],
                    ARM_SETTINGS[arm].get("synthesize", True),
                    ARM_SETTINGS[arm].get("supervise", False),
                    ARM_SETTINGS[arm].get("domain_agents", False),
                )
            ),
            timeout_s=args.timeout,
            rows_path=rows_path,
            done=done,
            judge=judge,
            report_wrong=report_wrong,
            write_skill=write_skill if every_task and arm in ("build", "build_steps") else None,
        )
        if arm in ("build", "build_steps"):
            count = skill_store.snapshot(args.store_url, LIBRARY_SNAPSHOT)
            if arm == "build":
                skill_store.snapshot(args.store_url, BEFORE_STEPS_SNAPSHOT)
            print(f"[{arm}] library saved ({count} skills)")
        skill_store.export(args.store_url, out_dir / f"skills_after_{arm}.json")
    summary = write_summary(rows, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
