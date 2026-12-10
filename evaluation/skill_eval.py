"""
Does skill synthesis help the small model? A paired evaluation.

The script plays the part of a researcher's notebook. For every question it asks the
copilot for code, runs the code against the permit's views, and lets the copilot retry
once with the error message. It does this in three arms, on the same questions:

    no_skills    skills switched off
    skills_cold  skills on; the store starts as it is (new skills get synthesized)
    skills_warm  skills on, second pass: skills stored in the cold pass are reused

A question counts as solved when the generated code runs without an error and its
result does not carry a person identifier. This checks that the code runs, not that
the answer is correct.

Run it where a notebook would run, with the permit's own database user:

    PERMIT_ID=<id> DATABASE_URL=<the SPE user's URL> LLM_GATEWAY_URL=http://localhost:8006 \\
        python -m evaluation.skill_eval --out evaluation/results

The gateway must be running with a small primary model (for example LLM_PROVIDER=ollama)
and a capable SKILL_SYNTH_PROVIDER. The skills arms add skills to the gateway's store, so
start from an empty store for a clean cold pass. Rows are written as they are produced;
running the command again resumes an interrupted run (delete the results to start over).
"""

import argparse
import contextlib
import csv
import io
import json
import math
import signal
from pathlib import Path

ARMS = ("no_skills", "skills_cold", "skills_warm")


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


def summarise(rows: list[dict]) -> dict:
    """Success rate per arm and the paired comparison of each skills arm with no_skills."""
    by_arm: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], {})[row["question_id"]] = row

    summary: dict = {"arms": {}, "comparisons": {}}
    for arm, results in by_arm.items():
        n = len(results)
        solved = sum(1 for r in results.values() if r["ok"])
        low, high = wilson(solved, n)
        summary["arms"][arm] = {
            "n": n,
            "solved": solved,
            "rate": round(solved / n, 3) if n else 0.0,
            "ci95": [round(low, 3), round(high, 3)],
            "mean_attempts": round(sum(r["attempts"] for r in results.values()) / n, 2) if n else 0,
            "skills_synthesized": sum(
                1 for r in results.values() if r["skill_source"] == "synthesized"
            ),
            "skills_reused": sum(1 for r in results.values() if r["skill_source"] == "cached"),
        }

    base = by_arm.get("no_skills", {})
    for arm in ("skills_cold", "skills_warm"):
        other = by_arm.get(arm, {})
        shared = sorted(set(base) & set(other))
        if not shared:
            continue
        only_skills = sum(1 for q in shared if other[q]["ok"] and not base[q]["ok"])
        only_base = sum(1 for q in shared if base[q]["ok"] and not other[q]["ok"])
        summary["comparisons"][f"{arm}_vs_no_skills"] = {
            "n_paired": len(shared),
            "solved_only_with_skills": only_skills,
            "solved_only_without_skills": only_base,
            "mcnemar_exact_p": round(mcnemar_exact(only_skills, only_base), 4),
        }
    return summary


# ── Running ───────────────────────────────────────────────────────────────────


class _Timeout(Exception):
    pass


def _raise_timeout(signum, frame):
    raise _Timeout()


FIELDS = ["arm", "question_id", "ok", "attempts", "skill_source", "skill_id", "error"]


def load_rows(path: Path) -> list[dict]:
    """Rows already written by an earlier, interrupted run."""
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["ok"] = row["ok"] == "True"
        row["attempts"] = int(row["attempts"] or 0)
    return rows


def run_arm(
    arm: str,
    questions: list[dict],
    ask,
    timeout_s: int = 300,
    rows_path: Path | None = None,
    done: set | None = None,
) -> list[dict]:
    """Run every question in one arm.

    `ask(question, use_skills)` must return the dict that spe_startup.run_assistant
    returns. It is a parameter so the loop can be tested without a gateway.

    With `rows_path`, each row is appended to that CSV as soon as it is known, and
    questions listed in `done` (as (arm, question_id)) are skipped, so an interrupted
    run can be resumed.
    """
    use_skills = arm != "no_skills"
    rows = []
    for item in questions:
        if done and (arm, item["id"]) in done:
            continue
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.alarm(timeout_s)
        try:
            # The generated code often prints whole tables; keep them out of the log.
            with contextlib.redirect_stdout(io.StringIO()):
                result = ask(item["question"], use_skills)
        except _Timeout:
            result = {"ok": False, "attempts": 0, "error": f"timed out after {timeout_s}s"}
        except Exception as exc:  # a crash in one question must not stop the run
            result = {"ok": False, "attempts": 0, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            signal.alarm(0)
        row = {
            "arm": arm,
            "question_id": item["id"],
            "ok": bool(result.get("ok")),
            "attempts": int(result.get("attempts") or 0),
            "skill_source": result.get("skill_source") or "",
            "skill_id": result.get("skill_id") or "",
            "error": (result.get("error") or "")[:300],
        }
        rows.append(row)
        if rows_path is not None:
            new_file = not rows_path.exists()
            rows_path.parent.mkdir(parents=True, exist_ok=True)
            with open(rows_path, "a", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        print(f"[{arm}] {item['id']}: {'ok' if row['ok'] else 'FAILED'}", flush=True)
    return rows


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
    args = parser.parse_args()

    # Importing spe_startup connects to DATABASE_URL and reads the permit's views,
    # exactly as a notebook kernel does.
    import pandas as pd
    from sqlalchemy import text

    import spe_startup as spe

    if not spe.available_views:
        raise SystemExit("No views visible. Set DATABASE_URL to the permit's SPE user.")

    def ask(question: str, use_skills: bool) -> dict:
        namespace = {
            "engine": spe.engine,
            "pd": pd,
            "text": text,
            "available_views": list(spe.available_views),
        }
        return spe.run_assistant(
            question, use_skills=use_skills, max_retries=args.max_retries, namespace=namespace
        )

    questions = json.loads(Path(args.questions).read_text())
    out_dir = Path(args.out)
    rows_path = out_dir / "skill_eval_rows.csv"
    rows = load_rows(rows_path)  # resume: rows from an interrupted run are kept
    done = {(r["arm"], r["question_id"]) for r in rows}
    if done:
        print(f"Resuming: {len(done)} question runs already recorded in {rows_path}")
    for arm in args.arms:
        rows += run_arm(arm, questions, ask, timeout_s=args.timeout, rows_path=rows_path, done=done)
    summary = write_summary(rows, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
