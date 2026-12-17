"""
Check the evaluation's reference answers: SQL and pandas must agree for every question.

Each question's `reference_sql` is run as the permit's own database user, and the same
answer is computed independently in pandas (`reference_pandas.py`). The two are compared
with the comparator the evaluation itself uses. Run it after changing a question, a
reference, the data or the permit:

    set -a; . evaluation/results/permit.env; set +a
    python -m evaluation.check_references

It exits with status 1 if any question disagrees.
"""

import argparse
import json
import os
from pathlib import Path

from sqlalchemy import create_engine

from evaluation.correctness import judge, reference_frames
from evaluation.reference_pandas import load_views, pandas_answer


def check(questions: list[dict], conn) -> list[dict]:
    views = load_views(conn)
    report = []
    for item in questions:
        references = reference_frames(conn, item)
        answer = pandas_answer(item, views)
        agree = bool(judge(references, {"answer": answer}, set(), ""))
        report.append(
            {
                "id": item["id"],
                "family": item["family"],
                "agree": agree,
                "rows": references[0].shape[0],
                "columns": references[0].shape[1],
                "accepted_tables": len(references),
            }
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions", default=str(Path(__file__).with_name("questions.json")))
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.connect() as conn:
        report = check(questions, conn)

    for row in report:
        ties = (
            f", {row['accepted_tables']} tables accepted (ties)"
            if row["accepted_tables"] > 1
            else ""
        )
        mark = "agree   " if row["agree"] else "DISAGREE"
        print(f"{mark} {row['id']} {row['family']}: {row['rows']}x{row['columns']}{ties}")
    disagree = [row["id"] for row in report if not row["agree"]]
    print(f"\n{len(report) - len(disagree)} of {len(report)} questions agree.")
    if disagree:
        raise SystemExit(f"SQL and pandas disagree for: {', '.join(disagree)}")


if __name__ == "__main__":
    main()
