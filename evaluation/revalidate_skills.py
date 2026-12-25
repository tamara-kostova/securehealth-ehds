"""
Validate the skills of a saved library by running each skill's own example call.

Skills used to be validated by the first code the small model wrote after it was given
the skill, even when that code never called it, so correct skills were rejected. This
applies the current rule to a library that is already stored: no model is called.

    set -a; . evaluation/results/permit.env; set +a
    SKILL_STORE_URL=<the gateway's DATABASE_URL> python -m evaluation.revalidate_skills

It reads the snapshot `after_build` and writes `after_build_revalidated`. The original
snapshot and the gateway's live store are not changed. Use the result with
`python -m evaluation.skill_eval --library after_build_revalidated`.
"""

import argparse
import contextlib
import io
import os

from evaluation import skill_store
from evaluation.skill_eval import LIBRARY_SNAPSHOT


def revalidate(skills: list[dict], run_example) -> dict[int, str]:
    """New status per skill id. `run_example(skill)` returns an error text or None.

    Skills a person reviewed, superseded skills and skills without an example call keep
    their status.
    """
    statuses = {}
    for skill in skills:
        if skill.get("reviewed_by") or skill["status"] == "superseded":
            continue
        if not skill.get("example_call"):
            continue
        statuses[skill["id"]] = "rejected" if run_example(skill) else "validated"
    return statuses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=LIBRARY_SNAPSHOT)
    parser.add_argument("--target", default=f"{LIBRARY_SNAPSHOT}_revalidated")
    parser.add_argument("--store-url", default=os.environ.get("SKILL_STORE_URL"))
    args = parser.parse_args()
    if not args.store_url:
        raise SystemExit("Give the gateway's database with --store-url or SKILL_STORE_URL.")

    import pandas as pd
    from sqlalchemy import text

    import spe_startup as spe
    from apps.llm_gateway.skill_safety import check_skill_code, is_safe_example_call

    def run_example(skill: dict) -> str | None:
        patients = bool(skill.get("returns_patients"))  # absent in older snapshots
        if check_skill_code(skill["code"], returns_patients=patients):
            return "the static safety check fails"
        name = skill["code"].split("def ", 1)[1].split("(", 1)[0].strip()
        if not is_safe_example_call(skill["example_call"], name):
            return "the example call does more than call the skill"
        namespace = {"engine": spe.engine, "pd": pd, "text": text}
        with contextlib.redirect_stdout(io.StringIO()):
            return spe.execute_code(skill["code"], namespace) or spe.execute_code(
                skill["example_call"], namespace, allow_patient_level=patients
            )

    skills = skill_store.read_snapshot(args.store_url, args.source)
    statuses = revalidate(skills, run_example)
    for skill in skills:
        new = statuses.get(skill["id"], skill["status"])
        change = "" if new == skill["status"] else f"  (was {skill['status']})"
        print(f"{skill['id']:>3} {new:<10} {skill['name']}{change}")
    skill_store.copy_snapshot(args.store_url, args.source, args.target, statuses)
    usable = sum(1 for s in skills if statuses.get(s["id"], s["status"]) == "validated")
    print(f"\nSaved as '{args.target}': {usable} of {len(skills)} skills are validated.")


if __name__ == "__main__":
    main()
