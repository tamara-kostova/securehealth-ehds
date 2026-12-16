"""
Create (or remove) the database projection of a permit used for the skill evaluation.

It calls the provisioner's own `create_projection`, so the views, the pseudonymised
identifier and the read-only database user are exactly what a granted permit gets.
It does not go through the permit workflow and does not start a JupyterLab container.

    python -m evaluation.setup_permit              # writes evaluation/results/permit.env
    python -m evaluation.setup_permit --teardown   # drops the schema and the user
"""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

from dotenv import load_dotenv

load_dotenv()

from apps.spe_provisioner.projection import (  # noqa: E402
    create_projection,
    schema_name,
    teardown_projection,
)
from shared.db import SessionLocal  # noqa: E402

PERMIT_ID = "skill-eval-0001"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--teardown", action="store_true")
    parser.add_argument("--out", default="evaluation/results/permit.env")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        if args.teardown:
            teardown_projection(PERMIT_ID, db)
            print(f"Removed {schema_name(PERMIT_ID)}")
            return

        permit = SimpleNamespace(
            permit_id=PERMIT_ID,
            format="pseudonymized",
            data_scope={
                "domains": ["Condition", "Drug", "Measurement", "Visit", "Person"],
                "concept_ids": [],
                "time_window_from": "1900-01-01",
                "time_window_until": "2100-01-01",
            },
        )
        user, password = create_projection(permit, db, os.environ["PROJECTION_SALT"])
    finally:
        db.close()

    admin = urlsplit(os.environ["DATABASE_URL"])
    url = f"postgresql://{user}:{quote(password)}@{admin.hostname}:{admin.port}{admin.path}"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"PERMIT_ID={PERMIT_ID}\nDATABASE_URL={url}\n")
    out.chmod(0o600)
    print(f"Created {schema_name(PERMIT_ID)} with read-only user {user}; wrote {out}")


if __name__ == "__main__":
    main()
