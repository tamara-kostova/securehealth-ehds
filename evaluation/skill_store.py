"""
Empty, save and restore the gateway's skill store (`llm_skills`) for the evaluation.

The evaluation compares arms that must start from the same skill library, so the library
built by the `build` arm is saved to a snapshot table and restored before each later arm.
The skills that were in the store before the first run are copied once to
`llm_skills_backup_before_evaluation` and are never overwritten.

These functions connect to the gateway's database with its own credentials. They are
not available to a permit's user.
"""

import json
import re
from pathlib import Path

from sqlalchemy import create_engine, text

BACKUP = "llm_skills_backup_before_evaluation"


def _snapshot_table(name: str) -> str:
    if not re.fullmatch(r"[a-z_]+", name):
        raise ValueError("a snapshot name may only contain lower-case letters and underscores")
    return f"llm_skills_snapshot_{name}"


def _exists(conn, table: str) -> bool:
    return conn.execute(text("SELECT to_regclass(:t)"), {"t": table}).scalar() is not None


def has_snapshot(url: str, name: str) -> bool:
    with create_engine(url).connect() as conn:
        return _exists(conn, _snapshot_table(name))


def backup_once(url: str) -> bool:
    """Copy the current store to the backup table, unless a backup already exists."""
    with create_engine(url).begin() as conn:
        if _exists(conn, BACKUP):
            return False
        conn.execute(text(f"CREATE TABLE {BACKUP} AS TABLE llm_skills"))
    return True


def clear(url: str) -> None:
    with create_engine(url).begin() as conn:
        conn.execute(text("TRUNCATE llm_skills RESTART IDENTITY"))


def snapshot(url: str, name: str) -> int:
    """Save the store under a name, replacing an earlier snapshot of that name."""
    table = _snapshot_table(name)
    with create_engine(url).begin() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
        conn.execute(text(f"CREATE TABLE {table} AS TABLE llm_skills"))
        return conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()


def restore(url: str, name: str) -> int:
    """Replace the store with a saved snapshot. Returns the number of skills restored."""
    table = _snapshot_table(name)
    with create_engine(url).begin() as conn:
        if not _exists(conn, table):
            raise SystemExit(f"No saved skill library '{name}'. Run the build arm first.")
        conn.execute(text("TRUNCATE llm_skills"))
        conn.execute(text(f"INSERT INTO llm_skills SELECT * FROM {table}"))
        # New skills must not reuse the ids of restored ones.
        conn.execute(
            text(
                "SELECT setval(pg_get_serial_sequence('llm_skills', 'id'), "
                "COALESCE((SELECT MAX(id) FROM llm_skills), 0) + 1, false)"
            )
        )
        return conn.execute(text("SELECT COUNT(*) FROM llm_skills")).scalar()


def read_snapshot(url: str, name: str) -> list[dict]:
    table = _snapshot_table(name)
    with create_engine(url).connect() as conn:
        if not _exists(conn, table):
            raise SystemExit(f"No saved skill library '{name}'.")
        rows = conn.execute(text(f"SELECT * FROM {table} ORDER BY id")).mappings()
        return [dict(row) for row in rows]


def copy_snapshot(url: str, source: str, target: str, statuses: dict[int, str]) -> None:
    """Copy a snapshot under another name, with new statuses for some of its skills."""
    old, new = _snapshot_table(source), _snapshot_table(target)
    if old == new:
        raise ValueError("the copy needs another name; the original snapshot is kept")
    with create_engine(url).begin() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {new}"))
        conn.execute(text(f"CREATE TABLE {new} AS TABLE {old}"))
        for skill_id, status in statuses.items():
            conn.execute(
                text(f"UPDATE {new} SET status = :status WHERE id = :id"),
                {"status": status, "id": skill_id},
            )


def export(url: str | None, path: Path) -> None:
    """Write the store (without embeddings) to a JSON file, as a record of a run."""
    if not url:
        return
    with create_engine(url).connect() as conn:
        rows = conn.execute(
            text(
                "SELECT id, name, status, description, code, example_call, use_count, "
                "success_count, failure_count, parent_id, superseded_by, source_provider, "
                "returns_patients "
                "FROM llm_skills ORDER BY id"
            )
        ).mappings()
        skills = [dict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(skills, indent=1))
