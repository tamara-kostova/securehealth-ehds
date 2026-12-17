"""
Audit logging — EHDS Article 73.

Every EHDS-relevant action calls log_event().  Records go to:
  1. Python logger (stdout/structured log aggregator)
  2. the audit.event DB table

The DB table is the authoritative, queryable trail.  Pass db= at every call site that
already has a session open; the row is then flushed together with the surrounding
transaction, so the audit row and the business row are committed atomically.  Without
db=, log_event writes the row in a short transaction of its own.

The table is a hash chain, which makes it tamper-evident: every row stores a SHA-256
hash of its own content and of the previous row's hash, so changing, removing or
inserting a row in the middle breaks every later hash.  verify_chain() recomputes it.
Writers take a Postgres advisory lock so that rows are chained in one order.  The
chain does not show that rows were removed from the END, and someone who can rewrite
the whole table can rebuild it; both need the head hash to be kept somewhere else.
The stdout log line of each event carries its hash for that purpose.
"""

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Column, DateTime, Integer, String, text
from sqlalchemy.orm import Session

from shared.db import Base, SessionLocal, engine

logger = logging.getLogger("audit")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setLevel(logging.INFO)
    logger.addHandler(_handler)
    logger.propagate = False


class AuditEvent(Base):
    __tablename__ = "event"
    __table_args__ = {"schema": "audit"}

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(DateTime(timezone=True), nullable=False)
    event_type = Column(String(100), nullable=False)
    actor = Column(String(200), nullable=False)
    resource_id = Column(String(200), nullable=False)
    details = Column(JSON, nullable=True)
    # NULL in rows written before the chain existed.
    prev_hash = Column(String(64), nullable=True)
    hash = Column(String(64), nullable=True)


GENESIS_HASH = "0" * 64
_CHAIN_LOCK = 7306001  # any constant; all audit writers use the same advisory lock
_schema_ready = False


def create_audit_schema() -> None:
    """Create the audit schema and table if they do not exist, and add the hash columns
    to a table created before the chain existed."""
    global _schema_ready
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS audit"))
    Base.metadata.create_all(engine, tables=[AuditEvent.__table__])
    with engine.begin() as conn:
        present = {
            row[0]
            for row in conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'audit' AND table_name = 'event'"
                )
            )
        }
        for column in ("prev_hash", "hash"):
            if column not in present:
                conn.execute(text(f"ALTER TABLE audit.event ADD COLUMN {column} VARCHAR(64)"))
    _schema_ready = True


def event_hash(
    prev_hash: str,
    ts: datetime,
    event_type: str,
    actor: str,
    resource_id: str,
    details: dict[str, Any] | None,
) -> str:
    """SHA-256 over the previous row's hash and this row's content."""
    payload = json.dumps(
        [
            prev_hash,
            ts.astimezone(timezone.utc).isoformat(),
            event_type,
            actor,
            resource_id,
            details or {},
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _append(db: Session, ts: datetime, event_type, actor, resource_id, details) -> str:
    """Add one chained row to `db`'s transaction and return its hash."""
    if db.get_bind().dialect.name == "postgresql":
        # Held until the transaction ends, so the next writer sees this row.
        db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _CHAIN_LOCK})
    prev = db.execute(text("SELECT hash FROM audit.event ORDER BY id DESC LIMIT 1")).scalar()
    prev = prev if isinstance(prev, str) else GENESIS_HASH
    row_hash = event_hash(prev, ts, event_type, actor, resource_id, details)
    db.add(
        AuditEvent(
            ts=ts,
            event_type=event_type,
            actor=actor,
            resource_id=resource_id,
            details=details or {},
            prev_hash=prev,
            hash=row_hash,
        )
    )
    db.flush()
    return row_hash


def _writes_own_rows() -> bool:
    """False (AUDIT_DB_WRITES=0) keeps events without a session out of the database."""
    return os.getenv("AUDIT_DB_WRITES", "1").lower() not in ("0", "false", "no")


def log_event(
    event_type: str,
    actor: str,
    resource_id: str,
    details: dict[str, Any] | None = None,
    db: Session | None = None,
) -> None:
    """Write a structured audit event to the DB table and to the logger."""
    ts = datetime.now(timezone.utc)
    entry = {
        "ts": ts.isoformat(),
        "event_type": event_type,
        "actor": actor,
        "resource_id": resource_id,
        "details": details or {},
    }
    try:
        if db is not None:
            if not _schema_ready:
                try:
                    create_audit_schema()
                except Exception as exc:  # the caller's session may still work
                    logger.error("audit schema check failed: %s", str(exc)[:200])
            # In a savepoint, so a failed audit write cannot abort the caller's work.
            with db.begin_nested():
                entry["hash"] = _append(db, ts, event_type, actor, resource_id, details)
        elif _writes_own_rows():
            if not _schema_ready:
                create_audit_schema()
            with SessionLocal() as own:
                entry["hash"] = _append(own, ts, event_type, actor, resource_id, details)
                own.commit()
    except Exception as exc:
        logger.error("audit db write failed: %s", exc)
    logger.info(json.dumps(entry, default=str))


def verify_chain(db: Session) -> dict[str, Any]:
    """Recompute the hash chain. Rows from before the chain existed are counted, not
    checked; an unchained row after a chained one is a break."""
    last_hash: str | None = None
    last_id: int | None = None
    legacy = checked = 0

    def _result(ok: bool, bad_id: int | None = None, reason: str | None = None):
        return {
            "ok": ok,
            "events_checked": checked,
            "unchained_legacy_events": legacy,
            "first_bad_id": bad_id,
            "reason": reason,
            "head_id": last_id,
            "head_hash": last_hash,
        }

    for row in db.query(AuditEvent).order_by(AuditEvent.id).yield_per(1000):
        if row.hash is None and last_hash is None:
            legacy += 1
            continue
        expected_prev = last_hash or GENESIS_HASH
        if row.hash is None or row.prev_hash != expected_prev:
            return _result(False, row.id, "row is not linked to the row before it")
        content = event_hash(
            row.prev_hash, row.ts, row.event_type, row.actor, row.resource_id, row.details
        )
        if content != row.hash:
            return _result(False, row.id, "row content does not match its hash")
        checked += 1
        last_hash, last_id = row.hash, row.id
    return _result(True)
