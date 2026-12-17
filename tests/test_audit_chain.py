"""The audit log is a hash chain: a changed, removed or inserted row must be detected."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from shared.audit import GENESIS_HASH, AuditEvent, event_hash, log_event, verify_chain

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _chain(n: int, legacy: int = 0) -> list[AuditEvent]:
    rows = [
        AuditEvent(id=i + 1, ts=T0, event_type="old", actor="a", resource_id="r", details={})
        for i in range(legacy)
    ]
    prev = GENESIS_HASH
    for i in range(n):
        ts = T0 + timedelta(minutes=i)
        details = {"n": i, "to": "granted"}
        row_hash = event_hash(prev, ts, "permit.granted", "reviewer", f"permit-{i}", details)
        rows.append(
            AuditEvent(
                id=legacy + i + 1,
                ts=ts,
                event_type="permit.granted",
                actor="reviewer",
                resource_id=f"permit-{i}",
                details=details,
                prev_hash=prev,
                hash=row_hash,
            )
        )
        prev = row_hash
    return rows


def _db(rows):
    db = MagicMock()
    db.query.return_value.order_by.return_value.yield_per.return_value = rows
    return db


def test_untouched_chain_verifies():
    rows = _chain(5)
    result = verify_chain(_db(rows))
    assert result["ok"] and result["events_checked"] == 5
    assert result["head_hash"] == rows[-1].hash and result["head_id"] == 5


def test_empty_log_verifies():
    assert verify_chain(_db([]))["ok"]


def test_changed_row_is_detected():
    rows = _chain(5)
    rows[2].actor = "someone-else"
    result = verify_chain(_db(rows))
    assert not result["ok"] and result["first_bad_id"] == 3


def test_changed_details_are_detected():
    rows = _chain(5)
    rows[1].details = {"n": 1, "to": "refused"}
    assert verify_chain(_db(rows))["first_bad_id"] == 2


def test_changed_timestamp_is_detected():
    rows = _chain(3)
    rows[0].ts = rows[0].ts + timedelta(seconds=1)
    assert verify_chain(_db(rows))["first_bad_id"] == 1


def test_removed_row_is_detected():
    rows = _chain(5)
    del rows[2]
    result = verify_chain(_db(rows))
    assert not result["ok"] and result["first_bad_id"] == 4


def test_inserted_unchained_row_is_detected():
    rows = _chain(4)
    rows.insert(2, AuditEvent(id=99, ts=T0, event_type="x", actor="a", resource_id="r", details={}))
    assert verify_chain(_db(rows))["first_bad_id"] == 99


def test_rehashed_row_still_breaks_the_next_link():
    """Recomputing a changed row's own hash is not enough: the next row points at the old one."""
    rows = _chain(4)
    row = rows[1]
    row.actor = "someone-else"
    row.hash = event_hash(
        row.prev_hash, row.ts, row.event_type, row.actor, row.resource_id, row.details
    )
    assert verify_chain(_db(rows))["first_bad_id"] == 3


def test_rows_from_before_the_chain_are_counted_not_checked():
    result = verify_chain(_db(_chain(3, legacy=2)))
    assert result["ok"] and result["unchained_legacy_events"] == 2
    assert result["events_checked"] == 3


def test_hash_is_the_same_in_any_timezone_and_key_order():
    skopje = timezone(timedelta(hours=1))
    one = event_hash(GENESIS_HASH, T0, "e", "a", "r", {"x": 1, "y": 2})
    two = event_hash(GENESIS_HASH, T0.astimezone(skopje), "e", "a", "r", {"y": 2, "x": 1})
    assert one == two


def test_log_event_links_a_new_row_to_the_last_one():
    db = MagicMock()
    db.execute.return_value.scalar.return_value = "ab" * 32
    log_event("permit.granted", actor="reviewer", resource_id="p1", details={"k": 1}, db=db)
    row = db.add.call_args.args[0]
    assert row.prev_hash == "ab" * 32
    assert row.hash == event_hash("ab" * 32, row.ts, "permit.granted", "reviewer", "p1", {"k": 1})


def test_first_row_starts_from_the_genesis_hash():
    db = MagicMock()
    db.execute.return_value.scalar.return_value = None
    log_event("permit.draft", actor="holder", resource_id="p1", db=db)
    assert db.add.call_args.args[0].prev_hash == GENESIS_HASH


def test_a_failing_audit_write_does_not_raise():
    db = MagicMock()
    db.execute.side_effect = RuntimeError("database is down")
    log_event("permit.draft", actor="holder", resource_id="p1", db=db)
