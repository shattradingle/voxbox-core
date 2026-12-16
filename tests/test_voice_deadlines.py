"""TDD tests for dependable offline deadlines: recurrence, handset sync/reconcile."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

from voxbox.brain.organizer import Organizer
from voxbox.brain.schedules import next_occurrence, parse_recurrence


class FakeClock:
    def __init__(self, start: dt.datetime) -> None:
        self.now = start

    def __call__(self) -> dt.datetime:
        return self.now

    def advance(self, **kwargs: float) -> dt.datetime:
        self.now = self.now + dt.timedelta(**kwargs)
        return self.now


def _make_org(path: Path, clock: FakeClock) -> Organizer:
    return Organizer(path, now_fn=clock)


def _only_recurring(org: Organizer) -> dict:
    rows = [e for e in org.schedules_snapshot() if e["recurrence"] and not e["deleted"]]
    assert len(rows) == 1
    return rows[0]


def test_recurrence_parsing_and_next_occurrence_math() -> None:
    now = dt.datetime(2026, 12, 14, 9, 0, 0)  # Monday

    rule, first = parse_recurrence("every day at 7", now)
    assert rule == {"type": "daily", "hour": 7, "minute": 0}
    assert first == dt.datetime(2026, 12, 15, 7, 0)
    assert next_occurrence(rule, first) == dt.datetime(2026, 12, 16, 7, 0)

    rule, first = parse_recurrence("every weekday at 8", now)
    assert rule == {"type": "weekday", "hour": 8, "minute": 0}
    assert first == dt.datetime(2026, 12, 15, 8, 0)
    assert next_occurrence(rule, dt.datetime(2026, 12, 18, 9, 0)) == dt.datetime(
        2026, 12, 21, 8, 0
    )
    assert next_occurrence(rule, dt.datetime(2026, 12, 19, 9, 0)) == dt.datetime(
        2026, 12, 21, 8, 0
    )

    rule, first = parse_recurrence("every monday at 7:30", now)
    assert rule == {"type": "weekly", "weekday": 0, "hour": 7, "minute": 30}
    assert first == dt.datetime(2026, 12, 21, 7, 30)

    rule, first = parse_recurrence("every hour", now)
    assert rule == {"type": "interval", "seconds": 3600}
    assert first == dt.datetime(2026, 12, 14, 10, 0)
    assert next_occurrence(rule, first, anchor_ts=first.timestamp()) == dt.datetime(
        2026, 12, 14, 11, 0
    )

    rule, first = parse_recurrence("every 30 minutes", now)
    assert rule == {"type": "interval", "seconds": 1800}
    assert first == dt.datetime(2026, 12, 14, 9, 30)
    assert parse_recurrence("every 30 minutes please", now) is None


def test_recurring_reminder_readback_and_delivery_advances_once(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = _make_org(tmp_path / "rec.db", clock)
    try:
        reply = org.handle("remind me every day at 7 to take meds")
        assert reply == "Reminder set for Tue 15 Dec at 7:00 AM: take meds."

        row = _only_recurring(org)
        assert json.loads(row["recurrence"]) == {"type": "daily", "hour": 7, "minute": 0}
        assert row["fire_seq"] == 1
        assert row["status"] == "active"

        clock.advance(days=1)  # Tue 09:00 -> 7:00 occurrence overdue
        due = org.due()
        assert len(due) == 1
        eid, msg = due[0]
        assert "take meds" in msg
        assert eid == row["event_id"]
        assert org.mark_delivered(eid) is True

        assert org.due() == []
        row2 = _only_recurring(org)
        assert row2["fire_seq"] == 2
        assert row2["status"] == "active"
        assert row2["due_at"] == dt.datetime(2026, 12, 16, 7, 0).timestamp()

        # Same occurrence cannot be acked twice.
        assert org.mark_delivered(eid) is False

        clock.advance(days=1)  # Wed 09:00
        due2 = org.due()
        assert len(due2) == 1 and due2[0][0] == row2["event_id"]
        assert org.mark_delivered(due2[0][0]) is True
        assert _only_recurring(org)["fire_seq"] == 3
    finally:
        org.close()


def test_offline_catch_up_fires_once_then_next_future(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))  # Monday
    org = _make_org(tmp_path / "offline.db", clock)
    try:
        org.handle("remind me every day at 10 to walk")
        clock.advance(days=3, hours=3)  # Thursday 12:00, missed Mon/Tue/Wed
        due = org.due()
        assert len(due) == 1
        assert "walk" in due[0][1]
        assert org.mark_delivered(due[0][0]) is True
        assert org.due() == []  # no storm after catch-up
        row = _only_recurring(org)
        assert row["due_at"] == dt.datetime(2026, 12, 18, 10, 0).timestamp()

        clock.advance(days=1, hours=-2)  # Friday 10:00
        due2 = org.due()
        assert len(due2) == 1
        org.mark_delivered(due2[0][0])
        assert org.due() == []
    finally:
        org.close()


def test_snooze_recurrence_and_cancel_stops(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = _make_org(tmp_path / "snooze.db", clock)
    try:
        org.handle("remind me every day at 10 to stretch")
        clock.advance(hours=1, minutes=1)  # 10:01
        due = org.due()
        assert len(due) == 1
        old_eid = due[0][0]

        snoozed = org.handle("snooze reminder for 10 minutes")
        assert snoozed is not None and "snoozed" in snoozed.lower()
        assert org.due() == []
        row = _only_recurring(org)
        assert row["fire_seq"] == 2
        assert row["due_at"] == dt.datetime(2026, 12, 14, 10, 11).timestamp()

        clock.advance(minutes=10)
        due2 = org.due()
        assert len(due2) == 1 and due2[0][0] != old_eid
        assert org.mark_delivered(due2[0][0]) is True
        # Recurrence continues from the following occurrence.
        assert _only_recurring(org)["due_at"] == dt.datetime(2026, 12, 15, 10, 0).timestamp()

        cancelled = org.handle("cancel reminder stretch")
        assert cancelled is not None and "cancel" in cancelled.lower()
        clock.advance(days=3)
        assert org.due() == []
        assert _only_recurring(org)["status"] == "cancelled"
    finally:
        org.close()


def test_handset_ack_stale_unknown_rejected_and_roll_forward(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = _make_org(tmp_path / "handset.db", clock)
    try:
        org.handle("remind me every day at 10 to sync")
        clock.advance(hours=1, minutes=1)  # 10:01, occurrence is due
        row = _only_recurring(org)
        eid = row["event_id"]
        seq = row["fire_seq"]
        rev_before = org.current_revision()

        assert org.apply_handset_ack("rem:missing:1", 1, "delivered") is False
        assert org.apply_handset_ack(eid, seq + 1, "delivered") is False
        assert org.apply_handset_ack(eid, seq, "bogus") is False
        # Rejections never mutate the revision counter or row.
        assert org.current_revision() == rev_before
        assert _only_recurring(org)["fire_seq"] == seq

        assert org.apply_handset_ack(eid, seq, "delivered") is True
        row2 = _only_recurring(org)
        assert row2["fire_seq"] == seq + 1
        assert row2["due_at"] == dt.datetime(2026, 12, 15, 10, 0).timestamp()
        # Stale event id for the old occurrence is rejected.
        assert org.apply_handset_ack(eid, seq, "snoozed") is False
        assert _only_recurring(org)["fire_seq"] == seq + 1

        # Snoozed ack works on the new occurrence and advances its fire_seq.
        eid2 = row2["event_id"]
        assert org.apply_handset_ack(eid2, row2["fire_seq"], "snoozed", snooze_seconds=60) is True
        row3 = _only_recurring(org)
        assert row3["fire_seq"] == row2["fire_seq"] + 1
        assert row3["due_at"] == clock.now.timestamp() + 60

        # Cancelled ack is stable and stops recurrence.
        assert org.apply_handset_ack(row3["event_id"], row3["fire_seq"], "cancelled") is True
        assert _only_recurring(org)["status"] == "cancelled"
        clock.advance(days=2)
        assert org.due() == []
    finally:
        org.close()


def test_snapshot_sync_since_revisions_and_deleted_tombstone(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = _make_org(tmp_path / "sync.db", clock)
    try:
        start_rev = org.current_revision()
        org.handle("remind me in 20 minutes to ship")
        row = org.schedules_snapshot()[0]
        assert row["event_id"] == f"reminder:{row['id']}:1"
        assert row["revision"] > start_rev
        assert org.sync_since(start_rev) == [row]
        assert org.sync_since(row["revision"]) == []

        rev_after_create = row["revision"]
        org.handle("cancel reminder ship")
        changed = org.sync_since(rev_after_create)
        assert len(changed) == 1
        assert changed[0]["status"] == "cancelled"
        assert changed[0]["revision"] > rev_after_create
        # Cancelled rows remain as tombstones in the snapshot.
        assert any(e["status"] == "cancelled" for e in org.schedules_snapshot())

        rev_before_create_alarm = org.current_revision()
        org.handle("set an alarm for 9:30 am called standup")
        alarm = [e for e in org.schedules_snapshot() if e["kind"] == "alarm"][0]
        # Undo the alarm creation -> row is deleted but a tombstone survives.
        assert org.handle("undo") is not None
        deleted = [e for e in org.schedules_snapshot() if e["deleted"]]
        assert len(deleted) == 1
        assert deleted[0]["event_id"] == alarm["event_id"]
        assert deleted[0]["status"] == "deleted"
        tomb_sync = org.sync_since(rev_before_create_alarm)
        assert any(e["deleted"] and e["event_id"] == alarm["event_id"] for e in tomb_sync)
    finally:
        org.close()


def test_old_schema_migrates_cleanly(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE schedules (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN ('timer', 'alarm', 'reminder')),
            label TEXT NOT NULL,
            body TEXT NOT NULL DEFAULT '',
            due_at REAL,
            duration_seconds INTEGER,
            time_str TEXT,
            status TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'delivered', 'cancelled', 'completed')),
            fire_seq INTEGER NOT NULL DEFAULT 1,
            delivered_seq INTEGER NOT NULL DEFAULT 0,
            delivered_at REAL,
            snooze_count INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    old_ts = dt.datetime(2026, 12, 14, 8, 0, 0).timestamp()
    conn.execute(
        "INSERT INTO schedules(id, kind, label, body, due_at, time_str, status, "
        "fire_seq, delivered_seq, snooze_count, created_at, updated_at) "
        "VALUES ('alm-old', 'alarm', 'old', '', ?, '8:00 AM', 'active', 1, 0, 0, ?, ?)",
        (old_ts, old_ts, old_ts),
    )
    conn.commit()
    conn.close()

    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = Organizer(path, now_fn=clock)
    try:
        cols = {
            r[1] for r in org._conn.execute("PRAGMA table_info(schedules)").fetchall()
        }
        assert {"recurrence", "recurrence_anchor", "sync_rev"} <= cols
        assert {"sync_revision", "schedule_tombstones"} <= {
            r[0] for r in org._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

        # Old rows are assigned a revision so a handset can sync from zero.
        assert any(e["event_id"] == "alarm:alm-old:1" for e in org.sync_since(0))

        # Old row still fires, and new recurring rows work on the upgraded DB.
        due = org.due()
        assert len(due) == 1 and due[0][0] == "alarm:alm-old:1"
        assert org.mark_delivered(due[0][0]) is True
        reply = org.handle("remind me every monday at 7:30 to plan")
        assert reply == "Reminder set for Mon 21 Dec at 7:30 AM: plan."
        assert json.loads(_only_recurring(org)["recurrence"])["type"] == "weekly"
    finally:
        org.close()


def test_date_readback_only_for_non_today(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = _make_org(tmp_path / "readback.db", clock)
    try:
        today = org.handle("remind me at 5 pm to buy milk")
        assert today == "Reminder set for 5:00 PM: buy milk."

        tomorrow = org.handle("remind me tomorrow at 4:30 pm to call mum")
        assert tomorrow == "Reminder set for Tue 15 Dec at 4:30 PM: call mum."

        alarm = org.handle("set an alarm for tomorrow at 6:30 am called run")
        assert alarm == "Alarm set for Tue 15 Dec at 6:30 AM (run)."

        preview = org.preview_schedule("take meds every day at 7")
        assert preview is not None
        assert preview["task"] == "take meds"
        assert preview["due_text"] == "Tue 15 Dec at 7:00 AM"
        assert preview["recurrence"] == {"type": "daily", "hour": 7, "minute": 0}
    finally:
        org.close()
