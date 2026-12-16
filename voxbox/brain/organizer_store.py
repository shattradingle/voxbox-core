from __future__ import annotations

import datetime as dt
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from voxbox.brain.organizer_state import OrganizerStateMixin
from voxbox.sqlite_util import close_local, connect_local

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schedules (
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
    updated_at REAL NOT NULL,
    recurrence TEXT,
    recurrence_anchor REAL,
    sync_rev INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_schedules_due
    ON schedules(status, due_at, delivered_seq, fire_seq);

CREATE TABLE IF NOT EXISTS schedule_tombstones (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    label TEXT,
    body TEXT,
    due_at REAL,
    time_str TEXT,
    recurrence TEXT,
    fire_seq INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'deleted',
    updated_at REAL,
    deleted_at REAL NOT NULL,
    sync_rev INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_tombstones_sync
    ON schedule_tombstones(sync_rev);

CREATE TABLE IF NOT EXISTS sync_revision (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    revision INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO sync_revision(id, revision) VALUES (1, 0);

CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'note',
    active INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    note_id UNINDEXED,
    title,
    body,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS dictation_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    active INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    segments_json TEXT NOT NULL DEFAULT '[]',
    started_at REAL,
    updated_at REAL
);
INSERT OR IGNORE INTO dictation_state(id, active, title, segments_json)
VALUES (1, 0, '', '[]');

CREATE TABLE IF NOT EXISTS undo_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_type TEXT NOT NULL,
    ops_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at REAL NOT NULL,
    undone INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS desk_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""




class OrganizerStore(OrganizerStateMixin):
    def __init__(
        self,
        path: Path | str,
        *,
        now_fn: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self._now_fn = now_fn or dt.datetime.now
        self._lock = threading.RLock()
        self._closed = False
        if isinstance(path, str) and path == ":memory:":
            self.db_path = Path(":memory:")
            conn_target = ":memory:"
        else:
            p = Path(path)
            if p.exists() and p.is_dir():
                p = p / "organizer.db"
            p.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = p
            conn_target = str(p)
        self._conn = connect_local(conn_target)
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schedules()

    def _migrate_schedules(self) -> None:
        """Add columns introduced after the original schedules schema (additive only)."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(schedules)").fetchall()}
        if "recurrence" not in cols:
            self._conn.execute("ALTER TABLE schedules ADD COLUMN recurrence TEXT")
        if "recurrence_anchor" not in cols:
            self._conn.execute("ALTER TABLE schedules ADD COLUMN recurrence_anchor REAL")
        if "sync_rev" not in cols:
            self._conn.execute(
                "ALTER TABLE schedules ADD COLUMN sync_rev INTEGER NOT NULL DEFAULT 0"
            )
        # Older DBs have no sync index; CREATE INDEX IF NOT EXISTS in the schema
        # ran against the pre-migration table, so make sure it exists now.
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_schedules_sync ON schedules(sync_rev)"
        )
        legacy = self._conn.execute(
            "SELECT COUNT(*) FROM schedules WHERE sync_rev = 0"
        ).fetchone()[0]
        if legacy:
            rev = self._next_revision()
            self._conn.execute(
                "UPDATE schedules SET sync_rev = ? WHERE sync_rev = 0", (rev,)
            )

    def _next_revision(self) -> int:
        self._conn.execute("UPDATE sync_revision SET revision = revision + 1 WHERE id = 1")
        row = self._conn.execute("SELECT revision FROM sync_revision WHERE id = 1").fetchone()
        return int(row[0])

    def current_revision(self) -> int:
        with self._lock:
            self._ensure_open()
            row = self._conn.execute("SELECT revision FROM sync_revision WHERE id = 1").fetchone()
            return int(row[0]) if row else 0

    def _now_dt(self) -> dt.datetime:
        return self._now_fn()

    def _now_ts(self) -> float:
        return float(self._now_dt().timestamp())

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Organizer is closed")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close_local(self._conn)

    # --- Low-level persistence & undo snapshot helpers ---

    def _record_undo(self, action_type: str, summary: str, ops: list[dict[str, Any]]) -> None:
        self._conn.execute(
            "INSERT INTO undo_log(action_type, ops_json, summary, created_at, undone) VALUES (?, ?, ?, ?, 0)",
            (action_type, json.dumps(ops), summary, self._now_ts()),
        )

    def _apply_snapshot(self, table: str, row_id: str, snap: dict[str, Any] | None) -> None:
        if table == "schedules":
            if snap is None:
                self._delete_schedule(row_id)
            else:
                self._upsert_schedule(snap)
        elif table == "notes":
            if snap is None:
                self._conn.execute("DELETE FROM notes WHERE id = ?", (row_id,))
                self._conn.execute("DELETE FROM notes_fts WHERE note_id = ?", (row_id,))
            else:
                self._upsert_note_row(snap)
        elif table == "dictation_state" and snap is not None:
            self._conn.execute(
                "UPDATE dictation_state SET active = ?, title = ?, segments_json = ?, "
                "started_at = ?, updated_at = ? WHERE id = 1",
                (snap["active"], snap["title"], snap["segments_json"], snap["started_at"], snap["updated_at"]),
            )

    def _upsert_schedule(self, r: dict[str, Any]) -> None:
        rev = self._next_revision()
        r["sync_rev"] = rev
        self._conn.execute(
            "INSERT OR REPLACE INTO schedules("
            "id, kind, label, body, due_at, duration_seconds, time_str, status, "
            "fire_seq, delivered_seq, delivered_at, snooze_count, created_at, updated_at, "
            "recurrence, recurrence_anchor, sync_rev"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                r["id"], r["kind"], r["label"], r["body"], r["due_at"],
                r["duration_seconds"], r["time_str"], r["status"], r["fire_seq"],
                r["delivered_seq"], r["delivered_at"], r["snooze_count"],
                r["created_at"], r["updated_at"],
                r.get("recurrence"), r.get("recurrence_anchor"), rev,
            ),
        )

    def _delete_schedule(self, row_id: str) -> None:
        row = self._conn.execute("SELECT * FROM schedules WHERE id = ?", (row_id,)).fetchone()
        if row is None:
            return
        rev = self._next_revision()
        now_ts = self._now_ts()
        self._conn.execute(
            "INSERT OR REPLACE INTO schedule_tombstones("
            "id, kind, label, body, due_at, time_str, recurrence, fire_seq, status, "
            "updated_at, deleted_at, sync_rev"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'deleted', ?, ?, ?)",
            (
                row["id"], row["kind"], row["label"], row["body"], row["due_at"],
                row["time_str"], row["recurrence"], row["fire_seq"], now_ts, now_ts, rev,
            ),
        )
        self._conn.execute("DELETE FROM schedules WHERE id = ?", (row_id,))

    def _upsert_note_row(self, r: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO notes(id, title, body, kind, active, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (r["id"], r["title"], r["body"], r["kind"], r["active"], r["created_at"], r["updated_at"]),
        )
        self._conn.execute("DELETE FROM notes_fts WHERE note_id = ?", (r["id"],))
        if r["active"]:
            self._conn.execute(
                "INSERT INTO notes_fts(note_id, title, body) VALUES (?, ?, ?)",
                (r["id"], r["title"], r["body"]),
            )
