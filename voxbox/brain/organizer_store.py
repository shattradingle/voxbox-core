from __future__ import annotations

import contextlib
import datetime as dt
import json
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_schedules_due
    ON schedules(status, due_at, delivered_seq, fire_seq);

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
"""




class OrganizerStore:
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
        self._conn = sqlite3.connect(conn_target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA_SQL)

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
            with contextlib.suppress(sqlite3.Error):
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._conn.close()

    # --- Low-level persistence & undo snapshot helpers ---

    def _record_undo(self, action_type: str, summary: str, ops: list[dict[str, Any]]) -> None:
        self._conn.execute(
            "INSERT INTO undo_log(action_type, ops_json, summary, created_at, undone) VALUES (?, ?, ?, ?, 0)",
            (action_type, json.dumps(ops), summary, self._now_ts()),
        )

    def _apply_snapshot(self, table: str, row_id: str, snap: dict[str, Any] | None) -> None:
        if table == "schedules":
            if snap is None:
                self._conn.execute("DELETE FROM schedules WHERE id = ?", (row_id,))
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
        self._conn.execute(
            "INSERT OR REPLACE INTO schedules("
            "id, kind, label, body, due_at, duration_seconds, time_str, status, "
            "fire_seq, delivered_seq, delivered_at, snooze_count, created_at, updated_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                r["id"], r["kind"], r["label"], r["body"], r["due_at"],
                r["duration_seconds"], r["time_str"], r["status"], r["fire_seq"],
                r["delivered_seq"], r["delivered_at"], r["snooze_count"],
                r["created_at"], r["updated_at"],
            ),
        )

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
