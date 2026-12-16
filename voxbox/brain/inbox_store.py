"""SQLite connection, schema and engine state for the silent inbox."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from voxbox.brain.inbox_model import DEFAULT_MAX_ITEMS
from voxbox.sqlite_util import close_local, connect_local

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inbox_items (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    priority REAL NOT NULL DEFAULT 0.0,
    source TEXT NOT NULL DEFAULT '',
    evidence TEXT NOT NULL DEFAULT '',
    topic TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    expires_at REAL,
    read_at REAL,
    spoken_at REAL,
    dedupe_key TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_inbox_unread
    ON inbox_items(read_at, expires_at, created_at);

CREATE TABLE IF NOT EXISTS seen_keys (
    dedupe_key TEXT PRIMARY KEY,
    first_seen_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedupe_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    would_speak INTEGER NOT NULL DEFAULT 0,
    inbox_only INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL,
    event_json TEXT NOT NULL,
    verdict TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_shadow_created ON shadow_log(created_at);

CREATE TABLE IF NOT EXISTS preferences (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    expires_at REAL
);

CREATE TABLE IF NOT EXISTS engine_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class InboxStore:
    """Owns the sqlite handle, engine state and open/close lifecycle."""

    def __init__(
        self,
        path: Path | str = ":memory:",
        *,
        now_fn: Any | None = None,
        max_items: int = DEFAULT_MAX_ITEMS,
    ) -> None:
        self._now_fn = now_fn or time.time
        self._lock = threading.RLock()
        self._max_items = max(1, int(max_items))
        self._closed = False
        if isinstance(path, str) and path == ":memory:":
            self.db_path = Path(":memory:")
            conn_target = ":memory:"
        else:
            p = Path(path)
            if p.exists() and p.is_dir():
                p = p / "inbox.db"
            p.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = p
            conn_target = str(p)
        self._conn = connect_local(conn_target)
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA_SQL)

    # --- lifecycle ---

    def _now(self) -> float:
        value = self._now_fn()
        return float(value if isinstance(value, (int, float)) else value.timestamp())

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Inbox is closed")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close_local(self._conn)

    def __enter__(self) -> InboxStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _state_get(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM engine_state WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def _state_set(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO engine_state(key, value) VALUES (?, ?)",
            (key, value),
        )

    @property
    def speaking_enabled(self) -> bool:
        return self._state_get("speaking_enabled") == "1"

    def enable_speaking(self) -> None:
        """Explicit opt-in. Until this is called the engine is shadow-only."""
        with self._lock, self._conn:
            self._state_set("speaking_enabled", "1")

    def disable_speaking(self) -> None:
        with self._lock, self._conn:
            self._state_set("speaking_enabled", "0")
