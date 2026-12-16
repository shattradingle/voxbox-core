"""Connection plumbing for the persistent thread store."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from voxbox.brain.threads_model import (
    DEFAULT_MAX_MESSAGES,
    DEFAULT_TTL_SECONDS,
    _LIST_COLUMNS,
    _SCHEMA_SQL,
    _decode,
)
from voxbox.sqlite_util import close_local, connect_local


class ThreadsStore:
    """Owns the sqlite handle and row decoding for threads."""

    def __init__(
        self,
        path: Path | str,
        *,
        now_fn: Callable[[], float] | None = None,
        retain_raw_audio: bool = False,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_messages: int = DEFAULT_MAX_MESSAGES,
    ) -> None:
        self._now = now_fn or time.time
        self._retain_raw_audio = retain_raw_audio
        self._ttl = float(ttl_seconds)
        self._max_messages = int(max_messages)
        self._lock = threading.RLock()
        self._closed = False
        if isinstance(path, str) and path == ":memory:":
            self.db_path = Path(":memory:")
            target = ":memory:"
        else:
            p = Path(path)
            if p.exists() and p.is_dir():
                p = p / "threads.db"
            p.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = p
            target = str(p)
        self._conn = connect_local(target)
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA_SQL)

    # --- plumbing -----------------------------------------------------

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close_local(self._conn)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Threads store is closed")

    def _thread_from_row(self, row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        for name in _LIST_COLUMNS:
            out[name] = _decode(out.get(name))
        return out

    def _fetch(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT * FROM threads WHERE id = ?", (thread_id,)
            ).fetchone()
        return self._thread_from_row(row) if row else None

    def _touch(self, thread_id: str) -> None:
        self._conn.execute(
            "UPDATE threads SET updated_at = ? WHERE id = ?", (self._now(), thread_id)
        )
