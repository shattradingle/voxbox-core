"""Shared local SQLite connection setup for private voxbox stores."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

_PRAGMAS = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=FULL",
    "PRAGMA busy_timeout=5000",
)


def connect_local(path: Path | str) -> sqlite3.Connection:
    """Open a private local store with WAL, full sync and a busy timeout."""
    target = ":memory:" if str(path) == ":memory:" else str(path)
    conn = sqlite3.connect(target, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    for pragma in _PRAGMAS:
        conn.execute(pragma)
    return conn


def close_local(conn: sqlite3.Connection) -> None:
    """Checkpoint the WAL and close a private local store."""
    with contextlib.suppress(sqlite3.Error):
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
