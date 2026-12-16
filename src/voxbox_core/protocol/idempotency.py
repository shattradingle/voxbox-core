"""SQLite-backed outbox idempotency ledger that survives daemon restarts."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from pathlib import Path

from voxbox_core.sqlite_util import close_local, connect_local

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS outbox_seen (
    client_msg_id TEXT PRIMARY KEY,
    seen_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outbox_seen_at ON outbox_seen(seen_at);
"""


class PersistentIdempotencyLedger:
    """Durable client_msg_id dedupe store with TTL and bounded size."""

    def __init__(
        self,
        path: Path | str,
        *,
        max_entries: int = 2048,
        ttl_s: float = 48.0 * 3600.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._max_entries = max(1, int(max_entries))
        self._ttl_s = max(1.0, float(ttl_s))
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._conn = None
        self._open()

    def _open(self) -> None:
        self._conn = connect_local(str(self._path))
        with contextlib.suppress(OSError):
            self._path.chmod(0o600)
        with self._conn:
            self._conn.executescript(_SCHEMA_SQL)

    def _prune(self, now: float) -> None:
        cutoff = now - self._ttl_s
        self._conn.execute("DELETE FROM outbox_seen WHERE seen_at < ?", (cutoff,))
        count = int(self._conn.execute("SELECT COUNT(*) FROM outbox_seen").fetchone()[0])
        excess = count - self._max_entries
        if excess > 0:
            self._conn.execute(
                "DELETE FROM outbox_seen WHERE client_msg_id IN "
                "(SELECT client_msg_id FROM outbox_seen ORDER BY seen_at ASC, rowid ASC LIMIT ?)",
                (excess,),
            )

    def check_and_record(self, client_msg_id: str) -> bool:
        """Return True if already seen within TTL; otherwise durably record and return False."""
        now = self._clock()
        with self._lock:
            if self._conn is None:
                self._open()
            with self._conn:
                self._prune(now)
                row = self._conn.execute(
                    "SELECT 1 FROM outbox_seen WHERE client_msg_id = ?", (client_msg_id,)
                ).fetchone()
                if row is not None:
                    return True
                self._conn.execute(
                    "INSERT INTO outbox_seen(client_msg_id, seen_at) VALUES (?, ?)",
                    (client_msg_id, now),
                )
        return False

    def close(self) -> None:
        with self._lock:
            if self._conn is None:
                return
            close_local(self._conn)
            self._conn = None
