"""Jobs table schema and additive migrations."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path

_JOBS_SCHEMA_SQL = """CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY, request TEXT UNIQUE, prompt TEXT NOT NULL,
            status TEXT NOT NULL, result TEXT DEFAULT '', delivered INTEGER DEFAULT 0,
            unread INTEGER DEFAULT 1, updated INTEGER DEFAULT (unixepoch()))"""

# One constant statement per added column so no SQL is built by interpolation.
_COLUMN_ADDITIONS = {
    "evidence_json": "ALTER TABLE jobs ADD COLUMN evidence_json TEXT DEFAULT ''",
    "snapshot": "ALTER TABLE jobs ADD COLUMN snapshot TEXT DEFAULT ''",
    "snapshot_id": "ALTER TABLE jobs ADD COLUMN snapshot_id TEXT DEFAULT ''",
    "verified": "ALTER TABLE jobs ADD COLUMN verified INTEGER DEFAULT 0",
    "proposal": "ALTER TABLE jobs ADD COLUMN proposal TEXT DEFAULT ''",
    "proposal_hash": "ALTER TABLE jobs ADD COLUMN proposal_hash TEXT DEFAULT ''",
}


class JobsStore:
    """Owns the sqlite handle, schema and worker handle."""

    def __init__(self, path: Path, worker: Callable[[str], Awaitable[str]]):
        self.db = sqlite3.connect(path, isolation_level=None)
        path.chmod(0o600)
        self.db.execute(_JOBS_SCHEMA_SQL)
        self._migrate()
        self.db.execute("UPDATE jobs SET status='queued' WHERE status='running'")
        self.worker = worker
        self.active: asyncio.Task | None = None
        self.running = None
        self.loop = asyncio.create_task(self._drain())

    def _migrate(self):
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(jobs)")}
        for name, statement in _COLUMN_ADDITIONS.items():
            if name not in columns:
                self.db.execute(statement)
