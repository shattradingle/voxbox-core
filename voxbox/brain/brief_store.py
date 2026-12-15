"""SQLite store for saved walking-prompt briefs (markdown + JSON + transcript)."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from voxbox.brain.brief import Brief, read_back, to_markdown
from voxbox.sqlite_util import connect_local, close_local

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS briefs (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL DEFAULT 'current',
    title TEXT NOT NULL,
    objective TEXT NOT NULL,
    markdown TEXT NOT NULL,
    brief_json TEXT NOT NULL,
    spoken TEXT NOT NULL,
    transcript TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_briefs_thread_created
    ON briefs(thread_id, active, created_at DESC);
"""


class BriefStore:
    """Persistent brief artifacts; transcript retained only when the brief is saved."""

    def __init__(self, path: str | Path) -> None:
        resolved = Path(path)
        if resolved.exists() and resolved.is_dir():
            resolved = resolved / "briefs.db"
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.path = resolved
        self._conn: sqlite3.Connection | None = connect_local(resolved)
        with self._db() as conn:
            conn.executescript(_SCHEMA_SQL)
        with contextlib.suppress(OSError):
            os.chmod(resolved, 0o600)

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("brief store is closed")
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            close_local(self._conn)
            self._conn = None

    def __enter__(self) -> BriefStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def save(
        self,
        brief: Brief,
        *,
        title: str = "",
        thread_id: str = "current",
        now: float | None = None,
    ) -> str:
        stamp = float(time.time() if now is None else now)
        brief_id = f"brief-{uuid.uuid4().hex[:12]}"
        clean_title = (title or brief.objective or "Walking brief").strip()[:120]
        with self._db() as conn:
            conn.execute(
                "INSERT INTO briefs(id,thread_id,title,objective,markdown,brief_json,"
                "spoken,transcript,active,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,1,?,?)",
                (
                    brief_id,
                    thread_id,
                    clean_title,
                    brief.objective,
                    to_markdown(brief),
                    json.dumps(brief.as_dict(), sort_keys=True),
                    read_back(brief),
                    brief.transcript,
                    stamp,
                    stamp,
                ),
            )
        return brief_id

    def get(self, brief_id: str) -> dict[str, Any] | None:
        row = self._db().execute(
            "SELECT * FROM briefs WHERE id = ? AND active = 1", (brief_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def latest(self, thread_id: str | None = None) -> dict[str, Any] | None:
        if thread_id is None:
            row = self._db().execute(
                "SELECT * FROM briefs WHERE active = 1 ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        else:
            row = self._db().execute(
                "SELECT * FROM briefs WHERE active = 1 AND thread_id = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list(self, *, thread_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        if thread_id is None:
            rows = self._db().execute(
                "SELECT * FROM briefs WHERE active = 1 ORDER BY created_at DESC, rowid DESC "
                "LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        else:
            rows = self._db().execute(
                "SELECT * FROM briefs WHERE active = 1 AND thread_id = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (thread_id, max(1, int(limit))),
            ).fetchall()
        return [dict(row) for row in rows]

    def forget(self, brief_id: str, *, now: float | None = None) -> bool:
        stamp = float(time.time() if now is None else now)
        with self._db() as conn:
            cur = conn.execute(
                "UPDATE briefs SET active = 0, updated_at = ? WHERE id = ? AND active = 1",
                (stamp, brief_id),
            )
        return cur.rowcount > 0
