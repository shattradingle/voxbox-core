"""Private vocabulary persistence: connection, schema and secret-name guards.

Everything lives in a local SQLite file (mode 0600). Secret-looking paths are
skipped so credentials never enter the vocabulary.
"""

from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from voxbox.sqlite_util import connect_local

DEFAULT_CONFIDENCE_THRESHOLD = 3
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9])(secret|secrets|token|tokens|passwd|password|credentials?"
    r"|private[_-]?key|api[_-]?key|env)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS terms (
    term TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    weight REAL NOT NULL,
    evidence INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS aliases (
    alias TEXT PRIMARY KEY,
    term TEXT NOT NULL,
    evidence INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    FOREIGN KEY (term) REFERENCES terms(term) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_aliases_term ON aliases(term);
"""


def is_secret_name(name: str) -> bool:
    return name.startswith(".") or bool(_SECRET_RE.search(name))


def safe_path(path: str | Path) -> bool:
    return not any(is_secret_name(part) for part in Path(path).parts)


def clean(text: str) -> str:
    return " ".join(text.split()).strip()


def title_from_markdown(path: Path) -> str | None:
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")[:64_000]
    except OSError:
        return None
    match = _HEADING_RE.search(content)
    if match:
        title = clean(match.group(1)).strip("#").strip()
        if title:
            return title
    stem = path.stem.replace("_", " ").replace("-", " ").strip()
    return clean(stem) or None


class VocabularyStore:
    """Owns the local SQLite connection and the raw term/alias primitives."""

    def __init__(
        self,
        path: str | Path,
        *,
        confidence_threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.confidence_threshold = max(1, int(confidence_threshold))
        self._clock = clock
        self._conn: sqlite3.Connection | None = connect_local(self.path)
        conn = self._db()
        with conn:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(_SCHEMA_SQL)
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o600)

    def _db(self) -> sqlite3.Connection:
        conn = self._conn
        if conn is None:
            raise RuntimeError("vocabulary connection is closed")
        return conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> VocabularyStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _now(self) -> float:
        return float(self._clock())

    def _add_term(
        self, term: str, kind: str, weight: float, *, evidence: int = 1
    ) -> bool:
        term = clean(term)
        if not term or is_secret_name(term):
            return False
        now = self._now()
        with self._db() as conn:
            conn.execute(
                "INSERT INTO terms(term, kind, weight, evidence, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(term) DO UPDATE SET "
                "evidence = evidence + excluded.evidence, "
                "weight = MAX(weight, excluded.weight), "
                "updated_at = excluded.updated_at",
                (term, kind, float(weight), int(evidence), now, now),
            )
        return True

    def _add_alias(self, alias: str, term: str, *, evidence: int = 1) -> bool:
        alias = clean(alias)
        term = clean(term)
        if not alias or not term or is_secret_name(alias):
            return False
        if alias.casefold() == term.casefold():
            return False
        self._add_term(term, "term", 1.0)
        now = self._now()
        with self._db() as conn:
            conn.execute(
                "INSERT INTO aliases(alias, term, evidence, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(alias) DO UPDATE SET "
                "evidence = evidence + excluded.evidence, updated_at = excluded.updated_at",
                (alias, term, int(evidence), now),
            )
        return True
