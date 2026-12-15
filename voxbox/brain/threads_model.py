"""Schema and value helpers shared by the thread store modules."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterable
from typing import Any

STATUSES = ("active", "archived", "expired", "merged")
RETENTIONS = ("durable", "ephemeral", "dictation")
DURABLE_KINDS = frozenset({"project", "work"})
DEFAULT_TTL_SECONDS = 6 * 3600.0
DEFAULT_MAX_MESSAGES = 50

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'ask',
    goal TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT '',
    decisions TEXT NOT NULL DEFAULT '[]',
    unresolved_questions TEXT NOT NULL DEFAULT '[]',
    relevant_files TEXT NOT NULL DEFAULT '[]',
    evidence TEXT NOT NULL DEFAULT '[]',
    last_result TEXT NOT NULL DEFAULT '',
    next_action TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    retention TEXT NOT NULL DEFAULT 'durable',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    expires_at REAL
);
CREATE INDEX IF NOT EXISTS idx_threads_updated ON threads(status, updated_at);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user',
    text TEXT NOT NULL,
    raw_audio BLOB,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id, id);

CREATE TABLE IF NOT EXISTS active_stack (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    pushed_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS pointers (
    name TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);
"""

_LIST_COLUMNS = (
    "decisions",
    "unresolved_questions",
    "relevant_files",
    "evidence",
)
_UPDATE_COLUMNS = (
    "title",
    "kind",
    "goal",
    "state",
    "decisions",
    "unresolved_questions",
    "relevant_files",
    "evidence",
    "last_result",
    "next_action",
    "status",
    "retention",
    "expires_at",
)
# Optional keyword bundles accepted by create(); kept as one constant so the
# signature stays small without silently ignoring unknown fields.
CREATE_SECTIONS = frozenset(_LIST_COLUMNS) | {"last_result", "next_action"}

_REF_PREFIX_RE = re.compile(
    r"^(?:anyway[,\s]+|ok(?:ay)?[,\s]+|so[,\s]+|right[,\s]+|wait[,\s]+)?"
    r"(?:let'?s\s+)?(?:go\s+)?back\s+to\s+"
    r"|^(?:switch|return|move)\s+(?:back\s+)?to\s+",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9']+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "that", "this", "it", "its", "thing", "stuff", "one",
        "to", "for", "about", "with", "and", "or", "of", "on", "in", "my", "me",
        "we", "you", "please", "back", "again", "now", "just", "like",
    }
)


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _encode(value: Any) -> str:
    return json.dumps(_as_list(value))


def update_statement(columns: list[str]) -> str:
    """Full UPDATE statement for already-validated columns (values stay bound)."""
    assignments = ", ".join(f"{name} = ?" for name in ("updated_at", *columns))
    return "UPDATE threads SET " + assignments + " WHERE id = ?"


def _decode(raw: Any) -> list[Any]:
    try:
        parsed = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []
