"""SQLite schema bootstrap, WAL TRUNCATE->PASSIVE checkpointing, and bounded vacuum."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import sqlite_vec

from voxbox.memory.models import CheckpointResult

_MARK_PROMOTED_SQL = """
UPDATE facts
SET promoted = 1, promoted_ts = ?
WHERE id IN (SELECT value FROM json_each(?))
"""

_TOUCH_ACCESSED_SQL = """
UPDATE facts
SET accessed_ts = ?, access_count = access_count + 1
WHERE id IN (SELECT value FROM json_each(?))
"""

_RECORD_DREAM_SQL = """
INSERT INTO dream_runs(
    started_ts, finished_ts, light_examined, rem_clusters,
    deep_promoted, skipped_untrusted, skipped_system, skipped_duplicates
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""

_CORE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'user',
    origin_class TEXT NOT NULL DEFAULT 'user',
    trust TEXT NOT NULL DEFAULT 'TRUST_AUTO',
    quarantined INTEGER NOT NULL DEFAULT 0,
    quarantine_reasons TEXT NOT NULL DEFAULT '[]',
    category TEXT NOT NULL DEFAULT 'fact',
    tags TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}',
    content_hash TEXT NOT NULL,
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL,
    accessed_ts REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    importance REAL NOT NULL DEFAULT 0.5,
    promoted INTEGER NOT NULL DEFAULT 0,
    promoted_ts REAL
);

CREATE INDEX IF NOT EXISTS idx_facts_trust_promoted
    ON facts(trust, quarantined, promoted, updated_ts);
CREATE INDEX IF NOT EXISTS idx_facts_updated
    ON facts(updated_ts DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    text,
    category,
    tags,
    content='facts',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, text, category, tags)
    VALUES (new.id, new.text, new.category, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text, category, tags)
    VALUES ('delete', old.id, old.text, old.category, old.tags);
END;

CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text, category, tags)
    VALUES ('delete', old.id, old.text, old.category, old.tags);
    INSERT INTO facts_fts(rowid, text, category, tags)
    VALUES (new.id, new.text, new.category, new.tags);
END;

CREATE TABLE IF NOT EXISTS dream_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_ts REAL NOT NULL,
    finished_ts REAL NOT NULL,
    light_examined INTEGER NOT NULL,
    rem_clusters INTEGER NOT NULL,
    deep_promoted INTEGER NOT NULL,
    skipped_untrusted INTEGER NOT NULL,
    skipped_system INTEGER NOT NULL,
    skipped_duplicates INTEGER NOT NULL
);
"""

_PRAGMA_QUERIES: dict[str, str] = {
    "journal_mode": "PRAGMA journal_mode;",
    "journal_size_limit": "PRAGMA journal_size_limit;",
    "auto_vacuum": "PRAGMA auto_vacuum;",
    "synchronous": "PRAGMA synchronous;",
    "busy_timeout": "PRAGMA busy_timeout;",
    "freelist_count": "PRAGMA freelist_count;",
    "page_count": "PRAGMA page_count;",
    "wal_autocheckpoint": "PRAGMA wal_autocheckpoint;",
}


def wal_file_size(db_path: Path) -> int:
    """Return current size in bytes of the SQLite WAL file (0 if absent)."""
    wal = Path(f"{db_path}-wal")
    try:
        return wal.stat().st_size
    except OSError:
        return 0


def init_writer_conn(
    db_path: Path, *, wal_journal_limit_bytes: int, embed_dim: int
) -> sqlite3.Connection:
    """Open and initialize the sole SQLite writer connection with WAL + FTS5 + vec0."""
    conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)

    conn.execute("PRAGMA auto_vacuum = INCREMENTAL;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    limit_sql = f"PRAGMA journal_size_limit = {int(wal_journal_limit_bytes)};"
    conn.execute(limit_sql)
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA temp_store = MEMORY;")

    conn.executescript(_CORE_SCHEMA_SQL)
    vec_ddl = (
        "CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0("
        f"fact_id INTEGER PRIMARY KEY, embedding float[{int(embed_dim)}] distance_metric=cosine);"
    )
    conn.execute(vec_ddl)
    return conn


def open_reader_conn(db_path: Path) -> sqlite3.Connection:
    """Open a read-only SQLite connection in autocommit mode so WAL checkpoints are not stalled."""
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def read_pragma(conn: sqlite3.Connection, name: str) -> Any:
    """Read an allowlisted SQLite PRAGMA using a static query lookup."""
    sql = _PRAGMA_QUERIES.get(name)
    if sql is None:
        raise ValueError(f"Disallowed pragma: {name!r}")
    row = conn.execute(sql).fetchone()
    return row[0] if row is not None else None


def run_checkpoint(
    conn: sqlite3.Connection, db_path: Path, *, max_vacuum_pages: int
) -> CheckpointResult:
    """Run TRUNCATE -> PASSIVE WAL checkpoint and bounded incremental_vacuum."""
    wal_before = wal_file_size(db_path)
    row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
    busy, log_frames, ckpt_frames = int(row[0]), int(row[1]), int(row[2])
    mode_used = "TRUNCATE"

    if busy != 0:
        row_p = conn.execute("PRAGMA wal_checkpoint(PASSIVE);").fetchone()
        mode_used = "PASSIVE"
        log_frames, ckpt_frames = int(row_p[1]), int(row_p[2])

    freelist = int(conn.execute("PRAGMA freelist_count;").fetchone()[0])
    vacuumed = 0
    if freelist > 0:
        to_reclaim = min(freelist, max(1, int(max_vacuum_pages)))
        vac_sql = f"PRAGMA incremental_vacuum({to_reclaim});"
        conn.execute(vac_sql)
        vacuumed = to_reclaim

    return CheckpointResult(
        mode_used=mode_used,
        busy=busy,
        log_frames=log_frames,
        checkpointed_frames=ckpt_frames,
        wal_bytes_before=wal_before,
        wal_bytes_after=wal_file_size(db_path),
        vacuumed_pages=vacuumed,
    )


def op_mark_promoted(conn: sqlite3.Connection, payload: dict[str, Any]) -> int:
    fact_ids: list[int] = payload["fact_ids"]
    if not fact_ids:
        return 0
    conn.execute("BEGIN IMMEDIATE;")
    cur = conn.execute(_MARK_PROMOTED_SQL, (payload["promoted_ts"], json.dumps(fact_ids)))
    conn.execute("COMMIT;")
    return cur.rowcount


def op_delete_fact(conn: sqlite3.Connection, payload: Any) -> bool:
    fact_id = int(payload)
    conn.execute("BEGIN IMMEDIATE;")
    conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact_id,))
    cur = conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
    conn.execute("COMMIT;")
    return cur.rowcount > 0


def op_touch_accessed(conn: sqlite3.Connection, payload: dict[str, Any]) -> int:
    fact_ids: list[int] = payload["fact_ids"]
    if not fact_ids:
        return 0
    conn.execute("BEGIN IMMEDIATE;")
    cur = conn.execute(_TOUCH_ACCESSED_SQL, (payload["now_ts"], json.dumps(fact_ids)))
    conn.execute("COMMIT;")
    return cur.rowcount


def op_record_dream_run(conn: sqlite3.Connection, payload: dict[str, Any]) -> int:
    conn.execute("BEGIN IMMEDIATE;")
    cur = conn.execute(
        _RECORD_DREAM_SQL,
        (
            payload["started_ts"],
            payload["finished_ts"],
            payload["light_examined"],
            payload["rem_clusters"],
            payload["deep_promoted"],
            payload["skipped_untrusted"],
            payload["skipped_system"],
            payload["skipped_duplicates"],
        ),
    )
    conn.execute("COMMIT;")
    return int(cur.lastrowid)
