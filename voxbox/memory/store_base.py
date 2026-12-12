"""Lifecycle, reader pool, and persistence helpers shared by MemoryStore."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from voxbox.memory.models import CheckpointResult, FactRecord, row_to_fact
from voxbox.memory.vec_worker import VecWorkerClient
from voxbox.memory.wal import open_reader_conn
from voxbox.memory.writer import SingleWriterEngine


class MemoryStoreBase:
    """Lifecycle, reader pool, and persistence helpers shared by MemoryStore."""

    db_path: Path
    _writer: SingleWriterEngine
    _reader_local: threading.local
    _readers_lock: threading.Lock
    _reader_conns: list[sqlite3.Connection]
    _owns_vec_worker: bool
    vec_worker: VecWorkerClient

    def _get_reader_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._reader_local, "conn", None)
        if conn is not None:
            return conn
        conn = open_reader_conn(self.db_path)
        self._reader_local.conn = conn
        with self._readers_lock:
            self._reader_conns.append(conn)
        return conn

    def checkpoint(self) -> CheckpointResult:
        """Execute TRUNCATE -> PASSIVE WAL checkpoint + bounded incremental_vacuum."""
        return self._writer.submit("checkpoint", None).result()

    def get_pragma(self, name: str) -> Any:
        """Read an allowlisted SQLite PRAGMA from the writer connection."""
        return self._writer.submit("get_pragma", name).result()

    def delete_fact(self, fact_id: int) -> bool:
        """Delete a fact and its vector entry via the single writer queue."""
        return bool(self._writer.submit("delete_fact", fact_id).result())

    def mark_facts_promoted(
        self, fact_ids: Sequence[int], *, promoted_ts: float | None = None
    ) -> int:
        """Mark facts as promoted to MEMORY.md via the single writer queue."""
        ts = promoted_ts if promoted_ts is not None else time.time()
        return int(
            self._writer.submit(
                "mark_promoted", {"fact_ids": list(fact_ids), "promoted_ts": ts}
            ).result()
        )

    def record_dream_run(self, stats: dict[str, Any]) -> int:
        """Persist a Dreaming audit row via the single writer queue."""
        return int(self._writer.submit("record_dream_run", stats).result())

    def count_facts(self, *, include_quarantined: bool = True) -> int:
        conn = self._get_reader_conn()
        sql = (
            "SELECT COUNT(*) FROM facts;"
            if include_quarantined
            else "SELECT COUNT(*) FROM facts WHERE quarantined = 0;"
        )
        return int(conn.execute(sql).fetchone()[0])

    def list_unpromoted_facts(
        self, *, limit: int = 500, since_ts: float | None = None
    ) -> list[FactRecord]:
        """List unpromoted facts for Dreaming consolidation (including quarantined for audit)."""
        conn = self._get_reader_conn()
        if since_ts is not None:
            rows = conn.execute(
                "SELECT * FROM facts WHERE promoted = 0 AND updated_ts >= ? "
                "ORDER BY updated_ts DESC LIMIT ?",
                (since_ts, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM facts WHERE promoted = 0 ORDER BY updated_ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [row_to_fact(r) for r in rows]

    def close(self) -> None:
        self._writer.shutdown()
        with self._readers_lock:
            for conn in self._reader_conns:
                with contextlib.suppress(sqlite3.Error):
                    conn.close()
            self._reader_conns.clear()
        if self._owns_vec_worker:
            self.vec_worker.close()
