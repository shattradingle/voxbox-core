"""Single-writer SQLite thread/queue with micro-batch group commits and WAL checkpoints."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import queue
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from voxbox.memory.models import CheckpointResult, FactRecord, StoreConfig
from voxbox.memory.scanner import TRUST_AUTO, TRUST_UNTRUSTED, InjectionScanner
from voxbox.memory.vec_worker import VecWorkerClient
from voxbox.memory.wal import (
    init_writer_conn,
    op_delete_fact,
    op_mark_promoted,
    op_record_dream_run,
    op_touch_accessed,
    read_pragma,
    run_checkpoint,
    wal_file_size,
)

_WRITER_ERRORS = (sqlite3.Error, ValueError, TypeError, RuntimeError, OSError, KeyError)

_INSERT_FACT_SQL = """
INSERT INTO facts(
    text, source, origin_class, trust, quarantined, quarantine_reasons,
    category, tags, metadata, content_hash,
    created_ts, updated_ts, accessed_ts, access_count, importance, promoted
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 0)
"""


def _fail_futures(futs: Sequence[concurrent.futures.Future[Any]], exc: BaseException) -> None:
    for fut in futs:
        if not fut.done():
            fut.set_exception(exc)


def _prepare_fact_item(
    scanner: InjectionScanner, vec_worker: VecWorkerClient, payload: dict[str, Any]
) -> tuple[dict[str, Any], bytes]:
    scan = scanner.scan(payload["text"], source=payload["source"])
    trust = scan.trust
    quarantined = scan.quarantined
    reasons = list(scan.reasons)
    if payload["trust_override"] == TRUST_UNTRUSTED and trust == TRUST_AUTO:
        trust = TRUST_UNTRUSTED
        quarantined = True
        reasons.append("trust_override:untrusted")
    vec = vec_worker.embed(payload["text"])
    return (
        {
            "text": payload["text"],
            "source": scan.source,
            "origin_class": scan.origin_class,
            "trust": trust,
            "quarantined": quarantined,
            "quarantine_reasons": tuple(reasons),
            "category": payload["category"],
            "tags": tuple(payload["tags"]),
            "metadata": dict(payload["metadata"]),
            "content_hash": scan.content_hash,
            "now_ts": payload["now_ts"],
            "importance": payload["importance"],
        },
        vec.tobytes(),
    )


def _insert_fact_row(
    conn: sqlite3.Connection, item: dict[str, Any], vec_bytes: bytes
) -> FactRecord:
    ts = item["now_ts"]
    cur = conn.execute(
        _INSERT_FACT_SQL,
        (
            item["text"],
            item["source"],
            item["origin_class"],
            item["trust"],
            1 if item["quarantined"] else 0,
            json.dumps(list(item["quarantine_reasons"])),
            item["category"],
            json.dumps(list(item["tags"])),
            json.dumps(item["metadata"]),
            item["content_hash"],
            ts,
            ts,
            ts,
            item["importance"],
        ),
    )
    fact_id = int(cur.lastrowid)
    conn.execute("INSERT INTO facts_vec(fact_id, embedding) VALUES (?, ?)", (fact_id, vec_bytes))
    return FactRecord(
        id=fact_id,
        text=item["text"],
        source=item["source"],
        origin_class=item["origin_class"],
        trust=item["trust"],
        quarantined=item["quarantined"],
        quarantine_reasons=item["quarantine_reasons"],
        category=item["category"],
        tags=item["tags"],
        metadata=item["metadata"],
        content_hash=item["content_hash"],
        created_ts=ts,
        updated_ts=ts,
        accessed_ts=ts,
        access_count=0,
        importance=item["importance"],
        promoted=False,
        promoted_ts=None,
    )


class SingleWriterEngine:
    """Dedicated single-writer SQLite thread with micro-batch group commits and WAL checkpoints."""

    def __init__(
        self,
        db_path: Path,
        config: StoreConfig,
        scanner: InjectionScanner,
        vec_worker: VecWorkerClient,
    ) -> None:
        self.db_path = db_path
        self.config = config
        self.scanner = scanner
        self.vec_worker = vec_worker
        self._write_q: queue.Queue[tuple[str, Any, concurrent.futures.Future[Any]] | None] = (
            queue.Queue()
        )
        self._closed = False
        self._metrics_lock = threading.Lock()
        self.checkpoint_count = 0
        self._ready_evt = threading.Event()
        self._init_error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._loop, name="voxbox-memory-writer", daemon=True
        )
        self._thread.start()
        self._ready_evt.wait()
        if self._init_error is not None:
            raise self._init_error

    def submit(self, op: str, payload: Any) -> concurrent.futures.Future[Any]:
        if self._closed:
            raise RuntimeError("MemoryStore is closed")
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._write_q.put((op, payload, fut))
        return fut

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._write_q.put(None)
        self._thread.join(timeout=10.0)

    def _checkpoint(self, conn: sqlite3.Connection) -> CheckpointResult:
        res = run_checkpoint(conn, self.db_path, max_vacuum_pages=self.config.max_vacuum_pages)
        with self._metrics_lock:
            self.checkpoint_count += 1
        return res

    def _insert_batch(
        self,
        conn: sqlite3.Connection,
        batch: list[tuple[dict[str, Any], concurrent.futures.Future[Any]]],
    ) -> None:
        prepared: list[tuple[dict[str, Any], bytes, concurrent.futures.Future[Any]]] = []
        for payload, fut in batch:
            try:
                item, vec_bytes = _prepare_fact_item(self.scanner, self.vec_worker, payload)
                prepared.append((item, vec_bytes, fut))
            except _WRITER_ERRORS as exc:
                _fail_futures((fut,), exc)

        if not prepared:
            return

        results: list[tuple[concurrent.futures.Future[Any], FactRecord]] = []
        try:
            conn.execute("BEGIN IMMEDIATE;")
            for item, vec_bytes, fut in prepared:
                results.append((fut, _insert_fact_row(conn, item, vec_bytes)))
            conn.execute("COMMIT;")
        except _WRITER_ERRORS as exc:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK;")
            _fail_futures([fut for _, _, fut in prepared], exc)
            return

        for fut, record in results:
            if not fut.done():
                fut.set_result(record)

    def _handle_op(
        self,
        conn: sqlite3.Connection,
        op: str,
        payload: Any,
        fut: concurrent.futures.Future[Any],
    ) -> None:
        handlers = {
            "checkpoint": lambda c, _p: self._checkpoint(c),
            "mark_promoted": op_mark_promoted,
            "delete_fact": op_delete_fact,
            "touch_accessed": op_touch_accessed,
            "get_pragma": lambda c, p: read_pragma(c, str(p)),
            "record_dream_run": op_record_dream_run,
        }
        handler = handlers.get(op)
        if handler is None:
            fut.set_exception(ValueError(f"Unknown writer op: {op!r}"))
            return
        try:
            fut.set_result(handler(conn, payload))
        except _WRITER_ERRORS as exc:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK;")
            _fail_futures((fut,), exc)

    def _drain_batch(
        self,
        first_payload: dict[str, Any],
        first_fut: concurrent.futures.Future[Any],
    ) -> tuple[
        list[tuple[dict[str, Any], concurrent.futures.Future[Any]]],
        tuple[str, Any, concurrent.futures.Future[Any]] | None,
        bool,
    ]:
        batch = [(first_payload, first_fut)]
        while len(batch) < 64:
            try:
                nxt = self._write_q.get_nowait()
            except queue.Empty:
                return batch, None, False
            if nxt is None:
                return batch, None, True
            if nxt[0] != "write_fact":
                return batch, nxt, False
            batch.append((nxt[1], nxt[2]))
        return batch, None, False

    def _loop(self) -> None:
        try:
            conn = init_writer_conn(
                self.db_path,
                wal_journal_limit_bytes=self.config.wal_journal_limit_bytes,
                embed_dim=self.config.embed_dim,
            )
        except _WRITER_ERRORS as exc:
            self._init_error = exc
            self._ready_evt.set()
            return

        self._ready_evt.set()
        writes_since_ckpt = 0
        try:
            while True:
                item = self._write_q.get()
                if item is None:
                    break
                op, payload, fut = item
                if op != "write_fact":
                    self._handle_op(conn, op, payload, fut)
                    if op == "checkpoint":
                        writes_since_ckpt = 0
                    continue
                batch, deferred, should_stop = self._drain_batch(payload, fut)
                self._insert_batch(conn, batch)
                writes_since_ckpt += len(batch)
                if (
                    writes_since_ckpt >= self.config.checkpoint_interval_writes
                    or wal_file_size(self.db_path) >= self.config.wal_soft_limit_bytes
                ):
                    self._checkpoint(conn)
                    writes_since_ckpt = 0
                if deferred is not None:
                    self._handle_op(conn, deferred[0], deferred[1], deferred[2])
                    if deferred[0] == "checkpoint":
                        writes_since_ckpt = 0
                if should_stop:
                    break
        finally:
            with contextlib.suppress(sqlite3.Error):
                self._checkpoint(conn)
            conn.close()
