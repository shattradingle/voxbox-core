"""Single-writer SQLite memory store with FTS5, subprocess sqlite-vec, RRF/decay/MMR, and WAL control."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from voxbox.memory.embedders import HashEmbedder
from voxbox.memory.models import (
    DEFAULT_CHECKPOINT_INTERVAL_WRITES,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_MAX_VACUUM_PAGES,
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RRF_K,
    DEFAULT_WAL_JOURNAL_LIMIT_BYTES,
    DEFAULT_WAL_SOFT_LIMIT_BYTES,
    CheckpointResult,
    FactRecord,
    MemoryHit,
    StoreConfig,
    build_write_payload,
)
from voxbox.memory.ranking import (
    SearchOptions,
    fetch_facts_by_ids,
    fetch_fts_candidates,
    fuse_and_rank,
)
from voxbox.memory.scanner import InjectionScanner
from voxbox.memory.store_base import MemoryStoreBase
from voxbox.memory.vec_worker import VecHit, VecWorkerClient, VecWorkerError
from voxbox.memory.writer import SingleWriterEngine


class MemoryStore(MemoryStoreBase):
    """Single-writer SQLite FTS5 + subprocess sqlite-vec memory engine."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        config: StoreConfig | None = None,
        scanner: InjectionScanner | None = None,
        vec_worker: VecWorkerClient | None = None,
        embed_model_dir: Path | str | None = None,
        **options: Any,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = StoreConfig.from_kwargs(config, options)
        self.scanner = scanner or InjectionScanner()
        self.wal_journal_limit_bytes = self.config.wal_journal_limit_bytes
        self.vec_timeout_s = self.config.vec_timeout_s

        self._owns_vec_worker = vec_worker is None
        self.vec_worker = vec_worker or VecWorkerClient(
            timeout_s=self.config.vec_timeout_s,
            dim=self.config.embed_dim,
            embed_model_dir=embed_model_dir,
        )
        self._mmr_embedder = HashEmbedder(dim=128)
        self._reader_local = threading.local()
        self._readers_lock = threading.Lock()
        self._reader_conns = []
        self._metrics_lock = threading.Lock()
        self.vec_fallback_count = 0
        self._writer = SingleWriterEngine(
            self.db_path, self.config, self.scanner, self.vec_worker
        )

    @property
    def checkpoint_count(self) -> int:
        return self._writer.checkpoint_count

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def write_fact(self, text: str, *, source: str = "user", **kwargs: Any) -> FactRecord:
        """Scan and persist a fact through the single writer queue."""
        payload = build_write_payload(text, source=source, **kwargs)
        return self._writer.submit("write_fact", payload).result()

    async def awrite_fact(self, text: str, *, source: str = "user", **kwargs: Any) -> FactRecord:
        """Non-blocking async write through the single writer queue."""
        payload = build_write_payload(text, source=source, **kwargs)
        return await asyncio.wrap_future(self._writer.submit("write_fact", payload))

    def search(
        self,
        query: str,
        limit: int = 6,
        now_ts: float | None = None,
        **options: Any,
    ) -> list[MemoryHit]:
        """Hybrid FTS5 + subprocess sqlite-vec search merged via RRF (k=60) + decay + MMR."""
        if limit <= 0 or not query.strip():
            return []

        opts = SearchOptions.from_kwargs(options)
        now = now_ts if now_ts is not None else time.time()
        candidate_k = max(limit * 4, 24)
        conn = self._get_reader_conn()

        fts_ids = fetch_fts_candidates(
            conn, query, candidate_k, include_quarantined=opts.include_quarantined
        )
        vec_hits, vec_fallback = self._vec_candidates(query, candidate_k, opts)

        all_ids = list(dict.fromkeys([*fts_ids, *(vh.fact_id for vh in vec_hits)]))
        if not all_ids:
            return []

        facts_by_id = fetch_facts_by_ids(
            conn, all_ids, include_quarantined=opts.include_quarantined
        )
        return fuse_and_rank(
            facts_by_id,
            fts_ids,
            vec_hits,
            now_ts=now,
            limit=limit,
            options=opts,
            vec_fallback=vec_fallback,
            sim_embedder=self._mmr_embedder,
        )

    def _vec_candidates(
        self, query: str, candidate_k: int, opts: SearchOptions
    ) -> tuple[list[VecHit], bool]:
        try:
            hits = self.vec_worker.search(
                self.db_path,
                query,
                k=candidate_k,
                timeout_s=opts.vec_timeout_s,
                _debug_delay_s=opts.debug_vec_delay_s,
            )
            return hits, False
        except (VecWorkerError, TimeoutError):
            with self._metrics_lock:
                self.vec_fallback_count += 1
            return [], True

    async def asearch(
        self,
        query: str,
        limit: int = 6,
        now_ts: float | None = None,
        **options: Any,
    ) -> list[MemoryHit]:
        """Non-blocking async wrapper for MemoryStore.search()."""
        return await asyncio.to_thread(self.search, query, limit, now_ts, **options)

    async def acheckpoint(self) -> CheckpointResult:
        """Non-blocking async WAL checkpoint."""
        return await asyncio.wrap_future(self._writer.submit("checkpoint", None))

    async def aget_pragma(self, name: str) -> Any:
        """Non-blocking async read of an allowlisted SQLite PRAGMA."""
        return await asyncio.wrap_future(self._writer.submit("get_pragma", name))

    async def aclose(self) -> None:
        """Non-blocking async shutdown."""
        await asyncio.to_thread(self.close)


__all__ = [
    "DEFAULT_CHECKPOINT_INTERVAL_WRITES",
    "DEFAULT_HALF_LIFE_DAYS",
    "DEFAULT_MAX_VACUUM_PAGES",
    "DEFAULT_MMR_LAMBDA",
    "DEFAULT_RRF_K",
    "DEFAULT_WAL_JOURNAL_LIMIT_BYTES",
    "DEFAULT_WAL_SOFT_LIMIT_BYTES",
    "CheckpointResult",
    "FactRecord",
    "MemoryHit",
    "MemoryStore",
    "StoreConfig",
]
