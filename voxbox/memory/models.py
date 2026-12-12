"""Data models, configuration, and row mappers for the SQLite memory engine."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from voxbox.memory.embedders import DEFAULT_EMBED_DIM

DEFAULT_WAL_JOURNAL_LIMIT_BYTES = 64 * 1024 * 1024  # 64 MiB
DEFAULT_RRF_K = 60
DEFAULT_HALF_LIFE_DAYS = 30.0
DEFAULT_MMR_LAMBDA = 0.7
DEFAULT_CHECKPOINT_INTERVAL_WRITES = 250
DEFAULT_WAL_SOFT_LIMIT_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_VACUUM_PAGES = 64


@dataclass(frozen=True, slots=True)
class StoreConfig:
    """Tuning parameters for MemoryStore WAL, vacuuming, and vector indexing."""

    embed_dim: int = DEFAULT_EMBED_DIM
    vec_timeout_s: float = 30.0
    wal_journal_limit_bytes: int = DEFAULT_WAL_JOURNAL_LIMIT_BYTES
    checkpoint_interval_writes: int = DEFAULT_CHECKPOINT_INTERVAL_WRITES
    wal_soft_limit_bytes: int = DEFAULT_WAL_SOFT_LIMIT_BYTES
    max_vacuum_pages: int = DEFAULT_MAX_VACUUM_PAGES

    @classmethod
    def from_kwargs(cls, base: StoreConfig | None, kwargs: dict[str, Any]) -> StoreConfig:
        valid = {
            "embed_dim",
            "vec_timeout_s",
            "wal_journal_limit_bytes",
            "checkpoint_interval_writes",
            "wal_soft_limit_bytes",
            "max_vacuum_pages",
        }
        unknown = set(kwargs) - valid
        if unknown:
            raise TypeError(f"Unexpected MemoryStore options: {sorted(unknown)}")
        ref = base or cls()
        return cls(
            embed_dim=int(kwargs.get("embed_dim", ref.embed_dim)),
            vec_timeout_s=float(kwargs.get("vec_timeout_s", ref.vec_timeout_s)),
            wal_journal_limit_bytes=int(
                kwargs.get("wal_journal_limit_bytes", ref.wal_journal_limit_bytes)
            ),
            checkpoint_interval_writes=max(
                1, int(kwargs.get("checkpoint_interval_writes", ref.checkpoint_interval_writes))
            ),
            wal_soft_limit_bytes=max(
                1024 * 1024, int(kwargs.get("wal_soft_limit_bytes", ref.wal_soft_limit_bytes))
            ),
            max_vacuum_pages=max(1, int(kwargs.get("max_vacuum_pages", ref.max_vacuum_pages))),
        )


@dataclass(frozen=True, slots=True)
class FactRecord:
    """Persisted fact row in SQLite memory."""

    id: int
    text: str
    source: str
    origin_class: str
    trust: str
    quarantined: bool
    quarantine_reasons: tuple[str, ...]
    category: str
    tags: tuple[str, ...]
    metadata: dict[str, Any]
    content_hash: str
    created_ts: float
    updated_ts: float
    accessed_ts: float
    access_count: int
    importance: float
    promoted: bool
    promoted_ts: float | None


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """Ranked search hit returned by MemoryStore.search()."""

    fact_id: int
    text: str
    score: float
    rrf_score: float
    decay_factor: float
    source: str
    trust: str
    category: str
    created_ts: float
    updated_ts: float
    fts_rank: int | None
    vec_rank: int | None
    vec_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "text": self.text,
            "score": self.score,
            "rrf_score": self.rrf_score,
            "decay_factor": self.decay_factor,
            "source": self.source,
            "trust": self.trust,
            "category": self.category,
            "created_ts": self.created_ts,
            "updated_ts": self.updated_ts,
            "fts_rank": self.fts_rank,
            "vec_rank": self.vec_rank,
            "vec_fallback": self.vec_fallback,
        }

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc


@dataclass(frozen=True, slots=True)
class CheckpointResult:
    """Outcome of a WAL checkpoint + bounded incremental_vacuum cycle."""

    mode_used: str
    busy: int
    log_frames: int
    checkpointed_frames: int
    wal_bytes_before: int
    wal_bytes_after: int
    vacuumed_pages: int


def row_to_fact(row: sqlite3.Row) -> FactRecord:
    """Convert a sqlite3.Row from the facts table into a FactRecord."""
    return FactRecord(
        id=int(row["id"]),
        text=str(row["text"]),
        source=str(row["source"]),
        origin_class=str(row["origin_class"]),
        trust=str(row["trust"]),
        quarantined=bool(row["quarantined"]),
        quarantine_reasons=tuple(json.loads(row["quarantine_reasons"] or "[]")),
        category=str(row["category"]),
        tags=tuple(json.loads(row["tags"] or "[]")),
        metadata=dict(json.loads(row["metadata"] or "{}")),
        content_hash=str(row["content_hash"]),
        created_ts=float(row["created_ts"]),
        updated_ts=float(row["updated_ts"]),
        accessed_ts=float(row["accessed_ts"]),
        access_count=int(row["access_count"]),
        importance=float(row["importance"]),
        promoted=bool(row["promoted"]),
        promoted_ts=float(row["promoted_ts"]) if row["promoted_ts"] is not None else None,
    )


def build_write_payload(
    text: str,
    *,
    source: str = "user",
    category: str = "fact",
    tags: Sequence[str] | None = None,
    importance: float = 0.5,
    metadata: dict[str, Any] | None = None,
    now_ts: float | None = None,
    created_ts: float | None = None,
    trust_override: str | None = None,
) -> dict[str, Any]:
    """Validate and normalize write_fact keyword arguments for the writer queue."""
    ts = now_ts if now_ts is not None else (created_ts if created_ts is not None else time.time())
    return {
        "text": text,
        "source": source,
        "category": category,
        "tags": list(tags) if tags is not None else [],
        "importance": max(0.0, min(1.0, float(importance))),
        "metadata": dict(metadata) if metadata is not None else {},
        "now_ts": float(ts),
        "trust_override": trust_override,
    }
