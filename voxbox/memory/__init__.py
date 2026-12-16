"""Voxbox memory engine: SQLite FTS5 + subprocess sqlite-vec, quarantine, and dreaming."""

from __future__ import annotations

from voxbox.memory.dreaming import (
    DreamConfig,
    DreamingConsolidator,
    DreamingEngine,
    DreamReport,
)
from voxbox.memory.files import (
    CANONICAL_MEMORY_FILES,
    LIFE_NOW_BUCKETS,
    LifeNowEntry,
    LifeNowModel,
    LoadedMemoryFile,
    MarkdownMemoryLoader,
    MemoryFileSecurityError,
    MemoryFileStore,
)
from voxbox.memory.scanner import (
    TRUST_AUTO,
    TRUST_UNTRUSTED,
    InjectionScanner,
    ScanResult,
)
from voxbox.memory.store import (
    CheckpointResult,
    FactRecord,
    MemoryHit,
    MemoryStore,
)
from voxbox.memory.vec_worker import (
    DEFAULT_EMBED_DIM,
    DEFAULT_VEC_TIMEOUT_S,
    HashEmbedder,
    OnnxEmbedder,
    SubprocessVecWorker,
    VecHit,
    VecWorkerClient,
    VecWorkerError,
    VecWorkerTimeoutError,
)

__all__ = [
    "CANONICAL_MEMORY_FILES",
    "DEFAULT_EMBED_DIM",
    "DEFAULT_VEC_TIMEOUT_S",
    "LIFE_NOW_BUCKETS",
    "TRUST_AUTO",
    "TRUST_UNTRUSTED",
    "CheckpointResult",
    "DreamConfig",
    "DreamReport",
    "DreamingConsolidator",
    "DreamingEngine",
    "FactRecord",
    "HashEmbedder",
    "InjectionScanner",
    "LifeNowEntry",
    "LifeNowModel",
    "LoadedMemoryFile",
    "MarkdownMemoryLoader",
    "MemoryFileSecurityError",
    "MemoryFileStore",
    "MemoryHit",
    "MemoryStore",
    "OnnxEmbedder",
    "ScanResult",
    "SubprocessVecWorker",
    "VecHit",
    "VecWorkerClient",
    "VecWorkerError",
    "VecWorkerTimeoutError",
]
