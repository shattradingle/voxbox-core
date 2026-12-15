"""SQLite-backed conversation threads for multi-subject continuity.

One active thread per subject instead of a single rolling context: switching
subjects does not destroy the previous one, "back to the performance thing"
pops the stored active stack, and every mutable field is persisted so a
desktop/vault handoff can be generated later.

Raw audio is never stored unless explicitly opted in (``retain_raw_audio=True``)
and the thread's retention is ``dictation``.
"""

from __future__ import annotations

from voxbox.brain.threads_handoff import ThreadsHandoff
from voxbox.brain.threads_lifecycle import ThreadsLifecycle
from voxbox.brain.threads_model import (
    DEFAULT_MAX_MESSAGES,
    DEFAULT_TTL_SECONDS,
    DURABLE_KINDS,
    RETENTIONS,
    STATUSES,
)
from voxbox.brain.threads_store import ThreadsStore
from voxbox.brain.threads_transcript import ThreadsTranscript


class Threads(ThreadsStore, ThreadsLifecycle, ThreadsTranscript, ThreadsHandoff):
    """Persistent, multi-thread conversation store."""


__all__ = [
    "DEFAULT_MAX_MESSAGES",
    "DEFAULT_TTL_SECONDS",
    "DURABLE_KINDS",
    "RETENTIONS",
    "STATUSES",
    "Threads",
]
