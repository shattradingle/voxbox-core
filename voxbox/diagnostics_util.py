"""Shared diagnostics constants, redaction helpers and numeric coercions."""

from __future__ import annotations

import contextlib
import math
import sqlite3
import time
from typing import Any

from voxbox.brain.speech_gate import redact_secrets

# End-to-end stage names in chain order. total_ms may be supplied explicitly or derived.
STAGES: tuple[str, ...] = (
    "vad_end_ms",
    "stt_ms",
    "route_ms",
    "tool_ms",
    "llm_ttft_ms",
    "tts_first_audio_ms",
    "playback_start_ms",
    "total_ms",
)
CHAIN_STAGES: tuple[str, ...] = STAGES[:-1]

DEFAULT_MAX_ROWS = 500
DEFAULT_MAX_DAYS = 14.0
DEFAULT_MAX_AUDIO_ROWS = 5
MAX_CONTEXT_CHARS = 600
MAX_TRANSCRIPT_CHARS = 2_000
MAX_SPOKE_CHARS = 1_000
MAX_ERROR_CHARS = 1_000
MAX_ARGS_CHARS = 2_000


def checkpoint_and_close(conn: sqlite3.Connection) -> None:
    """Flush the WAL and release one local diagnostics connection."""
    with contextlib.suppress(sqlite3.Error):
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()


def _redact_text(value: Any) -> str:
    return redact_secrets(str(value))[0]


def redact_obj(value: Any) -> Any:
    """Recursively redact secrets from strings inside JSON-like values."""
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        return {_redact_text(k): redact_obj(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_obj(v) for v in value]
    return value


def _clamp(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def _as_ms(value: Any) -> float | None:
    """Tolerant numeric ms coercion; malformed/missing values are ignored."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        ms = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ms) or ms < 0:
        return None
    return ms


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def _iso(ts: Any) -> str | None:
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(ts)))
    except (TypeError, ValueError, OverflowError, OSError):
        return None
