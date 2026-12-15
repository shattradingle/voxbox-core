"""Reliability diagnostics: local SQLite traces per voice turn, failure reports, latency stats."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from voxbox.diagnostics_flags import DiagnosticsFlags
from voxbox.diagnostics_queries import DiagnosticsQueries
from voxbox.diagnostics_report import DiagnosticsReports
from voxbox.diagnostics_trace import ToolAttempt as ToolAttempt
from voxbox.diagnostics_trace import TurnTrace
from voxbox.diagnostics_util import CHAIN_STAGES as CHAIN_STAGES
from voxbox.diagnostics_util import DEFAULT_MAX_AUDIO_ROWS as DEFAULT_MAX_AUDIO_ROWS
from voxbox.diagnostics_util import DEFAULT_MAX_DAYS as DEFAULT_MAX_DAYS
from voxbox.diagnostics_util import DEFAULT_MAX_ROWS as DEFAULT_MAX_ROWS
from voxbox.diagnostics_util import MAX_ARGS_CHARS as MAX_ARGS_CHARS
from voxbox.diagnostics_util import MAX_CONTEXT_CHARS as MAX_CONTEXT_CHARS
from voxbox.diagnostics_util import MAX_ERROR_CHARS as MAX_ERROR_CHARS
from voxbox.diagnostics_util import MAX_SPOKE_CHARS as MAX_SPOKE_CHARS
from voxbox.diagnostics_util import MAX_TRANSCRIPT_CHARS as MAX_TRANSCRIPT_CHARS
from voxbox.diagnostics_util import STAGES as STAGES
from voxbox.diagnostics_util import _as_ms, _clamp, _redact_text
from voxbox.diagnostics_util import checkpoint_and_close
from voxbox.diagnostics_util import redact_obj as redact_obj
from voxbox.sqlite_util import connect_local

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS interaction_traces (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL DEFAULT '',
    started_at REAL NOT NULL,
    ended_at REAL,
    transcript TEXT NOT NULL DEFAULT '',
    stt_confidence REAL,
    normalized_intent TEXT NOT NULL DEFAULT '',
    context_retrieved TEXT NOT NULL DEFAULT '',
    tool_attempts_json TEXT NOT NULL DEFAULT '[]',
    timings_json TEXT NOT NULL DEFAULT '{}',
    outcome TEXT NOT NULL DEFAULT 'unknown',
    error TEXT NOT NULL DEFAULT '',
    failure_reason TEXT NOT NULL DEFAULT '',
    spoke_text TEXT NOT NULL DEFAULT '',
    tier TEXT NOT NULL DEFAULT '',
    flagged INTEGER NOT NULL DEFAULT 0,
    flag_note TEXT NOT NULL DEFAULT '',
    fixed_note TEXT NOT NULL DEFAULT '',
    fixed_at REAL,
    audio_b64 TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_started ON interaction_traces(started_at);
CREATE INDEX IF NOT EXISTS idx_traces_flagged ON interaction_traces(flagged, started_at);
"""


class DiagnosticsStore(DiagnosticsQueries, DiagnosticsFlags, DiagnosticsReports):
    """SQLite-backed local diagnostics store with WAL, redaction, and retention caps."""

    def __init__(
        self,
        path: Path | str,
        *,
        max_rows: int = DEFAULT_MAX_ROWS,
        max_days: float = DEFAULT_MAX_DAYS,
        retain_raw_audio: bool = False,
        max_audio_rows: int = DEFAULT_MAX_AUDIO_ROWS,
        auto_prune: bool = True,
        now_fn: Any = time.time,
    ) -> None:
        self.max_rows = max(0, int(max_rows))
        self.max_days = max(0.0, float(max_days))
        self.retain_raw_audio = bool(retain_raw_audio)
        self.max_audio_rows = max(0, int(max_audio_rows))
        self.auto_prune = bool(auto_prune)
        self._now_fn = now_fn
        self._lock = threading.RLock()
        self._closed = False
        self.db_path = _resolve_path(path)
        self._conn = connect_local(self.db_path)
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA_SQL)

    # --- lifecycle ---

    def __enter__(self) -> DiagnosticsStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            checkpoint_and_close(self._conn)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Diagnostics store is closed")

    def start_trace(
        self,
        session_id: str = "",
        *,
        transcript: str = "",
        stt_confidence: float | None = None,
        started_at: float | None = None,
    ) -> TurnTrace:
        trace = TurnTrace(
            store=self,
            session_id=str(session_id or ""),
            started_at=float(self._now_fn() if started_at is None else started_at),
        )
        if transcript:
            trace.set_transcript(transcript, stt_confidence)
        return trace

    # --- persistence ---

    def _persist(self, trace: TurnTrace, *, ended_at: float | None = None) -> None:
        self._ensure_open()
        tool_attempts = [attempt.to_dict() for attempt in trace.tool_attempts]
        timings = {
            name: value
            for name, raw in trace.timings.items()
            if name in STAGES and (value := _as_ms(raw)) is not None
        }
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO interaction_traces(
                    turn_id, session_id, started_at, ended_at, transcript, stt_confidence,
                    normalized_intent, context_retrieved, tool_attempts_json, timings_json,
                    outcome, error, failure_reason, spoke_text, tier
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.turn_id,
                    _clamp(_redact_text(trace.session_id), 200),
                    float(trace.started_at),
                    float(self._now_fn() if ended_at is None else ended_at),
                    _clamp(_redact_text(trace.transcript), MAX_TRANSCRIPT_CHARS),
                    trace.stt_confidence,
                    _clamp(_redact_text(trace.normalized_intent), 200),
                    _clamp(_redact_text(trace.context_retrieved), MAX_CONTEXT_CHARS),
                    _clamp(json.dumps(tool_attempts), MAX_ARGS_CHARS * 4),
                    json.dumps(timings),
                    _clamp(_redact_text(trace.outcome), 40),
                    _clamp(_redact_text(trace.error), MAX_ERROR_CHARS),
                    _clamp(_redact_text(trace.failure_reason), MAX_ERROR_CHARS),
                    _clamp(_redact_text(trace.spoke_text), MAX_SPOKE_CHARS),
                    _clamp(_redact_text(trace.tier), 40),
                ),
            )
        if self.auto_prune:
            self.prune()


def _resolve_path(path: Path | str) -> Path:
    if isinstance(path, str) and path == ":memory:":
        return Path(":memory:")
    resolved = Path(path)
    if resolved.exists() and resolved.is_dir():
        resolved = resolved / "diagnostics.db"
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


# --- module-level default store (integration convenience) ---

_default_lock = threading.Lock()
_default_store: DiagnosticsStore | None = None


def default_store() -> DiagnosticsStore:
    """Lazily create the process-wide store (override path with VOXBOX_DIAGNOSTICS_DB)."""
    global _default_store
    with _default_lock:
        if _default_store is None:
            override = os.environ.get("VOXBOX_DIAGNOSTICS_DB")
            path = Path(override) if override else Path.home() / ".local/share/voxbox/diagnostics.db"
            _default_store = DiagnosticsStore(path)
        return _default_store


def start_trace(
    session_id: str = "",
    *,
    transcript: str = "",
    stt_confidence: float | None = None,
    started_at: float | None = None,
) -> TurnTrace:
    return default_store().start_trace(
        session_id,
        transcript=transcript,
        stt_confidence=stt_confidence,
        started_at=started_at,
    )


def recent(n: int = 20) -> list[dict[str, Any]]:
    return default_store().recent(n)


def get(turn_id: str) -> dict[str, Any] | None:
    return default_store().get(turn_id)


def flag(turn_id: str, note: str = "") -> bool:
    return default_store().flag(turn_id, note)


def flag_last(note: str = "") -> str | None:
    return default_store().flag_last(note)


def mark_fixed(turn_id: str, note: str = "") -> bool:
    return default_store().mark_fixed(turn_id, note)


def failure_report(turn_id: str, fmt: str = "dict") -> Any:
    return default_store().failure_report(turn_id, fmt=fmt)


def latency_summary(window_n: int = 50) -> dict[str, Any]:
    return default_store().latency_summary(window_n)


def prune(*, max_rows: int | None = None, max_days: float | None = None) -> int:
    return default_store().prune(max_rows=max_rows, max_days=max_days)
