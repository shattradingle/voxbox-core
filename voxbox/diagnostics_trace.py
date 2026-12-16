"""Trace builders recorded per voice turn, persisted by the diagnostics store."""

from __future__ import annotations

import contextlib
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from voxbox.diagnostics_util import (
    MAX_ERROR_CHARS,
    STAGES,
    _as_ms,
    _clamp,
    _redact_text,
    redact_obj,
)

if TYPE_CHECKING:
    from voxbox.diagnostics import DiagnosticsStore


@dataclass(slots=True)
class ToolAttempt:
    """One tool call made during a turn, with already-redacted arguments."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    outcome: str = "ok"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": _redact_text(self.name),
            "args": redact_obj(self.args),
            "outcome": _redact_text(self.outcome),
            "error": _clamp(_redact_text(self.error), MAX_ERROR_CHARS),
        }


@dataclass
class TurnTrace:
    """Builder handed out by ``start_trace``; persisted on ``finish`` or ``fail``."""

    store: DiagnosticsStore
    turn_id: str = field(default_factory=lambda: f"turn-{uuid.uuid4().hex[:12]}")
    session_id: str = ""
    started_at: float = field(default_factory=time.time)
    transcript: str = ""
    stt_confidence: float | None = None
    normalized_intent: str = ""
    context_retrieved: str = ""
    tier: str = ""
    tool_attempts: list[ToolAttempt] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    spoke_text: str = ""
    outcome: str = "unknown"
    error: str = ""
    failure_reason: str = ""
    _done: bool = False

    # --- recording helpers ---

    def set_transcript(self, text: str, confidence: float | None = None) -> TurnTrace:
        self.transcript = str(text)
        self.stt_confidence = None if confidence is None else float(confidence)
        return self

    def set_intent(self, intent: str, *, context: str = "", tier: str = "") -> TurnTrace:
        self.normalized_intent = str(intent)
        if context:
            self.context_retrieved = str(context)
        if tier:
            self.tier = str(tier)
        return self

    def set_context(self, summary: str) -> TurnTrace:
        self.context_retrieved = str(summary)
        return self

    def record_stage(self, stage: str, ms: float) -> float:
        """Record a stage duration in milliseconds (validated against ``STAGES``)."""
        if stage not in STAGES:
            raise ValueError(f"unknown diagnostic stage: {stage!r}")
        value = _as_ms(ms)
        if value is None:
            raise ValueError(f"invalid duration for {stage!r}: {ms!r}")
        self.timings[stage] = value
        return value

    record = record_stage

    @contextlib.contextmanager
    def stage(self, stage: str) -> Iterator[None]:
        """Time a block: ``with trace.stage("stt_ms"): ...``."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record_stage(stage, (time.perf_counter() - started) * 1000.0)

    def add_tool(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        outcome: str = "ok",
        error: str = "",
    ) -> ToolAttempt:
        attempt = ToolAttempt(name=str(name), args=dict(args or {}), outcome=outcome, error=error)
        self.tool_attempts.append(attempt)
        return attempt

    # --- lifecycle ---

    def finish(
        self,
        *,
        spoke_text: str | None = None,
        outcome: str = "ok",
        error: str = "",
        failure_reason: str = "",
    ) -> str:
        if self._done:
            raise RuntimeError(f"trace {self.turn_id} already finished")
        if spoke_text is not None:
            self.spoke_text = str(spoke_text)
        self.outcome = str(outcome)
        self.error = str(error)
        self.failure_reason = str(failure_reason)
        self._done = True
        self.store._persist(self)
        return self.turn_id

    def fail(
        self,
        error: str,
        *,
        failure_reason: str = "",
        spoke_text: str | None = None,
        outcome: str = "error",
    ) -> str:
        return self.finish(
            spoke_text=spoke_text,
            outcome=outcome,
            error=error,
            failure_reason=failure_reason,
        )
