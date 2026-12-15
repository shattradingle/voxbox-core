"""Turn trace lifecycle helpers: start, stage records, finish, and aborts."""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon

logger = logging.getLogger(__name__)


def _start_trace(
    daemon: VoxboxDaemon,
    session_id: str,
    transcript: str,
    vad_ms: float,
    stt_ms: float,
) -> Any:
    store = getattr(getattr(daemon, "desk", None), "diagnostics", None)
    if store is None:
        return None
    try:
        trace = store.start_trace(session_id, transcript=transcript)
        trace.record_stage("vad_end_ms", vad_ms)
        trace.record_stage("stt_ms", stt_ms)
        return trace
    except (sqlite3.Error, ValueError, RuntimeError, OSError):
        return None


def _record_trace_brain(
    trace: Any,
    local: str | None,
    daemon: VoxboxDaemon,
    raw_reply: Any,
    llm_ttft_ms: float,
) -> None:
    if trace is None:
        return
    with contextlib.suppress(sqlite3.Error, ValueError, RuntimeError, OSError):
        trace.set_intent(
            "local" if local is not None else "brain",
            context=f"history={len(daemon._history[-10:])}",
            tier=str(getattr(raw_reply, "tier", "") or ""),
        )
        trace.record_stage("llm_ttft_ms", llm_ttft_ms)


def _finish_trace(
    trace: Any,
    *,
    aborted: bool = False,
    spoke_text: str = "",
    tts_ttfa_ms: float = 0.0,
    total_ms: float = 0.0,
) -> None:
    if trace is None:
        return
    try:
        if aborted:
            trace.fail("aborted", failure_reason="barge_in", outcome="aborted", spoke_text=spoke_text)
            return
        if tts_ttfa_ms > 0:
            trace.record_stage("tts_first_audio_ms", tts_ttfa_ms)
        if total_ms > 0:
            trace.record_stage("total_ms", total_ms)
        trace.finish(spoke_text=spoke_text, outcome="ok")
    except (sqlite3.Error, ValueError, RuntimeError, OSError) as exc:
        logger.debug("Diagnostics trace not persisted for turn: %s", exc)
