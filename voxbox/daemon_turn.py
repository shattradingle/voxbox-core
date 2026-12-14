"""Audio/turn pipeline execution, barge-in flush, cards, and approval routing for VoxboxDaemon."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from typing import TYPE_CHECKING, Any

from voxbox.daemon_factory import read_rss_mb
from voxbox.daemon_types import ApprovalDecision, TurnMetrics
from voxbox.protocol.bus import AbortSignal
from voxbox.protocol.frames import (
    ApprovalRequestFrame,
    ApprovalResponseFrame,
    CardFrame,
    InterruptionFrame,
    MetricsFrame,
    TTSAudioFrame,
)
from voxbox.protocol.transport_ws import BinaryAudioFrame, StreamDirection

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon

logger = logging.getLogger(__name__)


async def broadcast_control(daemon: VoxboxDaemon, payload: dict[str, Any]) -> None:
    await daemon.gateway.broadcast_json(payload)
    if daemon.components.livekit is not None and daemon.components.livekit.running:
        await daemon.components.livekit.send_control_out(payload)


async def broadcast_audio(daemon: VoxboxDaemon, pcm: bytes, sample_rate: int = 16000) -> None:
    await daemon.gateway.broadcast_audio(
        pcm, sample_rate=sample_rate, direction=StreamDirection.SERVER_PCM
    )
    if daemon.components.livekit is not None and daemon.components.livekit.running:
        await daemon.components.livekit.send_audio_out(pcm, sample_rate=sample_rate)


async def publish_card(daemon: VoxboxDaemon, card: dict[str, Any]) -> CardFrame:
    """Publish a rich CardFrame via DashBus and broadcast to connected clients."""
    frame = CardFrame(
        id=str(card.get("id") or f"card-{secrets.token_hex(4)}"),
        kind=str(card.get("kind", "info")),
        title=str(card.get("title", "")),
        summary=str(card.get("summary", "")),
        payload=dict(card.get("payload", {})),
        actions=list(card.get("actions", [])),
        turn_id=daemon._current_turn_id or None,
    )
    daemon.dash_bus.publish(frame)
    await broadcast_control(
        daemon,
        {
            "type": "card",
            "id": frame.id,
            "kind": frame.kind,
            "title": frame.title,
            "summary": frame.summary,
            "payload": frame.payload,
            "actions": frame.actions,
        },
    )
    return frame


async def request_approval(
    daemon: VoxboxDaemon,
    approval_id: str,
    tool: str,
    summary: str,
    sha256: str = "",
    timeout_s: float = 60.0,
) -> ApprovalDecision:
    """Emit an ApprovalRequestFrame to FrameBus + clients and await approve/deny."""
    fut: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()
    daemon._pending_approvals[approval_id] = fut
    expires_at = time.time() + timeout_s
    daemon.frame_bus.put_nowait(
        ApprovalRequestFrame(
            id=approval_id,
            tool_name=tool,
            summary=summary,
            token_hash=sha256,
            expires_at=expires_at,
            turn_id=daemon._current_turn_id or None,
        )
    )
    await broadcast_control(
        daemon,
        {
            "type": "approval_request",
            "approval_id": approval_id,
            "tool": tool,
            "summary": summary,
            "sha256": sha256,
            "expires_at": int(expires_at),
        },
    )
    try:
        return await asyncio.wait_for(fut, timeout=timeout_s)
    except TimeoutError:
        return ApprovalDecision(approval_id=approval_id, approved=False, timed_out=True)
    finally:
        daemon._pending_approvals.pop(approval_id, None)


async def resolve_approval(
    daemon: VoxboxDaemon,
    _session_id: str,
    approval_id: str,
    approved: bool,
    token: str | None = None,
) -> bool:
    """Resolve a pending approval_request from Web HUD or Android."""
    fut = daemon._pending_approvals.pop(approval_id, None)
    if fut is None or fut.done():
        return False
    daemon.frame_bus.put_nowait(
        ApprovalResponseFrame(
            id=approval_id,
            approved=approved,
            token_hash=token or "",
            turn_id=daemon._current_turn_id or None,
        )
    )
    fut.set_result(ApprovalDecision(approval_id=approval_id, approved=approved, token=token))
    await broadcast_control(
        daemon,
        {"type": "approval_response", "approval_id": approval_id, "approved": approved, "resolved": True},
    )
    return True


async def trigger_barge_in(daemon: VoxboxDaemon, session_id: str, reason: str = "barge_in") -> int:
    """Push InterruptionFrame (SYSTEM_PRIORITY=10), fire AbortSignal (<10 ms), flush playback."""
    _ = session_id
    daemon._last_barge_in_reason = reason
    daemon._playback_active = False
    flushed = daemon.frame_bus.put_nowait(
        InterruptionFrame(
            reason=reason,
            spoken_prefix=daemon._last_spoken,
            turn_id=daemon._current_turn_id or None,
        )
    )
    daemon._abort_signal.abort(reason)
    task = daemon._active_turn_task
    if task is not None and not task.done():
        task.cancel()
    await broadcast_control(
        daemon, {"type": "barge_in", "reason": reason, "turn_id": daemon._current_turn_id}
    )
    await broadcast_control(daemon, {"type": "state", "state": "listening"})
    return flushed


async def handle_audio_frame(
    daemon: VoxboxDaemon, session_id: str, frame: BinaryAudioFrame
) -> None:
    """Process inbound 16 kHz mono int16 PCM through frontend -> turn -> STT -> echo gate -> brain."""
    t_vad = time.perf_counter()
    fe = daemon.components.frontend.process(frame.payload)
    vad_ms = (time.perf_counter() - t_vad) * 1000.0
    speech_active = bool(getattr(fe, "speech_active", False))
    speaker_verified = bool(getattr(fe, "speaker_verified", True))
    audio_chunk = bytes(getattr(fe, "audio_16k", frame.payload))

    if daemon._playback_active and speech_active and speaker_verified:
        await trigger_barge_in(daemon, session_id, reason="voice_barge_in")

    buf = daemon._audio_buffers.setdefault(session_id, bytearray())
    frame_ms = (len(audio_chunk) / max(1, daemon.config.sample_rate * 2)) * 1000.0
    if speech_active and speaker_verified:
        daemon._speech_started[session_id] = True
        daemon._silence_ms[session_id] = 0.0
        buf.extend(audio_chunk)
    elif daemon._speech_started.get(session_id, False):
        daemon._silence_ms[session_id] = daemon._silence_ms.get(session_id, 0.0) + frame_ms
        buf.extend(audio_chunk)

    else:
        # Retain the onset while VAD confirms speech, bounded to 300 ms of mono PCM16.
        if speaker_verified and not daemon._playback_active:
            buf.extend(audio_chunk)
            del buf[: -(daemon.config.sample_rate * 2 * 300 // 1000)]
        else:
            buf.clear()
        return
    decision = daemon.components.turn_detector.evaluate(
        bytes(buf), speech_active, daemon._silence_ms.get(session_id, 0.0)
    )
    if not bool(getattr(decision, "complete", False)):
        return

    utterance_pcm = bytes(buf)
    buf.clear()
    daemon._speech_started[session_id] = False
    daemon._silence_ms[session_id] = 0.0
    await _transcribe_and_dispatch(daemon, session_id, utterance_pcm, vad_ms=vad_ms)


async def _transcribe_and_dispatch(
    daemon: VoxboxDaemon, session_id: str, utterance_pcm: bytes, vad_ms: float
) -> None:
    t_stt = time.perf_counter()
    final_text = ""
    async for ev in daemon.components.stt.transcribe_stream(utterance_pcm):
        text = str(getattr(ev, "text", "")).strip()
        if not text:
            continue
        if not bool(getattr(ev, "is_final", True)):
            await broadcast_control(daemon, {"type": "asr", "text": text, "is_final": False})
        else:
            final_text = text
    stt_ms = (time.perf_counter() - t_stt) * 1000.0
    if not final_text:
        return
    echo = daemon.components.echo_gate.is_echo(final_text, daemon._last_spoken, daemon._playback_active)
    if bool(getattr(echo, "drop", False)):
        return
    await start_text_turn(daemon, session_id, final_text, vad_ms=vad_ms, stt_ms=stt_ms)


async def start_text_turn(
    daemon: VoxboxDaemon,
    session_id: str,
    transcript: str,
    vad_ms: float = 0.0,
    stt_ms: float = 0.0,
) -> asyncio.Task[None]:
    """Start a turn in a background task without blocking caller/WebSocket receive loop."""
    if daemon._active_turn_task is not None and not daemon._active_turn_task.done():
        await trigger_barge_in(daemon, session_id, reason="new_turn")
    daemon._abort_signal = daemon.frame_bus.reset_turn()
    task = asyncio.create_task(
        _run_turn(daemon, session_id, transcript, vad_ms=vad_ms, stt_ms=stt_ms)
    )
    daemon._active_turn_task = task
    return task


def _query_memory(daemon: VoxboxDaemon, transcript: str) -> list[Any]:
    if daemon.components.memory is None:
        return []
    try:
        return list(daemon.components.memory.search(transcript, limit=6))
    except (RuntimeError, ValueError, OSError) as exc:
        logger.debug("Memory search skipped for turn: %s", exc)
        return []


async def _stream_tts(
    daemon: VoxboxDaemon, spoken_text: str, turn_id: str, abort_sig: AbortSignal
) -> float:
    if not spoken_text or abort_sig.aborted:
        return 0.0
    daemon._playback_active = True
    await broadcast_control(daemon, {"type": "state", "state": "speaking"})
    tts_sample_rate = int(
        getattr(daemon.components.tts, "sample_rate", daemon.config.sample_rate)
        or daemon.config.sample_rate
    )
    t_tts = time.perf_counter()
    ttfa_ms = 0.0
    first_chunk = True
    try:
        async for chunk in daemon.components.tts.synthesize_stream(spoken_text, abort_sig):
            if abort_sig.aborted:
                break
            if first_chunk:
                ttfa_ms = (time.perf_counter() - t_tts) * 1000.0
                first_chunk = False
            if chunk:
                daemon.frame_bus.put_nowait(
                    TTSAudioFrame(pcm=chunk, sample_rate=tts_sample_rate, turn_id=turn_id)
                )
                await broadcast_audio(daemon, chunk, sample_rate=tts_sample_rate)
    finally:
        daemon._playback_active = False
    return ttfa_ms


async def _run_turn(
    daemon: VoxboxDaemon,
    session_id: str,
    transcript: str,
    vad_ms: float,
    stt_ms: float,
) -> None:
    _ = session_id
    turn_id = f"turn-{secrets.token_hex(4)}"
    daemon._current_turn_id = turn_id
    abort_sig = daemon._abort_signal
    t_start = time.perf_counter()
    await broadcast_control(
        daemon, {"type": "asr", "text": transcript, "is_final": True, "turn_id": turn_id}
    )
    await broadcast_control(daemon, {"type": "state", "state": "thinking"})
    context = {
        "turn_id": turn_id,
        "history": list(daemon._history[-10:]),
        "memory_snippets": _query_memory(daemon, transcript),
        "abort_signal": abort_sig,
        "stop_event": abort_sig,
    }
    t_llm = time.perf_counter()
    raw_reply = await daemon.components.brain.respond(transcript, context)
    llm_ttft_ms = (time.perf_counter() - t_llm) * 1000.0
    if abort_sig.aborted:
        return

    reply_text = str(getattr(raw_reply, "text", raw_reply))
    reply_cards: list[dict[str, Any]] = list(getattr(raw_reply, "cards", []) or [])
    spoken_text, gated_cards = daemon.components.speech_gate.gate(reply_text)

    await broadcast_control(daemon, {"type": "reply_open", "turn_id": turn_id})
    await broadcast_control(daemon, {"type": "reply_delta", "turn_id": turn_id, "text": reply_text})
    await broadcast_control(daemon, {"type": "say", "turn_id": turn_id, "text": spoken_text})
    for card in [*reply_cards, *gated_cards]:
        await publish_card(daemon, card)

    daemon._history.append({"role": "user", "content": transcript})
    daemon._history.append({"role": "assistant", "content": reply_text})
    daemon._last_spoken = spoken_text
    tts_ttfa_ms = await _stream_tts(daemon, spoken_text, turn_id, abort_sig)
    if abort_sig.aborted:
        return

    metrics = TurnMetrics(
        turn_id=turn_id,
        vad_ms=vad_ms,
        stt_ms=stt_ms,
        llm_ttft_ms=llm_ttft_ms,
        tts_ttfa_ms=tts_ttfa_ms,
        total_ms=(time.perf_counter() - t_start) * 1000.0 + vad_ms + stt_ms,
        rss_mb=read_rss_mb(),
    )
    daemon._last_metrics = metrics
    daemon.frame_bus.put_nowait(MetricsFrame(metrics=metrics.to_dict(), turn_id=turn_id))
    await broadcast_control(daemon, metrics.to_frame())
    await broadcast_control(daemon, {"type": "playback_done", "turn_id": turn_id})
    await broadcast_control(daemon, {"type": "state", "state": "listening"})
