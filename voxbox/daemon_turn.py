"""Audio/turn pipeline execution, barge-in flush, cards, and approval routing for VoxboxDaemon."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from typing import TYPE_CHECKING, Any

from voxbox.brain.speech_gate import redact_secrets
from voxbox.brain.vocabulary_live import correct_transcript
from voxbox.brain.stream_client import EmptyStreamError, ProviderUnavailableError
from voxbox.daemon_adapters import RealSTTAdapter
from voxbox.daemon_turn_context import (
    forget_if_asked,
    gate_reply,
    persist_exchange,
    query_memory,
    restore_history,
)
from voxbox.daemon_turn_metrics import announce_turn_metrics, build_turn_metrics
from voxbox.daemon_turn_trace import _finish_trace, _record_trace_brain, _start_trace
from voxbox.daemon_types import BrainReply
from voxbox.protocol.bus import AbortSignal
from voxbox.protocol.frames import TTSAudioFrame
from voxbox.protocol.transport_ws import BinaryAudioFrame

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon

from voxbox.daemon_playback import (
    BARGE_IN_MIN_FRAMES,
    BARGE_IN_MIN_MS,
    _call_echo_hook,
    _cancel_playback_timeout,
    _clear_playback_state,
    _reset_barge_in_gate,
    _schedule_playback_fallback,
    _session_dict,
    _trim_lead_in,
    broadcast_audio,
    broadcast_control,
    publish_card,
    trigger_barge_in,
)
from voxbox.daemon_playback import cleanup_session as cleanup_session
from voxbox.daemon_playback import finish_playback as finish_playback
from voxbox.daemon_playback import request_approval as request_approval
from voxbox.daemon_playback import resolve_approval as resolve_approval

logger = logging.getLogger(__name__)


def _should_background_stt(daemon: VoxboxDaemon) -> bool:
    return isinstance(daemon.components.stt, RealSTTAdapter) or bool(
        daemon.gateway.active_session_ids
    )


def _dispatch_stt(
    daemon: VoxboxDaemon, session_id: str, utterance_pcm: bytes, vad_ms: float
) -> asyncio.Task[None]:
    stt_tasks = _session_dict(daemon, "_stt_tasks")
    session_tasks = stt_tasks.setdefault(session_id, set())
    # Preserve dictated sentence order without holding up the socket reader.
    lock = _session_dict(daemon, "_recognition_locks").setdefault(session_id, asyncio.Lock())

    async def recognize() -> None:
        async with lock:
            await _transcribe_and_dispatch(daemon, session_id, utterance_pcm, vad_ms=vad_ms)

    task = asyncio.create_task(recognize())
    session_tasks.add(task)

    def _on_done(done_task: asyncio.Task[None]) -> None:
        session_tasks.discard(done_task)
        if not session_tasks and stt_tasks.get(session_id) is session_tasks:
            stt_tasks.pop(session_id, None)
        if not done_task.cancelled():
            exc = done_task.exception()
            if exc is not None:
                logger.warning("STT dispatch failed for session %s: %s", session_id, exc)

    task.add_done_callback(_on_done)
    return task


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

    buf = daemon._audio_buffers.setdefault(session_id, bytearray())
    frame_ms = (len(audio_chunk) / max(1, daemon.config.sample_rate * 2)) * 1000.0
    barge_frames = _session_dict(daemon, "_barge_in_frames")
    barge_ms = _session_dict(daemon, "_barge_in_ms")

    if daemon._playback_active:
        if speech_active and speaker_verified:
            frames = barge_frames.get(session_id, 0) + 1
            ms = barge_ms.get(session_id, 0.0) + frame_ms
            barge_frames[session_id] = frames
            barge_ms[session_id] = ms
            if frames >= BARGE_IN_MIN_FRAMES and ms >= BARGE_IN_MIN_MS:
                _reset_barge_in_gate(daemon, session_id)
                await trigger_barge_in(daemon, session_id, reason="voice_barge_in")
            else:
                buf.extend(audio_chunk)
                _trim_lead_in(buf, daemon.config.sample_rate)
                return
        else:
            _reset_barge_in_gate(daemon, session_id)
            if not daemon._speech_started.get(session_id, False):
                buf.clear()
                return
    else:
        _reset_barge_in_gate(daemon, session_id)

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
            _trim_lead_in(buf, daemon.config.sample_rate)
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
    if _should_background_stt(daemon):
        _dispatch_stt(daemon, session_id, utterance_pcm, vad_ms=vad_ms)
    else:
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
    corrected = correct_transcript(getattr(daemon, "vocabulary", None), final_text)
    for candidate in dict.fromkeys((final_text, corrected)):
        echo = daemon.components.echo_gate.is_echo(
            candidate, daemon._last_spoken, daemon._playback_active
        )
        if bool(getattr(echo, "drop", False)):
            return
    await start_text_turn(daemon, session_id, corrected, vad_ms=vad_ms, stt_ms=stt_ms)


async def start_text_turn(
    daemon: VoxboxDaemon,
    session_id: str,
    transcript: str,
    vad_ms: float = 0.0,
    stt_ms: float = 0.0,
    prepared: tuple[str | None] | None = None,
) -> asyncio.Task[None]:
    """Start a turn in a background task without blocking caller/WebSocket receive loop."""
    if (
        (daemon._active_turn_task is not None and not daemon._active_turn_task.done())
        or getattr(daemon, "_playback_active", False)
    ):
        await trigger_barge_in(daemon, session_id, reason="new_turn")
    daemon._abort_signal = daemon.frame_bus.reset_turn()
    local = prepared[0] if prepared else (daemon.desk.local(transcript) if daemon.desk else None)
    daemon._active_turn_session_id = session_id
    task = asyncio.create_task(
        _run_turn(daemon, session_id, transcript, vad_ms=vad_ms, stt_ms=stt_ms, local=local)
    )
    daemon._active_turn_task = task
    return task


async def _stream_tts(
    daemon: VoxboxDaemon,
    spoken_text: str,
    turn_id: str,
    abort_sig: AbortSignal,
    session_id: str = "",
) -> float:
    if not spoken_text or abort_sig.aborted:
        return 0.0
    _cancel_playback_timeout(daemon)
    daemon._playback_active = True
    daemon._playback_streaming = True
    daemon._playback_turn_id = turn_id
    daemon._playback_session_id = session_id
    await broadcast_control(daemon, {"type": "state", "state": "speaking"})
    tts_sample_rate = int(
        getattr(daemon.components.tts, "sample_rate", daemon.config.sample_rate)
        or daemon.config.sample_rate
    )
    t_tts = time.perf_counter()
    ttfa_ms = 0.0
    total_pcm_bytes = 0
    stream_failed = False
    try:
        async for chunk in daemon.components.tts.synthesize_stream(spoken_text, abort_sig):
            if abort_sig.aborted:
                break
            if not chunk:
                continue
            if total_pcm_bytes == 0:
                ttfa_ms = (time.perf_counter() - t_tts) * 1000.0
                _call_echo_hook(daemon, "mark_playback_start", spoken_text)
            total_pcm_bytes += len(chunk)
            daemon.frame_bus.put_nowait(
                TTSAudioFrame(pcm=chunk, sample_rate=tts_sample_rate, turn_id=turn_id)
            )
            await broadcast_audio(daemon, chunk, sample_rate=tts_sample_rate)
    except BaseException:
        stream_failed = True
        raise
    finally:
        daemon._playback_streaming = False
        if (
            (stream_failed or abort_sig.aborted or total_pcm_bytes == 0)
            and getattr(daemon, "_playback_turn_id", "") == turn_id
        ):
            _clear_playback_state(daemon, notify_echo=total_pcm_bytes > 0)

    if not abort_sig.aborted and total_pcm_bytes > 0:
        _schedule_playback_fallback(
            daemon,
            session_id=session_id,
            turn_id=turn_id,
            total_pcm_bytes=total_pcm_bytes,
            sample_rate=tts_sample_rate,
            stream_elapsed_s=time.perf_counter() - t_tts,
        )
    return ttfa_ms


async def _run_turn(
    daemon: VoxboxDaemon,
    session_id: str,
    transcript: str,
    vad_ms: float,
    stt_ms: float,
    local: str | None = None,
) -> None:
    turn_id = f"turn-{secrets.token_hex(4)}"
    daemon._current_turn_id = turn_id
    abort_sig = daemon._abort_signal
    t_start = time.perf_counter()
    forget_if_asked(daemon, transcript)
    trace = _start_trace(daemon, session_id, transcript, vad_ms, stt_ms)
    restore_history(daemon)
    await broadcast_control(
        daemon, {"type": "asr", "text": transcript, "is_final": True, "turn_id": turn_id}
    )
    await broadcast_control(daemon, {"type": "state", "state": "thinking"})
    context = {
        "turn_id": turn_id,
        "history": list(daemon._history[-10:]),
        "memory_snippets": [] if local is not None else query_memory(daemon, transcript),
        "abort_signal": abort_sig,
        "stop_event": abort_sig,
    }
    t_llm = time.perf_counter()
    if local is not None:
        raw_reply = BrainReply(text=local)
    else:
        try:
            raw_reply = await daemon.components.brain.respond(transcript, context)
        except (EmptyStreamError, ProviderUnavailableError, TimeoutError, OSError):
            raw_reply = BrainReply(text="I couldn't reach the assistant. Local commands still work.")
    if daemon.desk:
        daemon.desk.start_watch(daemon.components.mcp_host)
    llm_ttft_ms = (time.perf_counter() - t_llm) * 1000.0
    _record_trace_brain(trace, local, daemon, raw_reply, llm_ttft_ms)
    if abort_sig.aborted:
        _finish_trace(trace, aborted=True)
        return

    reply_text = redact_secrets(str(getattr(raw_reply, "text", raw_reply)))[0]
    reply_cards: list[dict[str, Any]] = list(getattr(raw_reply, "cards", []) or [])
    persist_exchange(daemon, transcript, reply_text, local is not None)
    spoken_text, gated_cards = gate_reply(daemon, reply_text, transcript)

    await broadcast_control(daemon, {"type": "reply_open", "turn_id": turn_id})
    await broadcast_control(daemon, {"type": "reply_delta", "turn_id": turn_id, "text": reply_text})
    await broadcast_control(daemon, {"type": "say", "turn_id": turn_id, "text": spoken_text})
    for card in [*reply_cards, *gated_cards]:
        await publish_card(daemon, card)

    if local is None:
        daemon._history.append({"role": "user", "content": transcript})
        daemon._history.append({"role": "assistant", "content": reply_text})
        del daemon._history[:-10]
    if daemon.desk and spoken_text:
        daemon.components.brain.router.tier0.remember_reply(spoken=spoken_text, full_text=reply_text)
    daemon._last_spoken = spoken_text
    tts_ttfa_ms = await _stream_tts(daemon, spoken_text, turn_id, abort_sig, session_id=session_id)
    if abort_sig.aborted:
        _finish_trace(trace, aborted=True, spoke_text=spoken_text)
        return

    metrics = build_turn_metrics(
        turn_id=turn_id,
        vad_ms=vad_ms,
        stt_ms=stt_ms,
        llm_ttft_ms=llm_ttft_ms,
        tts_ttfa_ms=tts_ttfa_ms,
        t_start=t_start,
    )
    daemon._turn_count += 1
    daemon._last_metrics = metrics
    _finish_trace(
        trace, spoke_text=spoken_text, tts_ttfa_ms=tts_ttfa_ms, total_ms=metrics.total_ms
    )
    await announce_turn_metrics(daemon, metrics, turn_id)
