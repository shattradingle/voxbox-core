"""Tests for sustained voice barge-in, echo start/end/tail, playback ack/timeout, stale ack, non-blocking STT, and session cleanup."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest

from voxbox import daemon_turn
from voxbox.audio.echo import EchoGate
from voxbox.daemon import (
    BrainReply,
    DaemonComponents,
    DaemonConfig,
    FrontendEvent,
    TranscriptEvent,
    TurnDecision,
    VoxboxDaemon,
)
from voxbox.daemon_adapters import RealSTTAdapter
from voxbox.protocol.transport_ws import StreamDirection, decode_pcm_frame, encode_pcm_frame


class _FakeFrontend:
    def __init__(self, speech_active: bool = True, speaker_verified: bool = True) -> None:
        self.speech_active = speech_active
        self.speaker_verified = speaker_verified

    def process(self, pcm_16k_int16: bytes) -> FrontendEvent:
        return FrontendEvent(
            speech_active=self.speech_active,
            audio_16k=pcm_16k_int16,
            speaker_verified=self.speaker_verified,
            wake_event=None,
        )


class _FakeTurnDetector:
    def __init__(self, complete_on_silence: bool = True) -> None:
        self.complete_on_silence = complete_on_silence

    def evaluate(self, audio_16k_tail: bytes, vad_active: bool, silence_ms: float) -> TurnDecision:
        _ = (audio_16k_tail, silence_ms)
        done = self.complete_on_silence and (not vad_active)
        return TurnDecision(complete=done, prob=0.95 if done else 0.1, reason="fake_eou")


class _FakeBrain:
    def __init__(self, reply_text: str = "Here is a long spoken response for testing.") -> None:
        self.reply_text = reply_text
        self.seen_inputs: list[str] = []

    async def respond(self, transcript: str, context: dict[str, Any]) -> BrainReply:
        _ = context
        self.seen_inputs.append(transcript)
        return BrainReply(text=self.reply_text)


class _SlowTTS:
    def __init__(self, chunks: int = 20, delay_s: float = 0.02, chunk_samples: int = 160) -> None:
        self.chunks = chunks
        self.delay_s = delay_s
        self.chunk_samples = chunk_samples
        self.emitted = 0
        self.aborted = False

    async def synthesize_stream(
        self, text: str, stop_event: asyncio.Event
    ) -> AsyncIterator[bytes]:
        _ = text
        for i in range(self.chunks):
            if stop_event.is_set():
                self.aborted = True
                return
            self.emitted += 1
            yield bytes([i % 256, 0]) * self.chunk_samples
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)


class _SlowSTT:
    def __init__(self, transcript: str = "hello world", delay_s: float = 0.0) -> None:
        self.transcript = transcript
        self.delay_s = delay_s
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.wait_for_release = False
        self.calls = 0

    async def transcribe_stream(self, audio_pcm: bytes) -> AsyncIterator[TranscriptEvent]:
        _ = audio_pcm
        self.calls += 1
        self.started.set()
        if self.wait_for_release:
            await self.release.wait()
        elif self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        yield TranscriptEvent(text=self.transcript, is_final=True, confidence=0.99, ts_ms=1)


class _RealStubSTT(RealSTTAdapter):
    """RealSTTAdapter subclass avoiding model download while exercising real-pipeline dispatch."""

    def __init__(self, inner: _SlowSTT) -> None:
        self._inner = inner

    async def transcribe_stream(self, audio_pcm: bytes) -> AsyncIterator[TranscriptEvent]:
        async for ev in self._inner.transcribe_stream(audio_pcm):
            yield ev


def _pcm_frame(samples: int = 320) -> Any:
    """Build a 16 kHz mono int16 CLIENT_PCM frame (320 samples = 20 ms)."""
    return decode_pcm_frame(encode_pcm_frame(b"\x05\x00" * samples, StreamDirection.CLIENT_PCM))


@pytest.mark.asyncio
async def test_single_speech_frame_does_not_interrupt_active_playback() -> None:
    frontend = _FakeFrontend(speech_active=True)
    tts = _SlowTTS(chunks=30, delay_s=0.02)
    daemon = VoxboxDaemon(
        components=DaemonComponents(
            frontend=frontend,
            turn_detector=_FakeTurnDetector(),
            brain=_FakeBrain(),
            tts=tts,
        )
    )

    turn_task = asyncio.create_task(daemon.handle_text_turn("s1", "tell me something"))
    for _ in range(50):
        if daemon.playback_active and tts.emitted >= 1:
            break
        await asyncio.sleep(0.01)
    assert daemon.playback_active

    # 1 standard 20ms frame and even 1 oversized 150ms frame must NOT barge in.
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    assert daemon.playback_active
    assert not tts.aborted
    assert not daemon._speech_started.get("s1", False)

    # Reset with a silent frame, then send 1 oversized 150ms frame: still only 1 frame.
    frontend.speech_active = False
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    frontend.speech_active = True
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=2400))
    assert daemon.playback_active
    assert not tts.aborted

    await daemon.trigger_barge_in("s1", reason="cleanup")
    await asyncio.wait_for(turn_task, timeout=1.0)


@pytest.mark.asyncio
async def test_non_consecutive_speech_blips_reset_barge_in_counter() -> None:
    frontend = _FakeFrontend(speech_active=True)
    tts = _SlowTTS(chunks=30, delay_s=0.02)
    daemon = VoxboxDaemon(
        components=DaemonComponents(
            frontend=frontend,
            turn_detector=_FakeTurnDetector(),
            brain=_FakeBrain(),
            tts=tts,
        )
    )

    turn_task = asyncio.create_task(daemon.handle_text_turn("s1", "keep talking"))
    for _ in range(50):
        if daemon.playback_active and tts.emitted >= 1:
            break
        await asyncio.sleep(0.01)
    assert daemon.playback_active

    # 2 speech frames (40ms), then 1 silent frame, then 2 speech frames -> never sustained.
    for _ in range(2):
        await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    frontend.speech_active = False
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    frontend.speech_active = True
    for _ in range(2):
        await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))

    assert daemon.playback_active
    assert not tts.aborted
    assert not daemon._speech_started.get("s1", False)

    await daemon.trigger_barge_in("s1", reason="cleanup")
    await asyncio.wait_for(turn_task, timeout=1.0)


@pytest.mark.asyncio
async def test_sustained_speech_interrupts_playback_and_preserves_onset() -> None:
    frontend = _FakeFrontend(speech_active=True)
    stt = _SlowSTT(transcript="stop talking now")
    brain = _FakeBrain(reply_text="Okay, stopped.")
    tts = _SlowTTS(chunks=40, delay_s=0.02)
    daemon = VoxboxDaemon(
        components=DaemonComponents(
            frontend=frontend,
            turn_detector=_FakeTurnDetector(),
            stt=stt,
            echo_gate=EchoGate(echo_tail_ms=0.0),
            brain=brain,
            tts=tts,
        )
    )
    daemon._playback_timeout_grace_s = 0.05  # type: ignore[attr-defined]

    turn_task = asyncio.create_task(daemon.handle_text_turn("s1", "tell me a story"))
    for _ in range(50):
        if daemon.playback_active and tts.emitted >= 1:
            break
        await asyncio.sleep(0.01)
    assert daemon.playback_active

    # 6 consecutive 20ms speech frames = 120ms sustained voice.
    for _ in range(6):
        await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))

    await asyncio.wait_for(turn_task, timeout=1.0)
    assert not daemon.playback_active
    assert daemon.last_barge_in_reason == "voice_barge_in"
    assert daemon._speech_started.get("s1", False) is True
    # All 6 onset frames (6 * 640 bytes = 3840 bytes) should be retained for STT.
    assert len(daemon._audio_buffers["s1"]) >= 6 * 640

    # Trailing silence completes the barge-in turn and dispatches to STT/brain.
    frontend.speech_active = False
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    await daemon.wait_idle(timeout=2.0)
    assert brain.seen_inputs == ["tell me a story", "stop talking now"]
    await daemon_turn.cleanup_session(daemon, "s1")


@pytest.mark.asyncio
async def test_echo_start_end_and_tail_drops_post_playback_bleed() -> None:
    spoken = "the weather in london is overcast today"
    frontend = _FakeFrontend(speech_active=True)
    stt = _SlowSTT(transcript="weather in london is overcast")
    brain = _FakeBrain(reply_text=spoken)
    tts = _SlowTTS(chunks=2, delay_s=0.0, chunk_samples=160)
    echo_gate = EchoGate(echo_tail_ms=120.0)

    daemon = VoxboxDaemon(
        components=DaemonComponents(
            frontend=frontend,
            turn_detector=_FakeTurnDetector(),
            stt=stt,
            echo_gate=echo_gate,
            brain=brain,
            tts=tts,
        )
    )

    await daemon.handle_text_turn("s1", "weather")
    assert daemon.playback_active is True
    assert echo_gate._playback_active is True
    assert echo_gate._last_spoken == spoken

    turn_id = daemon._current_turn_id
    assert await daemon_turn.finish_playback(daemon, "s1", turn_id) is True
    assert daemon.playback_active is False
    assert echo_gate._playback_active is False
    assert echo_gate._playback_ended_ms is not None

    # Bleed utterance arriving within echo_tail_ms must be dropped even though playback_active is False.
    brain.seen_inputs.clear()
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    frontend.speech_active = False
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    await daemon.wait_idle(timeout=2.0)
    assert brain.seen_inputs == []

    # Genuine user question during echo tail passes through.
    stt.transcript = "set an alarm for seven"
    frontend.speech_active = True
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    frontend.speech_active = False
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    await daemon.wait_idle(timeout=2.0)
    assert brain.seen_inputs == ["set an alarm for seven"]

    # Wait for echo tail to expire, then verify overlapping words are no longer dropped.
    await daemon_turn.finish_playback(daemon, "s1", daemon._current_turn_id)
    await asyncio.sleep(0.15)
    stt.transcript = "weather in london is overcast"
    frontend.speech_active = True
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    frontend.speech_active = False
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    await daemon.wait_idle(timeout=2.0)
    assert brain.seen_inputs[-1] == "weather in london is overcast"
    await daemon_turn.cleanup_session(daemon, "s1")


@pytest.mark.asyncio
async def test_client_playback_done_and_server_end_of_stream() -> None:
    events: list[dict[str, Any]] = []
    # 16000 samples = 1.0s of audio at 16 kHz, streamed immediately.
    tts = _SlowTTS(chunks=2, delay_s=0.0, chunk_samples=8000)
    daemon = VoxboxDaemon(
        components=DaemonComponents(brain=_FakeBrain("One second response."), tts=tts)
    )

    async def _record_control(payload: dict[str, Any]) -> int:
        events.append(payload)
        return 1

    daemon.gateway.broadcast_json = _record_control  # type: ignore[method-assign]

    await daemon.handle_text_turn("s1", "hello")
    turn_id = daemon._current_turn_id

    # Server still sends playback_done as end-of-stream for Android,
    # yet playback_active remains True until client acknowledges or timeout expires.
    assert any(e.get("type") == "playback_done" and e.get("turn_id") == turn_id for e in events)
    assert daemon.playback_active is True

    # Android-style ack (empty turn_id) also completes playback once streaming finished.
    assert await daemon_turn.finish_playback(daemon, "s1", "") is True
    assert daemon.playback_active is False
    assert events[-1] == {"type": "state", "state": "listening"}


@pytest.mark.asyncio
async def test_duration_timeout_fallback_clears_playback_without_client_ack() -> None:
    events: list[dict[str, Any]] = []
    echo_gate = EchoGate(echo_tail_ms=500.0)
    # 1600 samples = 100 ms of audio at 16 kHz.
    tts = _SlowTTS(chunks=2, delay_s=0.0, chunk_samples=800)
    daemon = VoxboxDaemon(
        components=DaemonComponents(
            brain=_FakeBrain("Short."),
            tts=tts,
            echo_gate=echo_gate,
        )
    )
    daemon._playback_timeout_grace_s = 0.05  # type: ignore[attr-defined]

    async def _record_control(payload: dict[str, Any]) -> int:
        events.append(payload)
        return 1

    daemon.gateway.broadcast_json = _record_control  # type: ignore[method-assign]

    await daemon.handle_text_turn("s1", "hi")
    assert daemon.playback_active is True

    # Wait past 100ms audio + 50ms grace without sending client playback_done.
    for _ in range(40):
        if not daemon.playback_active:
            break
        await asyncio.sleep(0.02)

    assert daemon.playback_active is False
    assert echo_gate._playback_active is False
    assert echo_gate._playback_ended_ms is not None
    assert events[-1] == {"type": "state", "state": "listening"}


@pytest.mark.asyncio
async def test_prevent_stale_playback_completion() -> None:
    tts = _SlowTTS(chunks=4, delay_s=0.02, chunk_samples=8000)
    daemon = VoxboxDaemon(components=DaemonComponents(brain=_FakeBrain("Turn reply."), tts=tts))
    daemon._playback_timeout_grace_s = 2.0  # type: ignore[attr-defined]

    await daemon.handle_text_turn("s1", "first turn")
    turn1 = daemon._current_turn_id
    assert daemon.playback_active is True

    # Start second turn while first is still playing.
    turn2_task = asyncio.create_task(daemon.handle_text_turn("s1", "second turn"))
    for _ in range(50):
        if daemon._current_turn_id != turn1 and getattr(daemon, "_playback_streaming", False):
            break
        await asyncio.sleep(0.005)

    turn2 = daemon._current_turn_id
    assert turn2 != turn1

    # Stale empty turn_id while Turn 2 is still streaming must be ignored.
    assert await daemon_turn.finish_playback(daemon, "s1", "") is False
    assert daemon.playback_active is True

    await asyncio.wait_for(turn2_task, timeout=2.0)

    # Stale turn1 id must NOT complete Turn 2.
    assert await daemon_turn.finish_playback(daemon, "s1", turn1) is False
    assert daemon.playback_active is True

    # Wrong session must NOT complete Turn 2.
    assert await daemon_turn.finish_playback(daemon, "s-other", turn2) is False
    assert daemon.playback_active is True

    # Matching turn2 id completes playback, and repeat ack is a no-op.
    assert await daemon_turn.finish_playback(daemon, "s1", turn2) is True
    assert daemon.playback_active is False
    assert await daemon_turn.finish_playback(daemon, "s1", turn2) is False


@pytest.mark.asyncio
async def test_stt_does_not_block_socket_for_real_pipeline() -> None:
    frontend = _FakeFrontend(speech_active=True)
    slow_inner = _SlowSTT(transcript="check weather", delay_s=0.25)
    slow_inner.wait_for_release = True
    stt = _RealStubSTT(slow_inner)
    brain = _FakeBrain("Sunny.")
    daemon = VoxboxDaemon(
        components=DaemonComponents(
            frontend=frontend,
            turn_detector=_FakeTurnDetector(),
            stt=stt,
            echo_gate=EchoGate(echo_tail_ms=0.0),
            brain=brain,
            tts=_SlowTTS(chunks=1, delay_s=0.0),
        )
    )

    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    frontend.speech_active = False

    t0 = time.perf_counter()
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # handle_audio_frame must return promptly instead of awaiting slow STT inline.
    assert elapsed_ms < 50.0
    await asyncio.wait_for(slow_inner.started.wait(), timeout=1.0)
    assert brain.seen_inputs == []

    # Release STT and verify turn still dispatches.
    slow_inner.release.set()
    for _ in range(50):
        if brain.seen_inputs:
            break
        await asyncio.sleep(0.01)
    assert brain.seen_inputs == ["check weather"]
    await daemon_turn.cleanup_session(daemon, "s1")


@pytest.mark.asyncio
async def test_cleanup_session_cancels_background_tasks_and_clears_state() -> None:
    frontend = _FakeFrontend(speech_active=True)
    slow_inner = _SlowSTT(transcript="never finishes")
    slow_inner.wait_for_release = True
    stt = _RealStubSTT(slow_inner)
    tts = _SlowTTS(chunks=2, delay_s=0.0, chunk_samples=8000)
    daemon = VoxboxDaemon(
        components=DaemonComponents(
            frontend=frontend,
            turn_detector=_FakeTurnDetector(),
            stt=stt,
            brain=_FakeBrain("Long audio"),
            tts=tts,
        )
    )
    daemon._playback_timeout_grace_s = 5.0  # type: ignore[attr-defined]

    # Start a blocked background STT task on s1 first.
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    frontend.speech_active = False
    await daemon.handle_audio_frame("s1", _pcm_frame(samples=320))
    await asyncio.wait_for(slow_inner.started.wait(), timeout=1.0)

    # Also start a turn so playback timeout task is active simultaneously.
    await daemon.handle_text_turn("s1", "hello")
    assert daemon.playback_active is True
    timeout_task = getattr(daemon, "_playback_timeout_task", None)
    assert timeout_task is not None and not timeout_task.done()

    stt_tasks = list(getattr(daemon, "_stt_tasks", {}).get("s1", ()))
    assert len(stt_tasks) == 1 and not stt_tasks[0].done()

    await daemon_turn.cleanup_session(daemon, "s1")

    assert daemon.playback_active is False
    assert timeout_task.cancelled() or timeout_task.done()
    assert stt_tasks[0].cancelled() or stt_tasks[0].done()
    assert "s1" not in daemon._audio_buffers
    assert "s1" not in daemon._speech_started
    assert "s1" not in daemon._silence_ms
    assert "s1" not in getattr(daemon, "_stt_tasks", {})


def test_websocket_socket_remains_responsive_during_slow_stt() -> None:
    from starlette.testclient import TestClient

    frontend = _FakeFrontend(speech_active=True)

    class _DelayedFakeSTT:
        async def transcribe_stream(self, audio_pcm: bytes) -> AsyncIterator[TranscriptEvent]:
            _ = audio_pcm
            await asyncio.sleep(0.25)
            yield TranscriptEvent(text="delayed voice command", is_final=True, confidence=0.99, ts_ms=1)

    brain = _FakeBrain("Got it.")
    daemon = VoxboxDaemon(
        config=DaemonConfig(auth_token="tok-ws"),
        components=DaemonComponents(
            frontend=frontend,
            turn_detector=_FakeTurnDetector(),
            stt=_DelayedFakeSTT(),
            echo_gate=EchoGate(echo_tail_ms=0.0),
            brain=brain,
            tts=_SlowTTS(chunks=1, delay_s=0.0),
        ),
    )
    daemon._playback_timeout_grace_s = 0.05  # type: ignore[attr-defined]

    client = TestClient(daemon.create_app())
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "token": "tok-ws", "client": "test"})
        assert ws.receive_json()["type"] == "hello"

        ws.send_bytes(encode_pcm_frame(b"\x05\x00" * 320, StreamDirection.CLIENT_PCM))
        frontend.speech_active = False
        ws.send_bytes(encode_pcm_frame(b"\x05\x00" * 320, StreamDirection.CLIENT_PCM))

        # Immediately send ping while STT is sleeping 250ms; pong must arrive without waiting 250ms.
        t0 = time.perf_counter()
        ws.send_json({"type": "ping", "ts": 999})
        pong = ws.receive_json()
        pong_ms = (time.perf_counter() - t0) * 1000.0
        assert pong["type"] == "pong"
        assert pong["ts"] == 999
        assert pong_ms < 120.0

        # Wait for the background STT -> brain turn to finish emitting metrics.
        for _ in range(20):
            msg = ws.receive()
            if msg.get("text") is not None:
                import json

                ev = json.loads(msg["text"])
                if ev.get("type") == "metrics":
                    break
        assert brain.seen_inputs == ["delayed voice command"]


@pytest.mark.asyncio
async def test_dictation_transcribes_in_order_and_resets_on_disconnect():
    stt = _SlowSTT()
    stt.wait_for_release = True
    echo = EchoGate()
    frontend = _FakeFrontend()
    resets = []
    frontend.reset = lambda: resets.append(True)
    daemon = VoxboxDaemon(components=DaemonComponents(stt=stt, frontend=frontend, echo_gate=echo))
    daemon_turn._dispatch_stt(daemon, "walking", b"first", 0)
    await asyncio.wait_for(stt.started.wait(), 1)
    daemon_turn._dispatch_stt(daemon, "walking", b"second", 0)
    await asyncio.sleep(0)
    calls = stt.calls
    echo.mark_playback_start("previous sentence")
    echo.mark_playback_end()
    await daemon_turn.cleanup_session(daemon, "walking")
    assert calls == 1
    assert resets == [True]
    assert not echo.is_echo("previous sentence", "", False).drop
    assert not daemon._stt_tasks
