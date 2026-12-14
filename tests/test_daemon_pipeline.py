"""TDD tests for voxbox.daemon unified voice lifecycle, barge-in flush, cards, approvals, and metrics."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from starlette.testclient import TestClient

from voxbox.daemon import (
    BrainReply,
    DaemonComponents,
    DaemonConfig,
    EchoDecision,
    FrontendEvent,
    TranscriptEvent,
    TurnDecision,
    VoxboxDaemon,
)
from voxbox.protocol.transport_ws import StreamDirection, decode_pcm_frame, encode_pcm_frame


class _FakeFrontend:
    def __init__(self, speech_active: bool = True, speaker_verified: bool = True) -> None:
        self.speech_active = speech_active
        self.speaker_verified = speaker_verified
        self.calls: int = 0

    def process(self, pcm_16k_int16: bytes) -> FrontendEvent:
        self.calls += 1
        return FrontendEvent(
            speech_active=self.speech_active,
            audio_16k=pcm_16k_int16,
            speaker_verified=self.speaker_verified,
            wake_event=None,
        )


class _FakeTurnDetector:
    def __init__(self, complete_after: int = 2) -> None:
        self.complete_after = complete_after
        self.calls = 0

    def evaluate(self, audio_16k_tail: bytes, vad_active: bool, silence_ms: float) -> TurnDecision:
        _ = (audio_16k_tail, vad_active, silence_ms)
        self.calls += 1
        done = self.calls >= self.complete_after
        return TurnDecision(complete=done, prob=0.95 if done else 0.1, reason="fake_eou")


class _FakeSTT:
    def __init__(self, transcript: str = "what time is it") -> None:
        self.transcript = transcript

    async def transcribe_stream(self, audio_pcm: bytes) -> AsyncIterator[TranscriptEvent]:
        _ = audio_pcm
        yield TranscriptEvent(text=self.transcript, is_final=True, confidence=0.99, ts_ms=1)


class _FakeEchoGate:
    def __init__(self, drop_substring: str | None = None) -> None:
        self.drop_substring = drop_substring

    def is_echo(self, asr_text: str, last_spoken: str, playback_active: bool) -> EchoDecision:
        _ = (last_spoken, playback_active)
        if self.drop_substring and self.drop_substring in asr_text.lower():
            return EchoDecision(drop=True, overlap=1.0, reason="fake_echo")
        return EchoDecision(drop=False, overlap=0.0, reason="clean")


class _SlowTTS:
    """Emits multiple PCM chunks with small async sleeps so barge-in can interrupt mid-stream."""

    def __init__(self, chunks: int = 20, delay_s: float = 0.02) -> None:
        self.chunks = chunks
        self.delay_s = delay_s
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
            yield bytes([i % 256, 0]) * 160
            await asyncio.sleep(self.delay_s)


class _FakeBrain:
    def __init__(self, reply_text: str = "It is 3 PM.", cards: list[dict[str, Any]] | None = None) -> None:
        self.reply_text = reply_text
        self.cards = cards or []
        self.seen_inputs: list[str] = []

    async def respond(self, transcript: str, context: dict[str, Any]) -> BrainReply:
        _ = context
        self.seen_inputs.append(transcript)
        return BrainReply(text=self.reply_text, cards=list(self.cards))


def test_daemon_text_turn_emits_asr_reply_say_card_audio_and_metrics() -> None:
    brain = _FakeBrain(
        reply_text="14 minutes walking, or 9 on the 42 bus.",
        cards=[
            {
                "id": "card-route-1",
                "kind": "route",
                "title": "Walk vs 42 Bus",
                "summary": "14 min walk / 9 min bus",
                "payload": {"walk_min": 14, "bus_min": 9},
                "actions": [{"id": "open_map", "label": "Open Map"}],
            }
        ],
    )
    tts = _SlowTTS(chunks=3, delay_s=0.001)
    daemon = VoxboxDaemon(
        config=DaemonConfig(host="127.0.0.1", port=8798, auth_token="tok-1"),
        components=DaemonComponents(brain=brain, tts=tts),
    )
    client = TestClient(daemon.create_app())

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "token": "tok-1", "client": "test"})
        hello = ws.receive_json()
        assert hello["type"] == "hello"

        ws.send_json({"type": "text", "text": "how far to station", "client_msg_id": "m-1"})

        json_events: list[dict[str, Any]] = []
        audio_chunks: list[bytes] = []
        for _ in range(30):
            msg = ws.receive()
            if msg.get("bytes") is not None:
                decoded = decode_pcm_frame(msg["bytes"], default_direction=StreamDirection.SERVER_PCM)
                assert decoded.direction == StreamDirection.SERVER_PCM
                audio_chunks.append(decoded.payload)
            elif msg.get("text") is not None:
                import json

                ev = json.loads(msg["text"])
                json_events.append(ev)
                if ev.get("type") == "metrics":
                    break

    types = [e["type"] for e in json_events]
    assert "asr" in types
    assert "reply_open" in types
    assert "reply_delta" in types
    assert "say" in types
    assert "card" in types
    assert "metrics" in types
    assert "outbox_ack" in types
    assert len(audio_chunks) == 3

    metrics = next(e for e in json_events if e["type"] == "metrics")
    for key in ("vad_ms", "stt_ms", "llm_ttft_ms", "tts_ttfa_ms", "total_ms", "rss_mb"):
        assert key in metrics
        assert metrics[key] >= 0

    card = next(e for e in json_events if e["type"] == "card")
    assert card["title"] == "Walk vs 42 Bus"


@pytest.mark.asyncio
async def test_daemon_audio_pipeline_and_echo_rejection() -> None:
    brain = _FakeBrain(reply_text="Done.")
    stt = _FakeSTT(transcript="hey echo repeat")
    echo_gate = _FakeEchoGate(drop_substring="echo")
    daemon = VoxboxDaemon(
        config=DaemonConfig(auth_token=None),
        components=DaemonComponents(
            frontend=_FakeFrontend(),
            turn_detector=_FakeTurnDetector(complete_after=2),
            stt=stt,
            echo_gate=echo_gate,
            brain=brain,
            tts=_SlowTTS(chunks=1, delay_s=0.0),
        ),
    )

    pcm = b"\x05\x00" * 160
    frame = decode_pcm_frame(encode_pcm_frame(pcm, StreamDirection.CLIENT_PCM))
    await daemon.handle_audio_frame("s1", frame)
    await daemon.handle_audio_frame("s1", frame)
    await daemon.wait_idle(timeout=2.0)
    # Echo gate dropped the utterance so brain was never called
    assert brain.seen_inputs == []

    # Now send clean transcript
    stt.transcript = "set a timer for 5 minutes"
    daemon.components.turn_detector = _FakeTurnDetector(complete_after=1)
    await daemon.handle_audio_frame("s1", frame)
    await daemon.wait_idle(timeout=2.0)
    assert brain.seen_inputs == ["set a timer for 5 minutes"]


@pytest.mark.asyncio
async def test_daemon_barge_in_flushes_playback_fast() -> None:
    tts = _SlowTTS(chunks=50, delay_s=0.02)
    brain = _FakeBrain(reply_text="This is a long spoken response that should be cut off.")
    daemon = VoxboxDaemon(
        config=DaemonConfig(auth_token=None),
        components=DaemonComponents(brain=brain, tts=tts),
    )

    turn_task = asyncio.create_task(daemon.handle_text_turn("s1", "tell me a story"))
    # Wait until TTS has emitted at least 1 chunk and playback is active
    for _ in range(50):
        if tts.emitted >= 1 and daemon.playback_active:
            break
        await asyncio.sleep(0.01)
    assert tts.emitted >= 1
    assert daemon.playback_active

    t0 = time.perf_counter()
    await daemon.trigger_barge_in("s1", reason="earbud_tap")
    barge_ms = (time.perf_counter() - t0) * 1000.0
    await asyncio.wait_for(turn_task, timeout=1.0)

    assert barge_ms < 10.0
    assert not daemon.playback_active
    assert tts.emitted < 50
    assert daemon.last_barge_in_reason == "earbud_tap"


@pytest.mark.asyncio
async def test_daemon_approval_roundtrip() -> None:
    daemon = VoxboxDaemon(config=DaemonConfig(auth_token=None))
    req_task = asyncio.create_task(
        daemon.request_approval(
            approval_id="apr-99",
            tool="send_message",
            summary="Send draft to team chat",
            sha256="abcdef0123456789",
            timeout_s=5.0,
        )
    )
    await asyncio.sleep(0.02)
    assert "apr-99" in daemon.pending_approvals
    resolved = await daemon.resolve_approval("s1", "apr-99", approved=True, token="tok-ok")
    assert resolved is True
    decision = await req_task
    assert decision.approved is True
    assert decision.approval_id == "apr-99"
    assert decision.token == "tok-ok"
    assert "apr-99" not in daemon.pending_approvals


@pytest.mark.asyncio
async def test_daemon_frame_bus_flush_and_dash_bus_history() -> None:
    from voxbox.protocol.frames import EndFrame, TTSAudioFrame

    daemon = VoxboxDaemon(config=DaemonConfig(auth_token=None))
    await daemon.publish_card(
        {
            "id": "c-dash-1",
            "kind": "route",
            "title": "Bus 42",
            "summary": "9 min",
            "payload": {"minutes": 9},
        }
    )
    recent = daemon.dash_bus.recent()
    assert len(recent) == 1
    assert recent[0].id == "c-dash-1"

    daemon.frame_bus.put_nowait(TTSAudioFrame(pcm=b"\x01\x02" * 160))
    daemon.frame_bus.put_nowait(TTSAudioFrame(pcm=b"\x03\x04" * 160))
    daemon.frame_bus.put_nowait(EndFrame(reason="eof"))

    flushed = await daemon.trigger_barge_in("s1", reason="user_interrupt")
    assert flushed == 2
    assert daemon.abort_signal.aborted is True

    remaining = []
    while not daemon.frame_bus.empty():
        remaining.append(daemon.frame_bus.get_nowait())
    assert any(isinstance(f, EndFrame) for f in remaining)


def test_daemon_from_settings_wires_real_brain_speech_gate_echo_and_memory(tmp_path) -> None:
    from voxbox.config import MemorySettings, VoxboxSettings

    settings = VoxboxSettings(
        data_dir=tmp_path / "data",
        memory=MemorySettings(db_path=tmp_path / "mem.sqlite3"),
    )
    daemon = VoxboxDaemon.from_settings(settings, auth_token="real-tok")
    try:
        client = TestClient(daemon.create_app())
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "hello", "token": "real-tok", "client": "e2e"})
            assert ws.receive_json()["type"] == "hello"

            ws.send_json({"type": "text", "text": "what time is it", "client_msg_id": "t0-1"})
            events = []
            for _ in range(20):
                msg = ws.receive()
                if msg.get("text") is not None:
                    import json

                    ev = json.loads(msg["text"])
                    events.append(ev)
                    if ev.get("type") == "metrics":
                        break
        say_ev = next(e for e in events if e["type"] == "say")
        assert say_ev["text"]
        assert any(e["type"] == "outbox_ack" and e["client_msg_id"] == "t0-1" for e in events)
    finally:
        if daemon.components.memory is not None and hasattr(daemon.components.memory, "close"):
            daemon.components.memory.close()


def test_voxbox_up_cli_launches_daemon_on_ephemeral_port(tmp_path) -> None:
    import json
    import os
    import socket
    import ssl
    import subprocess
    import sys
    import urllib.request

    # `voxbox up` now always serves WSS with the self-signed TOFU cert.
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    env = dict(os.environ)
    env["VOXBOX_DATA_DIR"] = str(tmp_path / "data")
    env["VOXBOX_OVERLAY_DIR"] = ""
    env["ZERO_OVERLAY_DIR"] = ""
    env.pop("VOXBOX_AUTH_TOKEN", None)

    proc = subprocess.Popen(
        [sys.executable, "-m", "voxbox.cli", "up", "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30.0
        health = None
        while time.monotonic() < deadline:
            assert proc.poll() is None, f"voxbox up exited early: {proc.stdout.read() if proc.stdout else ''}"
            try:
                with urllib.request.urlopen(f"https://127.0.0.1:{port}/health", timeout=0.5, context=ctx) as resp:
                    if resp.status == 200:
                        health = json.loads(resp.read().decode("utf-8"))
                        break
            except OSError:
                time.sleep(0.1)
        assert health is not None, proc.stdout.read() if proc.stdout else ""
        assert health["status"] == "ok"
        assert health["port"] == port

        with urllib.request.urlopen(f"https://127.0.0.1:{port}/", timeout=2.0, context=ctx) as hud:
            assert hud.status == 200
            assert b'id="voice-orb"' in hud.read()

        with urllib.request.urlopen(f"https://127.0.0.1:{port}/metrics", timeout=2.0, context=ctx) as mresp:
            assert mresp.status == 200
            metrics = json.loads(mresp.read().decode("utf-8"))
            assert metrics["status"] == "ok"
            assert metrics["rss_mb"] > 0
            assert "turns_completed" in metrics
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)





@pytest.mark.asyncio
async def test_delayed_speech_detection_keeps_bounded_lead_in_until_disconnect() -> None:
    frontend = _FakeFrontend(speech_active=False)
    daemon = VoxboxDaemon(components=DaemonComponents(
        frontend=frontend, turn_detector=_FakeTurnDetector(complete_after=5)
    ))
    frame = decode_pcm_frame(encode_pcm_frame(b"ab" * 320, StreamDirection.CLIENT_PCM))
    for _ in range(50):
        await daemon.handle_audio_frame("s1", frame)
    frontend.speech_active = True
    await daemon.handle_audio_frame("s1", frame)
    assert daemon._audio_buffers["s1"] == frame.payload * 16
    close = daemon.gateway.handlers.on_session_close
    assert close is not None
    await close("s1")
    assert "s1" not in daemon._audio_buffers
    assert "s1" not in daemon._speech_started
    assert "s1" not in daemon._silence_ms
