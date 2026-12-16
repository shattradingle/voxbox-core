"""Tests for clients.cli.console TUI and per-turn latency HUD."""

from __future__ import annotations

import io
import time
import wave
from collections.abc import AsyncIterator, Iterable, Iterator
from pathlib import Path

import numpy as np
import pytest

from clients.cli.console import (
    ConsoleTUI,
    TurnMetrics,
    format_card,
    format_hud_header,
    format_hud_line,
)
from voxbox.audio.echo import EchoGate
from voxbox.audio.frontend import AudioFrontend
from voxbox.audio.stt import STTAdapter, TranscriptEvent
from voxbox.audio.tts import StopSignal, TTSAdapter
from voxbox.audio.turn import TurnDetector
from voxbox.protocol.bus import AbortSignal, DashBus, FrameBus
from voxbox.protocol.frames import CardFrame

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "bench" / "fixtures"


class _FakeSTT(STTAdapter):
    def __init__(self, text: str) -> None:
        self._text = text

    async def transcribe_stream(
        self, audio_chunks: Iterable[bytes | np.ndarray], *, sample_rate: int = 16000
    ) -> AsyncIterator[TranscriptEvent]:
        _ = (audio_chunks, sample_rate)
        yield TranscriptEvent(text=self._text, is_final=True, confidence=0.99, ts_ms=time.monotonic() * 1000.0)


class _FakeTTS(TTSAdapter):
    sample_rate = 24000

    def synthesize_stream(self, text: str, stop_event: StopSignal | None = None) -> Iterator[bytes]:
        _ = text
        for _ in range(5):
            if stop_event is not None and stop_event.is_set():
                break
            yield (np.ones(960, dtype=np.int16) * 500).tobytes()


def test_hud_formatting_and_card_rendering() -> None:
    header = format_hud_header()
    for col in ("VAD/EOU", "STT", "LLM TTFT", "TTS TTFA", "TOTAL", "RSS MB"):
        assert col in header

    metrics = TurnMetrics(
        vad_eou_ms=42.0,
        stt_ms=115.0,
        llm_ttft_ms=180.0,
        tts_ttfa_ms=48.0,
        total_ms=385.0,
        rss_mb=312.4,
        user_text="what time is it",
        reply_text="It is half past four.",
    )
    line = format_hud_line(metrics)
    assert "42ms" in line
    assert "115ms" in line
    assert "180ms" in line
    assert "48ms" in line
    assert "385ms" in line
    assert "312.4 MB" in line

    card = CardFrame("c-1", "route", "Walk to Station", "14 min walk", {"eta": 14}, [{"label": "Open"}])
    rendered = format_card(card)
    assert "Walk to Station" in rendered
    assert "14 min walk" in rendered


@pytest.mark.asyncio
async def test_console_audio_turn_echo_gate_and_dashbus_cards() -> None:
    out = io.StringIO()
    frame_bus = FrameBus()
    dash_bus = DashBus()

    async def _reply(text: str, abort_signal: AbortSignal) -> str:
        assert not abort_signal.aborted
        dash_bus.publish(CardFrame("c-99", "timer", "Timer Set", f"Handled: {text}", {}, []))
        return "Got it. Timer set for ten minutes."

    tui = ConsoleTUI(
        frame_bus=frame_bus,
        dash_bus=dash_bus,
        frontend=AudioFrontend(backend="energy"),
        turn_detector=TurnDetector(backend="silence", trailing_silence_ms=100),
        echo_gate=EchoGate(),
        stt=_FakeSTT("set a timer for ten minutes"),
        tts=_FakeTTS(),
        reply_fn=_reply,
        out=out,
    )

    with wave.open(str(FIXTURES_DIR / "short_got_it.wav"), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())

    metrics = await tui.run_audio_turn(pcm)
    assert metrics.echo_dropped is False
    assert metrics.user_text == "set a timer for ten minutes"
    assert metrics.reply_text == "Got it. Timer set for ten minutes."
    assert metrics.total_ms >= 0.0
    assert metrics.rss_mb > 0.0
    rendered_out = out.getvalue()
    assert "VAD/EOU" in rendered_out
    assert "Timer Set" in rendered_out

    # Echo bleed during active playback is dropped before LLM/TTS
    echo_tui = ConsoleTUI(
        frame_bus=FrameBus(),
        dash_bus=DashBus(),
        frontend=AudioFrontend(backend="energy"),
        turn_detector=TurnDetector(backend="silence", trailing_silence_ms=100),
        echo_gate=EchoGate(),
        stt=_FakeSTT("timer set for ten minutes"),
        tts=_FakeTTS(),
        reply_fn=_reply,
        out=io.StringIO(),
    )
    dropped = await echo_tui.run_audio_turn(
        pcm,
        playback_active=True,
        last_spoken="Got it. Timer set for ten minutes.",
    )
    assert dropped.echo_dropped is True
    assert dropped.reply_text == ""


@pytest.mark.asyncio
async def test_console_repl_barge_in_and_commands() -> None:
    out = io.StringIO()
    frame_bus = FrameBus()
    dash_bus = DashBus()
    tui = ConsoleTUI(frame_bus=frame_bus, dash_bus=dash_bus, tts=_FakeTTS(), out=out)

    await tui.run_repl(["hello there", "/barge", "/metrics", "/quit"])
    assert frame_bus.abort_signal.aborted is True
    text = out.getvalue()
    assert "VAD/EOU" in text
    assert "barge-in" in text.lower()
