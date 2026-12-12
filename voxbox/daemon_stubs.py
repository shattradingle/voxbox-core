"""Fallback pipeline components used when real audio/brain models are not wired."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from typing import Any

from voxbox.daemon_types import BrainReply, FrontendEvent, TranscriptEvent, TurnDecision


class PassthroughFrontend:
    """Default energy-threshold frontend used when audio modules are not wired yet."""

    def __init__(self, rms_threshold: float = 0.015) -> None:
        self._threshold = rms_threshold

    def process(self, pcm_16k_int16: bytes) -> FrontendEvent:
        if len(pcm_16k_int16) < 2:
            return FrontendEvent(speech_active=False, audio_16k=pcm_16k_int16)
        samples = len(pcm_16k_int16) // 2
        total = 0.0
        for i in range(0, samples * 2, 2):
            val = int.from_bytes(pcm_16k_int16[i : i + 2], "little", signed=True) / 32768.0
            total += val * val
        rms = math.sqrt(total / max(1, samples))
        return FrontendEvent(
            speech_active=rms >= self._threshold,
            audio_16k=pcm_16k_int16,
            speaker_verified=True,
        )


class SimpleTurnDetector:
    """Default trailing-silence turn detector."""

    def __init__(self, trailing_silence_ms: float = 350.0) -> None:
        self._trailing_silence_ms = trailing_silence_ms

    def evaluate(self, audio_16k_tail: bytes, vad_active: bool, silence_ms: float) -> TurnDecision:
        _ = audio_16k_tail
        complete = (not vad_active) and silence_ms >= self._trailing_silence_ms
        return TurnDecision(
            complete=complete,
            prob=1.0 if complete else 0.0,
            reason="trailing_silence" if complete else "speaking",
        )


class StubSTT:
    async def transcribe_stream(self, audio_pcm: bytes) -> AsyncIterator[TranscriptEvent]:
        _ = audio_pcm
        if False:
            yield TranscriptEvent(text="", is_final=True)


class StubTTS:
    """Lightweight PCM chunk emitter for test/headless operation when no TTS model is loaded."""

    async def synthesize_stream(self, text: str, stop_event: Any) -> AsyncIterator[bytes]:
        if not text.strip() or stop_event.is_set():
            return
        yield b"\x00" * 640


class EchoBrain:
    async def respond(self, transcript: str, context: dict[str, Any]) -> BrainReply:
        _ = context
        return BrainReply(text=f"Heard: {transcript}", tier="fallback")


