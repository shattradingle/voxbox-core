"""Streaming CPU TTS entrypoint: ClauseChunker, adapter re-exports, and factory."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from voxbox.audio.tts_backends import (
    SECRET_RES,
    KokoroONNXAdapter,
    PiperTTSAdapter,
    PocketTTSAdapter,
    StopSignal,
    TTSAdapter,
    bridge_stop_event,
    is_stopped,
    pad_short_phrase,
    redact_secrets,
)

if TYPE_CHECKING:
    from voxbox.config import VoxboxSettings


class ClauseChunker:
    """Streams LLM text deltas into speakable clauses with fast clause-1 passthrough."""

    _FIRST_SPLIT = re.compile(r"([.!?;:,]\s+)")
    _SENT_SPLIT = re.compile(r"([.!?]\s+)")

    def __init__(self, passthrough_first: int = 1, min_first_chars: int = 8) -> None:
        self.passthrough_first = max(0, int(passthrough_first))
        self.min_first_chars = max(1, int(min_first_chars))
        self._buf = ""
        self._emitted_count = 0

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        out: list[str] = []
        while True:
            use_fast = self._emitted_count < self.passthrough_first
            splitter = self._FIRST_SPLIT if use_fast else self._SENT_SPLIT
            match = splitter.search(self._buf)
            if not match:
                break
            cut = match.end()
            candidate = self._buf[:cut].strip()
            if use_fast and len(candidate) < self.min_first_chars:
                next_match = splitter.search(self._buf, pos=cut)
                if not next_match:
                    break
                cut = next_match.end()
                candidate = self._buf[:cut].strip()
            self._buf = self._buf[cut:]
            if candidate:
                out.append(redact_secrets(candidate))
                self._emitted_count += 1
        return out

    def flush(self) -> list[str]:
        rem = self._buf.strip()
        self._buf = ""
        if not rem:
            return []
        self._emitted_count += 1
        return [redact_secrets(rem)]


def create_tts_adapter(settings: VoxboxSettings) -> TTSAdapter:
    """Construct a TTSAdapter from VoxboxSettings."""
    provider = settings.tts.provider
    if provider == "pocket":
        return PocketTTSAdapter(
            variant=settings.tts.pocket_variant,
            quantize=settings.tts.pocket_quantize,
            short_phrase_max_words=settings.tts.short_phrase_max_words,
        )
    if provider == "kokoro":
        return KokoroONNXAdapter()
    if provider == "piper":
        return PiperTTSAdapter(voice=settings.tts.piper_voice)
    raise ValueError(f"Unsupported TTS provider: {provider}")


__all__ = [
    "SECRET_RES",
    "ClauseChunker",
    "KokoroONNXAdapter",
    "PiperTTSAdapter",
    "PocketTTSAdapter",
    "StopSignal",
    "TTSAdapter",
    "bridge_stop_event",
    "create_tts_adapter",
    "is_stopped",
    "pad_short_phrase",
    "redact_secrets",
]
