"""Streaming STT entrypoint: Moonshine default adapter, failover chain, and factory."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np

from voxbox.audio._models import find_model_path, pcm_to_float32
from voxbox.audio.stt_backends import (
    GroqSTTAdapter,
    ParakeetSTTAdapter,
    STTAdapter,
    SyncWhisperHTTPSTTAdapter,
    TranscriptEvent,
    ZipformerSTTAdapter,
    aiter_chunks,
    now_ms,
)

if TYPE_CHECKING:
    from voxbox.config import VoxboxSettings


class MoonshineSTTAdapter(STTAdapter):
    """Default CPU streaming STT backed by moonshine-voice."""

    name = "moonshine"

    def __init__(
        self,
        model_size: str = "small",
        *,
        language: str = "en",
        model_path: Path | str | None = None,
        offline: bool = False,
        update_interval_s: float = 0.2,
    ) -> None:
        self.model_size = model_size
        self.language = language
        self.model_path = Path(model_path).expanduser() if model_path is not None else None
        self.offline = offline
        self.update_interval_s = float(update_interval_s)
        self._transcriber: Any = None

    def _ensure_loaded(self) -> Any:
        if self._transcriber is not None:
            return self._transcriber
        from moonshine_voice import ModelArch, Transcriber, get_model_for_language

        arch = ModelArch.TINY_STREAMING if self.model_size == "tiny" else ModelArch.SMALL_STREAMING
        if self.model_path is not None:
            resolved_path, resolved_arch = str(self.model_path), arch
        elif self.offline:
            cached = find_model_path([f"moonshine/{self.model_size}-en"])
            if cached is None:
                raise FileNotFoundError(f"Moonshine offline model not found: {self.model_size}")
            resolved_path, resolved_arch = str(cached), arch
        else:
            resolved_path, resolved_arch = get_model_for_language(self.language, arch)
        self._transcriber = Transcriber(resolved_path, model_arch=resolved_arch)
        return self._transcriber

    async def transcribe_stream(
        self,
        audio_chunks: Iterable[bytes | np.ndarray] | AsyncIterable[bytes | np.ndarray],
        *,
        sample_rate: int = 16000,
    ) -> AsyncIterator[TranscriptEvent]:
        transcriber = await asyncio.to_thread(self._ensure_loaded)
        stream = transcriber.create_stream(update_interval=self.update_interval_s)
        stream.start()
        last_emitted = ""
        buffered: list[np.ndarray] = []
        try:
            async for chunk in aiter_chunks(audio_chunks):
                samples = pcm_to_float32(chunk)
                if len(samples) == 0:
                    continue
                buffered.append(samples)
                await asyncio.to_thread(stream.add_audio, samples.tolist(), sample_rate)
                tr = await asyncio.to_thread(stream.update_transcription)
                text = " ".join(line.text.strip() for line in tr.lines if line.text.strip()).strip()
                if text and text != last_emitted:
                    last_emitted = text
                    yield TranscriptEvent(text=text, is_final=False, confidence=0.9, ts_ms=now_ms())

            await asyncio.to_thread(stream.stop)
            tr_final = await asyncio.to_thread(
                stream.update_transcription, transcriber.MOONSHINE_FLAG_FORCE_UPDATE
            )
            final_text = " ".join(
                line.text.strip() for line in tr_final.lines if line.text.strip()
            ).strip()
            if not final_text and buffered:
                full = np.concatenate(buffered)
                res = await asyncio.to_thread(
                    transcriber.transcribe_without_streaming, full.tolist(), sample_rate
                )
                final_text = " ".join(
                    line.text.strip() for line in res.lines if line.text.strip()
                ).strip()
            yield TranscriptEvent(
                text=final_text or last_emitted,
                is_final=True,
                confidence=0.95 if (final_text or last_emitted) else 0.0,
                ts_ms=now_ms(),
            )
        finally:
            stream.close()

    def close(self) -> None:
        if self._transcriber is not None:
            self._transcriber.close()
            self._transcriber = None


class FallbackSTTAdapter(STTAdapter):
    """Failover wrapper chaining primary -> fallback STT adapters."""

    name = "fallback_stt"

    def __init__(self, adapters: list[STTAdapter]) -> None:
        if not adapters:
            raise ValueError("FallbackSTTAdapter requires at least one adapter")
        self.adapters = list(adapters)

    async def transcribe_stream(
        self,
        audio_chunks: Iterable[bytes | np.ndarray] | AsyncIterable[bytes | np.ndarray],
        *,
        sample_rate: int = 16000,
    ) -> AsyncIterator[TranscriptEvent]:
        cached_chunks = [ch async for ch in aiter_chunks(audio_chunks)]
        last_err: Exception | None = None
        for adapter in self.adapters:
            try:
                emitted = False
                async for ev in adapter.transcribe_stream(cached_chunks, sample_rate=sample_rate):
                    emitted = True
                    yield ev
                if emitted:
                    return
            except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
                last_err = exc
                continue
        if last_err is not None:
            raise last_err
        yield TranscriptEvent(text="", is_final=True, confidence=0.0, ts_ms=now_ms())

    def close(self) -> None:
        for adapter in self.adapters:
            adapter.close()


def create_stt_adapter(settings: VoxboxSettings, *, offline: bool = False) -> STTAdapter:
    """Construct an STTAdapter from VoxboxSettings."""
    provider = settings.stt.provider
    if provider == "moonshine":
        return MoonshineSTTAdapter(model_size=settings.stt.model_size, offline=offline)
    if provider == "parakeet":
        return ParakeetSTTAdapter()
    if provider == "zipformer":
        return ZipformerSTTAdapter()
    if provider == "whisper_http":
        return SyncWhisperHTTPSTTAdapter(base_url=settings.stt.whisper_http_url)
    if provider == "groq":
        return GroqSTTAdapter()
    raise ValueError(f"Unsupported STT provider: {provider}")


__all__ = [
    "FallbackSTTAdapter",
    "GroqSTTAdapter",
    "MoonshineSTTAdapter",
    "ParakeetSTTAdapter",
    "STTAdapter",
    "SyncWhisperHTTPSTTAdapter",
    "TranscriptEvent",
    "ZipformerSTTAdapter",
    "aiter_chunks",
    "create_stt_adapter",
]
