"""STT base interface and backends: Parakeet int8, Zipformer, sync-whisper HTTP, Groq."""

from __future__ import annotations

import asyncio
import os
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from voxbox.audio._models import find_model_path, pcm_to_float32, pcm_to_wav_bytes


def now_ms() -> float:
    return time.monotonic() * 1000.0


async def aiter_chunks(
    chunks: Iterable[bytes | np.ndarray] | AsyncIterable[bytes | np.ndarray],
) -> AsyncIterator[bytes | np.ndarray]:
    if isinstance(chunks, AsyncIterable):
        async for chunk in chunks:
            yield chunk
    else:
        for chunk in chunks:
            yield chunk


@dataclass(frozen=True)
class TranscriptEvent:
    """Interim or final speech-to-text event."""

    text: str
    is_final: bool
    confidence: float = 1.0
    ts_ms: float = 0.0


class STTAdapter(ABC):
    """Base interface for streaming and single-shot speech-to-text adapters."""

    name: str = "stt"

    @abstractmethod
    def transcribe_stream(
        self,
        audio_chunks: Iterable[bytes | np.ndarray] | AsyncIterable[bytes | np.ndarray],
        *,
        sample_rate: int = 16000,
    ) -> AsyncIterator[TranscriptEvent]:
        """Yield interim and final TranscriptEvent items for an audio stream."""

    async def transcribe(
        self,
        pcm_16k: bytes | np.ndarray,
        *,
        sample_rate: int = 16000,
    ) -> TranscriptEvent:
        last: TranscriptEvent | None = None
        async for ev in self.transcribe_stream([pcm_16k], sample_rate=sample_rate):
            last = ev
        if last is None:
            return TranscriptEvent(text="", is_final=True, confidence=0.0, ts_ms=now_ms())
        if not last.is_final:
            return TranscriptEvent(
                text=last.text, is_final=True, confidence=last.confidence, ts_ms=now_ms()
            )
        return last

    def close(self) -> None:
        return None


class _BufferedSTTAdapter(STTAdapter):
    """Base class for utterance-buffered STT backends (Parakeet, HTTP Whisper, Groq)."""

    @abstractmethod
    async def _transcribe_buffer(self, audio: np.ndarray, sample_rate: int) -> TranscriptEvent:
        """Transcribe a concatenated float32 mono buffer."""

    def _preflight_check(self) -> None:
        return None

    async def transcribe_stream(
        self,
        audio_chunks: Iterable[bytes | np.ndarray] | AsyncIterable[bytes | np.ndarray],
        *,
        sample_rate: int = 16000,
    ) -> AsyncIterator[TranscriptEvent]:
        self._preflight_check()
        parts: list[np.ndarray] = []
        async for chunk in aiter_chunks(audio_chunks):
            arr = pcm_to_float32(chunk)
            if len(arr):
                parts.append(arr)
        if not parts:
            yield TranscriptEvent(text="", is_final=True, confidence=0.0, ts_ms=now_ms())
            return
        yield await self._transcribe_buffer(np.concatenate(parts), sample_rate)


async def _post_wav_transcription(
    url: str,
    wav_bytes: bytes,
    *,
    form_data: dict[str, str],
    headers: dict[str, str] | None,
    timeout_s: float,
    external_client: httpx.AsyncClient | None,
) -> TranscriptEvent:
    owns_client = external_client is None
    client = external_client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await client.post(
            url,
            headers=headers,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data=form_data,
            timeout=timeout_s,
        )
        resp.raise_for_status()
        text = str(resp.json().get("text", "")).strip()
        return TranscriptEvent(
            text=text, is_final=True, confidence=0.95 if text else 0.0, ts_ms=now_ms()
        )
    finally:
        if owns_client:
            await client.aclose()


class ParakeetSTTAdapter(_BufferedSTTAdapter):
    """2nd-pass high-accuracy CPU STT backed by sherpa-onnx Parakeet TDT 0.6B int8."""

    name = "parakeet"

    def __init__(self, model_dir: Path | str | None = None, num_threads: int = 4) -> None:
        self._explicit_dir = model_dir
        self._num_threads = max(1, int(num_threads))
        self._recognizer: Any = None

    def _ensure_loaded(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer
        resolved = find_model_path(
            [
                "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
                "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
            ],
            explicit=self._explicit_dir,
        )
        if resolved is None:
            raise FileNotFoundError("Parakeet int8 model directory not found")
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(resolved / "encoder.int8.onnx"),
            decoder=str(resolved / "decoder.int8.onnx"),
            joiner=str(resolved / "joiner.int8.onnx"),
            tokens=str(resolved / "tokens.txt"),
            num_threads=self._num_threads,
            sample_rate=16000,
            feature_dim=80,
            model_type="nemo_transducer",
        )
        return self._recognizer

    async def _transcribe_buffer(self, audio: np.ndarray, sample_rate: int) -> TranscriptEvent:
        rec = await asyncio.to_thread(self._ensure_loaded)

        def _decode() -> str:
            st = rec.create_stream()
            st.accept_waveform(sample_rate, audio)
            rec.decode_stream(st)
            return str(st.result.text).strip()

        text = await asyncio.to_thread(_decode)
        return TranscriptEvent(
            text=text, is_final=True, confidence=0.95 if text else 0.0, ts_ms=now_ms()
        )

    def close(self) -> None:
        self._recognizer = None


class ZipformerSTTAdapter(STTAdapter):
    """Low-RAM online streaming STT backed by sherpa-onnx streaming-en Zipformer."""

    name = "zipformer"

    def __init__(self, model_dir: Path | str | None = None, num_threads: int = 4) -> None:
        self._explicit_dir = model_dir
        self._num_threads = max(1, int(num_threads))
        self._recognizer: Any = None

    def _ensure_loaded(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer
        resolved = find_model_path(["streaming-en"], explicit=self._explicit_dir)
        if resolved is None:
            raise FileNotFoundError("streaming-en Zipformer model directory not found")
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(resolved / "encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
            decoder=str(resolved / "decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
            joiner=str(resolved / "joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
            tokens=str(resolved / "tokens.txt"),
            num_threads=self._num_threads,
            sample_rate=16000,
            feature_dim=80,
            enable_endpoint_detection=True,
        )
        return self._recognizer

    async def transcribe_stream(
        self,
        audio_chunks: Iterable[bytes | np.ndarray] | AsyncIterable[bytes | np.ndarray],
        *,
        sample_rate: int = 16000,
    ) -> AsyncIterator[TranscriptEvent]:
        rec = await asyncio.to_thread(self._ensure_loaded)
        st = rec.create_stream()
        last_text = ""
        async for chunk in aiter_chunks(audio_chunks):
            arr = pcm_to_float32(chunk)
            if len(arr) == 0:
                continue

            def _step(samples: np.ndarray) -> str:
                st.accept_waveform(sample_rate, samples)
                while rec.is_ready(st):
                    rec.decode_stream(st)
                return str(rec.get_result(st)).strip()

            text = await asyncio.to_thread(_step, arr)
            if text and text != last_text:
                last_text = text
                yield TranscriptEvent(text=text, is_final=False, confidence=0.85, ts_ms=now_ms())

        def _finish() -> str:
            st.input_finished()
            while rec.is_ready(st):
                rec.decode_stream(st)
            return str(rec.get_result(st)).strip()

        final_text = await asyncio.to_thread(_finish)
        yield TranscriptEvent(
            text=final_text or last_text,
            is_final=True,
            confidence=0.92 if (final_text or last_text) else 0.0,
            ts_ms=now_ms(),
        )

    def close(self) -> None:
        self._recognizer = None


class SyncWhisperHTTPSTTAdapter(_BufferedSTTAdapter):
    """Read-only HTTP client for local Vulkan whisper-server (e.g. :8093/inference)."""

    name = "whisper_http"

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float = 12.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        raw_url = base_url or os.environ.get("VOXBOX_WHISPER_URL", "http://127.0.0.1:8093")
        self.base_url = raw_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._external_client = client

    async def _transcribe_buffer(self, audio: np.ndarray, sample_rate: int) -> TranscriptEvent:
        wav_bytes = pcm_to_wav_bytes(audio, sample_rate=sample_rate)
        return await _post_wav_transcription(
            f"{self.base_url}/inference",
            wav_bytes,
            form_data={"response_format": "json", "temperature": "0.0"},
            headers=None,
            timeout_s=self.timeout_s,
            external_client=self._external_client,
        )


class GroqSTTAdapter(_BufferedSTTAdapter):
    """Cloud fallback STT via Groq Whisper API (key read from env only)."""

    name = "groq"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "whisper-large-v3-turbo",
        timeout_s: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        raw_base = base_url or os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        self.base_url = raw_base.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)
        self._external_client = client

    def _preflight_check(self) -> None:
        if not self._api_key:
            raise RuntimeError("GROQ_API_KEY is not configured")

    async def _transcribe_buffer(self, audio: np.ndarray, sample_rate: int) -> TranscriptEvent:
        wav_bytes = pcm_to_wav_bytes(audio, sample_rate=sample_rate)
        return await _post_wav_transcription(
            f"{self.base_url}/audio/transcriptions",
            wav_bytes,
            form_data={"model": self.model, "response_format": "json"},
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout_s=self.timeout_s,
            external_client=self._external_client,
        )


__all__ = [
    "GroqSTTAdapter",
    "ParakeetSTTAdapter",
    "STTAdapter",
    "SyncWhisperHTTPSTTAdapter",
    "TranscriptEvent",
    "ZipformerSTTAdapter",
    "aiter_chunks",
    "now_ms",
]
