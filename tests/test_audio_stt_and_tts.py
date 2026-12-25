"""Tests for voxbox.audio.stt and voxbox.audio.tts (Moonshine, HTTP/Groq, Pocket-TTS, Piper, chunker)."""

from __future__ import annotations

import gc
import os
import threading
import time
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from voxbox.audio.stt import (
    FallbackSTTAdapter,
    GroqSTTAdapter,
    MoonshineSTTAdapter,
    SyncWhisperHTTPSTTAdapter,
    TranscriptEvent,
)
from voxbox.audio.tts import (
    ClauseChunker,
    PiperTTSAdapter,
    PocketTTSAdapter,
    pad_short_phrase,
    redact_secrets,
)
from voxbox.protocol.bus import AbortSignal

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "bench" / "fixtures"


def _read_wav_bytes(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        return wf.readframes(wf.getnframes())


def _find_optional_model(rel_candidates: list[str]) -> Path | None:
    roots: list[Path] = []
    for key in ("VOXBOX_MODEL_DIR", "VOXBOX_EXTRA_MODEL_DIRS"):
        raw = os.environ.get(key, "").strip()
        if raw:
            for part in raw.split(os.pathsep):
                if part.strip():
                    roots.append(Path(part.strip()).expanduser())
    roots.append(Path.home() / ".local" / "share" / "voxbox" / "models")
    for root in roots:
        for rel in rel_candidates:
            cand = root / rel
            if cand.exists():
                return cand
    return None


@pytest.mark.asyncio
async def test_moonshine_streaming_stt_clean_and_short() -> None:
    adapter = MoonshineSTTAdapter(model_size="tiny")
    try:
        short_pcm = _read_wav_bytes(FIXTURES_DIR / "short_got_it.wav")
        chunk_bytes = 3200  # 100 ms of 16 kHz int16 mono

        async def _chunks(raw: bytes):
            for i in range(0, len(raw), chunk_bytes):
                yield raw[i : i + chunk_bytes]

        events = [ev async for ev in adapter.transcribe_stream(_chunks(short_pcm))]
        assert events, "Expected at least one TranscriptEvent"
        assert all(isinstance(e, TranscriptEvent) for e in events)
        finals = [e for e in events if e.is_final]
        assert finals
        final_text = finals[-1].text.lower()
        assert "got" in final_text and "it" in final_text

        clean_pcm = _read_wav_bytes(FIXTURES_DIR / "clean_speech.wav")
        clean_ev = await adapter.transcribe(clean_pcm)
        assert clean_ev.is_final is True
        assert "calendar" in clean_ev.text.lower() or "umbrella" in clean_ev.text.lower()
    finally:
        adapter.close()
        gc.collect()


@pytest.mark.asyncio
async def test_sync_whisper_http_groq_and_fallback_stt() -> None:
    wav_pcm = _read_wav_bytes(FIXTURES_DIR / "short_got_it.wav")

    def _whisper_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/inference"
        assert b"RIFF" in request.content
        return httpx.Response(200, json={"text": "got it from whisper"})

    whisper_client = httpx.AsyncClient(transport=httpx.MockTransport(_whisper_handler))
    whisper = SyncWhisperHTTPSTTAdapter(base_url="http://mock-whisper", client=whisper_client)
    try:
        ev = await whisper.transcribe(wav_pcm)
        assert ev.is_final is True
        assert ev.text == "got it from whisper"
    finally:
        await whisper_client.aclose()

    def _groq_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer test-groq-token"
        assert b"RIFF" in request.content
        return httpx.Response(200, json={"text": "got it from groq"})

    groq_client = httpx.AsyncClient(transport=httpx.MockTransport(_groq_handler))
    groq = GroqSTTAdapter(api_key="test-groq-token", client=groq_client)
    try:
        ev = await groq.transcribe(wav_pcm)
        assert ev.is_final is True
        assert ev.text == "got it from groq"
    finally:
        await groq_client.aclose()

    # Fallback chain recovers when primary raises
    def _fail_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    fail_client = httpx.AsyncClient(transport=httpx.MockTransport(_fail_handler))
    ok_client = httpx.AsyncClient(transport=httpx.MockTransport(_whisper_handler))
    chain = FallbackSTTAdapter(
        [
            SyncWhisperHTTPSTTAdapter(base_url="http://down", client=fail_client),
            SyncWhisperHTTPSTTAdapter(base_url="http://up", client=ok_client),
        ]
    )
    try:
        ev = await chain.transcribe(wav_pcm)
        assert ev.text == "got it from whisper"
    finally:
        await fail_client.aclose()
        await ok_client.aclose()


def test_clause_chunker_passthrough_first_and_secret_redaction() -> None:
    chunker = ClauseChunker(passthrough_first=1, min_first_chars=6)
    tokens = ["Sure, ", "I checked ", "your timer. ", "Five minutes ", "left!"]
    emitted: list[str] = []
    for tok in tokens:
        emitted.extend(chunker.push(tok))
    emitted.extend(chunker.flush())
    assert len(emitted) >= 2
    assert emitted[0].startswith("Sure")
    assert "Five minutes left!" in emitted[-1]

    fake_sk = "sk" + "-test1234567890abcdef"
    fake_gh = "ghp" + "_secret9876543210abcd"
    leaked = f"Your key is {fake_sk} and {fake_gh} ok."
    redacted = redact_secrets(leaked)
    assert fake_sk not in redacted
    assert fake_gh not in redacted
    assert "[redacted]" in redacted

    padded, applied = pad_short_phrase("got it", max_words=3)
    assert applied is True
    assert padded != "got it"


def test_pocket_tts_ttfa_on_got_it_and_interrupt_abort() -> None:
    """Mandatory TTS TTFA test on 'got it': frame-1 streaming < 150 ms warm + short-phrase pad."""
    adapter = PocketTTSAdapter(variant="english_18m_2026-10", short_phrase_max_words=3)
    try:
        # Warmup call so torch kernels & prompt state are warm
        warm_chunks = list(adapter.synthesize_stream("ready now"))
        assert warm_chunks

        # Measure TTFA on "got it" (<= 3 words, short-phrase pad applied)
        t0 = time.perf_counter()
        ttfa_ms: float | None = None
        chunks: list[bytes] = []
        for pcm in adapter.synthesize_stream("got it"):
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(pcm)
        assert ttfa_ms is not None
        assert ttfa_ms < 150.0, f"Pocket-TTS warm TTFA on 'got it' too high: {ttfa_ms:.1f} ms"
        raw = b"".join(chunks)
        arr = np.frombuffer(raw, dtype=np.int16)
        assert len(arr) > 2400, "Short phrase 'got it' clipped or empty"
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        assert rms > 100.0

        # AbortSignal cancels mid-utterance promptly
        sig = AbortSignal()
        aborted_chunks: list[bytes] = []
        for pcm in adapter.synthesize_stream(
            "This is a longer sentence with several clauses so interruption halts it cleanly.",
            stop_event=sig,
        ):
            aborted_chunks.append(pcm)
            if len(aborted_chunks) == 2:
                sig.abort("barge_in")
        assert len(aborted_chunks) <= 4
    finally:
        adapter.close()
        gc.collect()


def test_piper_tts_streaming_and_interrupt_abort() -> None:
    model_path = _find_optional_model(["piper-en_GB-alan-medium/en_GB-alan-medium.onnx"])
    if model_path is None:
        pytest.skip("Piper model not present locally")
    adapter = PiperTTSAdapter(model_path=model_path)
    try:
        chunks = list(adapter.synthesize_stream("Got it. Timer set for ten minutes."))
        assert chunks
        pcm = np.frombuffer(b"".join(chunks), dtype=np.int16)
        assert len(pcm) > 4000
        assert float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) > 100.0

        stop_ev = threading.Event()
        stop_ev.set()
        stopped_chunks = list(adapter.synthesize_stream("Should not synthesize.", stop_event=stop_ev))
        assert stopped_chunks == []

        # Mid-stream abort after chunk 1 must return in < 120 ms without synthesizing next sentence
        mid_stop = threading.Event()
        multi_text = (
            "First sentence sets a ten minute timer. "
            "Second sentence explains the full forecast in detail. "
            "Third sentence lists every station along the route."
        )
        t_abort_start: float | None = None
        seen = 0
        for _ in adapter.synthesize_stream(multi_text, stop_event=mid_stop):
            seen += 1
            if seen == 1:
                t_abort_start = time.perf_counter()
                mid_stop.set()
        assert t_abort_start is not None
        abort_ms = (time.perf_counter() - t_abort_start) * 1000.0
        assert seen == 1
        assert abort_ms < 120.0, f"Piper mid-stream abort too slow: {abort_ms:.2f} ms"
    finally:
        adapter.close()
        gc.collect()
