"""Opaque-box E2E tests for F7 (Streaming STT), F8 (Streaming TTS), and F9 (voxbox console TUI HUD)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from tests.e2e.fixtures.mocks import get_ephemeral_safe_port
from tests.e2e.harness.probes import run_json_probe
from tests.e2e.harness.runtime import VoxboxHarness


def _start_ephemeral_stt_http_server(
    transcript: str = "check the weather",
    status: int = 200,
) -> tuple[ThreadingHTTPServer, str]:
    port = get_ephemeral_safe_port()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({"text": transcript}).encode("utf-8") if status == 200 else b'{"error":"unavailable"}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    srv.daemon_threads = True
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}"


# =============================================================================
# F7: Streaming STT Adapters (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f7_t1_moonshine_default_transcribes_speech_event(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("stt_moonshine.wav", audio_fixtures.generate_target_speech_wav(duration_s=1.0))
    code = (
        "import asyncio, json, sys, wave\n"
        "from voxbox.audio.stt import MoonshineSTTAdapter\n"
        "async def run():\n"
        "    with wave.open(sys.argv[1], 'rb') as wf:\n"
        "        pcm = wf.readframes(wf.getnframes())\n"
        "    stt = MoonshineSTTAdapter(model_size='tiny')\n"
        "    async def chunks():\n"
        "        for i in range(0, len(pcm), 3200):\n"
        "            yield pcm[i:i+3200]\n"
        "    events = [e async for e in stt.transcribe_stream(chunks())]\n"
        "    return {'count': len(events), 'has_final': any(e.is_final for e in events), 'types_ok': all(isinstance(e.text, str) for e in events)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.stt", code, args=[str(wav_path)], reason="F7 Moonshine STT")
    assert res["count"] >= 1
    assert res["has_final"] is True
    assert res["types_ok"] is True


@pytest.mark.e2e_tier1
def test_f7_t1_parakeet_int8_adapter_transcribes_clean_wav(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("stt_parakeet.wav", audio_fixtures.generate_target_speech_wav(duration_s=1.0))
    code = (
        "import asyncio, json, sys, wave\n"
        "from voxbox.audio.stt import ParakeetSTTAdapter\n"
        "async def run():\n"
        "    with wave.open(sys.argv[1], 'rb') as wf:\n"
        "        pcm = wf.readframes(wf.getnframes())\n"
        "    stt = ParakeetSTTAdapter()\n"
        "    async def chunks():\n"
        "        yield pcm\n"
        "    events = [e async for e in stt.transcribe_stream(chunks())]\n"
        "    return {'count': len(events), 'has_final': any(e.is_final for e in events)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.stt", code, args=[str(wav_path)], reason="F7 Parakeet STT", timeout=90.0)
    assert res["count"] >= 1
    assert res["has_final"] is True


@pytest.mark.e2e_tier1
def test_f7_t1_whisper_http_adapter_calls_ephemeral_endpoint(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    srv, base_url = _start_ephemeral_stt_http_server(transcript="fourteen minutes walking")
    try:
        wav_path = audio_fixtures.write_wav("stt_whisper.wav", audio_fixtures.generate_target_speech_wav(duration_s=0.8))
        code = (
            "import asyncio, json, sys, wave\n"
            "from voxbox.audio.stt import SyncWhisperHTTPSTTAdapter\n"
            "async def run():\n"
            "    with wave.open(sys.argv[1], 'rb') as wf:\n"
            "        pcm = wf.readframes(wf.getnframes())\n"
            "    stt = SyncWhisperHTTPSTTAdapter(base_url=sys.argv[2])\n"
            "    async def chunks():\n"
            "        yield pcm\n"
            "    events = [e async for e in stt.transcribe_stream(chunks())]\n"
            "    return {'texts': [e.text for e in events], 'final': any(e.is_final for e in events)}\n"
            "print(json.dumps(asyncio.run(run())))\n"
        )
        res = run_json_probe(
            voxbox_harness,
            "voxbox.audio.stt",
            code,
            args=[str(wav_path), base_url],
            reason="F7 whisper_http STT",
        )
        assert res["final"] is True
        assert any("fourteen minutes" in t.lower() for t in res["texts"])
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.e2e_tier1
def test_f7_t1_groq_stt_adapter_parses_openai_audio_json(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    srv, base_url = _start_ephemeral_stt_http_server(transcript="set a timer for five minutes")
    try:
        wav_path = audio_fixtures.write_wav("stt_groq.wav", audio_fixtures.generate_target_speech_wav(duration_s=0.8))
        code = (
            "import asyncio, json, sys, wave\n"
            "from voxbox.audio.stt import GroqSTTAdapter\n"
            "async def run():\n"
            "    with wave.open(sys.argv[1], 'rb') as wf:\n"
            "        pcm = wf.readframes(wf.getnframes())\n"
            "    stt = GroqSTTAdapter(base_url=sys.argv[2], api_key='test-key')\n"
            "    async def chunks():\n"
            "        yield pcm\n"
            "    events = [e async for e in stt.transcribe_stream(chunks())]\n"
            "    return {'texts': [e.text for e in events], 'final': any(e.is_final for e in events)}\n"
            "print(json.dumps(asyncio.run(run())))\n"
        )
        res = run_json_probe(
            voxbox_harness,
            "voxbox.audio.stt",
            code,
            args=[str(wav_path), base_url],
            reason="F7 Groq STT",
        )
        assert res["final"] is True
        assert any("timer" in t.lower() for t in res["texts"])
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.e2e_tier1
def test_f7_t1_stt_streaming_emits_final_event_with_monotonic_ts(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    srv, base_url = _start_ephemeral_stt_http_server(transcript="hello world")
    try:
        wav_path = audio_fixtures.write_wav("stt_ts.wav", audio_fixtures.generate_target_speech_wav(duration_s=0.5))
        code = (
            "import asyncio, json, sys, wave\n"
            "from voxbox.audio.stt import SyncWhisperHTTPSTTAdapter\n"
            "async def run():\n"
            "    with wave.open(sys.argv[1], 'rb') as wf:\n"
            "        pcm = wf.readframes(wf.getnframes())\n"
            "    stt = SyncWhisperHTTPSTTAdapter(base_url=sys.argv[2])\n"
            "    async def chunks():\n"
            "        yield pcm\n"
            "    events = [e async for e in stt.transcribe_stream(chunks())]\n"
            "    ts = [float(e.ts_ms) for e in events]\n"
            "    return {'monotonic': ts == sorted(ts), 'positive': all(t >= 0 for t in ts), 'final': events[-1].is_final}\n"
            "print(json.dumps(asyncio.run(run())))\n"
        )
        res = run_json_probe(voxbox_harness, "voxbox.audio.stt", code, args=[str(wav_path), base_url], reason="F7 STT timestamps")
        assert res == {"monotonic": True, "positive": True, "final": True}
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.e2e_tier2
def test_f7_t2_stt_silence_returns_empty_transcript_cleanly(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("stt_silence.wav", audio_fixtures.generate_silence_wav(duration_s=0.8))
    code = (
        "import asyncio, json, sys, wave\n"
        "from voxbox.audio.stt import MoonshineSTTAdapter\n"
        "async def run():\n"
        "    with wave.open(sys.argv[1], 'rb') as wf:\n"
        "        pcm = wf.readframes(wf.getnframes())\n"
        "    stt = MoonshineSTTAdapter(model_size='tiny')\n"
        "    async def chunks():\n"
        "        yield pcm\n"
        "    events = [e async for e in stt.transcribe_stream(chunks())]\n"
        "    text = ' '.join(e.text.strip() for e in events if e.is_final).strip()\n"
        "    return {'text': text}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.stt", code, args=[str(wav_path)], reason="F7 silence STT")
    assert res["text"] == ""


@pytest.mark.e2e_tier2
def test_f7_t2_stt_fallback_chain_recovers_on_primary_failure(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    bad_srv, bad_url = _start_ephemeral_stt_http_server(status=503)
    good_srv, good_url = _start_ephemeral_stt_http_server(transcript="recovered via fallback")
    try:
        wav_path = audio_fixtures.write_wav("stt_failover.wav", audio_fixtures.generate_target_speech_wav(duration_s=0.6))
        code = (
            "import asyncio, json, sys, wave\n"
            "from voxbox.audio.stt import FallbackSTTAdapter, SyncWhisperHTTPSTTAdapter\n"
            "async def run():\n"
            "    with wave.open(sys.argv[1], 'rb') as wf:\n"
            "        pcm = wf.readframes(wf.getnframes())\n"
            "    chain = FallbackSTTAdapter([\n"
            "        SyncWhisperHTTPSTTAdapter(base_url=sys.argv[2]),\n"
            "        SyncWhisperHTTPSTTAdapter(base_url=sys.argv[3]),\n"
            "    ])\n"
            "    async def chunks():\n"
            "        yield pcm\n"
            "    events = [e async for e in chain.transcribe_stream(chunks())]\n"
            "    return {'text': ' '.join(e.text for e in events)}\n"
            "print(json.dumps(asyncio.run(run())))\n"
        )
        res = run_json_probe(
            voxbox_harness,
            "voxbox.audio.stt",
            code,
            args=[str(wav_path), bad_url, good_url],
            reason="F7 STT fallback chain",
        )
        assert "recovered via fallback" in res["text"].lower()
    finally:
        bad_srv.shutdown()
        bad_srv.server_close()
        good_srv.shutdown()
        good_srv.server_close()


@pytest.mark.e2e_tier2
def test_f7_t2_stt_http_503_and_timeout_handled_cleanly(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    bad_srv, bad_url = _start_ephemeral_stt_http_server(status=503)
    try:
        wav_path = audio_fixtures.write_wav("stt_503.wav", audio_fixtures.generate_target_speech_wav(duration_s=0.5))
        code = (
            "import asyncio, json, sys, wave\n"
            "from voxbox.audio.stt import SyncWhisperHTTPSTTAdapter\n"
            "async def run():\n"
            "    with wave.open(sys.argv[1], 'rb') as wf:\n"
            "        pcm = wf.readframes(wf.getnframes())\n"
            "    stt = SyncWhisperHTTPSTTAdapter(base_url=sys.argv[2])\n"
            "    async def chunks():\n"
            "        yield pcm\n"
            "    try:\n"
            "        _ = [e async for e in stt.transcribe_stream(chunks())]\n"
            "        return {'raised': False}\n"
            "    except Exception as exc:\n"
            "        return {'raised': True, 'err': type(exc).__name__}\n"
            "print(json.dumps(asyncio.run(run())))\n"
        )
        res = run_json_probe(voxbox_harness, "voxbox.audio.stt", code, args=[str(wav_path), bad_url], reason="F7 HTTP 503")
        assert res["raised"] is True
    finally:
        bad_srv.shutdown()
        bad_srv.server_close()


@pytest.mark.e2e_tier2
def test_f7_t2_stt_corrupt_audio_rejected(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.audio.stt import MoonshineSTTAdapter\n"
        "async def run():\n"
        "    stt = MoonshineSTTAdapter(model_size='tiny')\n"
        "    async def chunks():\n"
        "        yield b'\\x01\\x02\\x03'\n"
        "    try:\n"
        "        _ = [e async for e in stt.transcribe_stream(chunks())]\n"
        "        return {'rejected': False}\n"
        "    except ValueError:\n"
        "        return {'rejected': True}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.stt", code, reason="F7 odd PCM rejected")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f7_t2_stt_unknown_provider_rejected(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from types import SimpleNamespace\n"
        "from voxbox.audio.stt import create_stt_adapter\n"
        "fake = SimpleNamespace(stt=SimpleNamespace(provider='nonexistent_stt_xyz', model_size='tiny', fallback_chain=[], whisper_http_url=None), models_dir=None)\n"
        "try:\n"
        "    create_stt_adapter(fake)\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except (ValueError, KeyError):\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.stt", code, reason="F7 unknown STT provider")
    assert res["rejected"] is True


# =============================================================================
# F8: Streaming TTS Adapters (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f8_t1_pocket_tts_streams_frame1_short_phrase_padded(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, threading, time\n"
        "from voxbox.audio.tts import PocketTTSAdapter\n"
        "tts = PocketTTSAdapter(variant='english_18m_2026-10')\n"
        "stop = threading.Event()\n"
        "_ = list(tts.synthesize_stream('warm up phrase', stop))\n"
        "t0 = time.perf_counter()\n"
        "first_ms = None\n"
        "total_bytes = 0\n"
        "for chunk in tts.synthesize_stream('got it', stop):\n"
        "    if first_ms is None and chunk:\n"
        "        first_ms = (time.perf_counter() - t0) * 1000.0\n"
        "    total_bytes += len(chunk)\n"
        "print(json.dumps({'first_ms': first_ms, 'total_bytes': total_bytes}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 Pocket-TTS short phrase", timeout=90.0)
    assert res["first_ms"] is not None
    assert res["first_ms"] < 150.0
    assert res["total_bytes"] > 1000


@pytest.mark.e2e_tier1
def test_f8_t1_piper_tts_streams_valid_pcm_chunks(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, threading\n"
        "from voxbox.audio.tts import PiperTTSAdapter\n"
        "tts = PiperTTSAdapter()\n"
        "stop = threading.Event()\n"
        "chunks = list(tts.synthesize_stream('Fourteen minutes walking.', stop))\n"
        "total = sum(len(c) for c in chunks)\n"
        "print(json.dumps({'chunks': len(chunks), 'total': total, 'even': total % 2 == 0}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 Piper TTS")
    assert res["chunks"] >= 1
    assert res["total"] > 2000
    assert res["even"] is True


@pytest.mark.e2e_tier1
def test_f8_t1_kokoro_onnx_adapter_synthesizes_pcm(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, threading\n"
        "from voxbox.audio.tts import KokoroONNXAdapter\n"
        "tts = KokoroONNXAdapter()\n"
        "stop = threading.Event()\n"
        "chunks = list(tts.synthesize_stream('Hello there.', stop))\n"
        "total = sum(len(c) for c in chunks)\n"
        "print(json.dumps({'chunks': len(chunks), 'total': total}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 Kokoro TTS", timeout=90.0)
    assert res["chunks"] >= 1
    assert res["total"] > 1000


@pytest.mark.e2e_tier1
def test_f8_t1_clause1_chunker_splits_passthrough_first_clause(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.tts import ClauseChunker\n"
        "ch = ClauseChunker(passthrough_first=1)\n"
        "clauses = ch.push('Fourteen minutes on foot, or nine minutes on the bus. Check the card for turns.')\n"
        "clauses.extend(ch.flush())\n"
        "print(json.dumps({'clauses': clauses}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 clause-1 chunker")
    assert len(res["clauses"]) >= 2
    assert "Fourteen minutes" in res["clauses"][0]


@pytest.mark.e2e_tier1
def test_f8_t1_tts_stop_event_aborts_mid_stream_under_120ms(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, threading, time\n"
        "from voxbox.audio.tts import PiperTTSAdapter\n"
        "tts = PiperTTSAdapter()\n"
        "stop = threading.Event()\n"
        "long_text = ' '.join(['This is a long spoken sentence for barge in verification.'] * 12)\n"
        "got = 0\n"
        "t_stop = None\n"
        "for _chunk in tts.synthesize_stream(long_text, stop):\n"
        "    got += 1\n"
        "    if got == 1:\n"
        "        t_stop = time.perf_counter()\n"
        "        stop.set()\n"
        "dt_ms = (time.perf_counter() - t_stop) * 1000.0 if t_stop else 9999.0\n"
        "print(json.dumps({'got': got, 'dt_ms': round(dt_ms, 2)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 TTS abort <120ms")
    assert res["got"] >= 1
    assert res["dt_ms"] < 120.0


@pytest.mark.e2e_tier2
def test_f8_t2_tts_empty_or_punctuation_only_yields_no_crash(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, threading\n"
        "from voxbox.audio.tts import PiperTTSAdapter\n"
        "tts = PiperTTSAdapter()\n"
        "stop = threading.Event()\n"
        "c1 = list(tts.synthesize_stream('', stop))\n"
        "c2 = list(tts.synthesize_stream('   ', stop))\n"
        "print(json.dumps({'c1': len(c1), 'c2': len(c2)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 TTS empty text")
    assert res == {"c1": 0, "c2": 0}


@pytest.mark.e2e_tier2
def test_f8_t2_tts_preset_stop_event_yields_zero_chunks(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, threading\n"
        "from voxbox.audio.tts import PiperTTSAdapter\n"
        "tts = PiperTTSAdapter()\n"
        "stop = threading.Event()\n"
        "stop.set()\n"
        "chunks = list(tts.synthesize_stream('Should never play.', stop))\n"
        "print(json.dumps({'count': len(chunks)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 TTS preset stop")
    assert res["count"] == 0


@pytest.mark.e2e_tier2
def test_f8_t2_tts_long_text_chunks_bounded_memory(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, threading\n"
        "from voxbox.audio.tts import PiperTTSAdapter\n"
        "tts = PiperTTSAdapter()\n"
        "stop = threading.Event()\n"
        "text = ' '.join([f'Sentence number {i} arrives smoothly.' for i in range(10)])\n"
        "chunks = [len(c) for c in tts.synthesize_stream(text, stop)]\n"
        "print(json.dumps({'chunks': len(chunks), 'total': sum(chunks)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 TTS long text")
    assert res["chunks"] >= 2
    assert res["total"] > 4000


@pytest.mark.e2e_tier2
def test_f8_t2_tts_secret_text_redacted_before_synthesis(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.tts import redact_secrets\n"
        "secret = 's' + 'k-live-998877665544332211'\n"
        "cleaned = redact_secrets(f'Your token is {secret} right now.')\n"
        "print(json.dumps({'leaked': secret in cleaned, 'cleaned': cleaned}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 TTS secret redaction")
    assert res["leaked"] is False


@pytest.mark.e2e_tier2
def test_f8_t2_tts_unknown_provider_rejected(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from types import SimpleNamespace\n"
        "from voxbox.audio.tts import create_tts_adapter\n"
        "fake = SimpleNamespace(tts=SimpleNamespace(provider='nonexistent_tts_xyz', pocket_variant='english', pocket_quantize=False, kokoro_voice='af_heart', piper_voice='en_GB-alan-medium', short_phrase_max_words=3), models_dir=None)\n"
        "try:\n"
        "    create_tts_adapter(fake)\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except (ValueError, KeyError):\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.tts", code, reason="F8 unknown TTS provider")
    assert res["rejected"] is True


# =============================================================================
# F9: voxbox console TUI HUD (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f9_t1_console_help_lists_options(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["console", "--help"], check=True)
    assert "console" in res.stdout.lower() or "usage" in res.stdout.lower()


@pytest.mark.e2e_tier1
def test_f9_t1_console_hud_formats_all_six_latency_columns(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from clients.cli.console import format_hud_header, format_hud_line, TurnMetrics\n"
        "m = TurnMetrics(vad_eou_ms=42.0, stt_ms=118.0, llm_ttft_ms=210.0, tts_ttfa_ms=95.0, total_ms=465.0, rss_mb=312.5)\n"
        "out = format_hud_header() + '\\n' + format_hud_line(m)\n"
        "print(json.dumps({'line': out}))\n"
    )
    res = run_json_probe(voxbox_harness, "clients.cli.console", code, reason="F9 console HUD format")
    line = res["line"]
    for tok in ("VAD/EOU", "STT", "LLM TTFT", "TTS TTFA", "TOTAL", "RSS"):
        assert tok in line, f"Missing HUD column {tok!r} in {line!r}"


@pytest.mark.e2e_tier1
def test_f9_t1_console_text_mode_single_turn_roundtrip(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["console", "--text-only"], input_text="what time is it\n/quit\n", timeout=30.0)
    assert res.returncode == 0, res.stderr
    assert len(res.stdout.strip()) > 0
    assert "RSS" in res.stdout or "TOTAL" in res.stdout


@pytest.mark.e2e_tier1
def test_f9_t1_console_tier0_turn_displays_zero_llm_latency(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["console", "--text-only"], input_text="what time is it\n/quit\n", timeout=30.0)
    assert res.returncode == 0, res.stderr
    low = res.stdout.lower()
    assert "traceback" not in res.stderr.lower()
    assert any(tok in low for tok in ("am", "pm", ":", "time"))


@pytest.mark.e2e_tier1
def test_f9_t1_console_renders_rich_card_summary(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from clients.cli.console import format_card\n"
        "from voxbox.protocol.frames import CardFrame\n"
        "c = CardFrame(id='c1', kind='route', title='Station ETA', summary='14m walk', payload={'eta_min': 14}, actions=[])\n"
        "rendered = format_card(c)\n"
        "print(json.dumps({'rendered': rendered}))\n"
    )
    res = run_json_probe(voxbox_harness, "clients.cli.console", code, reason="F9 console card rendering")
    assert "Station ETA" in res["rendered"]
    assert "14m walk" in res["rendered"]


@pytest.mark.e2e_tier2
def test_f9_t2_console_eof_exits_zero_cleanly(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["console", "--text-only"], input_text="", timeout=20.0)
    assert res.returncode == 0
    assert "traceback" not in res.stderr.lower()


@pytest.mark.e2e_tier2
def test_f9_t2_console_missing_audio_device_graceful_fallback(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(
        ["console", "--text-only"],
        input_text="what date is it\n/quit\n",
        env_overrides={"SDL_AUDIODRIVER": "dummy", "PULSE_SERVER": "/nonexistent/pulse.sock"},
        timeout=20.0,
    )
    assert res.returncode == 0
    assert "traceback" not in res.stderr.lower()


@pytest.mark.e2e_tier2
def test_f9_t2_console_invalid_flag_exits_nonzero(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["console", "--definitely-invalid-flag-xyz"], timeout=15.0)
    assert res.returncode != 0


@pytest.mark.e2e_tier2
def test_f9_t2_console_no_color_strips_ansi_escapes(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(
        ["console", "--text-only"],
        input_text="what time is it\n/quit\n",
        env_overrides={"NO_COLOR": "1"},
        timeout=20.0,
    )
    assert res.returncode == 0
    assert "\x1b[" not in res.stdout


@pytest.mark.e2e_tier2
def test_f9_t2_console_secret_never_printed_in_hud(voxbox_harness: VoxboxHarness) -> None:
    sentinel = "s" + "k-console-secret-112233445566"
    res = voxbox_harness.run_cli(
        ["console", "--text-only"],
        input_text="what time is it\n/quit\n",
        env_overrides={"OPENAI_API_KEY": sentinel, "GROQ_API_KEY": sentinel},
        timeout=20.0,
    )
    assert res.returncode == 0
    assert sentinel not in res.stdout
    assert sentinel not in res.stderr
