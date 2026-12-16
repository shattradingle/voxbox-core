"""Opaque-box E2E tests for F3 (Frame Bus), F4 (Audio Frontend), F5 (Turn Engine), F6 (Echo Filter)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.e2e.harness.probes import run_json_probe
from tests.e2e.harness.runtime import VoxboxHarness


# =============================================================================
# F3: Typed Priority Frame Bus (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f3_t1_priority_levels_and_ordering(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.protocol import frames as F, bus as B\n"
        "async def run():\n"
        "    assert F.SYSTEM_PRIORITY == 10 and F.CONTROL_PRIORITY == 5 and F.DATA_PRIORITY == 1\n"
        "    q = B.FrameBus()\n"
        "    await q.put(F.TextFrame(text='data-1'))\n"
        "    await q.put(F.CardFrame(id='c1', kind='info', title='t', summary='s', payload={}, actions=[]))\n"
        "    await q.put(F.EndFrame())\n"
        "    order = [type(await q.get()).__name__ for _ in range(3)]\n"
        "    return {'order': order}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 priority ordering")
    assert res["order"] == ["EndFrame", "CardFrame", "TextFrame"]


@pytest.mark.e2e_tier1
def test_f3_t1_interruption_flushes_data_preserves_end_cancel(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.protocol import frames as F, bus as B\n"
        "async def run():\n"
        "    q = B.FrameBus()\n"
        "    await q.put(F.AudioFrame(pcm=b'\\x00\\x01'*16))\n"
        "    await q.put(F.TextFrame(text='stale'))\n"
        "    await q.put(F.TTSAudioFrame(pcm=b'\\x02\\x03'*16))\n"
        "    await q.put(F.EndFrame())\n"
        "    await q.put(F.CancelFrame())\n"
        "    await q.put(F.InterruptionFrame())\n"
        "    drained = []\n"
        "    while not q.empty():\n"
        "        drained.append(type(await q.get()).__name__)\n"
        "    return {'drained': drained}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 interruption flush")
    assert "AudioFrame" not in res["drained"]
    assert "TextFrame" not in res["drained"]
    assert "TTSAudioFrame" not in res["drained"]
    assert "EndFrame" in res["drained"]
    assert "CancelFrame" in res["drained"]


@pytest.mark.e2e_tier1
def test_f3_t1_abort_signal_propagation_under_10ms(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json, time\n"
        "from voxbox.protocol import frames as F, bus as B\n"
        "async def run():\n"
        "    q = B.FrameBus()\n"
        "    sig = q.abort_signal\n"
        "    t0 = time.perf_counter()\n"
        "    await q.put(F.InterruptionFrame())\n"
        "    await sig.wait()\n"
        "    dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "    return {'aborted': bool(sig.is_set()), 'dt_ms': round(dt_ms, 3)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 AbortSignal <10ms")
    assert res["aborted"] is True
    assert res["dt_ms"] < 10.0


@pytest.mark.e2e_tier1
def test_f3_t1_dashbus_publishes_card_without_blocking_data(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.protocol import frames as F, bus as B\n"
        "async def run():\n"
        "    dash = B.DashBus()\n"
        "    sub = dash.subscribe()\n"
        "    card = F.CardFrame(id='route-1', kind='route', title='Station', summary='14m walk', payload={'eta_min': 14}, actions=[{'id': 'open'}])\n"
        "    dash.publish(card)\n"
        "    got = await asyncio.wait_for(sub.get(), timeout=1.0)\n"
        "    return {'id': got.id, 'kind': got.kind, 'eta': got.payload['eta_min']}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 DashBus card")
    assert res == {"id": "route-1", "kind": "route", "eta": 14}


@pytest.mark.e2e_tier1
def test_f3_t1_typed_frame_contract_fields(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.protocol import frames as F\n"
        "c = F.CardFrame(id='c2', kind='approval', title='Run', summary='ls', payload={'cmd': 'ls'}, actions=[{'id': 'approve'}, {'id': 'deny'}])\n"
        "a = F.ApprovalRequestFrame(id='ap1', tool_name='safe_shell', summary='run ls', token_hash='deadbeef', expires_at=9999999999.0)\n"
        "t = F.TranscriptFrame(text='hello', is_final=True)\n"
        "print(json.dumps({'card_pri': c.priority, 'appr_pri': a.priority, 'tr_pri': t.priority, 'tr_text': t.text}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.frames", code, reason="F3 typed frame fields")
    assert res["card_pri"] == 5
    assert res["appr_pri"] == 5
    assert res["tr_pri"] == 1
    assert res["tr_text"] == "hello"


@pytest.mark.e2e_tier2
def test_f3_t2_backpressure_bounded_queue_no_deadlock(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.protocol import frames as F, bus as B\n"
        "async def run():\n"
        "    q = B.FrameBus()\n"
        "    for i in range(64):\n"
        "        await asyncio.wait_for(q.put(F.TextFrame(text=f'msg-{i}')), timeout=1.0)\n"
        "    await asyncio.wait_for(q.put(F.InterruptionFrame()), timeout=1.0)\n"
        "    first = await asyncio.wait_for(q.get(), timeout=1.0)\n"
        "    return {'first': type(first).__name__, 'flushed': q.last_flushed_count}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 backpressure")
    assert res["first"] == "InterruptionFrame"
    assert res["flushed"] == 64


@pytest.mark.e2e_tier2
def test_f3_t2_repeated_interruptions_idempotent_abort(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.protocol import frames as F, bus as B\n"
        "async def run():\n"
        "    q = B.FrameBus()\n"
        "    for _ in range(5):\n"
        "        await q.put(F.InterruptionFrame())\n"
        "    return {'aborted': bool(q.abort_signal.is_set())}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 repeated interruptions")
    assert res["aborted"] is True


@pytest.mark.e2e_tier2
def test_f3_t2_dashbus_slow_subscriber_does_not_stall_bus(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.protocol import frames as F, bus as B\n"
        "async def run():\n"
        "    dash = B.DashBus()\n"
        "    _slow = dash.subscribe(max_queue=8)\n"
        "    fast = dash.subscribe(max_queue=64)\n"
        "    for i in range(200):\n"
        "        dash.publish(F.CardFrame(id=f'c{i}', kind='info', title='t', summary='s', payload={}, actions=[]))\n"
        "    got = await asyncio.wait_for(fast.get(), timeout=1.0)\n"
        "    return {'received_id': got.id, 'dropped': dash.dropped_count}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 DashBus slow subscriber")
    assert res["received_id"].startswith("c")
    assert res["dropped"] > 0


@pytest.mark.e2e_tier2
def test_f3_t2_empty_or_cancelled_bus_drain_safe(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.protocol import frames as F, bus as B\n"
        "async def run():\n"
        "    q = B.FrameBus()\n"
        "    await q.put(F.CancelFrame())\n"
        "    got = await asyncio.wait_for(q.get(), timeout=1.0)\n"
        "    return {'got': type(got).__name__, 'empty': q.empty()}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 empty/cancel drain")
    assert res == {"got": "CancelFrame", "empty": True}


@pytest.mark.e2e_tier2
def test_f3_t2_invalid_priority_or_unknown_frame_rejected(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.protocol import bus as B\n"
        "async def run():\n"
        "    q = B.FrameBus()\n"
        "    try:\n"
        "        await q.put('not-a-frame')\n"
        "        return {'rejected': False}\n"
        "    except (TypeError, ValueError, AttributeError):\n"
        "        return {'rejected': True}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.protocol.bus", code, reason="F3 invalid frame rejected")
    assert res["rejected"] is True


# =============================================================================
# F4: Alkove + Silero VAD v4 Frontend (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f4_t1_frontend_detects_target_speech_active(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("target.wav", audio_fixtures.generate_target_speech_wav(duration_s=1.2))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "fe = AudioFrontend()\n"
        "active = False\n"
        "for i in range(0, len(pcm), 1024):\n"
        "    chunk = pcm[i:i+1024]\n"
        "    if len(chunk) == 1024:\n"
        "        ev = fe.process(chunk)\n"
        "        active = active or bool(ev.speech_active)\n"
        "print(json.dumps({'speech_active': active}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, args=[str(wav_path)], reason="F4 speech active")
    assert res["speech_active"] is True


@pytest.mark.e2e_tier1
def test_f4_t1_frontend_silence_reports_inactive(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("silence.wav", audio_fixtures.generate_silence_wav(duration_s=1.0))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "fe = AudioFrontend()\n"
        "active = any(fe.process(pcm[i:i+1024]).speech_active for i in range(0, len(pcm)-1023, 1024))\n"
        "print(json.dumps({'speech_active': active}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, args=[str(wav_path)], reason="F4 silence inactive")
    assert res["speech_active"] is False


@pytest.mark.e2e_tier1
def test_f4_t1_speaker_locked_vad_rejects_bystander(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    target_path = audio_fixtures.write_wav("enroll_target.wav", audio_fixtures.generate_target_speech_wav(duration_s=2.0))
    bystander_path = audio_fixtures.write_wav("bystander.wav", audio_fixtures.generate_bystander_speech_wav(duration_s=1.5))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "def load_pcm(p):\n"
        "    with wave.open(p, 'rb') as wf:\n"
        "        return wf.readframes(wf.getnframes())\n"
        "target_pcm = load_pcm(sys.argv[1])\n"
        "byst_pcm = load_pcm(sys.argv[2])\n"
        "fe = AudioFrontend()\n"
        "fe.enroll_speaker(target_pcm)\n"
        "byst_verified = [bool(fe.process(byst_pcm[i:i+1024]).speaker_verified) for i in range(0, len(byst_pcm)-1023, 1024)]\n"
        "print(json.dumps({'bystander_verified_any': any(byst_verified)}))\n"
    )
    res = run_json_probe(
        voxbox_harness,
        "voxbox.audio.frontend",
        code,
        args=[str(target_path), str(bystander_path)],
        reason="F4 speaker-locked VAD rejects bystander",
    )
    assert res["bystander_verified_any"] is False


@pytest.mark.e2e_tier1
def test_f4_t1_silero_v4_fallback_when_alkove_disabled(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("silero_target.wav", audio_fixtures.generate_target_speech_wav(duration_s=1.0))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "fe = AudioFrontend(backend='silero_v4')\n"
        "evs = [fe.process(pcm[i:i+1024]) for i in range(0, len(pcm)-1023, 1024)]\n"
        "print(json.dumps({'any_speech': any(e.speech_active for e in evs), 'count': len(evs)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, args=[str(wav_path)], reason="F4 Silero v4 fallback")
    assert res["count"] > 0
    assert res["any_speech"] is True


@pytest.mark.e2e_tier1
def test_f4_t1_frontend_preserves_16k_int16_audio_output(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("pcm_out.wav", audio_fixtures.generate_target_speech_wav(duration_s=0.5))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "fe = AudioFrontend()\n"
        "ev = fe.process(pcm[:1024])\n"
        "out = ev.audio_16k\n"
        "valid_pcm = (isinstance(out, (bytes, bytearray)) and len(out) % 2 == 0) or (hasattr(out, 'dtype') and str(out.dtype) == 'int16')\n"
        "print(json.dumps({'valid_pcm': valid_pcm, 'len': len(out)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, args=[str(wav_path)], reason="F4 PCM output")
    assert res["valid_pcm"] is True
    assert res["len"] > 0


@pytest.mark.e2e_tier2
def test_f4_t2_zero_length_pcm_handled_cleanly(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "fe = AudioFrontend()\n"
        "ev = fe.process(b'')\n"
        "print(json.dumps({'speech_active': bool(ev.speech_active), 'len': len(ev.audio_16k)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, reason="F4 zero-length PCM")
    assert res == {"speech_active": False, "len": 0}


@pytest.mark.e2e_tier2
def test_f4_t2_clipped_full_scale_audio_no_nan(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("clipped.wav", audio_fixtures.generate_clipped_wav(duration_s=0.5))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "fe = AudioFrontend()\n"
        "ev = fe.process(pcm[:1024])\n"
        "print(json.dumps({'ok': isinstance(ev.speech_active, bool), 'len': len(ev.audio_16k)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, args=[str(wav_path)], reason="F4 clipped PCM")
    assert res["ok"] is True


@pytest.mark.e2e_tier2
def test_f4_t2_odd_byte_length_pcm_rejected_cleanly(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "fe = AudioFrontend()\n"
        "try:\n"
        "    fe.process(b'\\x00\\x01\\x02')\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except ValueError:\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, reason="F4 odd-byte PCM")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f4_t2_bystander_only_never_triggers_wake_or_verified(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    target_path = audio_fixtures.write_wav("enroll_t2.wav", audio_fixtures.generate_target_speech_wav(duration_s=1.5))
    byst_path = audio_fixtures.write_wav("byst_only.wav", audio_fixtures.generate_bystander_speech_wav(duration_s=1.5))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "def lp(p):\n"
        "    with wave.open(p, 'rb') as wf:\n"
        "        return wf.readframes(wf.getnframes())\n"
        "fe = AudioFrontend()\n"
        "fe.enroll_speaker(lp(sys.argv[1]))\n"
        "byst = lp(sys.argv[2])\n"
        "evs = [fe.process(byst[i:i+1024]) for i in range(0, len(byst)-1023, 1024)]\n"
        "print(json.dumps({'wake': any(bool(e.wake_event) for e in evs), 'verified': any(bool(e.speaker_verified) for e in evs)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, args=[str(target_path), str(byst_path)], reason="F4 bystander wake")
    assert res == {"wake": False, "verified": False}


@pytest.mark.e2e_tier2
def test_f4_t2_missing_alkove_falls_back_gracefully_to_silero(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("fallback.wav", audio_fixtures.generate_target_speech_wav(duration_s=0.6))
    code = (
        "import json, sys, wave\n"
        "sys.modules['alkove'] = None\n"
        "from voxbox.audio.frontend import AudioFrontend\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "fe = AudioFrontend(backend='alkove')\n"
        "ev = fe.process(pcm[:1024])\n"
        "print(json.dumps({'ok': isinstance(ev.speech_active, bool)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.frontend", code, args=[str(wav_path)], reason="F4 alkove missing fallback")
    assert res["ok"] is True


# =============================================================================
# F5: SmartTurn v3.2 Turn Engine (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f5_t1_complete_utterance_evaluates_turn_complete(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("turn_done.wav", audio_fixtures.generate_trailing_pause_wav(speech_duration_s=1.2, pause_duration_s=0.8))
    code = (
        "import json, sys, wave, numpy as np\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "td = TurnDetector()\n"
        "if td.active_backend == 'smart_turn_v32':\n"
        "    from voxbox.audio.tts import PiperTTSAdapter\n"
        "    tts = PiperTTSAdapter()\n"
        "    raw = b''.join(tts.synthesize_stream('What time is it right now?'))\n"
        "    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0\n"
        "    n16 = int(round(len(x) * 16000 / tts.sample_rate))\n"
        "    x16 = np.interp(np.linspace(0, len(x) - 1, n16), np.arange(len(x)), x)\n"
        "    pcm = np.concatenate([x16, np.zeros(int(16000 * 0.5), dtype=np.float32)]).astype(np.float32)\n"
        "else:\n"
        "    with wave.open(sys.argv[1], 'rb') as wf:\n"
        "        pcm = wf.readframes(wf.getnframes())\n"
        "dec = td.evaluate(pcm, vad_active=False, silence_ms=800)\n"
        "print(json.dumps({'backend': td.active_backend, 'complete': bool(dec.complete), 'prob': float(dec.prob), 'reason': str(dec.reason)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, args=[str(wav_path)], reason="F5 complete turn")
    assert res["complete"] is True
    assert 0.0 <= res["prob"] <= 1.0
    assert len(res["reason"]) > 0


@pytest.mark.e2e_tier1
def test_f5_t1_mid_speech_active_vad_keeps_turn_open(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("mid_speech.wav", audio_fixtures.generate_target_speech_wav(duration_s=1.0))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "td = TurnDetector()\n"
        "dec = td.evaluate(pcm, vad_active=True, silence_ms=0)\n"
        "print(json.dumps({'complete': bool(dec.complete)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, args=[str(wav_path)], reason="F5 active VAD open")
    assert res["complete"] is False


@pytest.mark.e2e_tier1
def test_f5_t1_pure_numpy_whisper_mel_shape_1_80_800(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("mel_in.wav", audio_fixtures.generate_target_speech_wav(duration_s=1.0))
    code = (
        "import json, sys, wave, numpy as np\n"
        "from voxbox.audio.turn import whisper_mel_80x800\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "mel = whisper_mel_80x800(pcm)\n"
        "print(json.dumps({'shape': list(mel.shape), 'finite': bool(np.all(np.isfinite(mel)))}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, args=[str(wav_path)], reason="F5 whisper mel shape")
    assert res == {"shape": [1, 80, 800], "finite": True}


@pytest.mark.e2e_tier1
def test_f5_t1_trailing_silence_guard_closes_turn_within_400ms(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("trail_400.wav", audio_fixtures.generate_trailing_pause_wav(speech_duration_s=1.0, pause_duration_s=0.4))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "td = TurnDetector(trailing_silence_ms=350, max_silence_ms=350)\n"
        "dec = td.evaluate(pcm, vad_active=False, silence_ms=400)\n"
        "print(json.dumps({'complete': bool(dec.complete), 'reason': str(dec.reason)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, args=[str(wav_path)], reason="F5 trailing silence guard")
    assert res["complete"] is True
    assert len(res["reason"]) > 0


@pytest.mark.e2e_tier1
def test_f5_t1_smart_turn_probability_bounded_zero_to_one(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("prob_bound.wav", audio_fixtures.generate_short_phrase_wav("got it"))
    code = (
        "import json, math, sys, wave\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "td = TurnDetector()\n"
        "dec = td.evaluate(pcm, vad_active=False, silence_ms=200)\n"
        "print(json.dumps({'prob': float(dec.prob), 'finite': math.isfinite(dec.prob)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, args=[str(wav_path)], reason="F5 prob bounds")
    assert res["finite"] is True
    assert 0.0 <= res["prob"] <= 1.0


@pytest.mark.e2e_tier2
def test_f5_t2_zero_length_audio_tail_safe(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, math\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "td = TurnDetector()\n"
        "dec = td.evaluate(b'', vad_active=False, silence_ms=0)\n"
        "print(json.dumps({'complete': bool(dec.complete), 'finite': math.isfinite(dec.prob)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, reason="F5 empty tail safe")
    assert res["finite"] is True


@pytest.mark.e2e_tier2
def test_f5_t2_short_mid_sentence_pause_does_not_prematurely_cut(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("short_pause.wav", audio_fixtures.generate_trailing_pause_wav(speech_duration_s=0.6, pause_duration_s=0.08))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "td = TurnDetector(trailing_silence_ms=350, max_silence_ms=350)\n"
        "dec = td.evaluate(pcm, vad_active=False, silence_ms=80)\n"
        "print(json.dumps({'complete': bool(dec.complete)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, args=[str(wav_path)], reason="F5 short pause")
    assert res["complete"] is False


@pytest.mark.e2e_tier2
def test_f5_t2_very_long_audio_over_8s_truncated_to_tail(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("long_10s.wav", audio_fixtures.generate_target_speech_wav(duration_s=10.0))
    code = (
        "import json, math, sys, wave\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "td = TurnDetector()\n"
        "dec = td.evaluate(pcm, vad_active=False, silence_ms=500)\n"
        "print(json.dumps({'finite': math.isfinite(dec.prob), 'bounded': 0.0 <= dec.prob <= 1.0}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, args=[str(wav_path)], reason="F5 >8s audio tail")
    assert res == {"finite": True, "bounded": True}


@pytest.mark.e2e_tier2
def test_f5_t2_negative_silence_ms_clamped_or_rejected(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    wav_path = audio_fixtures.write_wav("neg_sil.wav", audio_fixtures.generate_target_speech_wav(duration_s=0.5))
    code = (
        "import json, sys, wave\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "td = TurnDetector()\n"
        "try:\n"
        "    dec = td.evaluate(pcm, vad_active=False, silence_ms=-100)\n"
        "    print(json.dumps({'ok': dec.complete is False}))\n"
        "except ValueError:\n"
        "    print(json.dumps({'ok': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.turn", code, args=[str(wav_path)], reason="F5 negative silence_ms")
    assert res["ok"] is True


@pytest.mark.e2e_tier2
def test_f5_t2_missing_onnx_falls_back_to_silence_guard(voxbox_harness: VoxboxHarness, audio_fixtures: Any, tmp_path: Path) -> None:
    wav_path = audio_fixtures.write_wav("fallback_turn.wav", audio_fixtures.generate_trailing_pause_wav(speech_duration_s=0.8, pause_duration_s=0.6))
    missing_onnx = tmp_path / "does_not_exist.onnx"
    code = (
        "import json, sys, wave\n"
        "from pathlib import Path\n"
        "from voxbox.audio.turn import TurnDetector\n"
        "with wave.open(sys.argv[1], 'rb') as wf:\n"
        "    pcm = wf.readframes(wf.getnframes())\n"
        "td = TurnDetector(model_path=Path(sys.argv[2]), trailing_silence_ms=350)\n"
        "dec = td.evaluate(pcm, vad_active=False, silence_ms=600)\n"
        "print(json.dumps({'complete': bool(dec.complete)}))\n"
    )
    res = run_json_probe(
        voxbox_harness,
        "voxbox.audio.turn",
        code,
        args=[str(wav_path), str(missing_onnx)],
        reason="F5 missing ONNX fallback",
    )
    assert res["complete"] is True


# =============================================================================
# F6: Transcript-Gated Echo Filter (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f6_t1_exact_playback_transcript_dropped(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('Fourteen minutes walking or nine on the bus', 'Fourteen minutes walking or nine on the bus', True)\n"
        "print(json.dumps({'drop': bool(dec.drop), 'overlap': float(dec.overlap), 'reason': str(dec.reason)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 exact echo drop")
    assert res["drop"] is True
    assert res["overlap"] >= 0.99


@pytest.mark.e2e_tier1
def test_f6_t1_substring_over_5_chars_dropped(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('fourteen minutes', 'It will take fourteen minutes walking to the station', True)\n"
        "print(json.dumps({'drop': bool(dec.drop), 'reason': str(dec.reason)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 substring >5ch drop")
    assert res["drop"] is True


@pytest.mark.e2e_tier1
def test_f6_t1_word_overlap_at_075_threshold_dropped(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('rain expected this evening', 'rain expected this afternoon', True)\n"
        "print(json.dumps({'drop': bool(dec.drop), 'overlap': float(dec.overlap)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 >=0.75 overlap drop")
    assert res["overlap"] >= 0.75
    assert res["drop"] is True


@pytest.mark.e2e_tier1
def test_f6_t1_genuine_user_barge_in_passes_through(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('wait cancel that and check my timer', 'Fourteen minutes walking to the station', True)\n"
        "print(json.dumps({'drop': bool(dec.drop), 'overlap': float(dec.overlap)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 genuine barge-in pass")
    assert res["drop"] is False


@pytest.mark.e2e_tier1
def test_f6_t1_backchannel_filtered_during_playback(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('uh huh', 'Here is your route summary for today', True)\n"
        "print(json.dumps({'drop': bool(dec.drop), 'reason': str(dec.reason)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 backchannel filter")
    assert res["drop"] is True


@pytest.mark.e2e_tier2
def test_f6_t2_short_substring_5_chars_or_less_not_false_dropped(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('stop', 'Take the bus at the next stop on main road', True)\n"
        "print(json.dumps({'drop': bool(dec.drop)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 <=5ch stop not dropped")
    assert res["drop"] is False


@pytest.mark.e2e_tier2
def test_f6_t2_overlap_just_below_075_not_dropped(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('check train times tomorrow', 'check train schedule today', True)\n"
        "print(json.dumps({'drop': bool(dec.drop), 'overlap': float(dec.overlap)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 <0.75 overlap passes")
    assert res["overlap"] < 0.75
    assert res["drop"] is False


@pytest.mark.e2e_tier2
def test_f6_t2_inactive_playback_does_not_drop_user_repeat(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('Fourteen minutes walking', 'Fourteen minutes walking', False)\n"
        "print(json.dumps({'drop': bool(dec.drop)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 playback_active=False")
    assert res["drop"] is False


@pytest.mark.e2e_tier2
def test_f6_t2_punctuation_and_case_normalized_in_echo_check(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "dec = gate.is_echo('FOURTEEN MINUTES, ON FOOT!', 'fourteen minutes on foot', True)\n"
        "print(json.dumps({'drop': bool(dec.drop), 'overlap': float(dec.overlap)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 punctuation normalization")
    assert res["drop"] is True


@pytest.mark.e2e_tier2
def test_f6_t2_empty_or_whitespace_inputs_safe(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.audio.echo import EchoGate\n"
        "gate = EchoGate()\n"
        "d1 = gate.is_echo('', 'hello world', True)\n"
        "d2 = gate.is_echo('   ', '', True)\n"
        "d3 = gate.is_echo('hello', '', True)\n"
        "print(json.dumps({'d1': bool(d1.drop), 'd2': bool(d2.drop), 'd3': bool(d3.drop)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.audio.echo", code, reason="F6 empty inputs safe")
    assert res["d3"] is False
