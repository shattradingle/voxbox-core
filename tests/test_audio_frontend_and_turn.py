"""Tests for voxbox.audio.frontend (Alkove + Silero v4) and voxbox.audio.turn (SmartTurn v3.2)."""

from __future__ import annotations

import json
import os
import wave
from pathlib import Path

import numpy as np
import pytest

from voxbox.audio.frontend import AudioFrontend, FrontendEvent
from voxbox.audio.turn import TurnDecision, TurnDetector, whisper_mel_80x800

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "bench" / "fixtures"


def _read_wav_int16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16)


def _find_optional_model(rel_candidates: list[str]) -> Path | None:
    roots: list[Path] = []
    for env_key in ("VOXBOX_MODEL_DIR", "VOXBOX_EXTRA_MODEL_DIRS"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            for part in raw.split(os.pathsep):
                if part.strip():
                    roots.append(Path(part.strip()).expanduser())
    roots.append(Path.home() / ".local" / "share" / "voxbox" / "models")
    for root in roots:
        for rel in rel_candidates:
            cand = root / rel
            if cand.is_file():
                return cand
    return None


def test_speaker_locked_vad_rejects_bystander() -> None:
    """Mandatory Review Focus test: Alkove Focus+Timbre suppresses non-enrolled bystander.

    Enrolls on target_enroll_6s.wav, streams two_speaker_mixed.wav (target ends at 3.5168s,
    350ms gap, bystander speaks 3.87s..7.33s), and asserts:
      - target speaker is detected as speech_active=True
      - bystander audio is strongly suppressed (>= 20 dB attenuation)
      - turn closes within <= 400 ms of target user stopping
      - bystander window triggers zero speech_active frames
    """
    manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    meta = next(item for item in manifest["fixtures"] if item["file"] == "two_speaker_mixed.wav")
    target_end_s = float(meta["target_end_s"])

    enroll_pcm = _read_wav_int16(FIXTURES_DIR / "target_enroll_6s.wav")
    mix_pcm = _read_wav_int16(FIXTURES_DIR / "two_speaker_mixed.wav")

    frontend = AudioFrontend(backend="alkove", stop_secs=0.32, download=False)
    try:
        assert frontend.active_backend == "alkove"
        frontend.enroll_speaker(enroll_pcm)
        assert frontend.has_voiceprint is True

        chunk_samples = 480  # 30 ms at 16 kHz
        target_active_frames = 0
        bystander_active_frames = 0
        last_active_s = 0.0
        first_inactive_after_target_s: float | None = None
        out_chunks: list[np.ndarray] = []

        for offset in range(0, len(mix_pcm), chunk_samples):
            chunk = mix_pcm[offset : offset + chunk_samples]
            t_s = (offset + len(chunk)) / 16000.0
            ev = frontend.process(chunk)
            assert isinstance(ev, FrontendEvent)
            if len(ev.audio_16k):
                out_chunks.append(ev.audio_16k)
            if ev.speech_active:
                last_active_s = t_s
                if t_s <= target_end_s + 0.1:
                    target_active_frames += 1
                elif t_s >= target_end_s + 0.45:
                    bystander_active_frames += 1
            elif (
                target_active_frames > 0
                and t_s >= target_end_s
                and first_inactive_after_target_s is None
            ):
                first_inactive_after_target_s = t_s

        assert target_active_frames >= 25, f"Target speech not detected: {target_active_frames}"
        assert bystander_active_frames == 0, (
            f"Bystander leaked into VAD: {bystander_active_frames} active frames"
        )
        assert first_inactive_after_target_s is not None
        close_delay_ms = (first_inactive_after_target_s - target_end_s) * 1000.0
        assert close_delay_ms <= 400.0, f"Turn closed too slowly: {close_delay_ms:.1f} ms"
        assert last_active_s <= target_end_s + 0.4

        out_pcm = np.concatenate(out_chunks).astype(np.float32) / 32768.0
        orig_byst = mix_pcm[int(3.95 * 16000) :].astype(np.float32) / 32768.0
        proc_byst = out_pcm[int(3.95 * 16000) :]
        orig_rms = float(np.sqrt(np.mean(orig_byst**2)))
        proc_rms = float(np.sqrt(np.mean(proc_byst**2)))
        atten_db = 20.0 * float(np.log10(max(proc_rms, 1e-9) / max(orig_rms, 1e-9)))
        assert atten_db <= -20.0, f"Insufficient bystander suppression: {atten_db:.1f} dB"
    finally:
        frontend.close()


def test_silero_v4_fallback_frontend() -> None:
    silero_path = _find_optional_model(["silero_vad.onnx"])
    clean_pcm = _read_wav_int16(FIXTURES_DIR / "clean_speech.wav")
    silence_pcm = np.zeros(16000, dtype=np.int16)

    frontend = AudioFrontend(
        backend="silero_v4",
        silero_model_path=silero_path,
    )
    try:
        if silero_path is not None:
            assert frontend.active_backend == "silero_v4"
        silence_active = 0
        for i in range(0, len(silence_pcm), 512):
            ev = frontend.process(silence_pcm[i : i + 512])
            if ev.speech_active:
                silence_active += 1
        assert silence_active == 0

        speech_active = 0
        for i in range(0, len(clean_pcm), 512):
            ev = frontend.process(clean_pcm[i : i + 512])
            if ev.speech_active:
                speech_active += 1
        assert speech_active >= 20
    finally:
        frontend.close()


def test_whisper_mel_shapes_and_turn_detector_smart_turn_and_silence_guard() -> None:
    # Boundary input sizes for pure-NumPy Whisper log-Mel extractor
    for n_samples in (0, 1, 16000, 128000, 160000):
        mel = whisper_mel_80x800(np.zeros(n_samples, dtype=np.float32))
        assert mel.shape == (1, 80, 800)
        assert mel.dtype == np.float32
        assert np.all(np.isfinite(mel))

    # Silence-fallback TurnDetector unit behavior
    sil_det = TurnDetector(backend="silence", trailing_silence_ms=350)
    assert sil_det.evaluate(np.zeros(16000, dtype=np.int16), vad_active=True, silence_ms=500).complete is False
    assert sil_det.evaluate(np.zeros(16000, dtype=np.int16), vad_active=False, silence_ms=200).complete is False
    done_dec = sil_det.evaluate(np.zeros(16000, dtype=np.int16), vad_active=False, silence_ms=360)
    assert isinstance(done_dec, TurnDecision)
    assert done_dec.complete is True
    assert done_dec.reason == "silence_threshold"

    # Real SmartTurn v3.2 ONNX inference when model is available
    smart_turn_path = _find_optional_model(
        ["smart-turn/smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-cpu.onnx"]
    )
    if smart_turn_path is not None:
        comp_pcm = _read_wav_int16(FIXTURES_DIR / "turn_complete.wav")
        inc_pcm = _read_wav_int16(FIXTURES_DIR / "turn_incomplete.wav")
        det = TurnDetector(
            backend="smart_turn_v32",
            model_path=smart_turn_path,
            threshold=0.5,
            min_silence_ms=100,
            max_silence_ms=1500,
        )
        try:
            assert det.active_backend == "smart_turn_v32"
            d_active = det.evaluate(comp_pcm, vad_active=True, silence_ms=250)
            assert d_active.complete is False
            assert d_active.reason == "vad_active"

            d_comp = det.evaluate(comp_pcm, vad_active=False, silence_ms=200)
            assert d_comp.complete is True
            assert 0.5 <= d_comp.prob <= 1.0
            assert d_comp.reason == "smart_turn_complete"

            d_inc = det.evaluate(inc_pcm, vad_active=False, silence_ms=200)
            assert d_inc.complete is False
            assert 0.0 <= d_inc.prob < 0.5
            assert d_inc.reason == "smart_turn_incomplete"

            # Trailing-silence safety timeout closes even an incomplete utterance eventually
            d_timeout = det.evaluate(inc_pcm, vad_active=False, silence_ms=1600)
            assert d_timeout.complete is True
            assert d_timeout.reason == "max_silence_timeout"
        finally:
            det.close()
    else:
        pytest.skip("smart-turn-v3.2-cpu.onnx not configured via VOXBOX_MODEL_DIR")
