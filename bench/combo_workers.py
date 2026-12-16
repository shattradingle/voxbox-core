"""Subprocess-isolated combined warm stack workers verifying <= 650 MB RSS budget."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bench.probes import RSS_BUDGET_MB, read_proc_mem_mb, whisper_mel_80x800
from bench.vad_stt_workers import find_model_path, read_wav_f32


def _load_silero_and_smart_turn() -> tuple[Any, Any]:
    import onnxruntime as ort

    silero_p = find_model_path(["silero_vad.onnx"])
    turn_p = find_model_path(["smart-turn/smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-cpu.onnx"])
    if silero_p is None or turn_p is None:
        raise FileNotFoundError("silero_vad.onnx or smart-turn-v3.2-cpu.onnx missing")
    silero = ort.InferenceSession(str(silero_p), providers=["CPUExecutionProvider"])
    turn = ort.InferenceSession(str(turn_p), providers=["CPUExecutionProvider"])
    return silero, turn


def _run_silero(sess: Any, pcm: np.ndarray) -> float:
    h = np.zeros((2, 1, 64), dtype=np.float32)
    c = np.zeros((2, 1, 64), dtype=np.float32)
    max_p = 0.0
    for i in range(0, len(pcm) - 511, 512):
        prob, h, c = sess.run(None, {"x": pcm[i : i + 512][None, :], "h": h, "c": c})
        max_p = max(max_p, float(prob[0, 0]))
    return max_p


def _run_combo_loop(
    target: str,
    base_mem: dict[str, float],
    post_mem: dict[str, float],
    load_ms: float,
    pcm: np.ndarray,
    iters: int,
    step_fn: Callable[[np.ndarray], str],
) -> dict[str, Any]:
    turn_ms: list[float] = []
    last_text = ""
    for _ in range(max(iters, 2)):
        t1 = time.perf_counter()
        last_text = step_fn(pcm)
        turn_ms.append((time.perf_counter() - t1) * 1000.0)
    warm_mem = read_proc_mem_mb()
    return {
        "target": target,
        "status": "ok",
        "load_ms": round(load_ms, 2),
        "baseline_rss_mb": base_mem["vm_rss_mb"],
        "post_load_rss_mb": post_mem["vm_rss_mb"],
        "warm_rss_mb": warm_mem["vm_rss_mb"],
        "peak_hwm_mb": warm_mem["vm_hwm_mb"],
        "swap_mb": warm_mem["vm_swap_mb"],
        "budget_pass": warm_mem["vm_rss_mb"] <= RSS_BUDGET_MB,
        "turn_p50_ms": round(float(np.median(turn_ms)), 2),
        "sample_transcript": last_text,
    }


def run_combo_lean_local(fixtures_dir: Path, iters: int) -> dict[str, Any]:
    target = "combo_lean_local_silero_smartturn_zipformer_piper"
    base_mem = read_proc_mem_mb()
    zip_dir = find_model_path(["streaming-en"])
    piper_p = find_model_path(["piper-en_GB-alan-medium/en_GB-alan-medium.onnx"])
    if zip_dir is None or piper_p is None:
        return {"target": target, "status": "skipped", "reason": "local_models_missing"}

    import sherpa_onnx
    from piper_tts import PiperVoice

    t0 = time.perf_counter()
    try:
        silero, turn = _load_silero_and_smart_turn()
    except FileNotFoundError as exc:
        return {"target": target, "status": "skipped", "reason": str(exc)}
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=str(zip_dir / "encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
        decoder=str(zip_dir / "decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
        joiner=str(zip_dir / "joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
        tokens=str(zip_dir / "tokens.txt"),
        num_threads=4,
        sample_rate=16000,
        feature_dim=80,
        enable_endpoint_detection=True,
    )
    voice = PiperVoice.load(str(piper_p))
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()
    pcm, _ = read_wav_f32(fixtures_dir / "turn_complete.wav")

    def _step(samples: np.ndarray) -> str:
        _run_silero(silero, samples)
        _ = float(turn.run(None, {"input_features": whisper_mel_80x800(samples)})[0][0, 0])
        st = rec.create_stream()
        st.accept_waveform(16000, samples)
        st.input_finished()
        while rec.is_ready(st):
            rec.decode_stream(st)
        for _chunk in voice.synthesize("Got it, checking that now."):
            break
        return str(rec.get_result(st)).strip()

    return _run_combo_loop(target, base_mem, post_mem, load_ms, pcm, iters, _step)


def run_combo_moonshine(
    use_alkove: bool,
    tts_backend: str,
    fixtures_dir: Path,
    iters: int,
    offline: bool,
) -> dict[str, Any]:
    fe_name = "alkove" if use_alkove else "silero"
    target = f"combo_{fe_name}_smartturn_moonshine_small_{tts_backend}"
    if offline:
        return {"target": target, "status": "skipped", "reason": "offline_flag_set"}
    base_mem = read_proc_mem_mb()

    try:
        from moonshine_voice import ModelArch, Transcriber, get_model_for_language
    except ImportError as exc:
        return {"target": target, "status": "skipped", "reason": f"import_error:{exc.name}"}

    t0 = time.perf_counter()
    try:
        silero, turn = _load_silero_and_smart_turn()
        alkove_models, vp = _maybe_load_alkove(use_alkove, fixtures_dir)
        m_path, m_arch = get_model_for_language("en", ModelArch.SMALL_STREAMING)
        transcriber = Transcriber(m_path, model_arch=m_arch)
        tts_fn = _load_tts_callable(tts_backend)
    except (OSError, RuntimeError, ValueError, ImportError, TimeoutError) as exc:
        return {"target": target, "status": "skipped", "reason": f"load_error:{type(exc).__name__}"}

    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()
    pcm, _ = read_wav_f32(fixtures_dir / "turn_complete.wav")

    def _step(samples: np.ndarray) -> str:
        if use_alkove and alkove_models is not None:
            from alkove import Processor

            proc = Processor(alkove_models, focus=True, cue=True, voiceprint=vp)
            for i in range(0, len(samples), 480):
                proc.push(samples[i : i + 480])
            proc.end()
        else:
            _run_silero(silero, samples)
        _ = float(turn.run(None, {"input_features": whisper_mel_80x800(samples)})[0][0, 0])
        res = transcriber.transcribe_without_streaming(samples.tolist(), sample_rate=16000)
        tts_fn("Got it, checking now.")
        return " ".join(line.text.strip() for line in res.lines).strip()

    try:
        return _run_combo_loop(target, base_mem, post_mem, load_ms, pcm, iters, _step)
    finally:
        transcriber.close()


def _maybe_load_alkove(use_alkove: bool, fixtures_dir: Path) -> tuple[Any, Any]:
    if not use_alkove:
        return None, None
    from alkove import Models, Timbre

    models = Models.load(("focus", "cue"), download=True)
    enroll_pcm, _ = read_wav_f32(fixtures_dir / "target_enroll_6s.wav")
    return models, Timbre(models).embed(enroll_pcm)


def _load_tts_callable(tts_backend: str) -> Callable[[str], None]:
    if tts_backend == "piper":
        from piper_tts import PiperVoice

        piper_p = find_model_path(["piper-en_GB-alan-medium/en_GB-alan-medium.onnx"])
        if piper_p is None:
            raise FileNotFoundError("piper model missing")
        voice = PiperVoice.load(str(piper_p))

        def _piper_step(text: str) -> None:
            for _chunk in voice.synthesize(text):
                break

        return _piper_step

    from bench.tts_workers import load_pocket_tts

    variant = "english" if tts_backend == "pocket_100m" else "english_18m_2026-10"
    tts, tts_state = load_pocket_tts(variant, False)

    def _pocket_step(text: str) -> None:
        for _chunk in tts.generate_audio_stream(tts_state, text, frames_after_eos=3):
            break

    return _pocket_step
