"""Subprocess-isolated VAD, turn-detection, and STT benchmark workers."""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from bench.probes import read_proc_mem_mb, whisper_mel_80x800


def read_wav_f32(path: Path) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return arr, len(arr) / float(sr)


def find_model_path(rel_candidates: list[str]) -> Path | None:
    roots: list[Path] = []
    primary = os.environ.get("VOXBOX_MODEL_DIR", "").strip()
    if primary:
        roots.append(Path(primary).expanduser())
    extra = os.environ.get("VOXBOX_EXTRA_MODEL_DIRS", "").strip()
    if extra:
        for part in extra.split(os.pathsep):
            if part.strip():
                roots.append(Path(part.strip()).expanduser())
    roots.append(Path.home() / ".local" / "share" / "voxbox" / "models")
    for root in roots:
        for rel in rel_candidates:
            candidate = root / rel
            if candidate.exists():
                return candidate
    return None


def summarize_latencies(
    target: str,
    base_mem: dict[str, float],
    post_load_mem: dict[str, float],
    load_ms: float,
    cold_ms: float,
    warm_ms: list[float],
    audio_dur_s: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    warm_mem = read_proc_mem_mb()
    arr = np.array(warm_ms, dtype=np.float64) if warm_ms else np.array([cold_ms])
    mean_s = float(np.mean(arr)) / 1000.0
    out: dict[str, Any] = {
        "target": target,
        "status": "ok",
        "load_ms": round(load_ms, 2),
        "baseline_rss_mb": base_mem["vm_rss_mb"],
        "post_load_rss_mb": post_load_mem["vm_rss_mb"],
        "warm_rss_mb": warm_mem["vm_rss_mb"],
        "peak_hwm_mb": warm_mem["vm_hwm_mb"],
        "swap_mb": warm_mem["vm_swap_mb"],
        "cold_ms": round(cold_ms, 2),
        "warm_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "warm_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "rtf": round(mean_s / max(audio_dur_s, 1e-6), 4),
    }
    if extra:
        out.update(extra)
    return out


def run_silero_vad(fixtures_dir: Path, iters: int) -> dict[str, Any]:
    model_path = find_model_path(["silero_vad.onnx"])
    if model_path is None:
        return {"target": "silero_vad", "status": "skipped", "reason": "model_not_found"}
    base_mem = read_proc_mem_mb()
    import onnxruntime as ort

    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()
    pcm, dur_s = read_wav_f32(fixtures_dir / "clean_speech.wav")

    def _infer() -> float:
        h = np.zeros((2, 1, 64), dtype=np.float32)
        c = np.zeros((2, 1, 64), dtype=np.float32)
        max_p = 0.0
        for i in range(0, len(pcm) - 511, 512):
            prob, h, c = sess.run(None, {"x": pcm[i : i + 512][None, :], "h": h, "c": c})
            max_p = max(max_p, float(prob[0, 0]))
        return max_p

    t_cold = time.perf_counter()
    peak_p = _infer()
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    warm_ms: list[float] = []
    for _ in range(iters):
        t1 = time.perf_counter()
        _infer()
        warm_ms.append((time.perf_counter() - t1) * 1000.0)
    return summarize_latencies(
        "silero_vad", base_mem, post_mem, load_ms, cold_ms, warm_ms, dur_s, {"peak_prob": round(peak_p, 4)}
    )


def run_smart_turn(fixtures_dir: Path, iters: int) -> dict[str, Any]:
    model_path = find_model_path(["smart-turn/smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-cpu.onnx"])
    if model_path is None:
        return {"target": "smart_turn_v3_2", "status": "skipped", "reason": "model_not_found"}
    base_mem = read_proc_mem_mb()
    import onnxruntime as ort

    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()
    comp_pcm, comp_dur = read_wav_f32(fixtures_dir / "turn_complete.wav")
    inc_pcm, _ = read_wav_f32(fixtures_dir / "turn_incomplete.wav")

    def _eval(pcm: np.ndarray) -> float:
        mel = whisper_mel_80x800(pcm)
        logits = sess.run(None, {"input_features": mel})[0]
        return float(logits[0, 0])

    t_cold = time.perf_counter()
    comp_prob = _eval(comp_pcm)
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    inc_prob = _eval(inc_pcm)
    warm_ms: list[float] = []
    for _ in range(iters):
        t1 = time.perf_counter()
        _eval(comp_pcm)
        warm_ms.append((time.perf_counter() - t1) * 1000.0)
    return summarize_latencies(
        "smart_turn_v3_2",
        base_mem,
        post_mem,
        load_ms,
        cold_ms,
        warm_ms,
        comp_dur,
        {"complete_prob": round(comp_prob, 4), "incomplete_prob": round(inc_prob, 4)},
    )


def run_alkove(fixtures_dir: Path, iters: int, offline: bool) -> dict[str, Any]:
    base_mem = read_proc_mem_mb()
    from alkove import AlkoveError, Models, Processor, Timbre

    t0 = time.perf_counter()
    try:
        models = Models.load(("focus", "cue"), download=not offline)
    except AlkoveError as exc:
        return {"target": "alkove_focus_cue", "status": "skipped", "reason": f"AlkoveError:{exc.code}"}
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()

    enroll_pcm, _ = read_wav_f32(fixtures_dir / "target_enroll_6s.wav")
    mix_pcm, mix_dur = read_wav_f32(fixtures_dir / "two_speaker_mixed.wav")
    vp = Timbre(models).embed(enroll_pcm)

    def _run_mix() -> dict[str, Any]:
        proc = Processor(models, focus=True, cue=True, voiceprint=vp)
        segments: list[tuple[float, float]] = []
        out_chunks: list[np.ndarray] = []
        for i in range(0, len(mix_pcm), 480):
            part = proc.push(mix_pcm[i : i + 480])
            if len(part.audio):
                out_chunks.append(np.asarray(part.audio, dtype=np.float32))
            for seg in part.speech:
                segments.append((round(float(seg.start), 3), round(float(seg.end), 3)))
        tail = proc.end()
        if len(tail.audio):
            out_chunks.append(np.asarray(tail.audio, dtype=np.float32))
        for seg in tail.speech:
            segments.append((round(float(seg.start), 3), round(float(seg.end), 3)))
        voiced_samples = sum(int(round(max(0.0, end - start) * 16000.0)) for start, end in segments)
        out_audio = np.concatenate(out_chunks) if out_chunks else np.zeros(0, dtype=np.float32)
        t_end = min(len(out_audio), int(3.5 * 16000))
        b_start = min(len(out_audio), int(3.9 * 16000))
        target_rms = float(np.sqrt(np.mean(out_audio[:t_end] ** 2))) if t_end > 0 else 0.0
        bystander_rms = float(np.sqrt(np.mean(out_audio[b_start:] ** 2))) if b_start < len(out_audio) else 0.0
        orig_byst_rms = float(np.sqrt(np.mean(mix_pcm[int(3.9 * 16000) :] ** 2)))
        attenuation_db = round(
            20.0 * float(np.log10(max(bystander_rms, 1e-9) / max(orig_byst_rms, 1e-9))), 2
        )
        return {
            "voiced_samples": voiced_samples,
            "voiced_ratio": round(voiced_samples / max(len(mix_pcm), 1), 4),
            "speech_segments": segments,
            "target_rms": round(target_rms, 4),
            "bystander_rms": round(bystander_rms, 4),
            "bystander_attenuation_db": attenuation_db,
        }

    t_cold = time.perf_counter()
    mix_metrics = _run_mix()
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    warm_ms: list[float] = []
    for _ in range(iters):
        t1 = time.perf_counter()
        _run_mix()
        warm_ms.append((time.perf_counter() - t1) * 1000.0)
    return summarize_latencies(
        "alkove_focus_cue",
        base_mem,
        post_mem,
        load_ms,
        cold_ms,
        warm_ms,
        mix_dur,
        {"enrolled": vp is not None, **mix_metrics},
    )


def run_moonshine(variant: str, fixtures_dir: Path, iters: int, offline: bool) -> dict[str, Any]:
    target = f"moonshine_{variant}"
    base_mem = read_proc_mem_mb()
    from moonshine_voice import ModelArch, Transcriber, get_model_for_language

    arch = ModelArch.TINY_STREAMING if variant == "tiny" else ModelArch.SMALL_STREAMING
    t0 = time.perf_counter()
    try:
        if offline:
            cached = find_model_path([f"moonshine/{variant}-en"])
            if cached is None:
                return {"target": target, "status": "skipped", "reason": "offline_uncached"}
            model_path, resolved_arch = str(cached), arch
        else:
            model_path, resolved_arch = get_model_for_language("en", arch)
        transcriber = Transcriber(model_path, model_arch=resolved_arch)
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        return {"target": target, "status": "skipped", "reason": f"load_error:{type(exc).__name__}"}
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()

    pcm, dur_s = read_wav_f32(fixtures_dir / "clean_speech.wav")
    short_pcm, _ = read_wav_f32(fixtures_dir / "short_got_it.wav")

    def _run_once(samples: np.ndarray) -> str:
        res = transcriber.transcribe_without_streaming(samples.tolist(), sample_rate=16000)
        return " ".join(line.text.strip() for line in res.lines).strip()

    t_cold = time.perf_counter()
    clean_text = _run_once(pcm)
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    short_text = _run_once(short_pcm)
    warm_ms: list[float] = []
    for _ in range(iters):
        t1 = time.perf_counter()
        _run_once(pcm)
        warm_ms.append((time.perf_counter() - t1) * 1000.0)
    transcriber.close()
    return summarize_latencies(
        target,
        base_mem,
        post_mem,
        load_ms,
        cold_ms,
        warm_ms,
        dur_s,
        {"clean_text": clean_text, "short_got_it": short_text},
    )


def run_sherpa_stt(kind: str, fixtures_dir: Path, iters: int) -> dict[str, Any]:
    is_parakeet = kind == "parakeet"
    target = "parakeet_tdt_v2_int8" if is_parakeet else "streaming_en_zipformer"
    rel_dir = (
        ["sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"]
        if is_parakeet
        else ["streaming-en"]
    )
    model_dir = find_model_path(rel_dir)
    if model_dir is None:
        return {"target": target, "status": "skipped", "reason": "model_not_found"}

    base_mem = read_proc_mem_mb()
    import sherpa_onnx

    t0 = time.perf_counter()
    if is_parakeet:
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder.int8.onnx"),
            decoder=str(model_dir / "decoder.int8.onnx"),
            joiner=str(model_dir / "joiner.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=4,
            sample_rate=16000,
            feature_dim=80,
            model_type="nemo_transducer",
        )
    else:
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
            decoder=str(model_dir / "decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
            joiner=str(model_dir / "joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=4,
            sample_rate=16000,
            feature_dim=80,
            enable_endpoint_detection=True,
        )
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()
    pcm, dur_s = read_wav_f32(fixtures_dir / "clean_speech.wav")
    short_pcm, _ = read_wav_f32(fixtures_dir / "short_got_it.wav")

    def _decode(samples: np.ndarray) -> str:
        st = rec.create_stream()
        st.accept_waveform(16000, samples)
        if is_parakeet:
            rec.decode_stream(st)
            return str(st.result.text).strip()
        st.input_finished()
        while rec.is_ready(st):
            rec.decode_stream(st)
        return str(rec.get_result(st)).strip()

    t_cold = time.perf_counter()
    clean_text = _decode(pcm)
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    short_text = _decode(short_pcm)
    warm_ms: list[float] = []
    for _ in range(iters):
        t1 = time.perf_counter()
        _decode(pcm)
        warm_ms.append((time.perf_counter() - t1) * 1000.0)
    return summarize_latencies(
        target,
        base_mem,
        post_mem,
        load_ms,
        cold_ms,
        warm_ms,
        dur_s,
        {"clean_text": clean_text, "short_got_it": short_text},
    )
