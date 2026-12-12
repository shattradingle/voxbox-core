"""Subprocess-isolated TTS benchmark workers (Pocket-TTS, Kokoro, Piper)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from bench.probes import read_proc_mem_mb
from bench.vad_stt_workers import find_model_path, summarize_latencies
from voxbox.audio.tts import pad_short_phrase
from voxbox.audio.tts_backends import load_kokoro_runtime

TTS_PROMPT = "I have set a timer for ten minutes and checked the forecast."
SHORT_PROMPT = "got it"


def _benchmark_tts_fn(
    target: str,
    base_mem: dict[str, float],
    post_mem: dict[str, float],
    load_ms: float,
    synth_fn: Callable[[str], tuple[float, float, float, bool]],
    iters: int,
) -> dict[str, Any]:
    cold_ttfa, cold_total, out_dur, _ = synth_fn(TTS_PROMPT)
    _, _, short_dur, short_ok = synth_fn(SHORT_PROMPT)
    warm_ttfa: list[float] = []
    warm_total: list[float] = []
    for _ in range(iters):
        ttfa, total, _, _ = synth_fn(TTS_PROMPT)
        warm_ttfa.append(ttfa)
        warm_total.append(total)
    return summarize_latencies(
        target,
        base_mem,
        post_mem,
        load_ms,
        cold_total,
        warm_total,
        out_dur,
        {
            "cold_ttfa_ms": round(cold_ttfa, 2),
            "warm_p50_ttfa_ms": round(float(np.median(warm_ttfa)), 2),
            "short_phrase_dur_s": round(short_dur, 3),
            "short_phrase_non_empty": short_ok,
        },
    )


def run_piper_tts(iters: int) -> dict[str, Any]:
    model_path = find_model_path(["piper-en_GB-alan-medium/en_GB-alan-medium.onnx"])
    if model_path is None:
        return {"target": "piper_en_gb", "status": "skipped", "reason": "model_not_found"}
    base_mem = read_proc_mem_mb()
    from piper_tts import PiperVoice

    t0 = time.perf_counter()
    voice = PiperVoice.load(str(model_path))
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()
    sr = int(voice.config.sample_rate)

    def _synth(text: str) -> tuple[float, float, float, bool]:
        t_start = time.perf_counter()
        ttfa_ms: float | None = None
        chunks: list[bytes] = []
        for chunk in voice.synthesize(text):
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0
            chunks.append(chunk.audio_int16_bytes)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        pcm = np.frombuffer(b"".join(chunks), dtype=np.int16)
        non_empty = len(pcm) > 0 and float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) > 50.0
        return ttfa_ms or total_ms, total_ms, len(pcm) / float(sr), non_empty

    return _benchmark_tts_fn("piper_en_gb", base_mem, post_mem, load_ms, _synth, iters)


def load_pocket_tts(variant: str, quantize: bool) -> tuple[Any, Any]:
    from pocket_tts import TTSModel

    model = TTSModel.load_model(language=variant, quantize=quantize)
    model.max_decoder_frames_per_call = 1
    state = model.get_state_for_audio_prompt("alba")
    return model, state


def run_pocket_tts(variant: str, quantize: bool, iters: int, offline: bool) -> dict[str, Any]:
    target = f"pocket_tts_{variant}{'_int8' if quantize else ''}"
    if offline:
        return {"target": target, "status": "skipped", "reason": "offline_flag_set"}
    base_mem = read_proc_mem_mb()
    t0 = time.perf_counter()
    try:
        model, state = load_pocket_tts(variant, quantize)
    except ImportError as exc:
        return {"target": target, "status": "skipped", "reason": f"import_error:{exc.name}"}
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        return {"target": target, "status": "skipped", "reason": f"load_error:{type(exc).__name__}"}
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()
    sr = int(getattr(model, "sample_rate", 24000))

    def _synth(text: str) -> tuple[float, float, float, bool]:
        t_start = time.perf_counter()
        ttfa_ms: float | None = None
        chunks: list[np.ndarray] = []
        for chunk in model.generate_audio_stream(state, text, frames_after_eos=3):
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0
            arr = chunk.detach().cpu().numpy() if hasattr(chunk, "detach") else np.asarray(chunk)
            chunks.append(arr.reshape(-1))
        total_ms = (time.perf_counter() - t_start) * 1000.0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        non_empty = len(audio) > 0 and float(np.sqrt(np.mean(audio**2))) > 1e-4
        return ttfa_ms or total_ms, total_ms, len(audio) / float(sr), non_empty

    res = _benchmark_tts_fn(target, base_mem, post_mem, load_ms, _synth, iters)
    padded_short, pad_applied = pad_short_phrase(SHORT_PROMPT, max_words=3)
    padded_ttfa, _, padded_dur, padded_ok = _synth(padded_short)
    res.update(
        {
            "short_phrase_unpadded_dur_s": res["short_phrase_dur_s"],
            "short_phrase_padded_dur_s": round(padded_dur, 3),
            "short_phrase_padded_ttfa_ms": round(padded_ttfa, 2),
            "short_phrase_padded_non_empty": padded_ok,
            "short_phrase_pad_applied": pad_applied,
        }
    )
    return res


def run_kokoro_onnx(iters: int) -> dict[str, Any]:
    model_dir = find_model_path(["kokoro-en-v0_19"])
    if model_dir is None or not (model_dir / "model.onnx").is_file():
        return {"target": "kokoro_onnx", "status": "skipped", "reason": "model_not_found"}
    base_mem = read_proc_mem_mb()
    t0 = time.perf_counter()
    try:
        tokenizer, style_vec, sess = load_kokoro_runtime(model_dir, voice_index=0)
    except ImportError as exc:
        return {"target": "kokoro_onnx", "status": "skipped", "reason": f"import_error:{exc.name}"}
    load_ms = (time.perf_counter() - t0) * 1000.0
    post_mem = read_proc_mem_mb()

    def _synth(text: str) -> tuple[float, float, float, bool]:
        t_start = time.perf_counter()
        tokens = tokenizer.tokenize(tokenizer.phonemize(text, lang="en-us"))
        input_ids = np.array([[0, *tokens[:510], 0]], dtype=np.int64)
        audio = sess.run(
            None,
            {"tokens": input_ids, "style": style_vec, "speed": np.array([1.0], dtype=np.float32)},
        )[0].reshape(-1)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        non_empty = len(audio) > 0 and float(np.sqrt(np.mean(audio**2))) > 1e-4
        return total_ms, total_ms, len(audio) / 24000.0, non_empty

    return _benchmark_tts_fn("kokoro_onnx", base_mem, post_mem, load_ms, _synth, iters)
