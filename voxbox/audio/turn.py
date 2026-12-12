"""SmartTurn v3.2 turn detector with pure-NumPy Whisper 80-bin log-Mel and silence guard."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from voxbox.audio._models import find_model_path, pcm_to_float32


def _slaney_mel_filterbank(sr: int = 16000, n_fft: int = 400, n_mels: int = 80) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return hz / f_sp

    def mel_to_hz(mel: float) -> float:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        if mel >= min_log_mel:
            return min_log_hz * math.exp(logstep * (mel - min_log_mel))
        return f_sp * mel

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mels = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)
    f_pts = np.array([mel_to_hz(float(m)) for m in mels])
    f_diff = np.diff(f_pts)
    slopes = f_pts[np.newaxis, :] - fft_freqs[:, np.newaxis]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower = -slopes[:, i] / f_diff[i]
        upper = slopes[:, i + 2] / f_diff[i + 1]
        enorm = 2.0 / (f_pts[i + 2] - f_pts[i])
        weights[i] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return weights


_WHISPER_FB = _slaney_mel_filterbank()
_WHISPER_HANN = np.hanning(401)[:-1].astype(np.float32)


def whisper_mel_80x800(pcm: bytes | np.ndarray) -> np.ndarray:
    """Compute pure-NumPy 80x800 Whisper Slaney log-Mel features for SmartTurn v3.2."""
    pcm_f32 = pcm_to_float32(pcm)
    max_samples = 128000
    if len(pcm_f32) >= max_samples:
        wav = pcm_f32[-max_samples:]
    else:
        wav = np.pad(pcm_f32, (max_samples - len(pcm_f32), 0))
    padded = np.pad(wav, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:800]
    spec = np.fft.rfft(frames * _WHISPER_HANN, n=400, axis=1)
    mag = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel = np.maximum(_WHISPER_FB @ mag.T, 1e-10)
    log_spec = np.log10(mel)
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    norm = (log_spec + 4.0) / 4.0
    return norm[np.newaxis, :, :].astype(np.float32)


@dataclass(frozen=True)
class TurnDecision:
    complete: bool
    prob: float
    reason: str


class TurnDetector:
    """SmartTurn v3.2 semantic end-of-turn detector with trailing-silence fallback guard."""

    def __init__(
        self,
        backend: Literal["smart_turn_v32", "silence"] = "smart_turn_v32",
        model_path: Path | str | None = None,
        threshold: float = 0.5,
        trailing_silence_ms: float = 350.0,
        min_silence_ms: float = 120.0,
        max_silence_ms: float = 1500.0,
        num_threads: int = 2,
    ) -> None:
        self.threshold = float(threshold)
        self.trailing_silence_ms = float(trailing_silence_ms)
        self.min_silence_ms = float(min_silence_ms)
        self.max_silence_ms = float(max_silence_ms)
        self._session: Any = None
        self.active_backend: Literal["smart_turn_v32", "silence"] = "silence"

        if backend == "smart_turn_v32":
            resolved = find_model_path(
                ["smart-turn/smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-cpu.onnx"],
                explicit=model_path,
                files_only=True,
            )
            if resolved is not None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(1, int(num_threads))
                opts.inter_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(resolved),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self.active_backend = "smart_turn_v32"

    def predict_prob(self, audio_16k_tail: bytes | np.ndarray) -> float:
        """Run SmartTurn v3.2; model logits[1,1] is already sigmoid-calibrated in [0, 1]."""
        if self._session is None:
            return 0.0
        mel = whisper_mel_80x800(audio_16k_tail)
        logits = self._session.run(None, {"input_features": mel})[0]
        return float(np.clip(float(logits[0, 0]), 0.0, 1.0))

    def evaluate(
        self,
        audio_16k_tail: bytes | np.ndarray,
        vad_active: bool,
        silence_ms: float,
    ) -> TurnDecision:
        if vad_active:
            return TurnDecision(complete=False, prob=0.0, reason="vad_active")

        if self.active_backend == "silence" or self._session is None:
            if silence_ms >= self.trailing_silence_ms:
                return TurnDecision(complete=True, prob=1.0, reason="silence_threshold")
            return TurnDecision(complete=False, prob=0.0, reason="silence_wait")

        if silence_ms < self.min_silence_ms:
            return TurnDecision(complete=False, prob=0.0, reason="min_silence_wait")

        prob = self.predict_prob(audio_16k_tail)
        if prob >= self.threshold:
            return TurnDecision(complete=True, prob=prob, reason="smart_turn_complete")
        if silence_ms >= self.max_silence_ms:
            return TurnDecision(complete=True, prob=prob, reason="max_silence_timeout")
        return TurnDecision(complete=False, prob=prob, reason="smart_turn_incomplete")

    def close(self) -> None:
        self._session = None


__all__ = [
    "TurnDecision",
    "TurnDetector",
    "whisper_mel_80x800",
]
