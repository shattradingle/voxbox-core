"""Street-proof audio frontend: Alkove (Focus+Cue+Timbre+Spot) with Silero v4 fallback."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from voxbox.audio._models import find_model_path, float32_to_int16, pcm_to_float32


@dataclass
class FrontendEvent:
    """Output emitted per processed audio frame."""

    speech_active: bool
    audio_16k: np.ndarray
    speaker_verified: bool | None = None
    wake_event: str | None = None
    speech_prob: float = 0.0
    completed_segments: list[tuple[float, float]] = field(default_factory=list)


class _SileroRunner:
    """Stateful ONNX Runtime Silero VAD v4 runner."""

    def __init__(self, model_path: Path, threshold: float = 0.5) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._threshold = float(threshold)
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0

    def process(self, audio_f32: np.ndarray) -> FrontendEvent:
        buf = np.concatenate([self._buf, audio_f32]) if len(self._buf) else audio_f32
        max_prob = self._last_prob
        idx = 0
        ran = False
        while idx + 512 <= len(buf):
            win = buf[idx : idx + 512][None, :]
            prob, self._h, self._c = self._sess.run(
                None, {"x": win, "h": self._h, "c": self._c}
            )
            p = float(prob[0, 0])
            max_prob = p if not ran else max(max_prob, p)
            ran = True
            idx += 512
        self._buf = buf[idx:].copy()
        if ran:
            self._last_prob = max_prob
        return FrontendEvent(
            speech_active=self._last_prob >= self._threshold,
            audio_16k=float32_to_int16(audio_f32),
            speech_prob=self._last_prob,
        )

    def close(self) -> None:
        self._sess = None


class AudioFrontend:
    """Alkove Focus+Cue+Timbre+Spot frontend with Silero VAD v4 and energy fallback."""

    def __init__(
        self,
        backend: Literal["alkove", "silero_v4", "energy"] = "alkove",
        *,
        silero_model_path: Path | str | None = None,
        voiceprint_path: Path | str | None = None,
        wake_words: Sequence[str] | None = None,
        stop_secs: float = 0.32,
        download: bool = False,
        **opts: Any,
    ) -> None:
        self._confidence = float(opts.get("confidence", 0.65))
        self._exit_confidence = float(opts.get("exit_confidence", 0.35))
        self._start_secs = float(opts.get("start_secs", 0.12))
        self._stop_secs = float(stop_secs)
        self._strength = float(opts.get("strength", 1.0))
        silero_threshold = float(opts.get("silero_threshold", 0.5))
        self._wake_words = list(wake_words) if wake_words else None

        self._alkove_models: Any = None
        self._alkove_proc: Any = None
        self._alkove_tracker: Any = None
        self._alkove_cue_idx = 0
        self._voiceprint: Any = None
        self._last_prob = 0.0
        self._silero: _SileroRunner | None = None
        self.active_backend: Literal["alkove", "silero_v4", "energy"] = "energy"

        if backend == "alkove":
            if self._init_alkove(download=download, voiceprint_path=voiceprint_path):
                self.active_backend = "alkove"
            else:
                sil_path = find_model_path(["silero_vad.onnx"], explicit=silero_model_path, files_only=True)
                if sil_path is not None:
                    self._silero = _SileroRunner(sil_path, threshold=silero_threshold)
                    self.active_backend = "silero_v4"
        elif backend == "silero_v4":
            sil_path = find_model_path(["silero_vad.onnx"], explicit=silero_model_path, files_only=True)
            if sil_path is not None:
                self._silero = _SileroRunner(sil_path, threshold=silero_threshold)
                self.active_backend = "silero_v4"

    @property
    def has_voiceprint(self) -> bool:
        return self._voiceprint is not None

    def _init_alkove(self, *, download: bool, voiceprint_path: Path | str | None) -> bool:
        try:
            from alkove import AlkoveError, Models, Voiceprint
        except ImportError:
            return False
        needed = ("focus", "cue", "spot") if self._wake_words else ("focus", "cue")
        try:
            self._alkove_models = Models.load(needed, download=download)
        except AlkoveError:
            if "spot" not in needed:
                return False
            try:
                self._alkove_models = Models.load(("focus", "cue"), download=download)
                self._wake_words = None
            except AlkoveError:
                return False
        if voiceprint_path is not None:
            vp_file = Path(voiceprint_path).expanduser()
            if vp_file.is_file():
                self._voiceprint = Voiceprint.load(str(vp_file))
        self._rebuild_alkove_processor()
        return True

    def _rebuild_alkove_processor(self) -> None:
        from alkove import Processor, SpeechParams, SpeechTracker

        params = SpeechParams(
            confidence=self._confidence,
            exit_confidence=self._exit_confidence,
            start_secs=self._start_secs,
            stop_secs=self._stop_secs,
        )
        kwargs: dict[str, Any] = {
            "focus": True,
            "cue": True,
            "voiceprint": self._voiceprint,
            "strength": self._strength,
            "speech": params,
            "trace": True,
        }
        if self._wake_words:
            kwargs["words"] = self._wake_words
        self._alkove_proc = Processor(self._alkove_models, **kwargs)
        self._alkove_tracker = SpeechTracker(params, frame_secs=0.03)
        self._alkove_cue_idx = 0
        self._last_prob = 0.0

    def enroll_speaker(
        self,
        pcm_16k: bytes | np.ndarray,
        *,
        save_path: Path | str | None = None,
    ) -> bool:
        if self.active_backend != "alkove" or self._alkove_models is None:
            return False
        from alkove import Timbre

        vp = Timbre(self._alkove_models).embed(pcm_to_float32(pcm_16k))
        if vp is None:
            return False
        self._voiceprint = vp
        if save_path is not None:
            out_path = Path(save_path).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            vp.save(str(out_path))
        self._rebuild_alkove_processor()
        return True

    def verify_speaker(self, pcm_16k: bytes | np.ndarray) -> tuple[bool, float]:
        if self.active_backend != "alkove" or self._alkove_models is None or self._voiceprint is None:
            return False, 0.0
        from alkove import Timbre

        timbre = Timbre(self._alkove_models)
        cand = timbre.embed(pcm_to_float32(pcm_16k))
        if cand is None:
            return False, 0.0
        ok, score = timbre.verify(cand, self._voiceprint)
        return bool(ok), float(score)

    def _process_alkove(self, audio_f32: np.ndarray) -> FrontendEvent:
        part = self._alkove_proc.push(audio_f32)
        for entry in (part.trace or {}).get("cue") or []:
            prob = float(entry.get("speech", 0.0))
            self._last_prob = prob
            self._alkove_tracker.push(prob, self._alkove_cue_idx)
            self._alkove_cue_idx += 1
        speech_active = bool(self._alkove_tracker.confirmed)
        segments = [(float(s.start), float(s.end)) for s in (part.speech or [])]
        wake_event = str(getattr(part.wakes[0], "word", part.wakes[0])) if part.wakes else None
        verified = True if (self._voiceprint is not None and speech_active) else None
        return FrontendEvent(
            speech_active=speech_active,
            audio_16k=float32_to_int16(np.asarray(part.audio, dtype=np.float32)),
            speaker_verified=verified,
            wake_event=wake_event,
            speech_prob=self._last_prob,
            completed_segments=segments,
        )

    def process(self, pcm_16k_int16: bytes | np.ndarray) -> FrontendEvent:
        audio_f32 = pcm_to_float32(pcm_16k_int16)
        if self.active_backend == "alkove" and self._alkove_proc is not None:
            return self._process_alkove(audio_f32)
        if self.active_backend == "silero_v4" and self._silero is not None:
            return self._silero.process(audio_f32)
        rms = float(np.sqrt(np.mean(audio_f32**2))) if len(audio_f32) else 0.0
        self._last_prob = min(1.0, rms / 0.05)
        return FrontendEvent(
            speech_active=rms >= 0.015,
            audio_16k=float32_to_int16(audio_f32),
            speech_prob=self._last_prob,
        )

    def reset(self) -> None:
        if self.active_backend == "alkove" and self._alkove_models is not None:
            self._rebuild_alkove_processor()
        elif self._silero is not None:
            self._silero.reset()
        else:
            self._last_prob = 0.0

    def close(self) -> None:
        self._alkove_proc = None
        self._alkove_tracker = None
        self._alkove_models = None
        self._voiceprint = None
        if self._silero is not None:
            self._silero.close()
            self._silero = None


__all__ = [
    "AudioFrontend",
    "FrontendEvent",
]
