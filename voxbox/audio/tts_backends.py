"""TTS base interface and CPU backends: Pocket-TTS, Kokoro-ONNX, Piper."""

from __future__ import annotations

import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from voxbox.audio._models import find_model_path, float32_to_int16_bytes
from voxbox.protocol.frames import TTSAudioFrame


class StopSignal(Protocol):
    def is_set(self) -> bool: ...


SECRET_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:sk|csk|rk|pk)-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{8,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\b(?:AIza|AKIA|hf_|xox[baprs]-)[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{12,}", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
)


def redact_secrets(text: str) -> str:
    """Scrub secret tokens and private keys so TTS never vocalizes credentials."""
    cleaned = text
    for pattern in SECRET_RES:
        cleaned = pattern.sub("[redacted]", cleaned)
    return cleaned


def pad_short_phrase(text: str, max_words: int = 3) -> tuple[str, bool]:
    """Pad <= max_words short replies so Pocket-TTS does not clip final phonemes."""
    cleaned = text.strip()
    if not cleaned:
        return cleaned, False
    if len(cleaned.split()) <= max_words:
        return f"{cleaned.rstrip('.!?')}. ...", True
    return cleaned, False


def is_stopped(stop_event: StopSignal | None) -> bool:
    return stop_event is not None and bool(stop_event.is_set())


def bridge_stop_event(stop_event: StopSignal | None) -> tuple[threading.Event | None, Any]:
    """Wrap threading.Event or AbortSignal into a threading.Event for Pocket-TTS."""
    if stop_event is None:
        return None, None
    if isinstance(stop_event, threading.Event):
        return stop_event, None
    ev = threading.Event()
    if stop_event.is_set():
        ev.set()
        return ev, None
    add_listener = getattr(stop_event, "add_listener", None)
    remove_listener = getattr(stop_event, "remove_listener", None)
    if callable(add_listener) and callable(remove_listener):

        def _on_abort(_: Any) -> None:
            ev.set()

        add_listener(_on_abort)
        return ev, lambda: remove_listener(_on_abort)
    return ev, None


class TTSAdapter(ABC):
    """Base interface for streaming CPU TTS adapters."""

    name: str = "tts"
    sample_rate: int = 24000

    @abstractmethod
    def synthesize_stream(
        self,
        text: str,
        stop_event: StopSignal | None = None,
    ) -> Iterator[bytes]:
        """Yield mono int16 PCM byte chunks, stopping immediately if stop_event is set."""

    def synthesize_frames(
        self, text: str, stop_event: StopSignal | None = None
    ) -> Iterator[TTSAudioFrame]:
        prev: bytes | None = None
        for pcm in self.synthesize_stream(text, stop_event=stop_event):
            if prev is not None:
                yield TTSAudioFrame(pcm=prev, sample_rate=self.sample_rate, is_final=False, text_chunk=text)
            prev = pcm
        if prev is not None:
            yield TTSAudioFrame(pcm=prev, sample_rate=self.sample_rate, is_final=True, text_chunk=text)

    def close(self) -> None:
        return None


class _GuardedTTSAdapter(TTSAdapter):
    """Template base enforcing secret redaction and pre/post-yield stop_event checks."""

    @abstractmethod
    def _generate_pcm_chunks(
        self, safe_text: str, stop_event: StopSignal | None, stop_ev: threading.Event | None
    ) -> Iterator[bytes]:
        """Yield raw mono int16 PCM chunks for redacted, non-empty text."""

    def synthesize_stream(self, text: str, stop_event: StopSignal | None = None) -> Iterator[bytes]:
        if is_stopped(stop_event):
            return
        safe_text = redact_secrets(text).strip()
        if not safe_text:
            return
        stop_ev, cleanup = bridge_stop_event(stop_event)
        try:
            for pcm in self._generate_pcm_chunks(safe_text, stop_event, stop_ev):
                if is_stopped(stop_event):
                    if stop_ev is not None:
                        stop_ev.set()
                    break
                if not pcm:
                    continue
                yield pcm
                if is_stopped(stop_event):
                    if stop_ev is not None:
                        stop_ev.set()
                    break
        finally:
            if cleanup is not None:
                cleanup()


class PocketTTSAdapter(_GuardedTTSAdapter):
    """Upstream PyTorch CPU Pocket-TTS with frame-1 streaming and <=3-word short-phrase padding."""

    name = "pocket"
    sample_rate = 24000

    def __init__(
        self,
        *,
        variant: str = "english",
        quantize: bool = False,
        voice: str = "alba",
        short_phrase_max_words: int = 3,
        frames_after_eos: int = 3,
        num_threads: int = 1,
    ) -> None:
        self.variant = variant
        self.quantize = bool(quantize)
        self.voice = voice
        self.short_phrase_max_words = int(short_phrase_max_words)
        self.frames_after_eos = int(frames_after_eos)
        self.num_threads = max(1, int(num_threads))
        self._model: Any = None
        self._state: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._state is not None:
            return self._model, self._state
        import torch
        from pocket_tts import TTSModel

        torch.set_num_threads(self.num_threads)
        model = TTSModel.load_model(language=self.variant, quantize=self.quantize)
        model.max_decoder_frames_per_call = 1
        state = model.get_state_for_audio_prompt(self.voice)
        self.sample_rate = int(getattr(model, "sample_rate", 24000))
        self._model = model
        self._state = state
        return model, state

    def _generate_pcm_chunks(
        self,
        safe_text: str,
        stop_event: StopSignal | None,
        stop_ev: threading.Event | None,
    ) -> Iterator[bytes]:
        _ = stop_event
        model, state = self._ensure_loaded()
        padded_text, _ = pad_short_phrase(safe_text, max_words=self.short_phrase_max_words)
        for chunk in model.generate_audio_stream(
            state, padded_text, frames_after_eos=self.frames_after_eos, stop=stop_ev
        ):
            arr = chunk.detach().cpu().numpy() if hasattr(chunk, "detach") else np.asarray(chunk)
            yield float32_to_int16_bytes(arr)

    def close(self) -> None:
        self._model = None
        self._state = None


def load_kokoro_vocab(tokens_path: Path) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].isdigit():
            vocab[parts[0]] = int(parts[1])
    return vocab


def load_kokoro_runtime(model_dir: Path, voice_index: int = 0) -> tuple[Any, np.ndarray, Any]:
    import onnxruntime as ort
    from kokoro_onnx import EspeakConfig, Tokenizer

    espeak_data = model_dir / "espeak-ng-data"
    espeak_cfg = EspeakConfig(data_path=str(espeak_data)) if espeak_data.is_dir() else None
    tokenizer = Tokenizer(espeak_cfg, vocab=load_kokoro_vocab(model_dir / "tokens.txt"))
    voices_raw = np.fromfile(str(model_dir / "voices.bin"), dtype=np.float32).reshape(-1, 256)
    idx = min(max(0, int(voice_index)), len(voices_raw) - 1)
    style_vec = voices_raw[idx : idx + 1, :]
    sess = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    return tokenizer, style_vec, sess


class KokoroONNXAdapter(_GuardedTTSAdapter):
    """CPU Kokoro-82M ONNX adapter yielding 24 kHz mono int16 PCM chunks."""

    name = "kokoro"
    sample_rate = 24000

    def __init__(
        self,
        *,
        model_dir: Path | str | None = None,
        voice_index: int = 0,
        speed: float = 1.0,
        chunk_samples: int = 4800,
    ) -> None:
        self._explicit_dir = model_dir
        self._voice_index = int(voice_index)
        self._speed = float(speed)
        self._chunk_samples = max(480, int(chunk_samples))
        self._tokenizer: Any = None
        self._style_vec: np.ndarray | None = None
        self._sess: Any = None

    def _ensure_loaded(self) -> None:
        if self._sess is not None:
            return
        resolved = find_model_path(["kokoro-en-v0_19"], explicit=self._explicit_dir)
        if resolved is None or not (resolved / "model.onnx").is_file():
            raise FileNotFoundError("Kokoro ONNX model directory not found")
        self._tokenizer, self._style_vec, self._sess = load_kokoro_runtime(
            resolved, voice_index=self._voice_index
        )

    def _generate_pcm_chunks(
        self, safe_text: str, stop_event: StopSignal | None, stop_ev: threading.Event | None
    ) -> Iterator[bytes]:
        _ = (stop_event, stop_ev)
        self._ensure_loaded()
        tokens = self._tokenizer.tokenize(self._tokenizer.phonemize(safe_text, lang="en-us"))
        input_ids = np.array([[0, *tokens[:510], 0]], dtype=np.int64)
        feeds = {
            "tokens": input_ids,
            "style": self._style_vec,
            "speed": np.array([self._speed], dtype=np.float32),
        }
        audio = self._sess.run(None, feeds)[0].reshape(-1)
        for offset in range(0, len(audio), self._chunk_samples):
            yield float32_to_int16_bytes(audio[offset : offset + self._chunk_samples])

    def close(self) -> None:
        self._sess = None
        self._tokenizer = None
        self._style_vec = None


class PiperTTSAdapter(_GuardedTTSAdapter):
    """Low-RAM streaming Piper CPU TTS adapter."""

    name = "piper"
    sample_rate = 22050

    def __init__(
        self,
        *,
        model_path: Path | str | None = None,
        voice: str = "en_GB-alan-medium",
    ) -> None:
        self._explicit_path = model_path
        self._voice_name = voice
        self._voice: Any = None

    def _ensure_loaded(self) -> Any:
        if self._voice is not None:
            return self._voice
        resolved = find_model_path(
            [
                f"piper-{self._voice_name}/{self._voice_name}.onnx",
                f"{self._voice_name}/{self._voice_name}.onnx",
                f"{self._voice_name}.onnx",
            ],
            explicit=self._explicit_path,
        )
        if resolved is None:
            raise FileNotFoundError(f"Piper voice model not found: {self._voice_name}")
        from piper_tts import PiperVoice

        self._voice = PiperVoice.load(str(resolved))
        self.sample_rate = int(self._voice.config.sample_rate)
        return self._voice

    def _generate_pcm_chunks(
        self,
        safe_text: str,
        stop_event: StopSignal | None,
        stop_ev: threading.Event | None,
    ) -> Iterator[bytes]:
        _ = (stop_event, stop_ev)
        voice = self._ensure_loaded()
        for chunk in voice.synthesize(safe_text):
            yield bytes(chunk.audio_int16_bytes)

    def close(self) -> None:
        self._voice = None


__all__ = [
    "SECRET_RES",
    "KokoroONNXAdapter",
    "PiperTTSAdapter",
    "PocketTTSAdapter",
    "StopSignal",
    "TTSAdapter",
    "bridge_stop_event",
    "is_stopped",
    "load_kokoro_runtime",
    "load_kokoro_vocab",
    "pad_short_phrase",
    "redact_secrets",
]
