"""Shared model-path resolution and PCM audio conversion helpers for voxbox.audio."""

from __future__ import annotations

import io
import os
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def model_search_roots() -> list[Path]:
    roots: list[Path] = []
    for key in ("VOXBOX_MODEL_DIR", "VOXBOX_EXTRA_MODEL_DIRS"):
        raw = os.environ.get(key, "").strip()
        if raw:
            for part in raw.split(os.pathsep):
                if part.strip():
                    roots.append(Path(part.strip()).expanduser())
    roots.append(Path.home() / ".local" / "share" / "voxbox" / "models")
    return roots


def find_model_path(
    rel_candidates: Sequence[str],
    explicit: Path | str | None = None,
    *,
    files_only: bool = False,
) -> Path | None:
    if explicit is not None:
        p = Path(explicit).expanduser()
        return p if (p.is_file() if files_only else p.exists()) else None
    for root in model_search_roots():
        for rel in rel_candidates:
            cand = root / rel
            if cand.is_file() if files_only else cand.exists():
                return cand
    return None


def pcm_to_float32(pcm: bytes | np.ndarray) -> np.ndarray:
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    arr = np.asarray(pcm)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    return arr.astype(np.float32, copy=False).reshape(-1)


def float32_to_int16(audio_f32: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.int16)
    return np.clip(np.round(arr * 32767.0), -32768.0, 32767.0).astype(np.int16)


def float32_to_int16_bytes(audio_f32: np.ndarray) -> bytes:
    return float32_to_int16(audio_f32).tobytes()


def pcm_to_wav_bytes(pcm: bytes | np.ndarray, sample_rate: int = 16000) -> bytes:
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        raw = bytes(pcm)
    else:
        arr = np.asarray(pcm)
        raw = arr.tobytes() if arr.dtype == np.int16 else float32_to_int16_bytes(arr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buf.getvalue()


__all__ = [
    "find_model_path",
    "float32_to_int16",
    "float32_to_int16_bytes",
    "model_search_roots",
    "pcm_to_float32",
    "pcm_to_wav_bytes",
]
