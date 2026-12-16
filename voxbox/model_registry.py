"""Castagnoli CRC32C model registry and integrity verification helpers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import google_crc32c
from pydantic import BaseModel

if TYPE_CHECKING:
    from voxbox.config import VoxboxSettings


class ModelIntegrityError(ValueError):
    """Raised when a model file fails size or Castagnoli CRC32C verification."""


ModelChecksumError = ModelIntegrityError


class ModelSpec(BaseModel):
    id: str
    kind: Literal["vad", "turn", "stt", "tts", "diarization", "embed"]
    rel_path: str
    crc32c: str | None = None
    size_bytes: int | None = None
    source_url: str | None = None


class ModelCheckResult(BaseModel):
    id: str
    path: Path
    status: Literal["ok", "unverified", "missing", "corrupt"]
    expected_crc32c: str | None = None
    actual_crc32c: str | None = None
    size_bytes: int | None = None


def default_models() -> dict[str, ModelSpec]:
    specs = [
        ModelSpec(id="silero_vad", kind="vad", rel_path="silero_vad.onnx"),
        ModelSpec(id="smart_turn_v3_2", kind="turn", rel_path="smart-turn/smart-turn-v3.2-cpu.onnx"),
        ModelSpec(id="moonshine_small", kind="stt", rel_path="moonshine/small-en"),
        ModelSpec(id="moonshine_tiny", kind="stt", rel_path="moonshine/tiny-en"),
        ModelSpec(
            id="parakeet_tdt_v2_int8",
            kind="stt",
            rel_path="sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx",
        ),
        ModelSpec(
            id="streaming_en_zipformer",
            kind="stt",
            rel_path="streaming-en/encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
        ),
        ModelSpec(id="kokoro_onnx", kind="tts", rel_path="kokoro-en-v0_19/model.onnx"),
        ModelSpec(
            id="piper_en_gb_alan",
            kind="tts",
            rel_path="piper-en_GB-alan-medium/en_GB-alan-medium.onnx",
        ),
    ]
    return {spec.id: spec for spec in specs}


DEFAULT_MODEL_REGISTRY: dict[str, ModelSpec] = default_models()


def crc32c_bytes(data: bytes) -> str:
    checksum = google_crc32c.value(data)
    return f"{checksum:08x}"


def crc32c_file(path: Path, chunk_size: int = 1_048_576) -> str:
    checksum = google_crc32c.Checksum()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            checksum.update(chunk)
    return f"{int.from_bytes(checksum.digest(), 'big'):08x}"


def resolve_model_path(settings: VoxboxSettings, model_id: str) -> Path:
    override = settings.model_overrides.get(model_id)
    if override is not None:
        return override.expanduser()
    spec = settings.models.get(model_id)
    if spec is None:
        raise KeyError(f"Unknown model id: {model_id}")
    return settings.resolved_models_dir / spec.rel_path


def verify_model(
    settings: VoxboxSettings,
    model_id: str,
    strict: bool = False,
) -> ModelCheckResult:
    spec = settings.models.get(model_id)
    if spec is None:
        raise KeyError(f"Unknown model id: {model_id}")
    path = resolve_model_path(settings, model_id)
    if not path.exists():
        if strict:
            raise FileNotFoundError(f"Model '{model_id}' not found at {path}")
        return ModelCheckResult(
            id=model_id, path=path, status="missing", expected_crc32c=spec.crc32c
        )

    actual_size = path.stat().st_size if path.is_file() else None
    actual_crc = crc32c_file(path) if path.is_file() else None
    if spec.size_bytes is not None and actual_size != spec.size_bytes:
        raise ModelIntegrityError(
            f"Size mismatch for {model_id}: expected {spec.size_bytes}, got {actual_size}"
        )
    if spec.crc32c is not None:
        expected = spec.crc32c.lower()
        if actual_crc != expected:
            raise ModelIntegrityError(
                f"CRC32C mismatch for {model_id}: expected {expected}, got {actual_crc}"
            )
        return ModelCheckResult(
            id=model_id,
            path=path,
            status="ok",
            expected_crc32c=expected,
            actual_crc32c=actual_crc,
            size_bytes=actual_size,
        )

    if strict:
        raise ModelIntegrityError(f"Model '{model_id}' has no registered CRC32C")
    return ModelCheckResult(
        id=model_id,
        path=path,
        status="unverified",
        expected_crc32c=None,
        actual_crc32c=actual_crc,
        size_bytes=actual_size,
    )


def verify_all_models(
    settings: VoxboxSettings,
    strict: bool = False,
) -> list[ModelCheckResult]:
    return [verify_model(settings, model_id, strict=strict) for model_id in settings.models]


__all__ = [
    "DEFAULT_MODEL_REGISTRY",
    "ModelCheckResult",
    "ModelChecksumError",
    "ModelIntegrityError",
    "ModelSpec",
    "crc32c_bytes",
    "crc32c_file",
    "default_models",
    "resolve_model_path",
    "verify_all_models",
    "verify_model",
]
