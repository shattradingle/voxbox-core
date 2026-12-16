"""voxbox: CPU-first, full-duplex, IRL-ready personal AI voice assistant."""

from voxbox.config import (
    DEFAULT_MODEL_REGISTRY,
    ModelCheckResult,
    ModelChecksumError,
    ModelIntegrityError,
    ModelSpec,
    OverlaySecurityError,
    VoxboxSettings,
    crc32c_bytes,
    crc32c_file,
    load_settings,
    resolve_model_path,
    resolve_overlay_dir,
    verify_all_models,
    verify_model,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_MODEL_REGISTRY",
    "ModelCheckResult",
    "ModelChecksumError",
    "ModelIntegrityError",
    "ModelSpec",
    "OverlaySecurityError",
    "VoxboxSettings",
    "crc32c_bytes",
    "crc32c_file",
    "load_settings",
    "resolve_model_path",
    "resolve_overlay_dir",
    "verify_all_models",
    "verify_model",
]
