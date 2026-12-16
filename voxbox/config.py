"""Configuration, private overlay loader, and Castagnoli CRC32C model registry."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from voxbox.model_registry import (
    DEFAULT_MODEL_REGISTRY,
    ModelCheckResult,
    ModelChecksumError,
    ModelIntegrityError,
    ModelSpec,
    crc32c_bytes,
    crc32c_file,
    default_models,
    resolve_model_path,
    verify_all_models,
    verify_model,
)


class OverlaySecurityError(ValueError):
    """Raised when an overlay path or symlink escapes the overlay directory."""


def _default_data_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "voxbox"
    return Path.home() / ".local" / "share" / "voxbox"


class AudioSettings(BaseModel):
    sample_rate: int = 16000
    frame_ms: int = 30
    vad_backend: Literal["alkove", "silero_v4"] = "alkove"
    vad_fallback: Literal["silero_v4"] = "silero_v4"
    turn_backend: Literal["smart_turn_v32", "silence"] = "smart_turn_v32"
    turn_threshold: float = 0.5
    trailing_silence_ms: int = 350
    echo_overlap_threshold: float = 0.75
    echo_substring_min_chars: int = 6


class STTSettings(BaseModel):
    provider: Literal["moonshine", "parakeet", "zipformer", "whisper_http", "groq"] = "moonshine"
    model_size: str = "small"
    fallback_chain: list[str] = Field(
        default_factory=lambda: ["parakeet", "whisper_http", "groq"]
    )
    whisper_http_url: str | None = None


class TTSSettings(BaseModel):
    provider: Literal["pocket", "kokoro", "piper"] = "pocket"
    pocket_variant: str = "english"
    pocket_quantize: bool = False
    kokoro_voice: str = "af_heart"
    piper_voice: str = "en_GB-alan-medium"
    short_phrase_max_words: int = 3


class ProviderEndpoint(BaseModel):
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_s: float = 30.0


class LLMSettings(BaseModel):
    fast_providers: list[ProviderEndpoint] = Field(default_factory=list)
    deep_providers: list[ProviderEndpoint] = Field(default_factory=list)
    enable_thinking: bool = False
    filler_delay_ms: int = 1200


class MemorySettings(BaseModel):
    db_path: Path | None = None
    markdown_dir: Path | None = None
    wal_journal_limit_bytes: int = 67_108_864
    vec_timeout_s: float = 30.0


class VocabularySettings(BaseModel):
    enabled: bool = True
    db_path: Path | None = None
    code_root: Path | None = None
    note_dirs: list[Path] = Field(default_factory=list)
    places: list[str] = Field(default_factory=list)
    people: dict[str, str] = Field(default_factory=dict)
    abbreviations: dict[str, str] = Field(default_factory=dict)
    confidence_threshold: int = 3


class MCPServerConfig(BaseModel):
    name: str
    transport: Literal["stdio", "http", "sse"]
    command: list[str] = Field(default_factory=list)
    url: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    read_only_default: bool = False


class VoxboxSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOXBOX_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8798
    rss_budget_mb: int = 650
    enable_thinking: bool = False
    data_dir: Path = Field(default_factory=_default_data_dir)
    models_dir: Path | None = None
    model_overrides: dict[str, Path] = Field(default_factory=dict)
    overlay_dir: Path | None = None
    persona_dir: Path | None = None
    voiceprint_path: Path | None = None
    audio: AudioSettings = Field(default_factory=AudioSettings)
    stt: STTSettings = Field(default_factory=STTSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    vocabulary: VocabularySettings = Field(default_factory=VocabularySettings)
    mcp_servers: list[MCPServerConfig] = Field(default_factory=list)
    models: dict[str, ModelSpec] = Field(default_factory=default_models)

    @property
    def overlay_active(self) -> bool:
        return self.overlay_dir is not None

    @property
    def resolved_models_dir(self) -> Path:
        return self.models_dir if self.models_dir is not None else self.data_dir / "models"


def resolve_overlay_dir(explicit: Path | str | None = None) -> Path | None:
    raw: str | Path | None = explicit
    if raw is None:
        env_vox = os.environ.get("VOXBOX_OVERLAY_DIR", "").strip()
        env_zero = os.environ.get("ZERO_OVERLAY_DIR", "").strip()
        raw = env_vox or env_zero or None
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if not candidate.exists() or not candidate.is_dir():
        return None
    return candidate.resolve()


def _resolve_safe_overlay_path(overlay_root: Path, raw_value: Any, field_name: str) -> Path:
    raw_path = Path(str(raw_value)).expanduser()
    candidate = raw_path if raw_path.is_absolute() else overlay_root / raw_path
    resolved = candidate.resolve()
    if not resolved.is_relative_to(overlay_root):
        raise OverlaySecurityError(
            f"Overlay path '{field_name}' escapes overlay root: {raw_value}"
        )
    return resolved


def _validate_overlay_tree(overlay_root: Path) -> None:
    cfg_path = overlay_root / "config.yaml"
    if cfg_path.is_symlink() and not cfg_path.resolve().is_relative_to(overlay_root):
        raise OverlaySecurityError("Overlay config.yaml symlink escapes overlay root")
    for root, dirs, files in os.walk(overlay_root, followlinks=False):
        root_path = Path(root)
        for name in (*dirs, *files):
            entry = root_path / name
            if entry.is_symlink() and not entry.resolve().is_relative_to(overlay_root):
                rel = entry.relative_to(overlay_root)
                raise OverlaySecurityError(
                    f"Overlay symlink '{rel}' escapes overlay root"
                )


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path.name}, got {type(raw).__name__}")
    return raw


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in patch.items():
        cur = merged.get(key)
        if isinstance(cur, dict) and isinstance(val, dict):
            merged[key] = _deep_merge(cur, val)
        else:
            merged[key] = val
    return merged


def _sanitize_overlay_payload(overlay_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(payload)
    for key in ("persona_dir", "voiceprint_path", "models_dir", "data_dir"):
        if cleaned.get(key) is not None:
            cleaned[key] = _resolve_safe_overlay_path(overlay_root, cleaned[key], key)
    overrides_raw = cleaned.get("model_overrides")
    if overrides_raw is not None:
        if not isinstance(overrides_raw, dict):
            raise ValueError("Overlay model_overrides must be a mapping")
        cleaned["model_overrides"] = {
            str(mid): _resolve_safe_overlay_path(overlay_root, mpath, f"model_overrides.{mid}")
            for mid, mpath in overrides_raw.items()
        }
    mem_raw = cleaned.get("memory")
    if isinstance(mem_raw, dict):
        mem_copy = dict(mem_raw)
        for mkey in ("db_path", "markdown_dir"):
            if mem_copy.get(mkey) is not None:
                mem_copy[mkey] = _resolve_safe_overlay_path(overlay_root, mem_copy[mkey], mkey)
        cleaned["memory"] = mem_copy
    return cleaned


def load_settings(
    overlay_dir: Path | str | None = None,
    config_file: Path | None = None,
) -> VoxboxSettings:
    env_settings = VoxboxSettings()
    merged = env_settings.model_dump()
    merged["overlay_dir"] = None
    if config_file is not None and config_file.is_file():
        file_data = _load_yaml_mapping(config_file)
        merged = _deep_merge(merged, file_data)

    resolved_ov = resolve_overlay_dir(overlay_dir)
    if resolved_ov is not None:
        _validate_overlay_tree(resolved_ov)
        merged["overlay_dir"] = resolved_ov
        ov_cfg = resolved_ov / "config.yaml"
        if ov_cfg.is_file():
            ov_data = _load_yaml_mapping(ov_cfg)
            merged = _deep_merge(merged, _sanitize_overlay_payload(resolved_ov, ov_data))

    env_patch = env_settings.model_dump(exclude_unset=True)
    env_patch.pop("overlay_dir", None)
    if env_patch:
        merged = _deep_merge(merged, env_patch)

    validated = VoxboxSettings.model_validate(merged)
    if not validated.enable_thinking and validated.llm.enable_thinking:
        validated.llm.enable_thinking = False
    return validated


__all__ = [
    "DEFAULT_MODEL_REGISTRY",
    "AudioSettings",
    "LLMSettings",
    "MCPServerConfig",
    "MemorySettings",
    "ModelCheckResult",
    "ModelChecksumError",
    "ModelIntegrityError",
    "ModelSpec",
    "OverlaySecurityError",
    "ProviderEndpoint",
    "STTSettings",
    "TTSSettings",
    "VocabularySettings",
    "VoxboxSettings",
    "crc32c_bytes",
    "crc32c_file",
    "load_settings",
    "resolve_model_path",
    "resolve_overlay_dir",
    "verify_all_models",
    "verify_model",
]
