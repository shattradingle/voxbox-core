"""Milestone M0 tests: config defaults, overlay isolation, hygiene, CRC32C, fixtures, bench."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from voxbox.config import (
    ModelIntegrityError,
    ModelSpec,
    OverlaySecurityError,
    VoxboxSettings,
    crc32c_bytes,
    crc32c_file,
    load_settings,
    verify_all_models,
    verify_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
R7_RESERVED_PORTS = {8790, 8791, 8802, 8803, 8765, 8835, 8840, 8093, 8795, 3001, 11434}


def test_config_defaults_and_port_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith(("VOXBOX_", "ZERO_")):
            monkeypatch.delenv(key, raising=False)
    settings = load_settings()
    assert settings.host == "127.0.0.1"
    assert settings.port == 8798
    assert settings.port not in R7_RESERVED_PORTS
    assert settings.rss_budget_mb == 650
    assert settings.enable_thinking is False
    assert settings.llm.enable_thinking is False
    assert settings.overlay_dir is None
    assert settings.overlay_active is False


def test_overlay_loading_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in list(os.environ):
        if key.startswith(("VOXBOX_", "ZERO_")):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("VOXBOX_OVERLAY_DIR", str(tmp_path / "does_not_exist"))
    absent = load_settings()
    assert absent.overlay_active is False
    assert absent.overlay_dir is None

    ov_dir = tmp_path / "overlay"
    (ov_dir / "persona").mkdir(parents=True)
    (ov_dir / "config.yaml").write_text(
        "tts:\n  provider: piper\npersona_dir: persona\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VOXBOX_OVERLAY_DIR", str(ov_dir))
    loaded = load_settings()
    assert loaded.overlay_active is True
    assert loaded.overlay_dir == ov_dir.resolve()
    assert loaded.tts.provider == "piper"
    assert loaded.persona_dir == (ov_dir / "persona").resolve()
    assert loaded.port == 8798

    monkeypatch.delenv("VOXBOX_OVERLAY_DIR")
    monkeypatch.setenv("ZERO_OVERLAY_DIR", str(ov_dir))
    loaded_fallback = load_settings()
    assert loaded_fallback.overlay_active is True
    assert loaded_fallback.tts.provider == "piper"

    outside = tmp_path / "outside_secret"
    outside.mkdir()
    escape_link = ov_dir / "escape"
    escape_link.symlink_to(outside)
    (ov_dir / "config.yaml").write_text("persona_dir: escape\n", encoding="utf-8")
    with pytest.raises(OverlaySecurityError):
        load_settings()


def test_overlay_recursive_symlink_escape_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in list(os.environ):
        if key.startswith(("VOXBOX_", "ZERO_")):
            monkeypatch.delenv(key, raising=False)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    ov_nested_file = tmp_path / "ov_nested_file"
    (ov_nested_file / "persona" / "sub").mkdir(parents=True)
    (ov_nested_file / "persona" / "sub" / "leak.txt").symlink_to(outside)
    (ov_nested_file / "config.yaml").write_text("persona_dir: persona\n", encoding="utf-8")
    with pytest.raises(OverlaySecurityError):
        load_settings(overlay_dir=ov_nested_file)

    ov_nested_dir = tmp_path / "ov_nested_dir"
    (ov_nested_dir / "mcp_servers").mkdir(parents=True)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (ov_nested_dir / "mcp_servers" / "linked").symlink_to(outside_dir)
    (ov_nested_dir / "config.yaml").write_text("port: 8899\n", encoding="utf-8")
    with pytest.raises(OverlaySecurityError):
        load_settings(overlay_dir=ov_nested_dir)

    ov_dangling = tmp_path / "ov_dangling"
    (ov_dangling / "persona").mkdir(parents=True)
    (ov_dangling / "persona" / "dangling").symlink_to(tmp_path / "missing_outside")
    with pytest.raises(OverlaySecurityError):
        load_settings(overlay_dir=ov_dangling)


def test_nested_env_override_preserves_yaml_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in list(os.environ):
        if key.startswith(("VOXBOX_", "ZERO_")):
            monkeypatch.delenv(key, raising=False)

    ov_dir = tmp_path / "ov_env"
    ov_dir.mkdir()
    (ov_dir / "config.yaml").write_text(
        (
            "audio:\n"
            "  turn_threshold: 0.77\n"
            "  trailing_silence_ms: 999\n"
            "tts:\n"
            "  provider: piper\n"
            "  kokoro_voice: custom_kokoro\n"
            "llm:\n"
            "  fast_providers:\n"
            "    - name: test-p1\n"
            "      base_url: http://127.0.0.1:9999/v1\n"
            "      model: fast-1\n"
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("VOXBOX_OVERLAY_DIR", str(ov_dir))
    monkeypatch.setenv("VOXBOX_AUDIO__SAMPLE_RATE", "8000")
    monkeypatch.setenv("VOXBOX_TTS__PIPER_VOICE", "en_US-lessac-medium")
    monkeypatch.setenv("VOXBOX_LLM__FILLER_DELAY_MS", "900")

    settings = load_settings()
    assert settings.audio.sample_rate == 8000
    assert settings.audio.turn_threshold == pytest.approx(0.77)
    assert settings.audio.trailing_silence_ms == 999
    assert settings.tts.provider == "piper"
    assert settings.tts.kokoro_voice == "custom_kokoro"
    assert settings.tts.piper_voice == "en_US-lessac-medium"
    assert len(settings.llm.fast_providers) == 1
    assert settings.llm.fast_providers[0].name == "test-p1"
    assert settings.llm.filler_delay_ms == 900


def test_overlay_model_overrides_traversal_and_nondict_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in list(os.environ):
        if key.startswith(("VOXBOX_", "ZERO_")):
            monkeypatch.delenv(key, raising=False)

    ov_trav = tmp_path / "ov_trav"
    ov_trav.mkdir()
    (ov_trav / "config.yaml").write_text(
        "model_overrides:\n  silero_vad: ../outside/secret.onnx\n",
        encoding="utf-8",
    )
    with pytest.raises(OverlaySecurityError):
        load_settings(overlay_dir=ov_trav)

    ov_list = tmp_path / "ov_list"
    ov_list.mkdir()
    (ov_list / "config.yaml").write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_settings(overlay_dir=ov_list)

    cfg_scalar = tmp_path / "scalar.yaml"
    cfg_scalar.write_text('"just-a-string"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_settings(config_file=cfg_scalar)


def test_bench_probe_thinking_flag_and_markdown_labels() -> None:
    from bench.probes import build_openai_probe_payload
    from bench.run_bench import render_markdown
    from bench.tts_workers import pad_short_phrase

    payload = build_openai_probe_payload("demo-model", include_reasoning_none=True)
    assert payload["enable_thinking"] is False
    assert payload["reasoning"] == {"effort": "none"}

    padded, applied = pad_short_phrase("got it", max_words=3)
    assert applied is True
    assert padded != "got it"
    assert "got it" in padded.lower()
    unchanged, applied_long = pad_short_phrase("one two three four words", max_words=3)
    assert applied_long is False
    assert unchanged == "one two three four words"

    md = render_markdown(
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "quick": True,
            "offline": True,
            "hardware": {"mem_avail_mib": 2000.0, "mem_total_mib": 16000.0, "swap_used_mib": 0.0},
            "components": [],
            "combos": [],
            "llm_probes": [],
            "track_b_yardstick": {"node_floor": {"present": False}, "openclaw": {"present": False}},
        }
    )
    assert "static reference" in md.lower()


def test_public_repo_zero_personal_strings_and_secrets() -> None:
    skip_dirs = {
        ".git",
        ".venv",
        ".gradle",
        "build",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".srclight",
        "models",
    }
    skip_exts = {".wav", ".onnx", ".ort", ".bin", ".pyc", ".png", ".jpg", ".safetensors"}
    patterns = [
        re.compile(r"/" + "home/[a-zA-Z0-9_-]+"),
        re.compile(r"/" + "Users/[a-zA-Z0-9_-]+"),
        re.compile(r"/" + "mnt/win"),
        re.compile(r"/" + "data/vault-runtime"),
        re.compile(r"/" + "data/my_maps"),
        re.compile(r"/" + "data/zero_loc"),
        re.compile(r"\b(?:Za" + r"hin|Ay" + r"dan|Muk" + r"htar|Sam\s+El" + r"lis)\b", re.IGNORECASE),
        re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
        re.compile(r"\b192\.168\.\d+\.\d+\b"),
        re.compile(r"(?:sk-|csk-|ghp_|github_pat_|AIza|AKIA|hf_|xox[baprs]-)[A-Za-z0-9_-]{8,}"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ]
    hits: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix.lower() in skip_exts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in patterns:
            match = pat.search(text)
            if match:
                rel = path.relative_to(REPO_ROOT)
                hits.append(f"{rel}: matched {match.group(0)}")
    assert not hits, f"Public hygiene violations: {hits}"


def test_crc32c_model_registry(tmp_path: Path) -> None:
    assert crc32c_bytes(b"123456789") == "e3069283"
    assert crc32c_bytes(b"123456789") != "cbf43926"

    model_file = tmp_path / "dummy.onnx"
    model_file.write_bytes(b"voxbox-model-payload")
    digest = crc32c_file(model_file)

    settings = VoxboxSettings(
        data_dir=tmp_path,
        models={"dummy": ModelSpec(id="dummy", kind="vad", rel_path="dummy.onnx", crc32c=digest)},
        model_overrides={"dummy": model_file},
    )
    ok_res = verify_model(settings, "dummy", strict=True)
    assert ok_res.status == "ok"
    assert ok_res.actual_crc32c == digest

    model_file.write_bytes(b"voxbox-model-payloae")
    with pytest.raises(ModelIntegrityError, match=digest):
        verify_model(settings, "dummy", strict=False)

    missing_settings = VoxboxSettings(
        data_dir=tmp_path,
        models={"missing": ModelSpec(id="missing", kind="vad", rel_path="absent.onnx")},
    )
    assert verify_all_models(missing_settings, strict=False)[0].status == "missing"
    with pytest.raises(FileNotFoundError):
        verify_model(missing_settings, "missing", strict=True)


def test_audio_fixtures_integrity() -> None:
    fixtures_dir = REPO_ROOT / "bench" / "fixtures"
    manifest_path = fixtures_dir / "manifest.json"
    assert manifest_path.is_file(), "Missing bench/fixtures/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_files = {
        "short_got_it.wav",
        "short_three_minutes.wav",
        "short_weather.wav",
        "clean_speech.wav",
        "turn_complete.wav",
        "turn_incomplete.wav",
        "street_noise_10db.wav",
        "street_noise_5db.wav",
        "target_enroll_6s.wav",
        "two_speaker_mixed.wav",
        "echo_bleed_only_minus6db.wav",
        "echo_bleed_bargein.wav",
    }
    manifest_files = {item["file"] for item in manifest["fixtures"]}
    assert expected_files.issubset(manifest_files)

    for fname in sorted(expected_files):
        wav_path = fixtures_dir / fname
        assert wav_path.is_file(), f"Missing fixture {fname}"
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            nframes = wf.getnframes()
            assert nframes > 1600
            pcm = np.frombuffer(wf.readframes(nframes), dtype=np.int16)
        rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
        assert rms > 100.0
        assert int(np.max(np.abs(pcm))) <= 32767

    with wave.open(str(fixtures_dir / "target_enroll_6s.wav"), "rb") as wf:
        assert wf.getnframes() / 16000.0 >= 6.5
    for long_name in ("two_speaker_mixed.wav", "echo_bleed_only_minus6db.wav"):
        with wave.open(str(fixtures_dir / long_name), "rb") as wf:
            assert wf.getnframes() / 16000.0 >= 2.0


def test_run_bench_quick_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    json_out = tmp_path / "res.json"
    md_out = tmp_path / "RESULTS.md"
    clean_env = dict(os.environ)
    for key in ("CEREBRAS_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "VOXBOX_ORPIN_API_KEY"):
        clean_env[key] = ""
    monkeypatch.setenv("CEREBRAS_API_KEY", "")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "bench.run_bench",
            "--quick",
            "--offline",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    data = json.loads(json_out.read_text(encoding="utf-8"))
    for key in ("timestamp", "hardware", "components", "combos", "llm_probes", "track_b_yardstick"):
        assert key in data
    statuses = {p["target"]: p["status"] for p in data["llm_probes"]}
    assert statuses.get("cerebras") == "skipped"
    assert statuses.get("groq") == "skipped"
    md_text = md_out.read_text(encoding="utf-8")
    assert "650 MB" in md_text
    assert "openclaw" in md_text.lower()
