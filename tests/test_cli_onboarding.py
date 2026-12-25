"""TDD tests for voxbox CLI (up, console, pair, bench, doctor) and systemd unit."""

from __future__ import annotations

import hashlib
import http.server
import json
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from voxbox.config import ModelSpec, crc32c_bytes, load_settings

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    import os

    full_env = dict(os.environ)
    full_env.setdefault("NO_COLOR", "1")
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, "-m", "voxbox.cli", *args],
        cwd=str(cwd or REPO_ROOT),
        env=full_env,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_cli_help_lists_all_subcommands() -> None:
    res = _run_cli(["--help"])
    assert res.returncode == 0, res.stderr
    for cmd in ("up", "console", "pair", "bench", "doctor"):
        assert cmd in res.stdout


def test_cli_unknown_subcommand_exits_nonzero() -> None:
    res = _run_cli(["does-not-exist"])
    assert res.returncode != 0


def test_doctor_passes_cleanly_and_creates_xdg_state(tmp_path: Path) -> None:
    port = _free_port()
    data_dir = tmp_path / "xdg_data" / "voxbox"
    env = {
        "XDG_DATA_HOME": str(tmp_path / "xdg_data"),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg_config"),
        "VOXBOX_DATA_DIR": str(data_dir),
        "VOXBOX_HOST": "127.0.0.1",
        "VOXBOX_PORT": str(port),
        "VOXBOX_OVERLAY_DIR": "",
        "ZERO_OVERLAY_DIR": "",
        "OPENAI_API_KEY": "sentinel-secret-do-not-print-12345",
        "GROQ_API_KEY": "sentinel-groq-secret-67890",
    }
    res = _run_cli(["doctor"], env=env)
    assert res.returncode == 0, res.stdout + res.stderr
    combined = f"{res.stdout}\n{res.stderr}"
    assert "traceback" not in combined.lower()
    assert "overlay" in combined.lower()
    assert "ram" in combined.lower()
    assert "sentinel-secret-do-not-print-12345" not in combined
    assert "sentinel-groq-secret-67890" not in combined
    assert data_dir.exists()


def test_doctor_json_output_structure(tmp_path: Path) -> None:
    port = _free_port()
    env = {
        "VOXBOX_DATA_DIR": str(tmp_path / "data"),
        "VOXBOX_HOST": "127.0.0.1",
        "VOXBOX_PORT": str(port),
        "VOXBOX_OVERLAY_DIR": "",
        "ZERO_OVERLAY_DIR": "",
    }
    res = _run_cli(["doctor", "--json"], env=env)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert {"overlay", "models", "ram", "port", "providers"} <= set(data)


def test_doctor_detects_port_conflict_and_r7_reserved(tmp_path: Path) -> None:
    port = _free_port()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", port))
        occupied.listen(1)
        res = _run_cli(
            ["doctor"],
            env={
                "VOXBOX_DATA_DIR": str(tmp_path / "data"),
                "VOXBOX_HOST": "127.0.0.1",
                "VOXBOX_PORT": str(port),
                "VOXBOX_OVERLAY_DIR": "",
                "ZERO_OVERLAY_DIR": "",
            },
        )
    assert res.returncode != 0
    assert "port" in (res.stdout + res.stderr).lower()

    res_r7 = _run_cli(
        ["doctor"],
        env={
            "VOXBOX_DATA_DIR": str(tmp_path / "data"),
            "VOXBOX_HOST": "127.0.0.1",
            "VOXBOX_PORT": "8835",
            "VOXBOX_OVERLAY_DIR": "",
            "ZERO_OVERLAY_DIR": "",
        },
    )
    assert res_r7.returncode != 0


def test_doctor_rejects_corrupt_model_and_bad_overlay(tmp_path: Path) -> None:
    ov_bad = tmp_path / "ov_bad"
    ov_bad.mkdir()
    (ov_bad / "config.yaml").write_text("mcp_servers:\n  broken: [unclosed\n", encoding="utf-8")
    res_yaml = _run_cli(
        ["doctor"],
        env={
            "VOXBOX_DATA_DIR": str(tmp_path / "data"),
            "VOXBOX_OVERLAY_DIR": str(ov_bad),
            "ZERO_OVERLAY_DIR": str(ov_bad),
            "VOXBOX_PORT": str(_free_port()),
        },
    )
    assert res_yaml.returncode != 0
    assert "traceback" not in res_yaml.stderr.lower()

    ov_crc = tmp_path / "ov_crc"
    models = ov_crc / "models"
    models.mkdir(parents=True)
    (models / "silero_vad.onnx").write_bytes(b"corrupted-payload")
    (ov_crc / "config.yaml").write_text(
        "models_dir: models\nmodels:\n  silero_vad:\n    crc32c: 00000000\n",
        encoding="utf-8",
    )
    res_crc = _run_cli(
        ["doctor"],
        env={
            "VOXBOX_DATA_DIR": str(tmp_path / "data2"),
            "VOXBOX_OVERLAY_DIR": str(ov_crc),
            "ZERO_OVERLAY_DIR": str(ov_crc),
            "VOXBOX_PORT": str(_free_port()),
        },
    )
    assert res_crc.returncode != 0
    assert "crc" in (res_crc.stdout + res_crc.stderr).lower()


def test_pair_emits_tofu_json_and_rejects_invalid_host_port(tmp_path: Path) -> None:
    port = _free_port()
    env = {
        "VOXBOX_DATA_DIR": str(tmp_path / "data"),
        "VOXBOX_HOST": "127.0.0.1",
        "VOXBOX_PORT": str(port),
        "VOXBOX_OVERLAY_DIR": "",
        "ZERO_OVERLAY_DIR": "",
    }
    res = _run_cli(["pair", "--json"], env=env)
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["host"] == "127.0.0.1"
    assert payload["port"] == port
    assert len(payload["token"]) >= 16
    assert len(payload["tofu_sha256"]) == 64
    assert payload["fingerprint"] == payload["tofu_sha256"]
    assert payload["sha256"] == payload["tofu_sha256"]

    bad_host = _run_cli(["pair", "--host", "invalid host with spaces", "--port", "99999"], env=env)
    assert bad_host.returncode != 0


def test_bench_rejects_unknown_engine_and_missing_fixtures(tmp_path: Path) -> None:
    bad_engine = _run_cli(["bench", "--engine", "bogus_nonexistent_engine"])
    assert bad_engine.returncode != 0

    missing_dir = tmp_path / "no_such_fixtures"
    bad_dir = _run_cli(["bench", "--fixtures-dir", str(missing_dir)])
    assert bad_dir.returncode != 0


def test_up_downloads_and_verifies_crc32c_models(tmp_path: Path) -> None:
    from voxbox.cli import ensure_models

    payload = b"voxbox-test-onnx-weights-v1"
    expected_crc = crc32c_bytes(payload)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            _ = (fmt, args)

        def do_GET(self) -> None:
            if self.path == "/good.onnx":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/bad.onnx":
                bad = b"tampered-bytes"
                self.send_response(200)
                self.send_header("Content-Length", str(len(bad)))
                self.end_headers()
                self.wfile.write(bad)
            else:
                self.send_response(404)
                self.end_headers()

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        settings = load_settings()
        settings.data_dir = tmp_path / "data"
        settings.models_dir = tmp_path / "models"
        settings.models = {
            "good_model": ModelSpec(
                id="good_model",
                kind="vad",
                rel_path="good.onnx",
                crc32c=expected_crc,
                size_bytes=len(payload),
                source_url=f"http://127.0.0.1:{port}/good.onnx",
            )
        }
        results = ensure_models(settings, download=True, strict=True)
        assert len(results) == 1
        assert results[0].status == "ok"
        assert (settings.models_dir / "good.onnx").read_bytes() == payload

        settings.models = {
            "bad_model": ModelSpec(
                id="bad_model",
                kind="vad",
                rel_path="bad.onnx",
                crc32c=expected_crc,
                source_url=f"http://127.0.0.1:{port}/bad.onnx",
            )
        }
        with pytest.raises(ValueError, match="CRC32C"):
            ensure_models(settings, download=True, strict=True)
        assert not (settings.models_dir / "bad.onnx").exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_up_fails_fast_on_occupied_or_r7_port(tmp_path: Path) -> None:
    port = _free_port()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", port))
        occupied.listen(1)
        res = _run_cli(
            ["up", "--host", "127.0.0.1", "--port", str(port), "--no-download"],
            env={
                "VOXBOX_DATA_DIR": str(tmp_path / "data"),
                "VOXBOX_OVERLAY_DIR": "",
                "ZERO_OVERLAY_DIR": "",
            },
        )
    assert res.returncode != 0

    res_r7 = _run_cli(
        ["up", "--host", "127.0.0.1", "--port", "8835", "--no-download"],
        env={
            "VOXBOX_DATA_DIR": str(tmp_path / "data"),
            "VOXBOX_OVERLAY_DIR": "",
            "ZERO_OVERLAY_DIR": "",
        },
    )
    assert res_r7.returncode != 0


def test_systemd_unit_contains_memory_hardening_and_no_personal_paths() -> None:
    unit_path = REPO_ROOT / "systemd" / "voxbox.service"
    assert unit_path.is_file()
    text = unit_path.read_text(encoding="utf-8")
    assert "MemoryLow=768M" in text
    assert "OOMScoreAdjust=-200" in text
    assert "/home/" not in text
    assert hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_public_docs_skills_and_hygiene() -> None:
    import re

    required_files = [
        "README.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "CHANGELOG.md",
        "skills/write-mcp-plugin/SKILL.md",
        "skills/add-speech-adapter/SKILL.md",
        "docs/architecture.md",
        "docs/mcp-plugins.md",
        "docs/android-pairing.md",
        "docs/benchmarks.md",
        "docs/demo-script-60s.md",
        "docs/launch-drafts.md",
    ]
    home_path_re = re.compile(r"/home/[a-z_][a-z0-9_-]*/")
    cgnat_re = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
    for rel in required_files:
        path = REPO_ROOT / rel
        assert path.is_file() and path.stat().st_size > 100, f"missing or tiny: {rel}"
        text = path.read_text(encoding="utf-8")
        assert not home_path_re.search(text), f"home path leak in {rel}"
        assert not cgnat_re.search(text), f"private CGNAT IP leak in {rel}"
        if rel == "README.md":
            assert not re.search(r"\b(?:TBD|FIXME|TODO)\b", text)
            assert "377.28" in text
            assert "architecture.png" in text


def test_console_subcommand_invokes_tui_hud(tmp_path: Path) -> None:
    res = _run_cli(
        ["console", "--text", "hello world"],
        env={
            "VOXBOX_DATA_DIR": str(tmp_path / "data"),
            "VOXBOX_OVERLAY_DIR": "",
            "ZERO_OVERLAY_DIR": "",
        },
    )
    assert res.returncode == 0, res.stderr
    assert "RSS" in res.stdout or "echo" in res.stdout

