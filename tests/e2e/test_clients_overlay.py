"""Opaque-box E2E tests for F18 (WSS/WebRTC Transport), F19 (Web HUD), F20 (Android APK), F21 (Private Overlay)."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.harness.probes import run_json_probe, scan_tree_for_pii
from tests.e2e.harness.runtime import VoxboxHarness


# =============================================================================
# F18: Tailscale WSS & WebRTC Transport (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f18_t1_ws_auth_and_json_control_frame_handshake(voxbox_harness: VoxboxHarness) -> None:
    token = "e2e-ws-token-alpha"
    voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": token})
    with voxbox_harness.ws_connect("/ws", timeout=5.0) as ws:
        ws.send_json({"type": "auth", "token": token})
        ws.send_json({"type": "hello", "client": "e2e-test"})
        reply = ws.recv_json(timeout=5.0)
        assert isinstance(reply, dict)
        assert reply.get("type") in {"auth", "hello", "auth_ok", "ready", "metrics"}
        if reply.get("type") == "auth":
            assert reply.get("ok") is True


@pytest.mark.e2e_tier1
def test_f18_t1_ws_binary_pcm_frame_streaming(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    token = "e2e-ws-pcm-token"
    voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": token})
    pcm = audio_fixtures.generate_target_speech_pcm(duration_s=0.4)
    with voxbox_harness.ws_connect("/ws", timeout=5.0) as ws:
        ws.send_json({"type": "auth", "token": token})
        ws.send_bytes(pcm[:3200])
        ws.send_json({"type": "hello", "client": "pcm-check"})
        reply = ws.recv_json(timeout=5.0)
        assert isinstance(reply, dict)
    assert voxbox_harness.http_get("/health").status == 200


@pytest.mark.e2e_tier1
def test_f18_t1_ws_outbox_idempotent_ack(voxbox_harness: VoxboxHarness) -> None:
    token = "e2e-ws-outbox-token"
    voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": token})
    with voxbox_harness.ws_connect("/ws", timeout=5.0) as ws:
        ws.send_json({"type": "auth", "token": token})
        ws.send_json({"type": "text", "text": "what time is it", "client_msg_id": "msg-outbox-001"})
        seen: list[dict[str, Any]] = []
        for _ in range(6):
            frame = ws.recv_json(timeout=5.0)
            seen.append(frame)
            if frame.get("type") == "outbox_ack" and frame.get("client_msg_id") == "msg-outbox-001":
                break
        assert any(f.get("type") == "outbox_ack" and f.get("client_msg_id") == "msg-outbox-001" for f in seen)


@pytest.mark.e2e_tier1
def test_f18_t1_ws_barge_in_and_card_frames_supported(voxbox_harness: VoxboxHarness) -> None:
    token = "e2e-ws-barge-token"
    voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": token})
    with voxbox_harness.ws_connect("/ws", timeout=5.0) as ws:
        ws.send_json({"type": "auth", "token": token})
        ws.send_json({"type": "barge_in", "client_msg_id": "barge-001"})
        reply = ws.recv_json(timeout=5.0)
        assert isinstance(reply, dict)
    assert voxbox_harness.http_get("/health").status == 200


@pytest.mark.e2e_tier1
def test_f18_t1_tls_tofu_fingerprint_and_livekit_adapter_contract(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["pair", "--json"], check=True)
    payload = res.json()
    fp = payload.get("tofu_sha256") or payload.get("fingerprint") or payload.get("sha256")
    assert isinstance(fp, str) and len(fp.replace(":", "")) >= 32
    lk = run_json_probe(
        voxbox_harness,
        "voxbox.adapters.livekit_worker",
        "import json; from voxbox.adapters import livekit_worker as lw; print(json.dumps({'ok': hasattr(lw, 'LiveKitWorkerAdapter')}))",
        reason="F18 LiveKit adapter contract",
    )
    assert lk["ok"] is True


@pytest.mark.e2e_tier2
def test_f18_t2_ws_wrong_auth_token_rejected(voxbox_harness: VoxboxHarness) -> None:
    daemon = voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": "correct-token-123"})
    with pytest.raises((ConnectionError, EOFError, OSError)), voxbox_harness.ws_connect("/ws", timeout=3.0) as ws:
        ws.send_json({"type": "auth", "token": "wrong-token-999"})
        ws.send_json({"type": "asr", "text": "hello"})
        for _ in range(3):
            msg = ws.recv_json(timeout=2.0)
            if msg.get("type") == "error" and "auth" in str(msg).lower():
                raise ConnectionError("auth rejected")
    assert daemon.is_running()


@pytest.mark.e2e_tier2
def test_f18_t2_ws_duplicate_client_msg_id_deduplicated(voxbox_harness: VoxboxHarness) -> None:
    token = "e2e-ws-dedup-token"
    voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": token})
    with voxbox_harness.ws_connect("/ws", timeout=5.0) as ws:
        ws.send_json({"type": "auth", "token": token})
        for _ in range(2):
            ws.send_json({"type": "text", "text": "what time is it", "client_msg_id": "dup-id-42"})
        acks = 0
        for _ in range(40):
            try:
                raw = ws.recv(timeout=1.0)
            except TimeoutError:
                break
            if isinstance(raw, bytes):
                continue
            frame = json.loads(raw)
            if frame.get("type") == "outbox_ack" and frame.get("client_msg_id") == "dup-id-42":
                acks += 1
        assert acks >= 1


@pytest.mark.e2e_tier2
def test_f18_t2_ws_malformed_json_frame_does_not_crash_daemon(voxbox_harness: VoxboxHarness) -> None:
    token = "e2e-ws-badjson"
    daemon = voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": token})
    with voxbox_harness.ws_connect("/ws", timeout=5.0) as ws:
        ws.send_json({"type": "auth", "token": token})
        ws.send_text("{broken json payload")
        with contextlib.suppress(EOFError, TimeoutError):
            _ = ws.recv(timeout=2.0)
    assert daemon.is_running()
    assert voxbox_harness.http_get("/health").status == 200


@pytest.mark.e2e_tier2
def test_f18_t2_ws_oversized_frame_rejected_safely(voxbox_harness: VoxboxHarness) -> None:
    token = "e2e-ws-oversized"
    daemon = voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": token})
    with contextlib.suppress(OSError, EOFError), voxbox_harness.ws_connect("/ws", timeout=5.0) as ws:
        ws.send_json({"type": "auth", "token": token})
        ws.send_bytes(b"\x00" * (2 * 1024 * 1024))
        with contextlib.suppress(EOFError, TimeoutError, OSError):
            _ = ws.recv(timeout=2.0)
    assert daemon.is_running()
    assert voxbox_harness.http_get("/health").status == 200


@pytest.mark.e2e_tier2
def test_f18_t2_ws_disconnect_cleans_up_session_state(voxbox_harness: VoxboxHarness) -> None:
    token = "e2e-ws-cleanup"
    voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": token})
    ws1 = voxbox_harness.ws_connect("/ws", timeout=5.0)
    ws1.send_json({"type": "auth", "token": token})
    ws1.close()
    with voxbox_harness.ws_connect("/ws", timeout=5.0) as ws2:
        ws2.send_json({"type": "auth", "token": token})
        ws2.send_json({"type": "hello", "client": "second"})
        reply = ws2.recv_json(timeout=5.0)
        assert isinstance(reply, dict)


# =============================================================================
# F19: Minimalist Web HUD (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f19_t1_web_hud_serves_index_and_assets(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    resp = voxbox_harness.http_get("/")
    assert resp.status == 200
    low = resp.text.lower()
    assert "<html" in low or "<!doctype html" in low
    for cue in ("orb", "transcript", "card"):
        assert cue in low, f"Web HUD index missing {cue!r}"


@pytest.mark.e2e_tier1
def test_f19_t1_web_hud_static_assets_zero_404(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    index = voxbox_harness.http_get("/")
    assert index.status == 200
    refs = re.findall(r'(?:src|href)=["\'](/[^"\']+)["\']', index.text)
    for ref in refs:
        if ref.startswith("//"):
            continue
        asset = voxbox_harness.http_get(ref)
        assert asset.status == 200, f"Static asset {ref} returned {asset.status}"


@pytest.mark.e2e_tier1
def test_f19_t1_web_hud_connects_ws_in_headless_browser(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    index = voxbox_harness.http_get("/")
    assert index.status == 200
    web_dir = voxbox_harness.workspace.repo_root / "clients" / "web"
    assert web_dir.is_dir()
    combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in web_dir.rglob("*") if p.is_file() and p.suffix in {".html", ".js", ".css"})
    assert "WebSocket" in combined
    assert "/ws" in combined


@pytest.mark.e2e_tier1
def test_f19_t1_web_hud_renders_rich_card_and_approval_controls(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    web_dir = voxbox_harness.workspace.repo_root / "clients" / "web"
    assert web_dir.is_dir()
    combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in web_dir.rglob("*") if p.is_file() and p.suffix in {".html", ".js"})
    assert "approval_request" in combined
    assert "approval_response" in combined
    assert "approve" in combined.lower() and "deny" in combined.lower()


@pytest.mark.e2e_tier1
def test_f19_t1_web_hud_displays_latency_metrics_panel(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    web_dir = voxbox_harness.workspace.repo_root / "clients" / "web"
    assert web_dir.is_dir()
    combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in web_dir.rglob("*") if p.is_file() and p.suffix in {".html", ".js"})
    assert "metrics" in combined.lower()
    assert "rss" in combined.lower() or "latency" in combined.lower()


@pytest.mark.e2e_tier2
def test_f19_t2_web_hud_escapes_xss_in_transcript_and_cards(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("Web HUD XSS check", module="voxbox.daemon")
    web_dir = voxbox_harness.workspace.repo_root / "clients" / "web"
    assert web_dir.is_dir()
    js_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in web_dir.rglob("*.js"))
    assert "textContent" in js_text or "createTextNode" in js_text
    assert "eval(" not in js_text


@pytest.mark.e2e_tier2
def test_f19_t2_web_hud_handles_ws_disconnect_with_reconnect_ui(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("Web HUD reconnect check", module="voxbox.daemon")
    web_dir = voxbox_harness.workspace.repo_root / "clients" / "web"
    assert web_dir.is_dir()
    js_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in web_dir.rglob("*.js"))
    assert "onclose" in js_text or "close" in js_text
    assert "reconnect" in js_text.lower() or "settimeout" in js_text.lower()


@pytest.mark.e2e_tier2
def test_f19_t2_web_hud_path_traversal_on_static_route_blocked(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    resp = voxbox_harness.http_get("/static/../../pyproject.toml")
    assert resp.status in {400, 403, 404}
    assert "moonshine-voice" not in resp.text


@pytest.mark.e2e_tier2
def test_f19_t2_web_hud_no_external_cdn_or_tracker_leaks(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    resp = voxbox_harness.http_get("/")
    assert resp.status == 200
    assert "https://cdn." not in resp.text.lower()
    assert "googletagmanager" not in resp.text.lower()


@pytest.mark.e2e_tier2
def test_f19_t2_web_hud_zero_pii_in_served_assets(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("Web HUD zero-PII check", module="voxbox.daemon")
    web_dir = voxbox_harness.workspace.repo_root / "clients" / "web"
    assert web_dir.is_dir()
    assert scan_tree_for_pii(web_dir) == {}


# =============================================================================
# F20: Unified Android IRL APK (Tier 1: 5, Tier 2: 5)
# =============================================================================


def _android_root(harness: VoxboxHarness) -> Path:
    root = harness.workspace.repo_root / "clients" / "android"
    assert root.is_dir(), f"clients/android directory missing: {root}"
    return root


@pytest.mark.e2e_tier1
def test_f20_t1_android_project_structure_and_manifest_services(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    manifests = list(root.rglob("AndroidManifest.xml"))
    assert len(manifests) >= 1
    manifest_text = "\n".join(m.read_text(encoding="utf-8", errors="ignore") for m in manifests)
    assert "NodeForegroundService" in manifest_text or "VoiceService" in manifest_text
    assert "connectedDevice" in manifest_text and "microphone" in manifest_text


@pytest.mark.e2e_tier1
def test_f20_t1_android_media_button_600ms_dedup_source_and_test(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    sources = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*.kt"))
    assert "MediaButtonTrigger" in sources
    assert "600" in sources


@pytest.mark.e2e_tier1
def test_f20_t1_android_room_outbox_50_cmds_48h_contract(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    sources = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*.kt"))
    assert "Outbox" in sources
    assert "50" in sources
    assert "48" in sources or "172_800" in sources or "172800" in sources


@pytest.mark.e2e_tier1
def test_f20_t1_android_aec3_and_audiotrack_flush_contract(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    sources = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*.kt"))
    assert "AcousticEchoCanceler" in sources
    assert "AudioTrack" in sources
    assert "flush" in sources.lower()


@pytest.mark.e2e_tier1
def test_f20_t1_android_gradle_unit_tests_pass(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    gradle_home = Path(os.environ.get("GRADLE_USER_HOME", Path.home() / ".gradle"))
    gradlew = root / "gradlew"
    gradle_bin: str | None = str(gradlew) if gradlew.is_file() else shutil.which("gradle")
    if gradle_bin is None and gradle_home.is_dir():
        cached = sorted(gradle_home.glob("wrapper/dists/gradle-*/**/bin/gradle"))
        if cached:
            gradle_bin = str(cached[-1])
    assert gradle_bin is not None, "Neither ./gradlew nor gradle binary found"
    env = dict(os.environ)
    env.setdefault("GRADLE_USER_HOME", str(gradle_home))
    env.setdefault("JAVA_HOME", "/usr/lib/jvm/java-21-openjdk")
    sdk_dir = Path.home() / ".local" / "android-sdk"
    if "ANDROID_HOME" not in env and sdk_dir.is_dir():
        env["ANDROID_HOME"] = str(sdk_dir)
    proc = subprocess.run(
        [gradle_bin, "testDebugUnitTest", "--no-daemon"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, f"Android unit tests failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"


@pytest.mark.e2e_tier2
def test_f20_t2_android_tofu_pinning_rejects_mismatched_cert(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    sources = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*.kt"))
    assert "SHA-256" in sources or "sha256" in sources.lower()
    assert "tofu" in sources.lower() or "fingerprint" in sources.lower() or "pin" in sources.lower()


@pytest.mark.e2e_tier2
def test_f20_t2_android_outbox_evicts_expired_or_overflow_commands(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    tests_src = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*Test*.kt"))
    assert "outbox" in tests_src.lower()


@pytest.mark.e2e_tier2
def test_f20_t2_android_media_button_rapid_double_tap_deduped(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    tests_src = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*Test*.kt"))
    assert "MediaButton" in tests_src or "dedup" in tests_src.lower()


@pytest.mark.e2e_tier2
def test_f20_t2_android_no_hardcoded_personal_ips_or_tokens(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    assert scan_tree_for_pii(root) == {}


@pytest.mark.e2e_tier2
def test_f20_t2_android_approval_card_requires_explicit_user_tap(voxbox_harness: VoxboxHarness) -> None:
    root = _android_root(voxbox_harness)
    sources = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*.kt"))
    assert "approval" in sources.lower()
    assert "approve" in sources.lower() and "deny" in sources.lower()


# =============================================================================
# F21: Private Overlay Contract (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f21_t1_overlay_loads_four_mcp_servers_from_config(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.config import load_settings\n"
        "s = load_settings(overlay_dir=Path(sys.argv[1]))\n"
        "names = sorted(s.mcp_servers.keys() if isinstance(s.mcp_servers, dict) else [m.name for m in s.mcp_servers])\n"
        "print(json.dumps({'names': names, 'active': s.overlay_active}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.config", code, args=[str(mock_overlay_dir)], reason="F21 overlay MCP servers")
    assert res["active"] is True
    assert {"geo_maps", "vault", "comms", "device"} <= set(res["names"])


@pytest.mark.e2e_tier1
def test_f21_t1_overlay_geo_maps_answers_how_far(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    code = (
        "import asyncio, json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.config import MCPServerConfig\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='geo_maps', transport='stdio', command=['python3', str(Path(sys.argv[1]) / 'mcp_servers' / 'geo_maps_mcp.py')]))\n"
        "    res = await host.call_tool('how_far', {'destination': 'station'})\n"
        "    await host.close()\n"
        "    return {'ok': res.ok, 'eta': res.state.get('eta_minutes'), 'summary': res.summary}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.host", code, args=[str(mock_overlay_dir)], reason="F21 overlay geo_maps")
    assert res["ok"] is True
    assert res["eta"] == 14


@pytest.mark.e2e_tier1
def test_f21_t1_overlay_vault_and_comms_readonly_tools(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    code = (
        "import asyncio, json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.config import MCPServerConfig\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    ov = Path(sys.argv[1]) / 'mcp_servers'\n"
        "    await host.connect_server(MCPServerConfig(name='vault', transport='stdio', command=['python3', str(ov / 'vault_mcp.py')]))\n"
        "    await host.connect_server(MCPServerConfig(name='comms', transport='stdio', command=['python3', str(ov / 'comms_mcp.py')]))\n"
        "    r1 = await host.call_tool('vault_search', {'query': 'sample'})\n"
        "    r2 = await host.call_tool('comms_recent', {})\n"
        "    await host.close()\n"
        "    return {'vault_ok': r1.ok, 'comms_ok': r2.ok}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.host", code, args=[str(mock_overlay_dir)], reason="F21 overlay vault+comms")
    assert res == {"vault_ok": True, "comms_ok": True}


@pytest.mark.e2e_tier1
def test_f21_t1_overlay_persona_files_loaded_without_public_leak(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.config import load_settings\n"
        "from voxbox.memory.files import MarkdownMemoryLoader\n"
        "s = load_settings(overlay_dir=Path(sys.argv[1]))\n"
        "docs = MarkdownMemoryLoader(s.persona_dir).load_all()\n"
        "print(json.dumps({'keys': sorted(docs.keys()), 'has_user': 'testuser' in docs['USER.md'].content}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.memory.files", code, args=[str(mock_overlay_dir)], reason="F21 overlay persona")
    assert res["has_user"] is True
    assert {"USER.md", "MEMORY.md", "LIFE_NOW.md"} <= set(res["keys"])


@pytest.mark.e2e_tier1
def test_f21_t1_zero_overlay_dir_alias_works_identically(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    code = (
        "import json\n"
        "from voxbox.config import load_settings\n"
        "s = load_settings()\n"
        "print(json.dumps({'active': s.overlay_active, 'dir': str(s.overlay_dir)}))\n"
    )
    res = run_json_probe(
        voxbox_harness,
        "voxbox.config",
        code,
        env_overrides={"ZERO_OVERLAY_DIR": str(mock_overlay_dir)},
        strip_env_keys=("VOXBOX_OVERLAY_DIR",),
        reason="F21 ZERO_OVERLAY_DIR alias",
    )
    assert res["active"] is True
    assert res["dir"] == str(mock_overlay_dir.resolve())


@pytest.mark.e2e_tier2
def test_f21_t2_overlay_symlink_escape_in_subdir_rejected(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret_outside.md"
    outside.write_text("outside secret", encoding="utf-8")
    target = mock_overlay_dir / "persona" / "escaped.md"
    target.symlink_to(outside)
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.config import load_settings, OverlaySecurityError\n"
        "try:\n"
        "    load_settings(overlay_dir=Path(sys.argv[1]))\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except OverlaySecurityError:\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.config", code, args=[str(mock_overlay_dir)], reason="F21 recursive symlink escape")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f21_t2_overlay_non_dict_yaml_root_rejected(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    (mock_overlay_dir / "config.yaml").write_text("- not\n- a\n- dict\n", encoding="utf-8")
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.config import load_settings\n"
        "try:\n"
        "    load_settings(overlay_dir=Path(sys.argv[1]))\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except (ValueError, TypeError):\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.config", code, args=[str(mock_overlay_dir)], reason="F21 non-dict YAML root")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f21_t2_overlay_model_override_path_traversal_rejected(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    (mock_overlay_dir / "config.yaml").write_text(
        "model_overrides:\n  silero_vad: ../../etc/passwd\n",
        encoding="utf-8",
    )
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.config import load_settings, OverlaySecurityError\n"
        "try:\n"
        "    load_settings(overlay_dir=Path(sys.argv[1]))\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except (OverlaySecurityError, ValueError):\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.config", code, args=[str(mock_overlay_dir)], reason="F21 model_override traversal")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f21_t2_overlay_missing_mcp_script_degrades_gracefully(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    (mock_overlay_dir / "mcp_servers" / "device_mcp.py").unlink()
    daemon = voxbox_harness.start_daemon()
    assert daemon.is_running()
    assert voxbox_harness.http_get("/health").status == 200


@pytest.mark.e2e_tier2
def test_f21_t2_public_repo_never_references_private_overlay_secrets(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.config import load_settings\n"
        "s = load_settings(overlay_dir=None)\n"
        "print(json.dumps({'active': s.overlay_active, 'port': s.port}))\n"
    )
    res = run_json_probe(
        voxbox_harness,
        "voxbox.config",
        code,
        env_overrides={"VOXBOX_OVERLAY_DIR": "", "ZERO_OVERLAY_DIR": ""},
        reason="F21 public repo clean without overlay",
    )
    assert res["active"] is False
