"""Tests for live pipeline wiring: brain adapters, TOFU pairing, MCP lifespan, and TTS rate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from voxbox import daemon_adapters, daemon_factory, daemon_turn
from voxbox.audio.turn import TurnDetector
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.tier1 import Tier1Client
from voxbox.brain.tier2 import Tier2Agent
from voxbox.brain.types import BrainResult
from voxbox.config import VoxboxSettings
from voxbox.daemon import DaemonComponents, DaemonConfig, VoxboxDaemon
from voxbox.daemon_factory import RealBrainRouterAdapter
from voxbox.mcp.host import MCPHost
from voxbox.protocol.bus import AbortSignal
from voxbox.protocol.frames import CardFrame, TTSAudioFrame
from voxbox.protocol.ws_tls import compute_cert_fingerprint, parse_pairing_payload

REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubRouter:
    def __init__(self, result: BrainResult) -> None:
        self.result = result
        self.context: object | None = None

    async def handle(self, ctx: object) -> BrainResult:
        self.context = ctx
        return self.result


@pytest.mark.asyncio
async def test_brain_adapter_preserves_singular_card_and_spoken() -> None:
    card = CardFrame(
        id="card-1",
        kind="timer",
        title="Timer set",
        summary="5 minutes",
        payload={"seconds": 300},
        actions=[{"id": "cancel"}],
    )
    router = _StubRouter(
        BrainResult(tier=1, spoken="Timer is set", full_text="Timer is set for five minutes", card=card)
    )
    reply = await RealBrainRouterAdapter(router).respond("set a timer", {})

    assert reply.text == "Timer is set"
    assert reply.cards == [
        {
            "id": "card-1",
            "kind": "timer",
            "title": "Timer set",
            "summary": "5 minutes",
            "payload": {"seconds": 300},
            "actions": [{"id": "cancel"}],
        }
    ]


@pytest.mark.asyncio
async def test_brain_adapter_passes_through_dict_cards() -> None:
    router = _StubRouter(
        BrainResult(tier=2, spoken="done", full_text="done", card={"id": "d1", "title": "D"})
    )
    reply = await RealBrainRouterAdapter(router).respond("hi", {})

    assert reply.cards == [{"id": "d1", "title": "D"}]


def _run_pair_json(data_dir: Path, host: str = "127.0.0.1") -> dict[str, str]:
    env = dict(os.environ)
    env["VOXBOX_DATA_DIR"] = str(data_dir)
    env["VOXBOX_OVERLAY_DIR"] = ""
    env["ZERO_OVERLAY_DIR"] = ""
    env.pop("VOXBOX_AUTH_TOKEN", None)
    res = subprocess.run(
        [sys.executable, "-m", "voxbox.cli", "pair", "--json", "--host", host],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def test_pair_credentials_are_shared_with_daemon_config(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("VOXBOX_AUTH_TOKEN", raising=False)
    data_dir = tmp_path / "data"
    payload = _run_pair_json(data_dir)

    cert = data_dir / "certs" / "voxbox-cert.pem"
    assert cert.is_file()
    der_fp = compute_cert_fingerprint(cert.read_bytes()).removeprefix("sha256:")
    assert payload["tofu_sha256"] == der_fp
    assert payload["fingerprint"] == der_fp
    assert "fp=sha256%3A" in payload["payload_uri"]
    assert "tls=1" in payload["payload_uri"]

    parsed = parse_pairing_payload(payload["payload_uri"])
    assert parsed.fingerprint_sha256 == f"sha256:{der_fp}"
    assert parsed.tls is True
    assert parsed.token == payload["token"]

    token_file = data_dir / "pair_token"
    assert token_file.read_text(encoding="utf-8").strip() == payload["token"]
    assert token_file.stat().st_mode & 0o777 == 0o600

    settings = VoxboxSettings(data_dir=data_dir)
    config = DaemonConfig.from_settings(settings)
    assert config.auth_token == payload["token"]
    assert config.tls is True
    assert config.cert_dir == cert.parent


class _RecordingMCPHost:
    def __init__(self, fail_for: set[str] | None = None) -> None:
        self.connected: list[str] = []
        self.closed = False
        self._fail_for = fail_for or set()

    async def connect_server(self, cfg: object) -> None:
        name = str(getattr(cfg, "name", ""))
        if name in self._fail_for:
            raise RuntimeError(f"cannot connect {name}")
        self.connected.append(name)

    async def close(self) -> None:
        self.closed = True


def test_create_app_lifespan_connects_and_closes_mcp_servers() -> None:
    host = _RecordingMCPHost(fail_for={"broken"})
    components = DaemonComponents(
        mcp_host=host,
        mcp_servers=[
            SimpleNamespace(name="timers", enabled=True),
            SimpleNamespace(name="broken", enabled=True),
        ],
    )
    daemon = VoxboxDaemon(components=components)

    with TestClient(daemon.create_app()) as client:
        assert host.connected == ["timers"]
        assert client.get("/health").status_code == 200

    assert host.closed is True


class _RateTTS:
    sample_rate = 22050

    async def synthesize_stream(self, _text: str, _stop_event: object):
        yield b"\x01\x00" * 160


@pytest.mark.asyncio
async def test_stream_tts_broadcasts_tts_sample_rate() -> None:
    daemon = VoxboxDaemon(components=DaemonComponents(tts=_RateTTS()))
    seen_rates: list[int] = []

    async def _record(_pcm: bytes, sample_rate: int = 16000, **_kwargs: object) -> None:
        seen_rates.append(sample_rate)

    daemon.gateway.broadcast_audio = _record  # type: ignore[method-assign]
    await daemon_turn._stream_tts(daemon, "hello", "turn-1", AbortSignal())

    assert seen_rates == [22050]
    frame = daemon.frame_bus.get_nowait()
    assert isinstance(frame, TTSAudioFrame)
    assert frame.sample_rate == 22050


class _FakeTTS:
    sample_rate = 22050

    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self._chunks = chunks
        self._error = error

    def synthesize_stream(self, _text: str, _stop_event: object):
        yield from self._chunks
        if self._error is not None:
            raise self._error


def _real_tts(monkeypatch, fake: _FakeTTS, tmp_path: Path) -> daemon_adapters.RealTTSAdapter:
    monkeypatch.setattr(daemon_adapters, "create_tts_adapter", lambda _settings: fake)
    return daemon_adapters.RealTTSAdapter(VoxboxSettings(data_dir=tmp_path / "data"))


@pytest.mark.asyncio
async def test_real_tts_adapter_streams_chunks(monkeypatch, tmp_path: Path) -> None:
    adapter = _real_tts(monkeypatch, _FakeTTS([b"\x01\x02", b"\x03\x04"]), tmp_path)
    assert adapter.sample_rate == 22050

    chunks = [c async for c in adapter.synthesize_stream("hello", AbortSignal())]
    assert chunks == [b"\x01\x02", b"\x03\x04"]


@pytest.mark.asyncio
async def test_real_tts_adapter_stops_on_abort_and_preabort(monkeypatch, tmp_path: Path) -> None:
    adapter = _real_tts(monkeypatch, _FakeTTS([b"\x01\x02", b"\x03\x04"]), tmp_path)
    pre = AbortSignal()
    pre.abort()
    assert [c async for c in adapter.synthesize_stream("hello", pre)] == []

    sig = AbortSignal()
    got: list[bytes] = []
    async for chunk in adapter.synthesize_stream("hello", sig):
        got.append(chunk)
        sig.abort()
    assert got == [b"\x01\x02"]


@pytest.mark.asyncio
async def test_real_tts_adapter_propagates_producer_error(monkeypatch, tmp_path: Path) -> None:
    adapter = _real_tts(
        monkeypatch, _FakeTTS([b"\x01\x02"], error=RuntimeError("synth exploded")), tmp_path
    )
    with pytest.raises(RuntimeError, match="synth exploded"):
        async for _ in adapter.synthesize_stream("hello", AbortSignal()):
            pass


def test_from_settings_live_pipeline_wires_real_adapters(tmp_path: Path, monkeypatch) -> None:
    class _Frontend:
        def __init__(self, settings: VoxboxSettings) -> None:
            self.settings = settings

    class _Stt:
        def __init__(self, settings: VoxboxSettings) -> None:
            self.settings = settings

    class _Tts:
        sample_rate = 22050

        def __init__(self, settings: VoxboxSettings) -> None:
            self.settings = settings

    monkeypatch.setattr(daemon_factory, "RealFrontendAdapter", _Frontend)
    monkeypatch.setattr(daemon_factory, "RealSTTAdapter", _Stt)
    monkeypatch.setattr(daemon_factory, "RealTTSAdapter", _Tts)

    settings = VoxboxSettings(data_dir=tmp_path / "data")
    daemon = VoxboxDaemon.from_settings(settings, live_pipeline=True, tls=True)
    components = daemon.components
    try:
        assert isinstance(components.frontend, _Frontend)
        assert isinstance(components.stt, _Stt)
        assert isinstance(components.tts, _Tts)
        assert isinstance(components.turn_detector, TurnDetector)
        assert isinstance(components.mcp_host, MCPHost)
        assert isinstance(components.brain, RealBrainRouterAdapter)
        router = components.brain.router
        assert isinstance(router.tier0, Tier0Router)
        assert isinstance(router.tier1, Tier1Client)
        assert isinstance(router.tier2, Tier2Agent)
        assert router.tier1.mcp_host is components.mcp_host
        assert daemon.config.tls is True
        assert daemon.config.cert_dir == settings.data_dir / "certs"
        assert (settings.data_dir / "certs" / "voxbox-cert.pem").is_file()
    finally:
        if components.memory is not None and hasattr(components.memory, "close"):
            components.memory.close()
