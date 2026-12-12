"""Tests for voxbox.protocol.transport_ws (WS/WSS gateway, TOFU TLS, pairing, PCM framing, outbox acks)."""

from __future__ import annotations

import asyncio
import json
import ssl
from pathlib import Path
from typing import Any

import pytest
import uvicorn
import websockets
from starlette.testclient import TestClient

from voxbox.protocol.transport_ws import (
    RESERVED_R7_PORTS,
    BinaryAudioFrame,
    IdempotencyLedger,
    StreamDirection,
    TransportConfig,
    TransportHandlers,
    WSGateway,
    build_pairing_payload,
    compute_cert_fingerprint,
    decode_pcm_frame,
    encode_pcm_frame,
    encode_pairing_uri,
    ensure_self_signed_cert,
    parse_pairing_payload,
    verify_tofu_pin,
)


def test_reserved_port_rejected() -> None:
    for port in (8790, 8791, 8802, 8803, 8765, 8835, 8840, 8093, 8795, 3001, 11434):
        assert port in RESERVED_R7_PORTS
        with pytest.raises(ValueError, match="reserved"):
            TransportConfig(port=port)


def test_binary_pcm_frame_roundtrip_and_raw_fallback() -> None:
    pcm = b"\x01\x02\x03\x04" * 80  # 320 bytes = 10 ms at 16 kHz int16
    encoded_in = encode_pcm_frame(pcm, StreamDirection.CLIENT_PCM, sample_rate=16000)
    decoded_in = decode_pcm_frame(encoded_in)
    assert decoded_in == BinaryAudioFrame(
        direction=StreamDirection.CLIENT_PCM,
        sample_rate=16000,
        payload=pcm,
    )

    encoded_out = encode_pcm_frame(pcm, StreamDirection.SERVER_PCM, sample_rate=24000)
    decoded_out = decode_pcm_frame(encoded_out)
    assert decoded_out.direction == StreamDirection.SERVER_PCM
    assert decoded_out.sample_rate == 24000
    assert decoded_out.payload == pcm

    # Raw untagged 16k PCM gracefully decodes as CLIENT_PCM 16000 Hz
    raw_decoded = decode_pcm_frame(pcm)
    assert raw_decoded.direction == StreamDirection.CLIENT_PCM
    assert raw_decoded.sample_rate == 16000
    assert raw_decoded.payload == pcm


def test_tofu_self_signed_cert_and_pairing_payload(tmp_path: Path) -> None:
    cert_info = ensure_self_signed_cert(tmp_path / "tls", hostnames=["localhost", "127.0.0.1"])
    assert cert_info.cert_path.is_file()
    assert cert_info.key_path.is_file()
    assert cert_info.fingerprint_sha256.startswith("sha256:")
    assert len(cert_info.fingerprint_sha256.removeprefix("sha256:")) == 64

    # Re-calling reuses existing cert deterministically
    cert_info2 = ensure_self_signed_cert(tmp_path / "tls")
    assert cert_info2.fingerprint_sha256 == cert_info.fingerprint_sha256

    cert_der = ssl.PEM_cert_to_DER_cert(cert_info.cert_path.read_text(encoding="utf-8"))
    assert compute_cert_fingerprint(cert_info.cert_path.read_bytes()) == cert_info.fingerprint_sha256
    assert verify_tofu_pin(cert_der, cert_info.fingerprint_sha256)
    assert verify_tofu_pin(cert_der, cert_info.fingerprint_sha256.upper().replace("SHA256:", ""))
    assert not verify_tofu_pin(cert_der, "sha256:" + "0" * 64)

    payload = build_pairing_payload(
        host="127.0.0.1",
        port=8798,
        token="tok-secret-123",
        fingerprint_sha256=cert_info.fingerprint_sha256,
        tls=True,
    )
    assert payload.host == "127.0.0.1"
    assert payload.port == 8798
    assert payload.token == "tok-secret-123"
    assert payload.fingerprint_sha256 == cert_info.fingerprint_sha256
    assert payload.tls is True

    uri = encode_pairing_uri(payload)
    assert uri.startswith("voxbox://pair?")
    parsed_uri = parse_pairing_payload(uri)
    assert parsed_uri == payload
    parsed_json = parse_pairing_payload(json.dumps(payload.to_dict()))
    assert parsed_json == payload


def test_idempotency_ledger_bounds_and_ttl() -> None:
    now = 1000.0
    ledger = IdempotencyLedger(max_entries=3, ttl_s=10.0, clock=lambda: now)
    assert ledger.check_and_record("m1") is False
    assert ledger.check_and_record("m1") is True
    assert ledger.check_and_record("m2") is False
    assert ledger.check_and_record("m3") is False
    assert ledger.check_and_record("m4") is False  # evicts m1
    assert ledger.check_and_record("m1") is False

    now = 1020.0  # past TTL
    assert ledger.check_and_record("m4") is False


def test_ws_auth_control_frames_binary_pcm_and_outbox_idempotency() -> None:
    received_text: list[str] = []
    received_audio: list[BinaryAudioFrame] = []
    received_barge: list[str] = []
    received_approvals: list[tuple[str, bool]] = []
    received_playback_done: list[str] = []

    async def on_text(session_id: str, text: str, meta: dict[str, Any]) -> None:
        _ = (session_id, meta)
        received_text.append(text)

    async def on_audio(session_id: str, frame: BinaryAudioFrame) -> None:
        _ = session_id
        received_audio.append(frame)

    async def on_barge(session_id: str, reason: str) -> None:
        _ = session_id
        received_barge.append(reason)

    async def on_approval(session_id: str, approval_id: str, approved: bool, token: str | None) -> None:
        _ = (session_id, token)
        received_approvals.append((approval_id, approved))

    async def on_playback_done(session_id: str, turn_id: str) -> None:
        _ = session_id
        received_playback_done.append(turn_id)

    gw = WSGateway(
        config=TransportConfig(host="127.0.0.1", port=8798, auth_token="test-token-42"),
        handlers=TransportHandlers(
            on_text=on_text,
            on_audio=on_audio,
            on_barge_in=on_barge,
            on_approval_response=on_approval,
            on_playback_done=on_playback_done,
        ),
    )
    app = gw.create_app()
    client = TestClient(app)

    # /health and /metrics work
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    mresp = client.get("/metrics")
    assert mresp.status_code == 200
    mdata = mresp.json()
    assert mdata["status"] == "ok"
    assert mdata["rss_mb"] > 0
    assert mdata["rss_bytes"] > 0

    # Reject bad token
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": "wrong-token"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "unauthorized"

    # Reject non-auth before auth
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text", "text": "sneaky"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "unauthorized"

    # Full authenticated session
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "token": "test-token-42", "client": "pytest", "version": "0.1"})
        hello_ack = ws.receive_json()
        assert hello_ack["type"] == "hello"
        assert hello_ack["status"] == "ready"
        assert hello_ack["session_id"]

        # Heartbeat ping/pong
        ws.send_json({"type": "ping", "ts": 12345})
        pong = ws.receive_json()
        assert pong["type"] == "pong"
        assert pong["ts"] == 12345

        # Idempotent outbox text command
        ws.send_json({"type": "text", "text": "set timer 5m", "client_msg_id": "cmd-001"})
        ack1 = ws.receive_json()
        assert ack1 == {
            "type": "outbox_ack",
            "client_msg_id": "cmd-001",
            "status": "accepted",
            "duplicate": False,
        }

        # Duplicate retry must NOT invoke on_text a second time
        ws.send_json({"type": "text", "text": "set timer 5m", "client_msg_id": "cmd-001"})
        ack2 = ws.receive_json()
        assert ack2 == {
            "type": "outbox_ack",
            "client_msg_id": "cmd-001",
            "status": "duplicate",
            "duplicate": True,
        }
        assert received_text == ["set timer 5m"]

        # Binary 16 kHz PCM frame
        pcm = b"\x10\x00\x20\x00" * 40
        ws.send_bytes(encode_pcm_frame(pcm, StreamDirection.CLIENT_PCM, sample_rate=16000))

        # Barge-in & playback_done & approval_response
        ws.send_json({"type": "barge_in", "reason": "earbud_tap"})
        ws.send_json({"type": "playback_done", "turn_id": "t-1"})
        ws.send_json(
            {
                "type": "approval_response",
                "approval_id": "apr-7",
                "approved": True,
                "client_msg_id": "cmd-002",
            }
        )
        ack_apr = ws.receive_json()
        assert ack_apr["type"] == "outbox_ack"
        assert ack_apr["client_msg_id"] == "cmd-002"
        assert ack_apr["duplicate"] is False

    assert len(received_audio) == 1
    assert received_audio[0].payload == pcm
    assert received_barge == ["earbud_tap"]
    assert received_playback_done == ["t-1"]
    assert received_approvals == [("apr-7", True)]


@pytest.mark.asyncio
async def test_live_wss_tofu_pinning_over_tls(tmp_path: Path) -> None:
    """Spin up a real WSS uvicorn server on an ephemeral port and verify SHA-256 TOFU pinning."""
    cert_info = ensure_self_signed_cert(tmp_path / "tls", hostnames=["127.0.0.1", "localhost"])
    gw = WSGateway(
        config=TransportConfig(
            host="127.0.0.1",
            port=0,
            auth_token="wss-tok",
            tls_cert_path=cert_info.cert_path,
            tls_key_path=cert_info.key_path,
        )
    )
    app = gw.create_app()

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        ssl_certfile=str(cert_info.cert_path),
        ssl_keyfile=str(cert_info.key_path),
        log_level="error",
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(50):
            if server.started:
                break
            await asyncio.sleep(0.05)
        assert server.started

        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE

        uri = f"wss://127.0.0.1:{port}/ws"
        async with websockets.connect(uri, ssl=ssl_ctx) as ws:
            # Verify server certificate matches TOFU SHA-256 fingerprint
            ssl_obj = ws.transport.get_extra_info("ssl_object")
            peer_der = ssl_obj.getpeercert(binary_form=True)
            assert verify_tofu_pin(peer_der, cert_info.fingerprint_sha256)

            await ws.send(json.dumps({"type": "hello", "token": "wss-tok", "client": "wss-test"}))
            ack = json.loads(await ws.recv())
            assert ack["type"] == "hello"
            assert ack["fingerprint_sha256"] == cert_info.fingerprint_sha256

            # Server push (broadcast) reaches WSS client
            await gw.broadcast_json({"type": "say", "text": "hello over tls"})
            pushed = json.loads(await ws.recv())
            assert pushed == {"type": "say", "text": "hello over tls"}
    finally:
        server.should_exit = True
        await task
