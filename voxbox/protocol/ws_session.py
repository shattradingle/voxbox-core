"""WebSocket session lifecycle, auth handshake, heartbeat, and control frame dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
from fastapi import WebSocket, WebSocketDisconnect

from voxbox.protocol.ws_tls import (
    DEFAULT_PORT,
    PROTOCOL_VERSION,
    RESERVED_R7_PORTS,
    BinaryAudioFrame,
    decode_pcm_frame,
)

if TYPE_CHECKING:
    from voxbox.protocol.transport_ws import WSGateway

logger = logging.getLogger(__name__)


@dataclass
class TransportConfig:
    """Configuration for the WS/WSS transport gateway."""

    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    auth_token: str | None = None
    tls_cert_path: Path | None = None
    tls_key_path: Path | None = None
    heartbeat_interval_s: float = 15.0
    sample_rate: int = 16000
    web_dir: Path | None = None
    single_owner: bool = False
    outbox_ttl_s: float = 48.0 * 3600.0
    outbox_max_entries: int = 2048
    outbox_db_path: Path | None = None

    def __post_init__(self) -> None:
        if self.port in RESERVED_R7_PORTS:
            raise ValueError(f"Port {self.port} is reserved by active R7 services")


@dataclass
class TransportHandlers:
    """Async callbacks wired by daemon.py (or tests) into WSGateway."""

    on_text: Callable[[str, str, dict[str, Any]], Awaitable[None]] | None = None
    on_audio: Callable[[str, BinaryAudioFrame], Awaitable[None]] | None = None
    on_barge_in: Callable[[str, str], Awaitable[None]] | None = None
    on_approval_response: Callable[[str, str, bool, str | None], Awaitable[None]] | None = None
    on_playback_done: Callable[[str, str], Awaitable[None]] | None = None
    on_control: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
    on_session_open: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
    on_session_close: Callable[[str], Awaitable[None]] | None = None
    metrics_provider: Callable[[], dict[str, Any]] | None = None


@dataclass
class ClientSession:
    """State for an authenticated connected /ws client."""

    session_id: str
    websocket: WebSocket
    authenticated: bool = False
    client_name: str = "unknown"
    route: str = "headphones"
    in_call: bool = False
    location: tuple[float, float] | None = None
    connected_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    last_pong_at: float = 0.0


def build_session(gateway: WSGateway, websocket: WebSocket) -> ClientSession:
    session_id = f"s-{secrets.token_hex(6)}"
    auth_header = websocket.headers.get("authorization", "")
    bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else None
    query_token = websocket.query_params.get("token")
    pre_auth = (
        not gateway.config.auth_token
        or (bearer is not None and gateway.token_valid(bearer))
        or (query_token is not None and gateway.token_valid(query_token))
    )
    session = ClientSession(
        session_id=session_id,
        websocket=websocket,
        authenticated=pre_auth,
    )
    if pre_auth and not (gateway.config.single_owner and gateway.active_session_ids):
        gateway._sessions[session_id] = session
    return session


async def reject_unauth(websocket: WebSocket) -> None:
    try:
        await websocket.send_json(
            {"type": "error", "code": "unauthorized", "message": "valid auth token required"}
        )
        await websocket.close(code=4401)
    except (RuntimeError, WebSocketDisconnect, OSError) as exc:
        logger.debug("Unauthenticated websocket closed during rejection: %s", exc)


async def complete_hello(gateway: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    session.client_name = str(data.get("client", "unknown"))
    if "route" in data:
        session.route = str(data["route"])
    if "in_call" in data or "call_active" in data:
        session.in_call = data.get("in_call") is True or data.get("call_active") is True
    await session.websocket.send_json(
        {
            "type": "hello",
            "status": "ready",
            "session_id": session.session_id,
            "protocol_version": PROTOCOL_VERSION,
            "sample_rate": gateway.config.sample_rate,
            "fingerprint_sha256": gateway.fingerprint_sha256,
        }
    )


async def _handle_unauth_frame(
    gateway: WSGateway,
    session: ClientSession,
    ftype: str,
    data: dict[str, Any],
) -> bool:
    if ftype not in {"hello", "auth"}:
        await reject_unauth(session.websocket)
        return False

    token = data.get("token")
    if not gateway.token_valid(str(token) if token is not None else None):
        await reject_unauth(session.websocket)
        return False

    if gateway.config.single_owner and gateway.active_session_ids:
        await session.websocket.close(code=4409)
        return False
    session.authenticated = True
    gateway._sessions[session.session_id] = session
    if ftype == "hello":
        await complete_hello(gateway, session, data)
    else:
        await session.websocket.send_json(
            {
                "type": "auth",
                "ok": True,
                "session_id": session.session_id,
                "protocol_version": PROTOCOL_VERSION,
            }
        )
    if gateway.handlers.on_session_open is not None:
        await gateway.handlers.on_session_open(session.session_id, data)
    return True


async def _on_hello(gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    await complete_hello(gw, session, data)
    if gw.handlers.on_session_open is not None:
        await gw.handlers.on_session_open(session.session_id, data)


async def _on_auth(_gw: WSGateway, session: ClientSession, _data: dict[str, Any]) -> None:
    await session.websocket.send_json(
        {"type": "auth", "ok": True, "session_id": session.session_id}
    )


async def _on_ping(_gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    await session.websocket.send_json(
        {"type": "pong", "ts": data.get("ts"), "server_ts": int(time.time() * 1000)}
    )


async def _on_pong(_gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    session.last_pong_at = time.monotonic()
    logger.debug("Received pong for session %s (ts=%s)", session.session_id, data.get("ts"))


async def _on_route(_gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    session.route = str(data.get("route", session.route))


async def _on_call(_gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    session.in_call = data.get("active") is True or data.get("in_call") is True


async def _on_loc(_gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    lat = data.get("lat")
    lon = data.get("lon")
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        session.location = (float(lat), float(lon))


async def _handle_control_frame(
    gateway: WSGateway,
    session: ClientSession,
    ftype: str,
    data: dict[str, Any],
) -> bool:
    if ftype not in {"location_mode", "loc", "result_ack", "route", "call"}:
        return False
    if gateway.handlers.on_control is None:
        return False
    if ftype == "route":
        session.route = str(data.get("route", session.route))
    elif ftype == "call":
        session.in_call = data.get("active") is True or data.get("in_call") is True
    await gateway.handlers.on_control(session.session_id, data)
    return True


async def _on_text(gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    text = str(data.get("text", "")).strip()
    if text and gw.handlers.on_text is not None:
        await gw.handlers.on_text(session.session_id, text, data)


async def _on_barge(gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    reason = str(data.get("reason", "client_barge_in"))
    if gw.handlers.on_barge_in is not None:
        await gw.handlers.on_barge_in(session.session_id, reason)


async def _on_playback_done(gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    turn_id = str(data.get("turn_id", ""))
    if gw.handlers.on_playback_done is not None:
        await gw.handlers.on_playback_done(session.session_id, turn_id)


async def _on_approval(gw: WSGateway, session: ClientSession, data: dict[str, Any]) -> None:
    approval_id = str(data.get("approval_id", ""))
    approved = bool(data.get("approved", False))
    token = data.get("token")
    if approval_id and gw.handlers.on_approval_response is not None:
        await gw.handlers.on_approval_response(
            session.session_id,
            approval_id,
            approved,
            str(token) if token is not None else None,
        )


_FRAME_DISPATCH: dict[str, Callable[[WSGateway, ClientSession, dict[str, Any]], Awaitable[None]]] = {
    "hello": _on_hello,
    "auth": _on_auth,
    "ping": _on_ping,
    "pong": _on_pong,
    "route": _on_route,
    "call": _on_call,
    "loc": _on_loc,
    "text": _on_text,
    "barge_in": _on_barge,
    "playback_done": _on_playback_done,
    "approval_response": _on_approval,
}


async def handle_text_frame(gateway: WSGateway, session: ClientSession, raw_text: str) -> bool:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        await session.websocket.send_json(
            {"type": "error", "code": "invalid_json", "message": "malformed JSON frame"}
        )
        return True

    if not isinstance(data, dict):
        await session.websocket.send_json(
            {"type": "error", "code": "invalid_frame", "message": "frame must be a JSON object"}
        )
        return True

    ftype = str(data.get("type", ""))
    if not session.authenticated:
        return await _handle_unauth_frame(gateway, session, ftype, data)

    if await _handle_control_frame(gateway, session, ftype, data):
        return True
    client_msg_id = data.get("client_msg_id")
    if isinstance(client_msg_id, str) and client_msg_id:
        if gateway._ledger.check_and_record(client_msg_id):
            await session.websocket.send_json(
                {
                    "type": "outbox_ack",
                    "client_msg_id": client_msg_id,
                    "status": "duplicate",
                    "duplicate": True,
                }
            )
            return True
        if ftype == "text":
            await _on_text(gateway, session, data)
        await session.websocket.send_json(
            {
                "type": "outbox_ack",
                "client_msg_id": client_msg_id,
                "status": "accepted",
                "duplicate": False,
            }
        )

        if ftype == "text":
            return True

    handler = _FRAME_DISPATCH.get(ftype)
    if handler is None:
        await session.websocket.send_json(
            {"type": "error", "code": "unknown_type", "message": f"unsupported frame: {ftype}"}
        )
        return True
    await handler(gateway, session, data)
    return True


async def _heartbeat_loop(gateway: WSGateway, session: ClientSession) -> None:
    interval = gateway.config.heartbeat_interval_s
    if interval <= 0:
        return
    while True:
        await asyncio.sleep(interval)
        if session.authenticated:
            if time.monotonic() - session.last_seen > max(3 * interval, 30):
                await session.websocket.close(code=4408)
                return
            ok = await gateway.send_json(
                session.session_id,
                {"type": "ping", "ts": int(time.time() * 1000)},
            )
            if not ok:
                return


async def _receive_once(gateway: WSGateway, session: ClientSession) -> bool:
    msg = await session.websocket.receive()
    if msg.get("type") == "websocket.disconnect":
        return False
    session.last_seen = time.monotonic()
    if msg.get("bytes") is not None:
        if not session.authenticated:
            await reject_unauth(session.websocket)
            return False
        frame = decode_pcm_frame(msg["bytes"], default_sample_rate=gateway.config.sample_rate)
        if gateway.handlers.on_audio is not None:
            await gateway.handlers.on_audio(session.session_id, frame)
        return True
    if msg.get("text") is not None:
        return await handle_text_frame(gateway, session, msg["text"])
    return True


async def handle_ws_connection(gateway: WSGateway, websocket: WebSocket) -> None:
    await websocket.accept()
    session = build_session(gateway, websocket)
    if session.authenticated and session.session_id not in gateway._sessions:
        await websocket.close(code=4409)
        return
    heartbeat_task = asyncio.create_task(_heartbeat_loop(gateway, session))
    try:
        while await _receive_once(gateway, session):
            pass
    except WebSocketDisconnect as exc:
        logger.debug("Session %s disconnected (code=%s)", session.session_id, exc.code)
    finally:
        with anyio.CancelScope(shield=True):
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat_task
            was_registered = gateway._sessions.pop(session.session_id, None) is not None
            if was_registered and gateway.handlers.on_session_close is not None:
                await gateway.handlers.on_session_close(session.session_id)
