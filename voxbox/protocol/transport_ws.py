"""Tailscale WSS/WS gateway, SHA-256 TOFU cert helper, QR pairing, and idempotent outbox acks."""

from __future__ import annotations

import hmac
import logging
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from voxbox.protocol.idempotency import PersistentIdempotencyLedger
from voxbox.protocol.ws_session import (
    ClientSession,
    TransportConfig,
    TransportHandlers,
    handle_ws_connection,
)
from voxbox.protocol.ws_tls import (
    BINARY_MAGIC,
    CONTROL_FRAME_TYPES,
    DEFAULT_PORT,
    PROTOCOL_VERSION,
    RESERVED_R7_PORTS,
    BinaryAudioFrame,
    IdempotencyLedger,
    PairingPayload,
    StreamDirection,
    TLSCertInfo,
    build_pairing_payload,
    compute_cert_fingerprint,
    decode_pcm_frame,
    encode_pairing_uri,
    encode_pcm_frame,
    ensure_self_signed_cert,
    normalize_fingerprint,
    parse_pairing_payload,
    read_process_rss_bytes,
    verify_tofu_pin,
)

logger = logging.getLogger(__name__)


def _default_web_dir() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "clients" / "web"
    return candidate if candidate.is_dir() else None


class WSGateway:
    """FastAPI WebSocket/WSS gateway implementing the voxbox /ws control + PCM protocol."""

    def __init__(
        self,
        config: TransportConfig | None = None,
        handlers: TransportHandlers | None = None,
    ) -> None:
        self.config = config or TransportConfig()
        self.handlers = handlers or TransportHandlers()
        self._sessions: dict[str, ClientSession] = {}
        self._started_at: float = time.monotonic()
        if self.config.outbox_db_path is not None:
            self._ledger = PersistentIdempotencyLedger(
                self.config.outbox_db_path,
                max_entries=self.config.outbox_max_entries,
                ttl_s=self.config.outbox_ttl_s,
            )
        else:
            self._ledger = IdempotencyLedger(
                max_entries=self.config.outbox_max_entries,
                ttl_s=self.config.outbox_ttl_s,
            )
        self._fingerprint_sha256: str = ""
        if self.config.tls_cert_path and self.config.tls_cert_path.is_file():
            self._fingerprint_sha256 = compute_cert_fingerprint(
                self.config.tls_cert_path.read_bytes()
            )

    @property
    def fingerprint_sha256(self) -> str:
        return self._fingerprint_sha256

    def close(self) -> None:
        close = getattr(self._ledger, "close", None)
        if callable(close):
            close()

    @property
    def active_session_ids(self) -> list[str]:
        return list(self._sessions.keys())

    def pairing_payload(self, advertise_host: str | None = None) -> PairingPayload:
        return build_pairing_payload(
            host=advertise_host or self.config.host,
            port=self.config.port,
            token=self.config.auth_token or "",
            fingerprint_sha256=self._fingerprint_sha256,
            tls=bool(self.config.tls_cert_path and self.config.tls_key_path),
        )

    def token_valid(self, provided: str | None) -> bool:
        expected = self.config.auth_token
        if not expected:
            return True
        if not provided:
            return False
        return hmac.compare_digest(provided, expected)

    async def send_json(self, session_id: str, payload: dict[str, Any]) -> bool:
        session = self._sessions.get(session_id)
        if session is None:
            return False
        try:
            await session.websocket.send_json(payload)
            return True
        except (RuntimeError, WebSocketDisconnect, OSError) as exc:
            logger.debug("send_json failed for %s: %s", session_id, exc)
            return False

    async def send_audio(
        self,
        session_id: str,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        direction: StreamDirection = StreamDirection.SERVER_PCM,
    ) -> bool:
        session = self._sessions.get(session_id)
        if session is None:
            return False
        framed = encode_pcm_frame(pcm_bytes, direction=direction, sample_rate=sample_rate)
        try:
            await session.websocket.send_bytes(framed)
            return True
        except (RuntimeError, WebSocketDisconnect, OSError) as exc:
            logger.debug("send_audio failed for %s: %s", session_id, exc)
            return False

    async def broadcast_json(self, payload: dict[str, Any]) -> int:
        sent = 0
        for sid in list(self._sessions.keys()):
            if await self.send_json(sid, payload):
                sent += 1
        return sent

    async def broadcast_audio(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        direction: StreamDirection = StreamDirection.SERVER_PCM,
    ) -> int:
        sent = 0
        for sid in list(self._sessions.keys()):
            if await self.send_audio(sid, pcm_bytes, sample_rate=sample_rate, direction=direction):
                sent += 1
        return sent

    def create_app(self, lifespan: Any = None) -> FastAPI:
        app = FastAPI(title="voxbox", version="0.1.0", lifespan=lifespan)
        web_dir = self.config.web_dir if self.config.web_dir is not None else _default_web_dir()

        @app.get("/health")
        async def health() -> JSONResponse:
            return JSONResponse(
                {
                    "status": "ok",
                    "version": "0.1.0",
                    "port": self.config.port,
                    "tls": bool(self.config.tls_cert_path),
                    "fingerprint_sha256": self._fingerprint_sha256,
                    "sessions": len(self._sessions),
                }
            )

        @app.get("/metrics")
        async def metrics() -> JSONResponse:
            rss_bytes = read_process_rss_bytes()
            payload: dict[str, Any] = {
                "status": "ok",
                "rss_bytes": rss_bytes,
                "rss_mb": round(rss_bytes / (1024 * 1024), 2),
                "sessions": len(self._sessions),
                "uptime_s": round(time.monotonic() - self._started_at, 2),
            }
            if self.handlers.metrics_provider is not None:
                payload.update(self.handlers.metrics_provider())
            return JSONResponse(payload)

        @app.get("/pair")
        async def pair_info(request: Request) -> JSONResponse:
            auth_header = request.headers.get("authorization", "")
            bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else None
            q_tok = request.query_params.get("token")
            if self.config.auth_token and not self.token_valid(bearer or q_tok):
                raise HTTPException(status_code=401, detail="unauthorized")
            payload = self.pairing_payload(advertise_host=request.url.hostname or self.config.host)
            return JSONResponse({"payload": payload.to_dict(), "uri": encode_pairing_uri(payload)})

        @app.websocket("/ws")
        async def ws_endpoint(websocket: WebSocket) -> None:
            await handle_ws_connection(self, websocket)

        if web_dir is not None and (web_dir / "index.html").is_file():

            @app.get("/")
            async def web_index() -> FileResponse:
                return FileResponse(web_dir / "index.html")

            app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        return app


__all__ = [
    "BINARY_MAGIC",
    "CONTROL_FRAME_TYPES",
    "DEFAULT_PORT",
    "PROTOCOL_VERSION",
    "RESERVED_R7_PORTS",
    "BinaryAudioFrame",
    "ClientSession",
    "IdempotencyLedger",
    "PairingPayload",
    "StreamDirection",
    "TLSCertInfo",
    "TransportConfig",
    "TransportHandlers",
    "WSGateway",
    "build_pairing_payload",
    "compute_cert_fingerprint",
    "decode_pcm_frame",
    "encode_pairing_uri",
    "encode_pcm_frame",
    "ensure_self_signed_cert",
    "normalize_fingerprint",
    "parse_pairing_payload",
    "verify_tofu_pin",
]
