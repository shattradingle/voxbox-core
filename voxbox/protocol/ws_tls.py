"""TLS/TOFU cert helper, QR pairing payload, binary PCM framing, and idempotent outbox ledger."""

from __future__ import annotations

import datetime
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import resource
import tempfile
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

logger = logging.getLogger(__name__)

RESERVED_R7_PORTS: frozenset[int] = frozenset(
    {8790, 8791, 8802, 8803, 8765, 8835, 8840, 8093, 8795, 3001, 11434}
)
DEFAULT_PORT: int = 8798
PROTOCOL_VERSION: str = "1"
BINARY_MAGIC: bytes = b"VP"

_RATE_TO_CODE: dict[int, int] = {16000: 0, 24000: 1, 22050: 2, 48000: 3}
_CODE_TO_RATE: dict[int, int] = {v: k for k, v in _RATE_TO_CODE.items()}

CONTROL_FRAME_TYPES: frozenset[str] = frozenset(
    {
        "hello",
        "auth",
        "asr",
        "reply_open",
        "reply_delta",
        "say",
        "card",
        "approval_request",
        "approval_response",
        "barge_in",
        "playback_done",
        "metrics",
        "outbox_ack",
        "text",
        "ping",
        "pong",
        "route",
        "loc",
        "state",
        "error",
    }
)


class StreamDirection(IntEnum):
    """Binary audio stream direction/encoding tag."""

    CLIENT_PCM = 1
    SERVER_PCM = 2
    CLIENT_OPUS = 3
    SERVER_OPUS = 4


@dataclass(frozen=True)
class BinaryAudioFrame:
    """Decoded binary audio frame exchanged over /ws."""

    direction: StreamDirection
    sample_rate: int
    payload: bytes


def encode_pcm_frame(
    payload: bytes,
    direction: StreamDirection = StreamDirection.SERVER_PCM,
    sample_rate: int = 16000,
) -> bytes:
    """Tag binary PCM/Opus payload with a 4-byte direction & rate header."""
    rate_code = _RATE_TO_CODE.get(sample_rate, 0)
    return BINARY_MAGIC + bytes((int(direction), rate_code)) + payload


def decode_pcm_frame(
    data: bytes,
    default_direction: StreamDirection = StreamDirection.CLIENT_PCM,
    default_sample_rate: int = 16000,
) -> BinaryAudioFrame:
    """Decode tagged binary PCM frame, falling back to raw 16 kHz mono PCM."""
    if len(data) >= 4 and data[:2] == BINARY_MAGIC:
        raw_dir = data[2]
        rate_code = data[3]
        try:
            direction = StreamDirection(raw_dir)
        except ValueError:
            direction = default_direction
        sample_rate = _CODE_TO_RATE.get(rate_code, default_sample_rate)
        return BinaryAudioFrame(direction=direction, sample_rate=sample_rate, payload=data[4:])
    return BinaryAudioFrame(
        direction=default_direction,
        sample_rate=default_sample_rate,
        payload=data,
    )


@dataclass(frozen=True)
class TLSCertInfo:
    """Generated or loaded self-signed TLS certificate and its TOFU SHA-256 fingerprint."""

    cert_path: Path
    key_path: Path
    fingerprint_sha256: str


def normalize_fingerprint(fingerprint: str) -> str:
    """Normalize a SHA-256 fingerprint string to lowercase `sha256:<64hex>`."""
    cleaned = fingerprint.strip().lower().removeprefix("sha256:")
    return f"sha256:{cleaned.replace(':', '').replace('-', '').replace(' ', '')}"


def compute_cert_fingerprint(cert_pem_or_der: bytes) -> str:
    """Compute canonical `sha256:<64hex>` fingerprint from PEM or DER X.509 cert bytes."""
    if b"-----BEGIN CERTIFICATE-----" in cert_pem_or_der:
        cert = x509.load_pem_x509_certificate(cert_pem_or_der)
        der = cert.public_bytes(serialization.Encoding.DER)
    else:
        der = cert_pem_or_der
    digest = hashlib.sha256(der).hexdigest()
    return f"sha256:{digest}"


def verify_tofu_pin(presented_der: bytes, expected_fingerprint: str) -> bool:
    """Constant-time TOFU SHA-256 certificate pin check."""
    actual = compute_cert_fingerprint(presented_der)
    expected = normalize_fingerprint(expected_fingerprint)
    return hmac.compare_digest(actual, expected)


def write_private_file(path: Path, text: str) -> None:
    """Atomically write a 0600 secret file so a crash never leaves it truncated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".voxbox-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except OSError:
        Path(tmp).unlink(missing_ok=True)
        raise


def ensure_self_signed_cert(
    cert_dir: Path,
    hostnames: list[str] | None = None,
    valid_days: int = 825,
) -> TLSCertInfo:
    """Load existing cert/key in cert_dir or generate a new ECDSA P-256 self-signed pair."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "voxbox-cert.pem"
    key_path = cert_dir / "voxbox-key.pem"

    if cert_path.is_file() and key_path.is_file():
        fp = compute_cert_fingerprint(cert_path.read_bytes())
        return TLSCertInfo(cert_path=cert_path, key_path=key_path, fingerprint_sha256=fp)

    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.UTC)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "voxbox")])

    san_entries: list[x509.GeneralName] = []
    seen: set[str] = set()
    for host in hostnames or ["localhost", "127.0.0.1"]:
        h = host.strip()
        if not h or h in seen:
            continue
        seen.add(h)
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(h)))
        except ValueError:
            san_entries.append(x509.DNSName(h))

    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=valid_days))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
    )
    if san_entries:
        builder = builder.add_extension(x509.SubjectAlternativeName(san_entries), critical=False)

    cert = builder.sign(private_key=key, algorithm=hashes.SHA256())
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    key_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    cert_path.write_bytes(cert_pem)
    key_path.write_bytes(key_pem)
    key_path.chmod(0o600)

    fp = compute_cert_fingerprint(cert_pem)
    return TLSCertInfo(cert_path=cert_path, key_path=key_path, fingerprint_sha256=fp)


@dataclass(frozen=True)
class PairingPayload:
    """Structured QR pairing payload for mobile/web clients."""

    host: str
    port: int
    token: str
    fingerprint_sha256: str = ""
    tls: bool = True
    protocol_version: str = PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "v": self.protocol_version,
            "host": self.host,
            "port": self.port,
            "token": self.token,
            "fingerprint_sha256": self.fingerprint_sha256,
            "tls": self.tls,
        }


def build_pairing_payload(
    host: str,
    port: int,
    token: str,
    fingerprint_sha256: str = "",
    tls: bool = True,
) -> PairingPayload:
    """Create a normalized pairing payload for QR code generation."""
    fp = normalize_fingerprint(fingerprint_sha256) if fingerprint_sha256 else ""
    return PairingPayload(
        host=host,
        port=port,
        token=token,
        fingerprint_sha256=fp,
        tls=tls,
    )


def encode_pairing_uri(payload: PairingPayload) -> str:
    """Encode pairing payload as a compact `voxbox://pair?...` URI."""
    params = {
        "v": payload.protocol_version,
        "host": payload.host,
        "port": str(payload.port),
        "token": payload.token,
        "tls": "1" if payload.tls else "0",
    }
    if payload.fingerprint_sha256:
        params["fp"] = payload.fingerprint_sha256
    return f"voxbox://pair?{urllib.parse.urlencode(params)}"


def parse_pairing_payload(raw: str) -> PairingPayload:
    """Parse either a `voxbox://pair?...` URI or a JSON pairing payload."""
    text = raw.strip()
    if text.startswith("voxbox://"):
        parsed = urllib.parse.urlparse(text)
        qs = urllib.parse.parse_qs(parsed.query)
        host = qs.get("host", [""])[0]
        port = int(qs.get("port", [str(DEFAULT_PORT)])[0])
        token = qs.get("token", [""])[0]
        fp = qs.get("fp", qs.get("fingerprint_sha256", [""]))[0]
        tls = qs.get("tls", ["1"])[0].lower() in {"1", "true", "yes"}
        version = qs.get("v", [PROTOCOL_VERSION])[0]
        return PairingPayload(
            host=host,
            port=port,
            token=token,
            fingerprint_sha256=normalize_fingerprint(fp) if fp else "",
            tls=tls,
            protocol_version=version,
        )
    data = json.loads(text)
    fp = str(data.get("fingerprint_sha256") or data.get("fp") or "")
    return PairingPayload(
        host=str(data["host"]),
        port=int(data["port"]),
        token=str(data.get("token", "")),
        fingerprint_sha256=normalize_fingerprint(fp) if fp else "",
        tls=bool(data.get("tls", True)),
        protocol_version=str(data.get("v", PROTOCOL_VERSION)),
    )


class IdempotencyLedger:
    """Bounded LRU+TTL tracker guaranteeing idempotent client outbox message handling."""

    def __init__(
        self,
        max_entries: int = 2048,
        ttl_s: float = 48.0 * 3600.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_entries = max(1, max_entries)
        self._ttl_s = max(1.0, ttl_s)
        self._clock = clock or time.monotonic
        self._seen: OrderedDict[str, float] = OrderedDict()

    def _prune(self, now: float) -> None:
        expired = [key for key, ts in self._seen.items() if now - ts > self._ttl_s]
        for key in expired:
            self._seen.pop(key, None)

    def check_and_record(self, client_msg_id: str) -> bool:
        """Return True if client_msg_id was already seen within TTL; otherwise record and return False."""
        now = self._clock()
        self._prune(now)
        if client_msg_id in self._seen:
            self._seen.move_to_end(client_msg_id)
            return True
        self._seen[client_msg_id] = now
        while len(self._seen) > self._max_entries:
            self._seen.popitem(last=False)
        return False


def read_process_rss_bytes() -> int:
    """Return current process RSS in bytes (/proc/self/statm with getrusage fallback)."""
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            parts = statm.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                return int(parts[1]) * 4096
        except (OSError, ValueError) as exc:
            logger.debug("Fallback to getrusage after /proc/self/statm error: %s", exc)
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
