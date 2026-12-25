"""Local append-only hash-chained JSONL execution log for MCP tool calls.

Entries are hash-chained with SHA-256 and signed with a local host key to detect
accidental log corruption or naive edits when verifying a log offline. Because
the signing key is stored on the same host, this log is not a security boundary
against a host-level attacker with write access to both the key and log file.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

_GENESIS_HASH = "0" * 64


class AuditChainError(RuntimeError):
    """Raised when the local hash-chained execution log fails integrity verification."""


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


class AuditLedger:
    """Local append-only hash-chained JSONL execution log for MCP tool calls."""

    def __init__(
        self,
        log_path: Path | None = None,
        key_path: Path | None = None,
        private_key: Ed25519PrivateKey | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.log_path = log_path
        self.key_path = key_path
        self._private_key = private_key or self._load_or_create_key(key_path)
        self._public_key: Ed25519PublicKey = self._private_key.public_key()
        self._entries: list[dict[str, Any]] = []
        self._seq = 0
        self._last_hash = _GENESIS_HASH

        if self.log_path is not None and self.log_path.is_file():
            existing = self._read_disk_entries()
            self._entries = existing
            if existing:
                self._seq = int(existing[-1]["seq"])
                self._last_hash = str(existing[-1]["entry_hash"])

    @staticmethod
    def _load_or_create_key(key_path: Path | None) -> Ed25519PrivateKey:
        if key_path is not None and key_path.is_file():
            pem = key_path.read_bytes()
            loaded = serialization.load_pem_private_key(pem, password=None)
            if not isinstance(loaded, Ed25519PrivateKey):
                raise AuditChainError(f"Expected Ed25519 private key at {key_path}")
            return loaded

        key = Ed25519PrivateKey.generate()
        if key_path is not None:
            key_path.parent.mkdir(parents=True, exist_ok=True)
            pem = key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, pem)
            finally:
                os.close(fd)
            os.chmod(key_path, 0o600)
        return key

    @property
    def public_key_b64(self) -> str:
        raw = self._public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return base64.b64encode(raw).decode("ascii")

    def _read_disk_entries(self) -> list[dict[str, Any]]:
        if self.log_path is None or not self.log_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for raw_line in self.log_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuditChainError(f"Corrupt JSONL entry in audit ledger: {exc}") from exc
            if not isinstance(parsed, dict):
                raise AuditChainError("Audit ledger entry must be a JSON object")
            entries.append(parsed)
        return entries

    def load_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.log_path is not None and self.log_path.is_file():
                return self._read_disk_entries()
            return list(self._entries)

    def record(self, event: dict[str, Any]) -> dict[str, Any]:
        """Append a signed hash-chained entry to the audit ledger."""
        with self._lock:
            self._seq += 1
            body = {
                "seq": self._seq,
                "ts": time.time(),
                "prev_hash": self._last_hash,
                "event": event,
            }
            entry_hash = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
            sig_bytes = self._private_key.sign(entry_hash.encode("ascii"))
            entry = {
                **body,
                "entry_hash": entry_hash,
                "signature": base64.b64encode(sig_bytes).decode("ascii"),
                "public_key": self.public_key_b64,
            }
            self._entries.append(entry)
            self._last_hash = entry_hash

            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(canonical_json(entry) + "\n")
            return entry

    def verify_chain(self, entries: list[dict[str, Any]] | None = None) -> bool:
        """Verify monotonic sequence, SHA-256 chain links, and local-key signatures."""
        items = self.load_entries() if entries is None else entries
        expected_prev = _GENESIS_HASH
        for idx, entry in enumerate(items, start=1):
            if entry.get("seq") != idx:
                raise AuditChainError(f"Audit seq mismatch at index {idx}: got {entry.get('seq')}")
            if entry.get("prev_hash") != expected_prev:
                raise AuditChainError(f"Audit prev_hash mismatch at seq {idx}")
            body = {
                "seq": entry["seq"],
                "ts": entry["ts"],
                "prev_hash": entry["prev_hash"],
                "event": entry["event"],
            }
            expected_hash = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
            actual_hash = str(entry.get("entry_hash", ""))
            if not hmac.compare_digest(actual_hash, expected_hash):
                raise AuditChainError(f"Audit entry_hash tampered at seq {idx}")
            try:
                sig = base64.b64decode(str(entry.get("signature", "")), validate=True)
                self._public_key.verify(sig, actual_hash.encode("ascii"))
            except (ValueError, InvalidSignature) as exc:
                raise AuditChainError(f"Audit Ed25519 signature invalid at seq {idx}") from exc
            expected_prev = actual_hash
        return True
