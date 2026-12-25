"""In-process SHA-256 argument-hash approval tokens and single-use verification gate.

Note: This gate verifies that the arguments passed to a tool call inside this
Python process match the exact payload approved by the user. It does not guard
against OS-level filesystem races outside the process.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from voxbox.mcp.audit import canonical_json


class ApprovalRequiredError(PermissionError):
    """Raised when a destructive or approval-gated tool is called without an ApprovalToken."""

    def __init__(
        self,
        tool_name: str,
        params_hash: str,
        *,
        params: dict[str, Any] | None = None,
        cwd: str | None = None,
        argv: Sequence[str] | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.params_hash = params_hash
        self.params = dict(params or {})
        self.cwd = cwd
        self.argv = list(argv) if argv is not None else None
        super().__init__(
            f"Approval required for destructive tool '{tool_name}' (params_hash={params_hash[:12]})"
        )


class ApprovalVerificationError(PermissionError):
    """Raised when an ApprovalToken fails argument-hash, expiry, or single-use verification."""


def compute_toctou_hash(
    tool_name: str,
    params: dict[str, Any],
    *,
    cwd: str | None = None,
    argv: Sequence[str] | None = None,
) -> str:
    """Compute an in-process SHA-256 binding over tool name, canonical params, cwd, and argv."""
    binding = {
        "tool": tool_name,
        "params": params,
        "cwd": os.path.normpath(cwd) if cwd else "",
        "argv": list(argv) if argv is not None else [],
    }
    return hashlib.sha256(canonical_json(binding).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ApprovalToken:
    """Single-use in-process SHA-256 approval token bound to exact call parameters."""

    sha256_params_cwd_argv: str
    expires_at: float
    single_use: bool = True
    token_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    issued_at: float = field(default_factory=time.time)
    approver: str = "user"


class ApprovalGate:
    """Issues, verifies, and consumes single-use in-process argument-hash ApprovalTokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._consumed_ids: set[str] = set()

    def issue_token(
        self,
        tool_name: str,
        params: dict[str, Any],
        *,
        cwd: str | None = None,
        argv: Sequence[str] | None = None,
        ttl_s: float = 300.0,
        approver: str = "user",
        now: float | None = None,
    ) -> ApprovalToken:
        ts = time.time() if now is None else now
        digest = compute_toctou_hash(tool_name, params, cwd=cwd, argv=argv)
        return ApprovalToken(
            sha256_params_cwd_argv=digest,
            expires_at=ts + ttl_s,
            single_use=True,
            issued_at=ts,
            approver=approver,
        )

    def verify_and_consume(
        self,
        token: ApprovalToken,
        tool_name: str,
        params: dict[str, Any],
        *,
        cwd: str | None = None,
        argv: Sequence[str] | None = None,
        now: float | None = None,
    ) -> None:
        ts = time.time() if now is None else now
        if not token.single_use:
            raise ApprovalVerificationError("Approval token must be single_use=True")
        if ts > token.expires_at:
            raise ApprovalVerificationError("Approval token has expired")

        expected = compute_toctou_hash(tool_name, params, cwd=cwd, argv=argv)
        if not hmac.compare_digest(token.sha256_params_cwd_argv, expected):
            raise ApprovalVerificationError(
                f"Argument-hash mismatch for tool '{tool_name}': parameters, cwd, or argv changed"
            )

        with self._lock:
            if token.token_id in self._consumed_ids:
                raise ApprovalVerificationError(
                    f"Approval token replay rejected (token_id={token.token_id[:8]})"
                )
            self._consumed_ids.add(token.token_id)
