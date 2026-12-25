"""MCP safety gate: speculative guard, post-mutation state contract, and policy enforcement."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from voxbox.mcp.approval import (
    ApprovalGate,
    ApprovalRequiredError,
    ApprovalToken,
    ApprovalVerificationError,
    compute_toctou_hash,
)
from voxbox.mcp.audit import AuditChainError, AuditLedger

ToolAccess = Literal["read_only", "write", "destructive"]

_TRIVIAL_STATUS_KEYS = frozenset({"ok", "status", "result", "message", "msg"})
_BARE_CONFIRMATION_WORDS = frozenset({"", "ok", "okay", "done", "success", "succeeded", "true"})


class SpeculativeSideEffectError(RuntimeError):
    """Raised when a non-read-only tool is invoked while speculative=True."""


class PostMutationStateError(RuntimeError):
    """Raised when a write or destructive tool omits structured post-mutation state."""


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """Safety classification for an MCP tool."""

    name: str
    access: ToolAccess = "write"
    requires_approval: bool | None = None
    description: str = ""

    @property
    def read_only(self) -> bool:
        return self.access == "read_only"

    @property
    def needs_approval(self) -> bool:
        if self.requires_approval is not None:
            return self.requires_approval
        return self.access == "destructive"

    @property
    def requires_post_mutation_state(self) -> bool:
        return self.access in ("write", "destructive")


@dataclass(slots=True)
class ToolResult:
    """Structured tool return contract carrying verified post-mutation state."""

    ok: bool
    state: dict[str, Any]
    summary: str
    card: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"ok": self.ok, "state": self.state, "summary": self.summary}
        if self.card is not None:
            payload["card"] = self.card
        return payload


def _is_trivial_state(state: dict[str, Any]) -> bool:
    if not state:
        return True
    for key, val in state.items():
        if key.lower() not in _TRIVIAL_STATUS_KEYS:
            return False
        if isinstance(val, bool):
            continue
        if isinstance(val, str) and val.strip().lower() in _BARE_CONFIRMATION_WORDS:
            continue
        return False
    return True


def _coerce_tool_result(raw: Any, tool_name: str) -> ToolResult:
    if isinstance(raw, ToolResult):
        return raw
    if isinstance(raw, dict):
        if "state" in raw and isinstance(raw["state"], dict):
            return ToolResult(
                ok=bool(raw.get("ok", True)),
                state=dict(raw["state"]),
                summary=str(raw.get("summary", "")).strip(),
                card=raw.get("card") if isinstance(raw.get("card"), dict) else None,
            )
        if not _is_trivial_state(raw):
            summary = str(raw.get("summary", f"{tool_name} completed")).strip()
            return ToolResult(ok=bool(raw.get("ok", True)), state=dict(raw), summary=summary)
    raise PostMutationStateError(
        f"Write tool '{tool_name}' returned invalid post-mutation result: {type(raw).__name__}"
    )


def validate_post_mutation_result(raw: Any, tool_name: str) -> ToolResult:
    """Validate that a mutating tool returned structured post-mutation state."""
    if raw is None or isinstance(raw, (str, bool, int, float, list)):
        raise PostMutationStateError(
            f"Write tool '{tool_name}' must return structured ToolResult with post-mutation state"
        )
    result = _coerce_tool_result(raw, tool_name)
    if not isinstance(result.state, dict) or _is_trivial_state(result.state):
        raise PostMutationStateError(
            f"Write tool '{tool_name}' returned empty or bare confirmation state: {result.state!r}"
        )
    if not result.summary:
        raise PostMutationStateError(f"Write tool '{tool_name}' omitted summary")
    return result


def coerce_readonly_result(raw: Any, tool_name: str) -> ToolResult:
    """Coerce a read-only tool return value into a ToolResult."""
    if isinstance(raw, ToolResult):
        return raw
    if isinstance(raw, dict) and "state" in raw and isinstance(raw["state"], dict):
        return ToolResult(
            ok=bool(raw.get("ok", True)),
            state=dict(raw["state"]),
            summary=str(raw.get("summary", "")).strip(),
            card=raw.get("card") if isinstance(raw.get("card"), dict) else None,
        )
    if isinstance(raw, dict):
        return ToolResult(
            ok=bool(raw.get("ok", True)),
            state=dict(raw),
            summary=str(raw.get("summary", f"{tool_name} result")).strip(),
        )
    if isinstance(raw, str):
        return ToolResult(ok=True, state={"text": raw}, summary=raw)
    return ToolResult(ok=True, state={"value": raw}, summary=str(raw))


class SafetyGate:
    """Central MCP call enforcer: speculative guard, argument-hash approval, post-mutation check, local audit log."""

    def __init__(
        self,
        *,
        approval_gate: ApprovalGate | None = None,
        audit_ledger: AuditLedger | None = None,
        default_access: ToolAccess = "write",
    ) -> None:
        self.approval_gate = approval_gate or ApprovalGate()
        self.audit_ledger = audit_ledger or AuditLedger()
        self.default_access: ToolAccess = default_access
        self._policies: dict[str, ToolPolicy] = {}

    def register_policy(self, policy: ToolPolicy) -> None:
        self._policies[policy.name] = policy

    def get_policy(self, tool_name: str, access_override: ToolAccess | None = None) -> ToolPolicy:
        if tool_name in self._policies:
            pol = self._policies[tool_name]
            if access_override is not None and access_override != pol.access:
                return ToolPolicy(name=tool_name, access=access_override)
            return pol
        return ToolPolicy(name=tool_name, access=access_override or self.default_access)

    def _audit(
        self,
        tool_name: str,
        policy: ToolPolicy,
        params_hash: str,
        speculative: bool,
        approval_token: ApprovalToken | None,
        outcome: str,
        detail: str = "",
    ) -> None:
        self.audit_ledger.record(
            {
                "tool_name": tool_name,
                "access": policy.access,
                "params_hash": params_hash,
                "speculative": speculative,
                "approved": approval_token is not None and outcome == "ok",
                "token_id": approval_token.token_id if approval_token is not None else None,
                "outcome": outcome,
                "detail": detail[:240],
            }
        )

    def _enforce_approval(
        self,
        tool_name: str,
        params: dict[str, Any],
        *,
        policy: ToolPolicy,
        params_hash: str,
        speculative: bool,
        approval_token: ApprovalToken | None,
        cwd: str | None,
        argv: Sequence[str] | None,
    ) -> None:
        if not policy.needs_approval:
            return
        if approval_token is None:
            self._audit(tool_name, policy, params_hash, speculative, None, "approval_required")
            raise ApprovalRequiredError(tool_name, params_hash, params=params, cwd=cwd, argv=argv)
        try:
            self.approval_gate.verify_and_consume(
                approval_token, tool_name, params, cwd=cwd, argv=argv
            )
        except ApprovalVerificationError as exc:
            self._audit(
                tool_name, policy, params_hash, speculative, approval_token, "approval_rejected", str(exc)
            )
            raise

    async def execute_call(
        self,
        tool_name: str,
        params: dict[str, Any],
        *,
        execute_fn: Callable[[], Any | Awaitable[Any]],
        access: ToolAccess | None = None,
        speculative: bool = False,
        approval_token: ApprovalToken | None = None,
        cwd: str | None = None,
        argv: Sequence[str] | None = None,
    ) -> ToolResult:
        policy = self.get_policy(tool_name, access_override=access)
        params_hash = compute_toctou_hash(tool_name, params, cwd=cwd, argv=argv)

        if speculative and not policy.read_only:
            self._audit(tool_name, policy, params_hash, True, approval_token, "blocked_speculative")
            raise SpeculativeSideEffectError(
                f"Tool '{tool_name}' ({policy.access}) cannot run during speculative generation"
            )

        self._enforce_approval(
            tool_name,
            params,
            policy=policy,
            params_hash=params_hash,
            speculative=speculative,
            approval_token=approval_token,
            cwd=cwd,
            argv=argv,
        )

        raw_result = execute_fn()
        if inspect.isawaitable(raw_result):
            raw_result = await raw_result

        if policy.requires_post_mutation_state:
            try:
                result = validate_post_mutation_result(raw_result, tool_name)
            except PostMutationStateError as exc:
                self._audit(
                    tool_name,
                    policy,
                    params_hash,
                    speculative,
                    approval_token,
                    "post_mutation_violation",
                    str(exc),
                )
                raise
        else:
            result = coerce_readonly_result(raw_result, tool_name)

        self._audit(
            tool_name, policy, params_hash, speculative, approval_token, "ok", result.summary
        )
        return result


__all__ = [
    "ApprovalGate",
    "ApprovalRequiredError",
    "ApprovalToken",
    "ApprovalVerificationError",
    "AuditChainError",
    "AuditLedger",
    "PostMutationStateError",
    "SafetyGate",
    "SpeculativeSideEffectError",
    "ToolAccess",
    "ToolPolicy",
    "ToolResult",
    "coerce_readonly_result",
    "compute_toctou_hash",
    "validate_post_mutation_result",
]
