"""Bound single-use approvals to the exact tool invocation."""
from __future__ import annotations

import asyncio
import copy
import json
import uuid
from collections.abc import Sequence
from typing import Any

from mcp import types

from voxbox.mcp.preview import (
    _ApprovalPreviewError,
    _blocked_bridge_reason,
    _build_approval_summary,
)
from voxbox.mcp.safety import (
    ApprovalRequiredError,
    ApprovalToken,
    ToolAccess,
    ToolPolicy,
    ToolResult,
    compute_toctou_hash,
)

_ACCESS_RANK: dict[ToolAccess, int] = {"read_only": 0, "write": 1, "destructive": 2}

class ApprovalBridgeError(ApprovalRequiredError):
    """Raised when foreground approval is denied, timed out, or blocked by bridge policy."""

    def __init__(
        self,
        tool_name: str,
        params_hash: str,
        message: str,
        *,
        reason: str,
        params: dict[str, Any] | None = None,
        cwd: str | None = None,
        argv: Sequence[str] | None = None,
    ) -> None:
        super().__init__(tool_name, params_hash, params=params, cwd=cwd, argv=argv)
        self.reason = reason
        self.args = (message,)


def _extract_call_payload(call_res: types.CallToolResult) -> Any:
    structured = getattr(call_res, "structured_content", None)
    if isinstance(structured, dict):
        if set(structured.keys()) == {"result"} and not isinstance(structured["result"], dict):
            return structured["result"]
        return structured

    texts: list[str] = []
    for block in call_res.content or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            texts.append(text)
    combined = "\n".join(texts).strip()
    if not combined:
        return ""
    if combined.startswith("{") and combined.endswith("}"):
        try:
            parsed = json.loads(combined)
        except json.JSONDecodeError:
            return combined
        if isinstance(parsed, dict):
            return parsed
    return combined


class ToolExecution:
    def _effective_policy(self, name: str, reg_policy: ToolPolicy) -> ToolPolicy:
        policies = getattr(self.safety, "_policies", None)
        gate_policy = policies.get(name) if isinstance(policies, dict) else None
        if gate_policy is None:
            return reg_policy
        if _ACCESS_RANK[reg_policy.access] > _ACCESS_RANK[gate_policy.access]:
            return reg_policy
        return gate_policy

    def _record_bridge_audit(
        self,
        tool_name: str,
        policy: ToolPolicy,
        params_hash: str,
        speculative: bool,
        outcome: str,
        detail: str,
    ) -> None:
        from voxbox.brain.speech_gate import redact_secrets

        safe_detail, _ = redact_secrets(detail)
        self.safety.audit_ledger.record(
            {
                "tool_name": tool_name,
                "access": policy.access,
                "params_hash": params_hash,
                "speculative": speculative,
                "approved": False,
                "token_id": None,
                "outcome": outcome,
                "detail": safe_detail[:240],
            }
        )

    async def _authorize_foreground_call(
        self,
        name: str,
        args: dict[str, Any],
        *,
        policy: ToolPolicy,
        params_hash: str,
        speculative: bool,
        cwd: str | None,
        argv: Sequence[str] | None,
        timeout_s: float,
    ) -> ApprovalToken:
        assert self.request_approval is not None

        def reject(reason, message, outcome="approval_blocked", detail=None):
            self._record_bridge_audit(
                name, policy, params_hash, speculative, outcome, detail or reason
            )
            return ApprovalBridgeError(
                name, params_hash, message, reason=reason, params=args, cwd=cwd, argv=argv
            )

        if timeout_s <= 0:
            raise reject("invalid_timeout", f"Approval timeout must be positive for '{name}'")
        try:
            summary = _build_approval_summary(
                name, args, cwd=cwd, argv=argv, max_chars=self.max_approval_summary_chars
            )
        except _ApprovalPreviewError as exc:
            raise reject("preview_truncated", str(exc)) from exc

        approval_id = f"apr-{uuid.uuid4().hex[:12]}"
        detail = f"approval_id={approval_id}"
        try:
            async with asyncio.timeout(timeout_s):
                decision = await self.request_approval(
                    approval_id, name, summary, sha256=params_hash, timeout_s=timeout_s,
                )
        except TimeoutError as exc:
            raise reject("timed_out", f"Approval timed out for '{name}'", "approval_timed_out", detail) from exc
        if getattr(decision, "approval_id", None) != approval_id:
            raise reject("invalid_decision", "Invalid approval decision", "approval_rejected")
        if getattr(decision, "timed_out", False):
            raise reject("timed_out", f"Approval timed out for '{name}'", "approval_timed_out", detail)
        if getattr(decision, "approved", None) is not True:
            raise reject("denied", f"Approval denied for '{name}'", "approval_denied", detail)
        return self.safety.approval_gate.issue_token(
            name, args, cwd=cwd, argv=argv, ttl_s=max(10.0, min(300.0, timeout_s)), approver="user",
        )

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        speculative: bool = False,
        approval_token: ApprovalToken | None = None,
        cwd: str | None = None,
        argv: Sequence[str] | None = None,
        foreground: bool = True,
        approval_timeout_s: float | None = None,
    ) -> ToolResult:
        reg = self._tools.get(name)
        if reg is None:
            raise KeyError(f"Unknown MCP tool: {name}")
        conn = self._servers[reg.server_name]
        args = copy.deepcopy(dict(arguments or {}))
        eff_cwd = cwd if cwd is not None else (
            str(args["cwd"]) if isinstance(args.get("cwd"), str) else None
        )
        eff_argv: list[str] | None = None
        if argv is not None:
            eff_argv = [str(item) for item in argv]
        elif isinstance(args.get("argv"), list):
            eff_argv = [str(item) for item in args["argv"]]

        policy = self._effective_policy(name, reg.policy)
        params_hash = compute_toctou_hash(name, args, cwd=eff_cwd, argv=eff_argv)

        async def _invoke() -> Any:
            return _extract_call_payload(await conn.client.call_tool(name, args))

        if approval_token is None and self.request_approval and not (speculative and not policy.read_only):
            blocked = _blocked_bridge_reason(name)
            reason = "blocked_tool"
            if not blocked and policy.needs_approval and not foreground:
                reason = "background_disallowed"
                blocked = f"Background tool call '{name}' cannot request foreground approval"
            if blocked:
                self._record_bridge_audit(name, policy, params_hash, speculative, "approval_blocked", blocked)
                raise ApprovalBridgeError(
                    name, params_hash, blocked, reason=reason, params=args, cwd=eff_cwd, argv=eff_argv,
                )
            if policy.needs_approval:
                timeout = self.approval_timeout_s if approval_timeout_s is None else float(approval_timeout_s)
                approval_token = await self._authorize_foreground_call(
                    name, args, policy=policy, params_hash=params_hash, speculative=speculative,
                    cwd=eff_cwd, argv=eff_argv, timeout_s=timeout,
                )

        return await self.safety.execute_call(
            name,
            args,
            execute_fn=_invoke,
            access=policy.access,
            speculative=speculative,
            approval_token=approval_token,
            cwd=eff_cwd,
            argv=eff_argv,
        )
