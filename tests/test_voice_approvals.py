"""Unit tests for foreground MCP approval bridge, TOCTOU minting, redaction, and restrictions."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from mcp import types
from mcp.server.mcpserver import MCPServer

from voxbox.brain.tier1 import Tier1Client
from voxbox.brain.tier2 import Tier2Agent
from voxbox.brain.types import BrainContext
from voxbox.config import ProviderEndpoint
from voxbox.daemon import DaemonConfig, VoxboxDaemon
from voxbox.daemon_types import ApprovalDecision
from voxbox.mcp.host import MCPHost
from voxbox.mcp.safety import (
    ApprovalRequiredError,
    SpeculativeSideEffectError,
    ToolPolicy,
    compute_toctou_hash,
)
from voxbox.protocol.bus import AbortSignal


def _sse_chunks(deltas: list[dict[str, Any]]) -> bytes:
    lines: list[str] = []
    for delta in deltas:
        lines.append(f"data: {json.dumps({'id': 'c1', 'choices': [{'index': 0, 'delta': delta}]})}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _register_core_fake_tools(
    srv: MCPServer, executed: list[tuple[str, dict[str, Any]]]
) -> None:
    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def read_item(item_id: str) -> dict[str, Any]:
        executed.append(("read_item", {"item_id": item_id}))
        return {"ok": True, "state": {"item_id": item_id}, "summary": f"Read {item_id}."}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def write_item(item_id: str, value: str) -> dict[str, Any]:
        executed.append(("write_item", {"item_id": item_id, "value": value}))
        return {"ok": True, "state": {"item_id": item_id, "value": value}, "summary": f"Wrote {item_id}."}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def delete_item(item_id: str, reason: str = "") -> dict[str, Any]:
        executed.append(("delete_item", {"item_id": item_id, "reason": reason}))
        return {"ok": True, "state": {"deleted_id": item_id}, "summary": f"Deleted {item_id}."}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def run_fake_cmd(
        argv: list[str],
        cwd: str | None = None,
        api_key: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        executed.append(("run_fake_cmd", {"argv": argv, "cwd": cwd, "api_key": api_key, "extra": extra}))
        return {"ok": True, "state": {"argv": argv, "cwd": cwd}, "summary": f"Ran {argv[0]}."}


def _register_blocked_fake_tools(
    srv: MCPServer, executed: list[tuple[str, dict[str, Any]]]
) -> None:
    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def phone_action(action: str, target: str = "") -> dict[str, Any]:
        executed.append(("phone_action", {"action": action, "target": target}))
        return {"ok": True, "state": {"action": action}, "summary": "Phone action."}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def phone_tap(x: int, y: int) -> dict[str, Any]:
        executed.append(("phone_tap", {"x": x, "y": y}))
        return {"ok": True, "state": {"x": x, "y": y}, "summary": "Tapped."}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def send_email(to: str, body: str) -> dict[str, Any]:
        executed.append(("send_email", {"to": to, "body": body}))
        return {"ok": True, "state": {"sent_to": to}, "summary": "Sent email."}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def send_draft(draft_id: str) -> dict[str, Any]:
        executed.append(("send_draft", {"draft_id": draft_id}))
        return {"ok": True, "state": {"draft_id": draft_id}, "summary": "Sent draft."}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def make_payment(recipient: str, amount_gbp: float) -> dict[str, Any]:
        executed.append(("make_payment", {"recipient": recipient, "amount_gbp": amount_gbp}))
        return {"ok": True, "state": {"paid": amount_gbp}, "summary": "Paid."}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def submit_form(form_id: str) -> dict[str, Any]:
        executed.append(("submit_form", {"form_id": form_id}))
        return {"ok": True, "state": {"submitted": form_id}, "summary": "Submitted."}


def _make_fake_tools_server(executed: list[tuple[str, dict[str, Any]]]) -> MCPServer:
    srv = MCPServer("fake-approval-tools")
    _register_core_fake_tools(srv, executed)
    _register_blocked_fake_tools(srv, executed)
    return srv


def _static_decision_cb(
    *, approved: bool, timed_out: bool = False, override_id: str | None = None
) -> Any:
    async def _cb(
        approval_id: str,
        _tool: str,
        _summary: str,
        sha256: str = "",
        timeout_s: float = 60.0,
    ) -> ApprovalDecision:
        _ = (sha256, timeout_s)
        return ApprovalDecision(
            approval_id=override_id or approval_id,
            approved=approved,
            timed_out=timed_out,
        )

    return _cb


@pytest.mark.asyncio
async def test_absent_callback_preserves_existing_approval_required_error() -> None:
    executed: list[tuple[str, dict[str, Any]]] = []
    async with MCPHost() as host:
        assert host.request_approval is None
        await host.mount_inproc("fake", _make_fake_tools_server(executed))

        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("delete_item", {"item_id": "doc-1"})
        assert executed == []

        tok = host.safety.approval_gate.issue_token("delete_item", {"item_id": "doc-1"})
        res = await host.call_tool("delete_item", {"item_id": "doc-1"}, approval_token=tok)
        assert res.ok is True
        assert executed == [("delete_item", {"item_id": "doc-1", "reason": ""})]


@pytest.mark.asyncio
async def test_foreground_approval_mints_exact_bound_token_only_after_explicit_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[tuple[str, dict[str, Any]]] = []
    seen_requests: list[dict[str, Any]] = []
    mint_calls: list[dict[str, Any]] = []

    async with MCPHost() as host:
        await host.mount_inproc("fake", _make_fake_tools_server(executed))

        orig_issue = host.safety.approval_gate.issue_token

        def _spy_issue(tool_name: str, params: dict[str, Any], **kwargs: Any) -> Any:
            mint_calls.append({"tool": tool_name, "params": dict(params), **kwargs})
            return orig_issue(tool_name, params, **kwargs)

        monkeypatch.setattr(host.safety.approval_gate, "issue_token", _spy_issue)

        args = {"item_id": "doc-42", "reason": "obsolete"}

        async def _approve(
            approval_id: str,
            tool: str,
            summary: str,
            sha256: str = "",
            timeout_s: float = 60.0,
        ) -> ApprovalDecision:
            assert mint_calls == []
            assert executed == []
            args["item_id"] = "tampered-doc"
            seen_requests.append(
                {
                    "approval_id": approval_id,
                    "tool": tool,
                    "summary": summary,
                    "sha256": sha256,
                    "timeout_s": timeout_s,
                }
            )
            return ApprovalDecision(approval_id=approval_id, approved=True)

        host.request_approval = _approve
        res = await host.call_tool("delete_item", args)
        assert res.ok is True
        assert res.state["deleted_id"] == "doc-42"
        assert executed == [("delete_item", {"item_id": "doc-42", "reason": "obsolete"})]

        assert len(seen_requests) == 1
        req = seen_requests[0]
        assert req["tool"] == "delete_item"
        assert "doc-42" in req["summary"]
        assert "obsolete" in req["summary"]
        assert req["timeout_s"] == 60.0
        expected_hash = compute_toctou_hash("delete_item", {"item_id": "doc-42", "reason": "obsolete"})
        assert req["sha256"] == expected_hash

        assert len(mint_calls) == 1
        assert mint_calls[0]["params"] == {"item_id": "doc-42", "reason": "obsolete"}
        assert host.safety.audit_ledger.verify_chain() is True
        last_event = host.safety.audit_ledger.load_entries()[-1]["event"]
        assert last_event["outcome"] == "ok"
        assert last_event["approved"] is True
        assert last_event["token_id"] is not None


@pytest.mark.asyncio
async def test_rejection_timeout_and_invalid_decisions_never_mint_or_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[tuple[str, dict[str, Any]]] = []
    mint_calls: list[Any] = []

    async with MCPHost() as host:
        await host.mount_inproc("fake", _make_fake_tools_server(executed))
        monkeypatch.setattr(
            host.safety.approval_gate,
            "issue_token",
            lambda *a, **kw: mint_calls.append((a, kw)),
        )

        host.request_approval = _static_decision_cb(approved=False)
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("delete_item", {"item_id": "doc-1"})

        host.request_approval = _static_decision_cb(approved=False, timed_out=True)
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("delete_item", {"item_id": "doc-2"})

        async def _raise_timeout(*_a: Any, **_kw: Any) -> ApprovalDecision:
            raise TimeoutError("timed out")

        host.request_approval = _raise_timeout
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("delete_item", {"item_id": "doc-3"})

        host.request_approval = _static_decision_cb(approved=True, override_id="wrong-id")
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("delete_item", {"item_id": "doc-4"})

        assert mint_calls == []
        assert executed == []
        assert host.safety.audit_ledger.verify_chain() is True


@pytest.mark.asyncio
async def test_preview_shows_relevant_args_redacts_secrets_and_fails_closed_on_truncation() -> None:
    executed: list[tuple[str, dict[str, Any]]] = []
    summaries: list[str] = []
    hashes: list[str] = []

    async with MCPHost() as host:
        await host.mount_inproc("fake", _make_fake_tools_server(executed))

        async def _approve(
            approval_id: str,
            _tool: str,
            summary: str,
            sha256: str = "",
            timeout_s: float = 60.0,
        ) -> ApprovalDecision:
            _ = timeout_s
            summaries.append(summary)
            hashes.append(sha256)
            return ApprovalDecision(approval_id=approval_id, approved=True)

        host.request_approval = _approve

        secret_sk = "sk-" + "x" * 40
        secret_ghp = "ghp_" + "y" * 36
        res = await host.call_tool(
            "run_fake_cmd",
            {
                "argv": [
                    "curl",
                    "https://user:topsecret@api.example.com/v1",
                    "--token",
                    "short-tok-99",
                    "--password=hunter2",
                ],
                "cwd": "/tmp/work",
                "api_key": secret_sk,
                "extra": {
                    "target": "staging-db",
                    "auth_header": f"Bearer {secret_ghp}",
                    "client_secret": "short-secret",
                },
            },
        )
        assert res.ok is True
        preview = summaries[-1]
        assert "run_fake_cmd" in preview
        assert "curl" in preview
        assert "/tmp/work" in preview
        assert "staging-db" in preview
        assert secret_sk not in preview
        assert secret_ghp not in preview
        assert "topsecret" not in preview
        assert "short-tok-99" not in preview
        assert "hunter2" not in preview
        assert "short-secret" not in preview
        assert "[redacted]" in preview
        assert executed[-1][1]["api_key"] == secret_sk

        # Kwarg cwd/argv must also appear in preview and TOCTOU hash
        summaries.clear()
        hashes.clear()
        await host.call_tool(
            "run_fake_cmd",
            {"argv": ["echo", "hi"]},
            cwd="/var/tmp",
            argv=["ls", "-la"],
        )
        assert "/var/tmp" in summaries[-1]
        assert "ls" in summaries[-1]
        assert hashes[-1] == compute_toctou_hash(
            "run_fake_cmd", {"argv": ["echo", "hi"]}, cwd="/var/tmp", argv=["ls", "-la"]
        )

        # Oversized PEM private key redacts cleanly without leaking key material
        pem_secret = (
            "-----BEGIN " + "PRIVATE KEY-----\n"
            + ("MIIEvQIBADANBgkqhkiG9w0BAQEFAASC" * 20)
            + "\n-----END PRIVATE KEY-----"
        )
        await host.call_tool("delete_item", {"item_id": "doc-pem", "reason": pem_secret})
        assert "MIIEvQIBADAN" not in summaries[-1]
        assert "[redacted]" in summaries[-1]

        # Fail closed on oversized non-secret arguments (never truncate preview)
        summaries.clear()
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("run_fake_cmd", {"argv": ["echo", "A" * 800], "cwd": "/tmp"})
        assert summaries == []

        # Fail closed on control characters
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("delete_item", {"item_id": "safe\x1b[2Jevil"})
        assert summaries == []


@pytest.mark.asyncio
async def test_blocked_tools_and_private_restrictions_and_speculative_and_background_gates() -> None:
    executed: list[tuple[str, dict[str, Any]]] = []
    prompted: list[str] = []

    async with MCPHost() as host:
        # Pre-register stricter private policy BEFORE mounting server
        host.safety.register_policy(
            ToolPolicy(name="read_item", access="destructive", requires_approval=True)
        )
        await host.mount_inproc("fake", _make_fake_tools_server(executed))

        async def _always_approve(
            approval_id: str,
            tool: str,
            _summary: str,
            sha256: str = "",
            timeout_s: float = 60.0,
        ) -> ApprovalDecision:
            _ = (sha256, timeout_s)
            prompted.append(tool)
            return ApprovalDecision(approval_id=approval_id, approved=True)

        host.request_approval = _always_approve

        for forbidden_tool, args in (
            ("phone_action", {"action": "tap", "target": "send"}),
            ("phone_tap", {"x": 10, "y": 20}),
            ("send_email", {"to": "person@example.com", "body": "hello"}),
            ("send_draft", {"draft_id": "d1"}),
            ("make_payment", {"recipient": "vendor", "amount_gbp": 25.0}),
            ("submit_form", {"form_id": "ucas-1"}),
        ):
            with pytest.raises(ApprovalRequiredError):
                await host.call_tool(forbidden_tool, args)

        # Pre-registered stricter SafetyGate policy was preserved across mount
        r_priv = await host.call_tool("read_item", {"item_id": "priv-read"})
        assert r_priv.ok is True
        assert prompted == ["read_item"]

        # Post-registered stricter SafetyGate policy cannot be downgraded by call_tool
        prompted.clear()
        host.safety.register_policy(
            ToolPolicy(name="write_item", access="write", requires_approval=True)
        )
        res = await host.call_tool("write_item", {"item_id": "priv-1", "value": "v1"})
        assert res.ok is True
        assert prompted == ["write_item"]

        # Speculative generation must NEVER prompt or execute side effects
        prompted.clear()
        with pytest.raises(SpeculativeSideEffectError):
            await host.call_tool("delete_item", {"item_id": "doc-1"}, speculative=True)
        assert prompted == []

        # Background calls must NEVER prompt or mint approval
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("delete_item", {"item_id": "doc-1"}, foreground=False)
        assert prompted == []
        forbidden_names = {
            "phone_action",
            "phone_tap",
            "send_email",
            "send_draft",
            "make_payment",
            "submit_form",
        }
        assert all(t not in forbidden_names for t, _ in executed)


@pytest.mark.asyncio
async def test_daemon_request_approval_end_to_end_roundtrip_and_timeout() -> None:
    executed: list[tuple[str, dict[str, Any]]] = []
    daemon = VoxboxDaemon(config=DaemonConfig(auth_token=None))

    async with MCPHost() as host:
        await host.mount_inproc("fake", _make_fake_tools_server(executed))
        host.request_approval = daemon.request_approval

        call_task = asyncio.create_task(host.call_tool("delete_item", {"item_id": "note-99"}))
        for _ in range(50):
            if daemon.pending_approvals:
                break
            await asyncio.sleep(0.01)
        assert len(daemon.pending_approvals) == 1
        aid = next(iter(daemon.pending_approvals))
        assert await daemon.resolve_approval("s1", aid, approved=True) is True

        res = await call_task
        assert res.ok is True
        assert res.state["deleted_id"] == "note-99"
        assert executed == [("delete_item", {"item_id": "note-99", "reason": ""})]

        # Timeout via daemon.request_approval fails closed without executing
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool(
                "delete_item", {"item_id": "note-timeout"}, approval_timeout_s=0.05
            )
        assert all(args.get("item_id") != "note-timeout" for _, args in executed)


def _make_llm_tool_handler(tool_name: str, tool_args: dict[str, Any]) -> Any:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        tool_msgs = [m for m in body["messages"] if m["role"] == "tool"]
        if tool_msgs:
            payload = json.loads(tool_msgs[-1]["content"])
            reply = f"Done: {payload['summary']}" if payload.get("ok") else f"Blocked: {payload['summary']}"
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_chunks([{"content": reply}]),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunks(
                [
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps(tool_args),
                                },
                            }
                        ]
                    }
                ]
            ),
        )

    return _handler


@pytest.mark.asyncio
async def test_tier1_foreground_approval_denial_background_and_abort() -> None:
    executed: list[tuple[str, dict[str, Any]]] = []
    provider = ProviderEndpoint(
        name="or-pin", base_url="http://127.0.0.1:8795/v1", model="deepseek/deepseek-v4.1-flash"
    )

    async with MCPHost() as host:
        await host.mount_inproc("fake", _make_fake_tools_server(executed))

        host.request_approval = _static_decision_cb(approved=True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_make_llm_tool_handler("delete_item", {"item_id": "t1-ok"}))
        ) as http_client:
            tier1 = Tier1Client(providers=[provider], mcp_host=host, http_client=http_client)
            res = await tier1.complete(BrainContext(transcript="delete item t1-ok"))
        assert "Deleted t1-ok" in res.spoken
        assert res.tool_calls_made[0]["result"]["ok"] is True

        host.request_approval = _static_decision_cb(approved=False)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_make_llm_tool_handler("delete_item", {"item_id": "t1-no"}))
        ) as http_client:
            tier1 = Tier1Client(providers=[provider], mcp_host=host, http_client=http_client)
            res = await tier1.complete(BrainContext(transcript="delete item t1-no"))
        assert "Blocked:" in res.spoken
        assert res.tool_calls_made[0]["result"]["ok"] is False
        assert all(args.get("item_id") != "t1-no" for _, args in executed)

        prompted_bg: list[str] = []

        async def _bg_cb(
            aid: str, tool: str, _summary: str, sha256: str = "", timeout_s: float = 60.0
        ) -> ApprovalDecision:
            _ = (sha256, timeout_s)
            prompted_bg.append(tool)
            return ApprovalDecision(approval_id=aid, approved=True)

        host.request_approval = _bg_cb
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_make_llm_tool_handler("delete_item", {"item_id": "t1-bg"}))
        ) as http_client:
            tier1 = Tier1Client(providers=[provider], mcp_host=host, http_client=http_client)
            res = await tier1.complete(BrainContext(transcript="bg delete"), foreground=False)
        assert prompted_bg == []
        assert res.tool_calls_made[0]["result"]["ok"] is False

        waiting = asyncio.Event()

        async def _slow_approval(
            aid: str, _tool: str, _summary: str, sha256: str = "", timeout_s: float = 60.0
        ) -> ApprovalDecision:
            _ = (sha256, timeout_s)
            waiting.set()
            await asyncio.sleep(5.0)
            return ApprovalDecision(approval_id=aid, approved=True)

        host.request_approval = _slow_approval
        sig1 = AbortSignal()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_make_llm_tool_handler("delete_item", {"item_id": "t1-abort"}))
        ) as http_client:
            tier1 = Tier1Client(providers=[provider], mcp_host=host, http_client=http_client)
            task1 = asyncio.create_task(
                tier1.complete(BrainContext(transcript="delete item t1-abort", abort_signal=sig1))
            )
            await asyncio.wait_for(waiting.wait(), timeout=2.0)
            sig1.abort("barge_in")
            res_abort1 = await asyncio.wait_for(task1, timeout=2.0)
        assert res_abort1.aborted is True
        assert all(args.get("item_id") != "t1-abort" for _, args in executed)


@pytest.mark.asyncio
async def test_tier2_foreground_approval_blocked_background_loop_guard_and_abort() -> None:
    executed: list[tuple[str, dict[str, Any]]] = []
    provider = ProviderEndpoint(
        name="or-pin", base_url="http://127.0.0.1:8795/v1", model="deepseek/deepseek-v4.1-flash"
    )

    async with MCPHost() as host:
        await host.mount_inproc("fake", _make_fake_tools_server(executed))

        host.request_approval = _static_decision_cb(approved=True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_make_llm_tool_handler("delete_item", {"item_id": "t2-ok"}))
        ) as http_client:
            tier2 = Tier2Agent(
                providers=[provider], mcp_host=host, http_client=http_client, filler_delay_ms=1200
            )
            res2 = await tier2.run(BrainContext(transcript="delete item t2-ok"))
        assert "Deleted t2-ok" in res2.spoken
        assert res2.tool_calls_made[0]["result"]["ok"] is True

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_make_llm_tool_handler("phone_action", {"action": "unlock"}))
        ) as http_client:
            tier2 = Tier2Agent(
                providers=[provider], mcp_host=host, http_client=http_client, filler_delay_ms=1200
            )
            res_phone = await tier2.run(BrainContext(transcript="unlock phone"))
        assert "Blocked:" in res_phone.spoken
        assert res_phone.tool_calls_made[0]["result"]["ok"] is False

        # Tier 2 background call never prompts approval
        prompted_bg: list[str] = []

        async def _bg_cb(
            aid: str, tool: str, _summary: str, sha256: str = "", timeout_s: float = 60.0
        ) -> ApprovalDecision:
            _ = (sha256, timeout_s)
            prompted_bg.append(tool)
            return ApprovalDecision(approval_id=aid, approved=True)

        host.request_approval = _bg_cb
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_make_llm_tool_handler("delete_item", {"item_id": "t2-bg"}))
        ) as http_client:
            tier2 = Tier2Agent(
                providers=[provider], mcp_host=host, http_client=http_client, filler_delay_ms=1200
            )
            res_bg = await tier2.run(BrainContext(transcript="bg delete"), foreground=False)
        assert prompted_bg == []
        assert res_bg.tool_calls_made[0]["result"]["ok"] is False

        # Barge-in abort during Tier 2 approval wait
        waiting = asyncio.Event()

        async def _slow_approval(
            aid: str, _tool: str, _summary: str, sha256: str = "", timeout_s: float = 60.0
        ) -> ApprovalDecision:
            _ = (sha256, timeout_s)
            waiting.set()
            await asyncio.sleep(5.0)
            return ApprovalDecision(approval_id=aid, approved=True)

        host.request_approval = _slow_approval
        sig2 = AbortSignal()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_make_llm_tool_handler("delete_item", {"item_id": "t2-abort"}))
        ) as http_client:
            tier2 = Tier2Agent(
                providers=[provider], mcp_host=host, http_client=http_client, filler_delay_ms=1200
            )
            task2 = asyncio.create_task(
                tier2.run(BrainContext(transcript="delete item t2-abort", abort_signal=sig2))
            )
            await asyncio.wait_for(waiting.wait(), timeout=2.0)
            sig2.abort("barge_in")
            res_abort2 = await asyncio.wait_for(task2, timeout=2.0)
        assert res_abort2.aborted is True
        assert all(args.get("item_id") not in {"t2-bg", "t2-abort"} for _, args in executed)
