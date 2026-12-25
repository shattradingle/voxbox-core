"""TDD tests for voxbox.mcp.safety: post-mutation state, speculative guard, argument-hash approval, local audit log."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from voxbox.mcp.safety import (
    ApprovalGate,
    ApprovalRequiredError,
    ApprovalVerificationError,
    AuditChainError,
    AuditLedger,
    PostMutationStateError,
    SafetyGate,
    SpeculativeSideEffectError,
    ToolPolicy,
    ToolResult,
    compute_toctou_hash,
    validate_post_mutation_result,
)


@pytest.mark.asyncio
async def test_write_tool_returns_post_mutation_state_or_raises() -> None:
    gate = SafetyGate()
    gate.register_policy(ToolPolicy(name="create_item", access="write"))

    bad_returns: list[Any] = [
        "ok",
        "done",
        "OK",
        "",
        None,
        True,
        {},
        {"status": "ok"},
        {"result": "done"},
        {"ok": True, "state": {}, "summary": "done"},
        ToolResult(ok=True, state={}, summary="done"),
        ToolResult(ok=True, state={"status": "ok"}, summary="ok"),
        ToolResult(ok=True, state={"result": "done"}, summary="done"),
    ]
    for bad in bad_returns:
        async def _bad_exec(val: Any = bad) -> Any:
            return val

        with pytest.raises(PostMutationStateError):
            await gate.execute_call("create_item", {"name": "alpha"}, execute_fn=_bad_exec)

    async def _good_exec() -> ToolResult:
        return ToolResult(
            ok=True,
            state={"item_id": "item-1", "name": "alpha", "count": 1},
            summary="Created item alpha.",
        )

    res = await gate.execute_call("create_item", {"name": "alpha"}, execute_fn=_good_exec)
    assert res.ok is True
    assert res.state["item_id"] == "item-1"
    assert res.summary == "Created item alpha."


def test_validate_post_mutation_coerces_structured_dict() -> None:
    res = validate_post_mutation_result(
        {"ok": True, "state": {"id": "n1", "title": "groceries"}, "summary": "Saved note."},
        "create_note",
    )
    assert isinstance(res, ToolResult)
    assert res.state["id"] == "n1"

    with pytest.raises(PostMutationStateError):
        validate_post_mutation_result({"ok": True, "state": {"message": "ok"}, "summary": "ok"}, "x")


@pytest.mark.asyncio
async def test_speculative_blocks_write_and_destructive_allows_readonly() -> None:
    gate = SafetyGate()
    gate.register_policy(ToolPolicy(name="list_timers", access="read_only"))
    gate.register_policy(ToolPolicy(name="set_timer", access="write"))
    gate.register_policy(ToolPolicy(name="delete_note", access="destructive"))

    called = {"read": 0, "write": 0, "destructive": 0}

    async def _read() -> ToolResult:
        called["read"] += 1
        return ToolResult(ok=True, state={"timers": []}, summary="No timers.")

    async def _write() -> ToolResult:
        called["write"] += 1
        return ToolResult(ok=True, state={"timer_id": "t1"}, summary="Set timer.")

    async def _destructive() -> ToolResult:
        called["destructive"] += 1
        return ToolResult(ok=True, state={"deleted": "n1"}, summary="Deleted note.")

    read_res = await gate.execute_call("list_timers", {}, speculative=True, execute_fn=_read)
    assert read_res.ok is True
    assert called["read"] == 1

    with pytest.raises(SpeculativeSideEffectError):
        await gate.execute_call("set_timer", {"seconds": 60}, speculative=True, execute_fn=_write)
    assert called["write"] == 0

    with pytest.raises(SpeculativeSideEffectError):
        await gate.execute_call(
            "delete_note", {"note_id": "n1"}, speculative=True, execute_fn=_destructive
        )
    assert called["destructive"] == 0


@pytest.mark.asyncio
async def test_toctou_approval_tamper_replay_and_expiry_rejected() -> None:
    approval_gate = ApprovalGate()
    gate = SafetyGate(approval_gate=approval_gate)
    gate.register_policy(ToolPolicy(name="run_shell_command", access="destructive"))

    exec_calls = 0

    async def _exec() -> ToolResult:
        nonlocal exec_calls
        exec_calls += 1
        return ToolResult(ok=True, state={"returncode": 0, "stdout": "hi"}, summary="Ran command.")

    params = {"argv": ["echo", "hi"]}
    argv = ["echo", "hi"]
    cwd = "/tmp"

    # Missing token raises ApprovalRequiredError with binding hash
    with pytest.raises(ApprovalRequiredError) as exc_info:
        await gate.execute_call(
            "run_shell_command", params, cwd=cwd, argv=argv, execute_fn=_exec
        )
    assert exc_info.value.params_hash == compute_toctou_hash(
        "run_shell_command", params, cwd=cwd, argv=argv
    )
    assert exec_calls == 0

    # Issue valid token, then tamper argv -> rejected
    tok_tamper = approval_gate.issue_token("run_shell_command", params, cwd=cwd, argv=argv)
    with pytest.raises(ApprovalVerificationError, match="Argument-hash mismatch"):
        await gate.execute_call(
            "run_shell_command",
            {"argv": ["echo", "evil"]},
            cwd=cwd,
            argv=["echo", "evil"],
            approval_token=tok_tamper,
            execute_fn=_exec,
        )
    assert exec_calls == 0

    # Tamper cwd -> rejected
    with pytest.raises(ApprovalVerificationError, match="Argument-hash mismatch"):
        await gate.execute_call(
            "run_shell_command",
            params,
            cwd="/var/tmp",
            argv=argv,
            approval_token=tok_tamper,
            execute_fn=_exec,
        )
    assert exec_calls == 0

    # Expired token -> rejected
    tok_expired = approval_gate.issue_token(
        "run_shell_command", params, cwd=cwd, argv=argv, ttl_s=-1.0
    )
    with pytest.raises(ApprovalVerificationError, match="expired"):
        await gate.execute_call(
            "run_shell_command",
            params,
            cwd=cwd,
            argv=argv,
            approval_token=tok_expired,
            execute_fn=_exec,
        )
    assert exec_calls == 0

    # Valid single-use token succeeds once, then replay is rejected
    tok_ok = approval_gate.issue_token("run_shell_command", params, cwd=cwd, argv=argv, ttl_s=60.0)
    res = await gate.execute_call(
        "run_shell_command",
        params,
        cwd=cwd,
        argv=argv,
        approval_token=tok_ok,
        execute_fn=_exec,
    )
    assert res.ok is True
    assert exec_calls == 1

    with pytest.raises(ApprovalVerificationError, match="replay"):
        await gate.execute_call(
            "run_shell_command",
            params,
            cwd=cwd,
            argv=argv,
            approval_token=tok_ok,
            execute_fn=_exec,
        )
    assert exec_calls == 1


@pytest.mark.asyncio
async def test_ed25519_hash_chained_audit_ledger_detects_tampering(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    key_path = tmp_path / "audit.key"
    ledger = AuditLedger(log_path=log_path, key_path=key_path)
    gate = SafetyGate(audit_ledger=ledger)
    gate.register_policy(ToolPolicy(name="list_timers", access="read_only"))
    gate.register_policy(ToolPolicy(name="set_timer", access="write"))

    async def _read() -> ToolResult:
        return ToolResult(ok=True, state={"timers": []}, summary="No timers.")

    async def _write() -> ToolResult:
        return ToolResult(ok=True, state={"timer_id": "t1", "seconds": 10}, summary="Set 10s.")

    await gate.execute_call("list_timers", {}, execute_fn=_read)
    await gate.execute_call("set_timer", {"seconds": 10}, execute_fn=_write)
    with pytest.raises(SpeculativeSideEffectError):
        await gate.execute_call("set_timer", {"seconds": 10}, speculative=True, execute_fn=_write)

    assert ledger.verify_chain() is True
    entries = ledger.load_entries()
    assert len(entries) == 3
    assert entries[0]["seq"] == 1
    assert entries[1]["prev_hash"] == entries[0]["entry_hash"]
    assert entries[2]["prev_hash"] == entries[1]["entry_hash"]
    assert entries[2]["event"]["outcome"] == "blocked_speculative"

    # Reload from disk and verify
    reloaded = AuditLedger(log_path=log_path, key_path=key_path)
    assert reloaded.verify_chain() is True

    # Tamper with middle entry event on disk -> verify_chain raises AuditChainError
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["event"]["tool_name"] = "evil_tool"
    lines[1] = json.dumps(tampered)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(AuditChainError):
        reloaded.verify_chain()

    # Check key file permissions (owner read/write only)
    assert (key_path.stat().st_mode & 0o777) == 0o600
    assert time.time() > 0
