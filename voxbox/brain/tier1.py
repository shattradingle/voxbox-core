"""Tier 1 fast streaming LLM lane with provider failover and speculative side-effect guard."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from voxbox.brain.speech_gate import gateForSpeech
from voxbox.brain.stream_client import (
    DEFAULT_SYSTEM_PROMPT,
    EmptyStreamError,
    ProviderUnavailableError,
    StreamOutcome,
    ThinkStripper,
    build_messages,
    parse_tool_arguments,
    stream_with_failover,
)
from voxbox.brain.types import BrainContext, BrainResult
from voxbox.config import ProviderEndpoint
from voxbox.mcp.host import MCPHost
from voxbox.mcp.safety import (
    ApprovalRequiredError,
    ApprovalVerificationError,
    SpeculativeSideEffectError,
)
from voxbox.protocol.bus import AbortSignal, DashBus


async def _await_with_abort(coro: Any, abort_signal: AbortSignal | None) -> tuple[bool, Any]:
    """Run an awaitable while racing against AbortSignal, cancelling cleanly on abort."""
    if abort_signal is None:
        return False, await coro
    if abort_signal.is_set():
        coro.close()
        return True, None

    work_task: asyncio.Task[Any] = asyncio.create_task(coro)
    abort_task: asyncio.Task[str] = asyncio.create_task(abort_signal.wait())
    done, pending = await asyncio.wait(
        {work_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
    )
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    if abort_task in done and work_task not in done:
        return True, None
    return False, work_task.result()


def approval_denied_tool_result(tool_name: str, exc: BaseException) -> dict[str, Any]:
    """Build structured tool failure payload when approval is denied, timed out, or blocked."""
    return {
        "ok": False,
        "state": {
            "error": getattr(exc, "reason", "approval_required"),
            "approved": False,
            "tool": tool_name,
        },
        "summary": str(exc),
    }

DEFAULT_FAST_PROVIDERS: tuple[ProviderEndpoint, ...] = (
    ProviderEndpoint(
        name="cerebras",
        base_url="https://api.cerebras.ai/v1",
        model="llama-3.3-70b",
        api_key_env="CEREBRAS_API_KEY",
        timeout_s=15.0,
    ),
    ProviderEndpoint(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        api_key_env="GROQ_API_KEY",
        timeout_s=15.0,
    ),
    ProviderEndpoint(
        name="or-pin",
        base_url="http://127.0.0.1:8795/v1",
        model="deepseek/deepseek-v4.1-flash",
        api_key_env="VOXBOX_ORPIN_API_KEY",
        timeout_s=20.0,
    ),
    ProviderEndpoint(
        name="freellmapi",
        base_url="http://127.0.0.1:3001/v1",
        model="auto",
        api_key_env=None,
        timeout_s=20.0,
    ),
    ProviderEndpoint(
        name="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5:3b",
        api_key_env=None,
        timeout_s=25.0,
    ),
)


class Tier1Client:
    """Fast streaming LLM lane with failover, speech gate, and speculative side-effect guard."""

    def __init__(
        self,
        *,
        providers: Sequence[ProviderEndpoint] | None = None,
        mcp_host: MCPHost | None = None,
        dash_bus: DashBus | None = None,
        http_client: httpx.AsyncClient | None = None,
        max_tokens: int = 384,
        temperature: float = 0.2,
    ) -> None:
        self.providers: list[ProviderEndpoint] = list(providers or DEFAULT_FAST_PROVIDERS)
        self.mcp_host = mcp_host
        self.dash_bus = dash_bus
        self._http_client = http_client
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def _run_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        *,
        speculative: bool,
        foreground: bool = True,
        abort_signal: AbortSignal | None = None,
    ) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], bool]:
        executed: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for call in tool_calls:
            if abort_signal is not None and abort_signal.is_set():
                return executed, True
            fn = call.get("function") or {}
            name = str(fn.get("name", ""))
            args = parse_tool_arguments(str(fn.get("arguments", "")))
            if self.mcp_host is None:
                if speculative:
                    raise SpeculativeSideEffectError(
                        f"Cannot execute unverified tool '{name}' during speculative prefill"
                    )
                executed.append(
                    (
                        call,
                        {"ok": False, "state": {"error": "no_mcp_host"}, "summary": "No MCP host."},
                    )
                )
                continue
            tool_meta = self.mcp_host.get_tool(name)
            if speculative and (tool_meta is None or not tool_meta.policy.read_only):
                raise SpeculativeSideEffectError(
                    f"Speculative generation blocked non-read-only tool '{name}'"
                )
            call_kwargs: dict[str, Any] = {"speculative": speculative}
            if not foreground:
                call_kwargs["foreground"] = False
            try:
                aborted, res = await _await_with_abort(
                    self.mcp_host.call_tool(name, args, **call_kwargs),
                    abort_signal,
                )
            except (ApprovalRequiredError, ApprovalVerificationError) as exc:
                executed.append((call, approval_denied_tool_result(name, exc)))
                continue
            if aborted:
                return executed, True
            executed.append((call, res.to_dict()))
        return executed, False

    async def complete(
        self,
        ctx: BrainContext,
        *,
        on_delta: Callable[[str], Any] | None = None,
        foreground: bool = True,
    ) -> BrainResult:
        """Run a fast streaming turn, enforcing speculative tool safety and speech gating."""
        t0 = time.perf_counter()
        if ctx.abort_signal is not None and ctx.abort_signal.is_set():
            return BrainResult(tier=1, spoken="", full_text="", aborted=True)

        eff_foreground = (
            foreground
            and bool(getattr(ctx, "foreground", True))
            and not bool(getattr(ctx, "background", False))
        )
        messages = build_messages(ctx, default_system=DEFAULT_SYSTEM_PROMPT)
        openai_tools = self.mcp_host.list_openai_tools() if self.mcp_host is not None else None
        async def stream(tools):
            return await stream_with_failover(
                self.providers, messages, tools=tools, http_client=self._http_client,
                abort_signal=ctx.abort_signal, on_delta=on_delta,
                max_tokens=self.max_tokens, temperature=self.temperature,
            )

        tool_log: list[dict[str, Any]] = []
        outcome = await stream(openai_tools or None)
        if outcome.aborted:
            return _aborted_result(outcome, t0, tool_log)
        if outcome.tool_calls:
            executed, tools_aborted = await self._run_tool_calls(
                outcome.tool_calls, speculative=ctx.speculative,
                foreground=eff_foreground, abort_signal=ctx.abort_signal,
            )
            tool_log = [{"name": c["function"]["name"], "result": r} for c, r in executed]
            if tools_aborted:
                return _aborted_result(outcome, t0, tool_log)
            messages.append(
                {"role": "assistant", "content": outcome.text, "tool_calls": outcome.tool_calls}
            )
            for call, res_dict in executed:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id") or "call_0",
                        "content": json.dumps(res_dict),
                    }
                )
            outcome = await stream(None)
            if outcome.aborted:
                return _aborted_result(outcome, t0, tool_log)

        gated = gateForSpeech(outcome.text, dash_bus=self.dash_bus)
        return BrainResult(
            tier=1,
            spoken=gated.spoken,
            full_text=gated.full_text,
            provider=outcome.provider,
            model=outcome.model,
            ttft_ms=outcome.ttft_ms,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            card=gated.card,
            aborted=outcome.aborted,
            tool_calls_made=tool_log,
        )


def _aborted_result(outcome: StreamOutcome, start: float, calls: list[dict[str, Any]]) -> BrainResult:
    return BrainResult(
        tier=1, spoken="", full_text=outcome.text, provider=outcome.provider,
        model=outcome.model, ttft_ms=outcome.ttft_ms, aborted=True,
        total_ms=round((time.perf_counter() - start) * 1000.0, 2), tool_calls_made=calls,
    )


__all__ = [
    "DEFAULT_FAST_PROVIDERS",
    "DEFAULT_SYSTEM_PROMPT",
    "EmptyStreamError",
    "ProviderUnavailableError",
    "StreamOutcome",
    "ThinkStripper",
    "Tier1Client",
    "build_messages",
    "parse_tool_arguments",
    "stream_with_failover",
]
