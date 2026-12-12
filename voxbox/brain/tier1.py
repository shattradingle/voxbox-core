"""Tier 1 fast streaming LLM lane with provider failover and speculative side-effect guard."""

from __future__ import annotations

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
from voxbox.mcp.safety import SpeculativeSideEffectError
from voxbox.protocol.bus import DashBus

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
        max_tokens: int = 256,
        temperature: float = 0.2,
    ) -> None:
        self.providers: list[ProviderEndpoint] = list(providers or DEFAULT_FAST_PROVIDERS)
        self.mcp_host = mcp_host
        self.dash_bus = dash_bus
        self._http_client = http_client
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def _run_tool_calls(
        self, tool_calls: list[dict[str, Any]], *, speculative: bool
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        executed: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for call in tool_calls:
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
            res = await self.mcp_host.call_tool(name, args, speculative=speculative)
            executed.append((call, res.to_dict()))
        return executed

    async def complete(
        self,
        ctx: BrainContext,
        *,
        on_delta: Callable[[str], Any] | None = None,
    ) -> BrainResult:
        """Run a fast streaming turn, enforcing speculative tool safety and speech gating."""
        t0 = time.perf_counter()
        if ctx.abort_signal is not None and ctx.abort_signal.is_set():
            return BrainResult(tier=1, spoken="", full_text="", aborted=True)

        messages = build_messages(ctx, default_system=DEFAULT_SYSTEM_PROMPT)
        openai_tools = self.mcp_host.list_openai_tools() if self.mcp_host is not None else None
        outcome = await stream_with_failover(
            self.providers,
            messages,
            tools=openai_tools or None,
            http_client=self._http_client,
            abort_signal=ctx.abort_signal,
            on_delta=on_delta,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        if outcome.aborted:
            return BrainResult(
                tier=1,
                spoken="",
                full_text=outcome.text,
                provider=outcome.provider,
                model=outcome.model,
                ttft_ms=outcome.ttft_ms,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                aborted=True,
            )

        tool_log: list[dict[str, Any]] = []
        if outcome.tool_calls:
            executed = await self._run_tool_calls(outcome.tool_calls, speculative=ctx.speculative)
            messages.append(
                {"role": "assistant", "content": outcome.text, "tool_calls": outcome.tool_calls}
            )
            for call, res_dict in executed:
                tool_log.append({"name": call["function"]["name"], "result": res_dict})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id") or "call_0",
                        "content": json.dumps(res_dict),
                    }
                )
            outcome = await stream_with_failover(
                self.providers,
                messages,
                tools=None,
                http_client=self._http_client,
                abort_signal=ctx.abort_signal,
                on_delta=on_delta,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )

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
