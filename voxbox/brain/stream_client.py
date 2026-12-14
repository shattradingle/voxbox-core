"""OpenAI-compatible SSE streaming client with failover, thinking filter, and abort support."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

from voxbox.brain.types import BrainContext
from voxbox.config import ProviderEndpoint
from voxbox.protocol.bus import AbortSignal

DEFAULT_SYSTEM_PROMPT = (
    "You are voxbox, a fast personal voice assistant. "
    "Reply in 1 to 3 crisp plain-English sentences suitable for speech. "
    "Avoid markdown tables, raw URLs, or file paths unless asked."
)

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"


class EmptyStreamError(RuntimeError):
    """Raised when an LLM stream produces no visible content or tool calls."""


class ProviderUnavailableError(RuntimeError):
    """Raised when all configured LLM providers fail."""


class ThinkStripper:
    """Incremental streaming filter that strips <think>...</think> across chunk boundaries."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    @staticmethod
    def _partial_tag_len(text: str, tag: str) -> int:
        lower = text.lower()
        max_k = min(len(lower), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if lower.endswith(tag[:k]):
                return k
        return 0

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            lower = self._buf.lower()
            if self._in_think:
                end_idx = lower.find(_CLOSE_TAG)
                if end_idx == -1:
                    keep = self._partial_tag_len(self._buf, _CLOSE_TAG)
                    self._buf = self._buf[-keep:] if keep else ""
                    break
                self._buf = self._buf[end_idx + len(_CLOSE_TAG) :]
                self._in_think = False
            else:
                start_idx = lower.find(_OPEN_TAG)
                if start_idx == -1:
                    keep = self._partial_tag_len(self._buf, _OPEN_TAG)
                    emit_end = len(self._buf) - keep
                    if emit_end > 0:
                        out.append(self._buf[:emit_end])
                    self._buf = self._buf[emit_end:]
                    break
                if start_idx > 0:
                    out.append(self._buf[:start_idx])
                self._buf = self._buf[start_idx + len(_OPEN_TAG) :]
                self._in_think = True
        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


@dataclass(slots=True)
class StreamOutcome:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    ttft_ms: float = 0.0
    aborted: bool = False


def build_messages(
    ctx: BrainContext, *, default_system: str = DEFAULT_SYSTEM_PROMPT
) -> list[dict[str, Any]]:
    """Build OpenAI chat messages from BrainContext, memory snippets, and interrupt repair note."""
    system_parts = [ctx.system_prompt or default_system]
    if ctx.memory_snippets:
        joined = "\n".join(f"- {s.strip()}" for s in ctx.memory_snippets if s.strip())
        if joined:
            system_parts.append(f"Relevant context:\n{joined}")
    messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
    for msg in ctx.history:
        messages.append(dict(msg))

    user_content = ctx.transcript.strip()
    if ctx.interrupt_note:
        user_content = f"{ctx.interrupt_note.strip()}\n{user_content}"
    messages.append({"role": "user", "content": user_content})
    return messages


def parse_tool_arguments(raw_args: str) -> dict[str, Any]:
    if not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _resolve_provider_headers(provider: ProviderEndpoint) -> tuple[dict[str, str] | None, str | None]:
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if not provider.api_key_env:
        return headers, None
    key = os.environ.get(provider.api_key_env, "").strip()
    if not key and provider.name == "or-pin":
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
        return headers, None
    if _is_local_url(provider.base_url):
        return headers, None
    return None, f"env {provider.api_key_env} unset"


def _merge_tool_call_delta(acc: dict[int, dict[str, Any]], deltas: list[dict[str, Any]]) -> None:
    for item in deltas:
        idx = int(item.get("index", 0))
        slot = acc.setdefault(
            idx,
            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if item.get("id"):
            slot["id"] = str(item["id"])
        fn = item.get("function") or {}
        if fn.get("name"):
            slot["function"]["name"] += str(fn["name"])
        if fn.get("arguments"):
            slot["function"]["arguments"] += str(fn["arguments"])


def _parse_sse_delta(raw_line: str) -> tuple[bool, dict[str, Any] | None]:
    line = raw_line.strip()
    if not line or not line.startswith("data:"):
        return False, None
    data_str = line[5:].strip()
    if data_str == "[DONE]":
        return True, None
    try:
        chunk = json.loads(data_str)
    except json.JSONDecodeError:
        return False, None
    choices = chunk.get("choices") or []
    if not choices:
        return False, None
    delta = choices[0].get("delta")
    return False, delta if isinstance(delta, dict) else None


class _SSEAccumulator:
    def __init__(self, t0: float, on_delta: Callable[[str], Any] | None) -> None:
        self._t0 = t0
        self._on_delta = on_delta
        self.stripper = ThinkStripper()
        self.visible_parts: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.ttft_ms: float | None = None

    def emit(self, text: str) -> None:
        if not text:
            return
        if self.ttft_ms is None:
            self.ttft_ms = round((time.perf_counter() - self._t0) * 1000.0, 2)
        self.visible_parts.append(text)
        if self._on_delta is not None:
            self._on_delta(text)

    def apply_delta(self, delta: dict[str, Any]) -> None:
        if delta.get("tool_calls"):
            _merge_tool_call_delta(self.tool_calls, delta["tool_calls"])
        content = delta.get("content")
        if isinstance(content, str) and content:
            self.emit(self.stripper.feed(content))


async def _consume_sse_stream(
    resp: httpx.Response,
    *,
    t0: float,
    abort_signal: AbortSignal | None,
    on_delta: Callable[[str], Any] | None,
) -> tuple[str, list[dict[str, Any]], float | None, bool]:
    acc = _SSEAccumulator(t0, on_delta)
    async for raw_line in resp.aiter_lines():
        if abort_signal is not None and abort_signal.is_set():
            return "".join(acc.visible_parts), [], acc.ttft_ms, True
        done, delta = _parse_sse_delta(raw_line)
        if done:
            break
        if delta:
            acc.apply_delta(delta)

    acc.emit(acc.stripper.flush())
    ordered_tools = [acc.tool_calls[i] for i in sorted(acc.tool_calls)]
    return "".join(acc.visible_parts).strip(), ordered_tools, acc.ttft_ms, False


async def _stream_single_provider(
    provider: ProviderEndpoint,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    client: httpx.AsyncClient,
    abort_signal: AbortSignal | None,
    on_delta: Callable[[str], Any] | None,
    max_tokens: int,
    temperature: float,
) -> StreamOutcome:
    headers, skip_reason = _resolve_provider_headers(provider)
    if headers is None:
        raise ProviderUnavailableError(f"Skipped {provider.name}: {skip_reason}")

    payload: dict[str, Any] = {
        "model": provider.model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning": {"enabled": False},
    }
    if provider.name == "ollama":
        payload["reasoning_effort"] = "none"
        payload.pop("reasoning")
        payload.pop("chat_template_kwargs")
    if tools:
        payload["tools"] = tools

    url = provider.base_url.rstrip("/") + "/chat/completions"
    t0 = time.perf_counter()
    async with client.stream(
        "POST", url, headers=headers, json=payload, timeout=provider.timeout_s
    ) as resp:
        if resp.status_code >= 400:
            raise ProviderUnavailableError(f"{provider.name} HTTP {resp.status_code}")
        full_text, ordered_tools, ttft_ms, aborted = await _consume_sse_stream(
            resp, t0=t0, abort_signal=abort_signal, on_delta=on_delta
        )

    if aborted:
        return StreamOutcome(
            text=full_text,
            provider=provider.name,
            model=provider.model,
            ttft_ms=ttft_ms or 0.0,
            aborted=True,
        )
    if not full_text and not ordered_tools:
        raise EmptyStreamError(f"Provider '{provider.name}' returned empty stream after filtering")

    return StreamOutcome(
        text=full_text,
        tool_calls=ordered_tools,
        provider=provider.name,
        model=provider.model,
        ttft_ms=ttft_ms if ttft_ms is not None else round((time.perf_counter() - t0) * 1000.0, 2),
        aborted=False,
    )


async def stream_with_failover(
    providers: Sequence[ProviderEndpoint],
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    http_client: httpx.AsyncClient | None = None,
    abort_signal: AbortSignal | None = None,
    on_delta: Callable[[str], Any] | None = None,
    max_tokens: int = 256,
    temperature: float = 0.2,
) -> StreamOutcome:
    """Stream a chat completion with ordered provider failover and empty-stream rejection."""
    if abort_signal is not None and abort_signal.is_set():
        return StreamOutcome(text="", aborted=True)
    if not providers:
        raise ProviderUnavailableError("No LLM providers configured")

    own_client = http_client is None
    client = http_client or httpx.AsyncClient()
    empty_errors: list[EmptyStreamError] = []
    other_errors: list[str] = []
    try:
        for provider in providers:
            if abort_signal is not None and abort_signal.is_set():
                return StreamOutcome(text="", aborted=True)
            try:
                return await _stream_single_provider(
                    provider,
                    messages,
                    tools=tools,
                    client=client,
                    abort_signal=abort_signal,
                    on_delta=on_delta,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except EmptyStreamError as exc:
                empty_errors.append(exc)
            except (httpx.HTTPError, ProviderUnavailableError) as exc:
                other_errors.append(f"{provider.name}: {exc}")
    finally:
        if own_client:
            await client.aclose()

    if empty_errors and not other_errors:
        raise empty_errors[-1]
    if empty_errors:
        raise EmptyStreamError(
            f"All providers failed or returned empty streams ({'; '.join(other_errors)})"
        )
    raise ProviderUnavailableError("All providers failed: " + "; ".join(other_errors))
