"""SSE parsing and provider header helpers for the streaming client."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import urlparse

from voxbox.config import ProviderEndpoint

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


__all__ = [
    "_is_local_url",
    "_merge_tool_call_delta",
    "_parse_sse_delta",
    "_resolve_provider_headers",
]
