"""Built-in MCP server for web search and SSRF-guarded page fetching."""

from __future__ import annotations

import html
import ipaddress
import os
import re
import socket
from typing import Any
from urllib.parse import urlparse

import httpx
from mcp import types
from mcp.server.mcpserver import MCPServer

_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_DDG_LINK_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)


def strip_html(raw_html: str) -> str:
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    cleaned = _TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _check_resolved_host(host: str, port: int) -> tuple[bool, str]:
    try:
        infos = socket.getaddrinfo(host, port)
    except OSError:
        return True, "unresolved"
    for info in infos:
        try:
            resolved = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        if _is_non_public_ip(resolved):
            return False, f"blocked resolved non-public IP {resolved}"
    return True, "ok"


def is_safe_public_url(url: str) -> tuple[bool, str]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, f"unsupported scheme '{parsed.scheme}'"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "missing hostname"
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False, "blocked local host"
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        return _check_resolved_host(host, port)
    if _is_non_public_ip(ip_obj):
        return False, f"blocked non-public IP {ip_obj}"
    return True, "ok"


async def _http_get(
    url: str,
    *,
    params: dict[str, Any] | None,
    timeout_s: float,
    http_client: httpx.AsyncClient | None,
) -> httpx.Response:
    if http_client is not None:
        return await http_client.get(url, params=params, timeout=timeout_s, follow_redirects=True)
    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
        return await client.get(url, params=params)


async def _run_search(
    query: str,
    limit: int,
    *,
    searxng_url: str | None,
    timeout_s: float,
    http_client: httpx.AsyncClient | None,
) -> list[dict[str, str]]:
    if searxng_url:
        resp = await _http_get(
            searxng_url,
            params={"q": query, "format": "json"},
            timeout_s=timeout_s,
            http_client=http_client,
        )
        resp.raise_for_status()
        data = resp.json()
        return [
            {
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("url", "")).strip(),
                "snippet": str(item.get("content", "")).strip()[:300],
            }
            for item in data.get("results", [])[:limit]
        ]
    resp = await _http_get(
        "https://html.duckduckgo.com/html/",
        params={"q": query},
        timeout_s=timeout_s,
        http_client=http_client,
    )
    resp.raise_for_status()
    return [
        {"title": strip_html(title_html), "url": href, "snippet": ""}
        for href, title_html in _DDG_LINK_RE.findall(resp.text)[:limit]
    ]


def create_web_search_server(
    *,
    searxng_url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    timeout_s: float = 10.0,
) -> MCPServer:
    """Create the built-in read-only web search & fetch MCPServer."""
    srv = MCPServer("voxbox-web-search")
    resolved_searx = searxng_url or os.environ.get("VOXBOX_SEARXNG_URL", "").strip() or None

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    async def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
        """Search the web via SearXNG (if configured) or DuckDuckGo HTML."""
        limit = max(1, min(max_results, 10))
        try:
            results = await _run_search(
                query,
                limit,
                searxng_url=resolved_searx,
                timeout_s=timeout_s,
                http_client=http_client,
            )
        except httpx.HTTPError as exc:
            return {
                "ok": False,
                "state": {"query": query, "results": [], "error": str(exc)},
                "summary": f"Web search failed: {exc}",
            }

        summary = (
            f"Found {len(results)} results for '{query}'."
            if results
            else f"No web results for '{query}'."
        )
        return {
            "ok": True,
            "state": {"query": query, "results": results, "count": len(results)},
            "summary": summary,
            "card": {
                "kind": "web_search",
                "title": f"Search: {query}",
                "summary": summary,
                "payload": {"query": query, "results": results},
            },
        }

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    async def web_fetch(url: str, max_chars: int = 4000) -> dict[str, Any]:
        """Fetch a public HTTP(S) URL and return stripped plain text (SSRF guarded)."""
        safe, reason = is_safe_public_url(url)
        if not safe:
            return {
                "ok": False,
                "state": {"url": url, "error": reason},
                "summary": f"URL fetch blocked: {reason}.",
            }
        try:
            resp = await _http_get(url, params=None, timeout_s=timeout_s, http_client=http_client)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            return {
                "ok": False,
                "state": {"url": url, "error": str(exc)},
                "summary": f"Failed to fetch page: {exc}",
            }

        ctype = resp.headers.get("content-type", "")
        text = strip_html(resp.text) if "html" in ctype.lower() else resp.text.strip()
        trimmed = text[: max(100, min(max_chars, 20000))]
        return {
            "ok": True,
            "state": {"url": str(resp.url), "status_code": resp.status_code, "text": trimmed},
            "summary": f"Fetched {len(trimmed)} characters from {urlparse(url).netloc}.",
        }

    return srv


if __name__ == "__main__":
    create_web_search_server().run("stdio")
