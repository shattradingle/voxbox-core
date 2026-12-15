"""Built-in MCP server for web search and SSRF-guarded page fetching."""

from __future__ import annotations

import base64
import datetime as dt
import html
import ipaddress
import os
import re
import socket
from typing import Any
from urllib.parse import parse_qs, urlparse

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
_BING_ITEM_RE = re.compile(r'<li class="b_algo".*?</li>', re.IGNORECASE | re.DOTALL)
_BING_LINK_RE = re.compile(
    r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL
)
_BING_SNIPPET_RE = re.compile(r'<p[^>]*>(.*?)</p>', re.IGNORECASE | re.DOTALL)
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-GB,en;q=0.9",
}
_PUBLISHED_META_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:article:published_time|datePublished|og:updated_time)["\'][^>]+content=["\']([^"\']+)["\']'
    r'|<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:article:published_time|datePublished|og:updated_time)["\']',
    re.IGNORECASE,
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
                "published_at": str(
                    item.get("publishedDate") or item.get("pubdate") or item.get("published_at") or ""
                ).strip()
                or None,
            }
            for item in data.get("results", [])[:limit]
        ]
    try:
        resp = await _http_get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            timeout_s=timeout_s,
            http_client=http_client,
        )
        resp.raise_for_status()
        ddg_results = [
            {"title": strip_html(title_html), "url": html.unescape(href), "snippet": ""}
            for href, title_html in _DDG_LINK_RE.findall(resp.text)[:limit]
        ]
    except httpx.HTTPError:
        ddg_results = []
    if ddg_results:
        return ddg_results
    return await _run_bing_search(
        query, limit, timeout_s=timeout_s, http_client=http_client
    )


def _decode_bing_url(url: str) -> str:
    raw = html.unescape(url)
    parsed = urlparse(raw)
    if "bing.com" not in parsed.netloc or "/ck/a" not in parsed.path:
        return raw
    encoded = parse_qs(parsed.query).get("u", [""])[0]
    if encoded.startswith("a1"):
        encoded = encoded[2:]
    if not encoded:
        return raw
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        decoded = base64.urlsafe_b64decode(padded).decode("utf-8", "replace")
    except (ValueError, base64.binascii.Error):
        return raw
    return decoded if decoded.startswith(("http://", "https://")) else raw


def parse_bing_results(raw_html: str, limit: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for block in _BING_ITEM_RE.findall(raw_html):
        link = _BING_LINK_RE.search(block)
        if not link:
            continue
        url = _decode_bing_url(link.group(1))
        if not url.startswith(("http://", "https://")):
            continue
        snippet_match = _BING_SNIPPET_RE.search(block)
        snippet = strip_html(snippet_match.group(1)) if snippet_match else ""
        results.append(
            {
                "title": strip_html(link.group(2)),
                "url": url,
                "snippet": snippet[:300],
            }
        )
        if len(results) >= limit:
            break
    return results


async def _run_bing_search(
    query: str,
    limit: int,
    *,
    timeout_s: float,
    http_client: httpx.AsyncClient | None,
) -> list[dict[str, str]]:
    resp = await _http_get(
        "https://www.bing.com/search",
        params={"q": query, "setlang": "en-GB", "cc": "GB"},
        timeout_s=timeout_s,
        http_client=http_client,
    )
    resp.raise_for_status()
    return parse_bing_results(resp.text, limit)


def _extract_published(html_text: str) -> str | None:
    match = _PUBLISHED_META_RE.search(html_text)
    if not match:
        return None
    return (match.group(1) or match.group(2) or "").strip() or None


async def _search_payload(
    query: str,
    max_results: int,
    *,
    resolved_searx: str | None,
    timeout_s: float,
    http_client: httpx.AsyncClient | None,
) -> dict[str, Any]:
    limit = max(1, min(max_results, 10))
    try:
        results = await _run_search(
            query, limit, searxng_url=resolved_searx, timeout_s=timeout_s, http_client=http_client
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
        "state": {
            "query": query,
            "results": results,
            "count": len(results),
            "checked_at": dt.datetime.now(dt.UTC).isoformat(),
        },
        "summary": summary,
        "card": {
            "kind": "web_search",
            "title": f"Search: {query}",
            "summary": summary,
            "payload": {"query": query, "results": results},
        },
    }


async def _fetch_payload(
    url: str,
    max_chars: int,
    *,
    timeout_s: float,
    http_client: httpx.AsyncClient | None,
) -> dict[str, Any]:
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
    published = _extract_published(resp.text) if "html" in ctype.lower() else None
    host = urlparse(str(resp.url)).netloc
    summary = f"Fetched {len(trimmed)} characters from {host}."
    state = {
        "url": str(resp.url),
        "status_code": resp.status_code,
        "text": trimmed,
        "fetched_at": dt.datetime.now(dt.UTC).isoformat(),
        "published_at": published,
    }
    return {
        "ok": True,
        "state": state,
        "summary": summary,
        "card": {
            "kind": "web_fetch",
            "title": f"Page: {host}",
            "summary": summary,
            "payload": {"url": str(resp.url), "published_at": published, "status_code": resp.status_code},
        },
    }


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
        return await _search_payload(
            query, max_results,
            resolved_searx=resolved_searx, timeout_s=timeout_s, http_client=http_client,
        )

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    async def web_fetch(url: str, max_chars: int = 4000) -> dict[str, Any]:
        """Fetch a public HTTP(S) URL and return stripped plain text (SSRF guarded)."""
        return await _fetch_payload(url, max_chars, timeout_s=timeout_s, http_client=http_client)

    return srv

if __name__ == "__main__":
    create_web_search_server().run("stdio")
