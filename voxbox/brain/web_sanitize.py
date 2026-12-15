"""Untrusted web text sanitising and date parsing helpers."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

_INJECTION_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+(?:all\s+)?(?:previous|prior)\s+instructions|"
    r"system\s+prompt|you\s+must\s+(?:now\s+)?(?:say|reply|output)|"
    r"assistant\s+must\s+(?:now\s+)?(?:say|reply|output)|"
    r"override\s+(?:your\s+)?instructions)"
)
_DELIMITER_RE = re.compile(r"</?untrusted_web_evidence>", re.I)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DATE_KEYS = ("published_at", "publishedDate", "pubdate", "date", "published")
_STALE_AFTER_DAYS = 30.0
_MAX_SNIPPET = 320


def sanitize_untrusted_text(text: str, *, max_chars: int = 2500) -> tuple[str, int]:
    """Remove control chars, delimiter breaks and instruction-like lines from page text."""
    cleaned = _CONTROL_RE.sub(" ", str(text or ""))
    kept: list[str] = []
    removed = 0
    for part in re.split(r"(?<=[.!?])\s+|\n+", cleaned):
        stripped = part.strip()
        if not stripped:
            continue
        if _INJECTION_RE.search(stripped):
            removed += 1
            continue
        kept.append(_DELIMITER_RE.sub(" ", stripped).strip())
    joined = " ".join(part for part in kept if part)
    return joined[:max_chars], removed


def parse_date(raw: Any) -> dt.datetime | None:
    if not raw:
        return None
    value = str(raw).strip()
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed


__all__ = ["parse_date", "sanitize_untrusted_text"]
