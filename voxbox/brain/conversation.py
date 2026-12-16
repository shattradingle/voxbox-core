"""Conversation cues: return-to-idea anchors and live-web search need."""

from __future__ import annotations

import re
from typing import Any

_RETURN_RE = re.compile(
    r"\b(?:back\s+to|return\s+to|go\s+back\s+to|revisit)\s+(?:the\s+)?"
    r"(?P<ord>first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|previous|last)\s+"
    r"(?:idea|option|point|one|approach|plan)\b",
    re.I,
)
_ORDINAL = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
}
_NUMBERED_LINE_RE = re.compile(r"(?m)^\s*(?:\d+[\).]|[-*])\s+(?P<text>.+?)\s*$")
_EXPLICIT_SEARCH_RE = re.compile(
    r"\b(?:look\s+up|lookup|search(?:\s+(?:for|the\s+web|online))?|google|"
    r"web\s+search|find\s+(?:online|on\s+the\s+web)|check\s+(?:online|the\s+web))\b",
    re.I,
)
_VERIFY_RE = re.compile(
    r"\b(?:are\s+you\s+sure|double[- ]check|check\s+that|verify(?:\s+that)?|"
    r"fact[- ]check|prove\s+it|is\s+that\s+(?:true|right|accurate)|"
    r"are\s+you\s+certain)\b",
    re.I,
)
_FRESH_RE = re.compile(
    r"\b(?:who\s+won|latest|current(?:ly)?|right\s+now|today|tonight|yesterday|"
    r"last\s+night|this\s+(?:week|morning|month|year)|news|weather|forecast|"
    r"score|scores|stock\s+price|exchange\s+rate|release\s+date|"
    r"just\s+(?:released|announced|happened)|breaking|recently)\b",
    re.I,
)
_CLAIM_RE = re.compile(
    r"\b(?:is\s+it\s+true\s+that|did\s+.+?\s+really|apparently|"
    r"someone\s+(?:said|told\s+me)|i\s+heard\s+that)\b",
    re.I,
)
_FOLLOWUP_SEARCH_RE = re.compile(
    r"^(?:and|what\s+about|how\s+about|check\s+again|still|update\s+me|any\s+update)\b",
    re.I,
)
_ORDINARY_LEAD_RE = re.compile(
    r"^(?:what\s+is|what's|what\s+are|tell\s+me\s+about|explain|how\s+does|"
    r"how\s+do|teach\s+me|brainstorm|help\s+me\s+think|let'?s\s+think)\b",
    re.I,
)
_SEARCH_META_RE = re.compile(
    r"^(?:(?:can\s+you|could\s+you|please|would\s+you)\s+)*"
    r"(?:look\s+up|lookup|search(?:\s+for|\s+the\s+web|\s+online)?|google|"
    r"web\s+search|find\s+(?:online|on\s+the\s+web)|check\s+(?:online|the\s+web))\s+",
    re.I,
)
_TRAIL_RE = re.compile(r"[\s?!.,;:]+$")


def _message_text(item: Any) -> tuple[str, str]:
    if isinstance(item, dict):
        role = str(item.get("role") or "")
        content = item.get("content") or item.get("text") or ""
    else:
        role = str(getattr(item, "role", "") or "")
        content = getattr(item, "content", "") or getattr(item, "text", "")
    return role.lower(), str(content)


def extract_ideas(history: list[Any]) -> list[str]:
    """Extract numbered ideas from the latest assistant message that has them."""
    for item in reversed(history or []):
        role, content = _message_text(item)
        if role != "assistant":
            continue
        ideas = [m.group("text").strip() for m in _NUMBERED_LINE_RE.finditer(content)]
        ideas = [idea for idea in ideas if idea]
        if len(ideas) >= 2:
            return ideas
        inline = re.findall(r"(?:^|\s)(?:[1-5][\).]|[-*])\s+(.+?)(?=\s+(?:[1-5][\).]|[-*])\s+|$)", content)
        inline = [item.strip().rstrip(".;") for item in inline if item.strip()]
        if len(inline) >= 2:
            return inline
    return []


def return_anchor(transcript: str, history: list[Any]) -> str | None:
    """Build a deterministic anchor for 'back to the second idea' style returns."""
    match = _RETURN_RE.search(transcript)
    if match is None:
        return None
    ordinal = match.group("ord").lower()
    ideas = extract_ideas(history)
    if ordinal in {"previous", "last"}:
        if ideas:
            return f"The user is returning to the last idea: {ideas[-1]!r}. Resume it and relate it to current constraints."
        return "The user is returning to their previous idea; use the conversation history and resume that exact point."
    index = _ORDINAL.get(ordinal)
    if index is not None and index <= len(ideas):
        return f"The user is returning to idea {index}: {ideas[index - 1]!r}. Resume it and relate it to current constraints."
    return f"The user is returning to the {ordinal} idea from earlier; resume that idea from history, not a new one."


def focus_hint(transcript: str, history: list[Any]) -> str | None:
    """Optional system-prompt anchor for reference-heavy turns."""
    return return_anchor(transcript, history)


def _prior_search_like(history: list[Any]) -> bool:
    user_messages = [
        text for role, text in (_message_text(item) for item in history or []) if role == "user"
    ]
    return any(
        needs_web_search(text, history=None)
        for text in user_messages[-4:]
        if text.strip()
    )


def search_reason(transcript: str, history: list[Any] | None = None) -> str | None:
    """Return why this turn needs live evidence, or None for ordinary chat."""
    text = transcript.strip()
    if not text:
        return None
    if _EXPLICIT_SEARCH_RE.search(text):
        return "explicit"
    if _VERIFY_RE.search(text):
        return "verify"
    if _CLAIM_RE.search(text):
        return "verify"
    if _ORDINARY_LEAD_RE.match(text) and not _FRESH_RE.search(text):
        return None
    if _FOLLOWUP_SEARCH_RE.match(text):
        return "followup" if _prior_search_like(history or []) else None
    if _FRESH_RE.search(text):
        return "fresh"
    return None


def needs_web_search(transcript: str, history: list[Any] | None = None) -> bool:
    """True for explicit search, changing facts, obscure claims or verification asks."""
    return search_reason(transcript, history) is not None


def search_query(transcript: str, history: list[Any] | None = None) -> str:
    """Strip search meta-commands; recover the prior topic for bare 'check that'."""
    text = _TRAIL_RE.sub("", transcript.strip())
    cleaned = _SEARCH_META_RE.sub("", text).strip()
    reason = search_reason(transcript, history)
    residual = _TRAIL_RE.sub("", _VERIFY_RE.sub("", cleaned)).strip()
    if reason == "verify" and (not cleaned or len(cleaned.split()) <= 3 or not residual):
        prior = [
            _message_text(item)[1].strip()
            for item in (history or [])
            if _message_text(item)[0] == "user"
        ]
        for candidate in reversed(prior):
            if candidate and not _VERIFY_RE.fullmatch(candidate):
                return _TRAIL_RE.sub("", candidate)
    return cleaned or text


__all__ = [
    "extract_ideas",
    "focus_hint",
    "needs_web_search",
    "return_anchor",
    "search_query",
    "search_reason",
]
