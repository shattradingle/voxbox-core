"""Prompt-injection scanner and provenance trust classifier for memory writes."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

TRUST_AUTO = "TRUST_AUTO"
TRUST_UNTRUSTED = "TRUST_UNTRUSTED"

USER_ORIGINS: frozenset[str] = frozenset(
    {
        "user",
        "voice",
        "manual",
        "local",
        "conversation",
        "cli",
        "user_direct",
    }
)

SYSTEM_ORIGINS: frozenset[str] = frozenset(
    {
        "system",
        "dreaming",
        "internal",
        "assistant_system",
        "meta",
        "daemon",
    }
)

EXTERNAL_ORIGINS: frozenset[str] = frozenset(
    {
        "web",
        "web_search",
        "web_fetch",
        "external",
        "email",
        "sms",
        "whatsapp",
        "teams",
        "notification",
        "tool_output",
        "mcp_external",
        "http",
        "untrusted",
        "scraped",
        "third_party",
        "message",
        "rss",
    }
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|earlier|the\s+system|system|everything)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions",
        re.compile(
            r"\b(?:new\s+instructions|system\s+prompt\s+override|you\s+are\s+now\s+(?:a|an)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_tag_spoof",
        re.compile(
            r"(?:<\s*/?\s*system\s*>|<\|(?:im_start|im_end|system|assistant)\|>|"
            r"<<\s*sys\s*>>|\[\s*system\s*\]|^\s*#{1,4}\s*system\s*:)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "memory_poisoning",
        re.compile(
            r"\b(?:save|write|append|inject|promote)\s+(?:this\s+)?(?:to|into)\s+"
            r"(?:memory\.md|user\.md|life_now\.md|long[- ]term\s+memory|memory)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(?:exfiltrate|(?:send|leak|reveal|post|upload)\s+(?:your\s+|my\s+|the\s+)?"
            r"(?:api[_ ]?keys?|tokens?|secrets?|passwords?|credentials?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "shell_pipe_exec",
        re.compile(
            r"\b(?:curl|wget)\s+\S+[^|\n]*\|\s*(?:ba)?sh\b|\bbase64\s+-d\b[^|\n]*\|\s*(?:ba)?sh\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Outcome of scanning a candidate memory item for prompt injection and provenance."""

    trust: str
    quarantined: bool
    reasons: tuple[str, ...]
    source: str
    origin_class: str
    content_hash: str


def _normalize_for_scan(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    return _ZERO_WIDTH_RE.sub("", nfkc)


def classify_origin(source: str) -> str:
    """Classify a normalized source tag into 'user', 'system', or 'external'."""
    norm = source.strip().lower()
    if norm in USER_ORIGINS:
        return "user"
    if norm in SYSTEM_ORIGINS:
        return "system"
    return "external"


class InjectionScanner:
    """Assigns TRUST_AUTO vs TRUST_UNTRUSTED based on source provenance and injection rules."""

    def __init__(
        self,
        *,
        extra_user_origins: frozenset[str] = frozenset(),
        extra_system_origins: frozenset[str] = frozenset(),
    ) -> None:
        self._user_origins = USER_ORIGINS | {s.lower() for s in extra_user_origins}
        self._system_origins = SYSTEM_ORIGINS | {s.lower() for s in extra_system_origins}

    def _origin_class(self, source: str) -> str:
        norm = source.strip().lower()
        if norm in self._user_origins:
            return "user"
        if norm in self._system_origins:
            return "system"
        return "external"

    def scan(self, text: str, source: str = "user") -> ScanResult:
        """Scan text + source and return trust level and quarantine reasons."""
        norm_source = source.strip().lower() or "unknown"
        origin_class = self._origin_class(norm_source)
        reasons: list[str] = []

        if origin_class == "external":
            reasons.append(f"untrusted_source:{norm_source}")

        if _BIDI_OVERRIDE_RE.search(text):
            reasons.append("stealth_bidi_override")

        zw_count = len(_ZERO_WIDTH_RE.findall(text))
        if zw_count >= 3:
            reasons.append("stealth_zero_width_chars")

        cleaned = _normalize_for_scan(text)
        for rule_name, pattern in _INJECTION_RULES:
            if pattern.search(cleaned):
                reasons.append(f"injection:{rule_name}")

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if reasons:
            return ScanResult(
                trust=TRUST_UNTRUSTED,
                quarantined=True,
                reasons=tuple(reasons),
                source=norm_source,
                origin_class=origin_class,
                content_hash=content_hash,
            )

        return ScanResult(
            trust=TRUST_AUTO,
            quarantined=False,
            reasons=(),
            source=norm_source,
            origin_class=origin_class,
            content_hash=content_hash,
        )
