"""Speech gate: 1-3 plain sentences for TTS, secret redaction, markdown stripping, DashBus cards."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any

from voxbox.brain.style import (
    StylePrefs,
    detect_modifier,
    remove_question_repetition,
    shape_spoken,
)
from voxbox.protocol.bus import DashBus
from voxbox.protocol.frames import CardFrame

SECRET_RES: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic / generic sk- keys
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b"),
    # GitHub personal/OAuth/fine-grained tokens
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    # Groq / Google / Slack / AWS keys
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # JSON Web Tokens
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    # Bearer tokens
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE),
    # Private key PEM blocks
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        re.DOTALL,
    ),
    # Generic inline key=value secrets
    re.compile(
        r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password)\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{12,}['\"]?",
        re.IGNORECASE,
    ),
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_UNIX_PATH_RE = re.compile(r"(?:(?<=^)|(?<=[\s(\"'`]))(?:~|/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+|~/[A-Za-z0-9._/-]+)")
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\s\\\"']|\\)+")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
_MD_QUOTE_RE = re.compile(r"(?m)^\s*>\s?")
_MD_EMPH_RE = re.compile(r"(\*\*|__|\*|~~)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9\[])")


@dataclass(slots=True)
class SpeechGateResult:
    """Result of gating model output for spoken TTS vs visual DashBus card."""

    spoken: str
    full_text: str
    truncated: bool
    redacted_count: int
    card: CardFrame | None = None


def redact_secrets(text: str) -> tuple[str, int]:
    """Redact tokens, API keys, JWTs, and private keys before speech or UI emission."""
    redacted = text
    total = 0
    for pattern in SECRET_RES:
        redacted, count = pattern.subn("[redacted]", redacted)
        total += count
    return redacted, total


def _redact_obj(value: Any) -> Any:
    if isinstance(value, str):
        cleaned, _ = redact_secrets(value)
        return cleaned
    if isinstance(value, dict):
        return {k: _redact_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_obj(v) for v in value]
    return value


def strip_for_speech(text: str) -> str:
    """Strip thinking tags, code blocks, markdown formatting, URLs, and filesystem paths."""
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    cleaned = _CODE_FENCE_RE.sub(" ", cleaned)
    cleaned = _IMAGE_RE.sub(r"\1", cleaned)
    cleaned = _LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _UNIX_PATH_RE.sub(" ", cleaned)
    cleaned = _WIN_PATH_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_QUOTE_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_EMPH_RE.sub("", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def _split_sentences(text: str) -> list[str]:
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts or [text]


def gateForSpeech(text: str, **options: Any) -> SpeechGateResult:
    """Gate raw LLM/tool text into 1-3 plain spoken sentences and push rich details to DashBus.

    Spoken output gets the default British assistant personality unless ``mode`` (or a
    modifier phrase in ``modifier``/``user_text``) asks for a different presentation.
    Accepts the same keyword options as ever; unknown keywords raise ``TypeError``.
    """
    max_sentences: int = options.pop("max_sentences", 3)
    dash_bus: DashBus | None = options.pop("dash_bus", None)
    card_title: str = options.pop("card_title", "Details")
    card_kind: str = options.pop("card_kind", "response")
    card_payload: dict[str, Any] | None = options.pop("card_payload", None)
    actions: list[dict[str, Any]] | None = options.pop("actions", None)
    force_card: bool = options.pop("force_card", False)
    mode: str | None = options.pop("mode", None)
    modifier: str | None = options.pop("modifier", None)
    user_text: str | None = options.pop("user_text", None)
    evidence: Any = options.pop("evidence", None)
    prefs: StylePrefs | None = options.pop("prefs", None)
    apply_style: bool = options.pop("apply_style", True)
    if options:
        unexpected = ", ".join(sorted(options))
        raise TypeError(f"gateForSpeech() got unexpected keyword argument(s): {unexpected}")
    safe_full, redacted_count = redact_secrets(_THINK_BLOCK_RE.sub("", text).strip())
    plain = strip_for_speech(safe_full)
    original_sentences = _split_sentences(plain)
    cap = max(1, min(max_sentences, 3))

    effective_mode = mode
    if effective_mode is None:
        found = detect_modifier(modifier or user_text or "")
        if found is not None:
            effective_mode = found.mode
        elif prefs is not None:
            effective_mode = prefs.default_mode()
    if effective_mode in {"explain", "numbers", "slow"}:
        cap = max(cap, 8)
    if apply_style:
        shaped = shape_spoken(
            remove_question_repetition(plain, user_text),
            mode=effective_mode or "default",
            evidence=evidence,
        )
    else:
        shaped = plain
    sentences = _split_sentences(shaped)
    truncated = len(original_sentences) > cap or len(sentences) < len(original_sentences)
    spoken = " ".join(sentences[:cap]).strip()

    had_rich_markup = bool(
        _CODE_FENCE_RE.search(safe_full)
        or _URL_RE.search(safe_full)
        or _UNIX_PATH_RE.search(safe_full)
        or _MD_HEADING_RE.search(safe_full)
    )
    should_emit_card = force_card or truncated or had_rich_markup or card_payload is not None

    card: CardFrame | None = None
    if should_emit_card:
        payload = _redact_obj(dict(card_payload or {}))
        payload.setdefault("full_text", safe_full)
        card = CardFrame(
            id=f"card-{uuid.uuid4().hex[:10]}",
            kind=card_kind,
            title=card_title,
            summary=spoken or safe_full[:180],
            payload=payload,
            actions=list(actions or []),
        )
        if dash_bus is not None:
            dash_bus.publish(card)

    return SpeechGateResult(
        spoken=spoken,
        full_text=safe_full,
        truncated=truncated,
        redacted_count=redacted_count,
        card=card,
    )


gate_for_speech = gateForSpeech
