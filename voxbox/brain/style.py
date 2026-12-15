"""Spoken personality, user modifiers, and domain-aware shaping for TTS.

The defaults here describe an ideal British spoken assistant: brief, plain,
confident only when the evidence is there, and never reading markup, links,
paths, coordinates, code, or long lists aloud.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from voxbox.brain.style_modifiers import Modifier as Modifier
from voxbox.brain.style_modifiers import _MODE_ALIASES
from voxbox.brain.style_modifiers import detect_modifier as detect_modifier
from voxbox.brain.style_prefs import StylePrefs as StylePrefs
from voxbox.brain.style_prefs import default_prefs_path as default_prefs_path


DEFAULT_VERBOSITY = 2
DEFAULT_TONE = "relaxed_uk"

DEFAULT_PERSONALITY = (
    "Speak like a calm, capable British assistant. Be concise by default: two "
    "sentences is usually enough. Never open with filler such as 'Certainly!' or "
    "'Based on your current location'. Do not repeat the question. Sound confident "
    "when the evidence supports it, and say 'I don't know' or 'no fresh data' when "
    "it does not. Never read raw markdown, links, file paths, coordinates, long "
    "lists, or code aloud."
)

# ---------------------------------------------------------------------------
# Sanitisation and helper shaping
# ---------------------------------------------------------------------------

_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_UNIX_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\"'`]))(?:~|/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+|~/[A-Za-z0-9._/-]+)"
)
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\s\\\"']|\\)+")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+")
_MD_QUOTE_RE = re.compile(r"(?m)^\s*>\s?")
_MD_EMPH_RE = re.compile(r"(\*\*|__|\*|~~)")
_MD_UNDERSCORE_RE = re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_COORD_RE = re.compile(
    r"(?<![\d.])(-?\d{1,3})\.(\d{2,})\s*[,;]\s*(-?\d{1,3})\.(\d{2,})(?!\d)"
)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*\S)\s*$")

_FILLER_PREFIX_RE = re.compile(
    r"(?i)^\s*(?:certainly|of course|sure thing|sure|absolutely|great question|"
    r"good question|happy to help|no problem)[!,.…:\-–— ]*"
)
_FILLER_INLINE_RE = re.compile(
    r"(?i)\b(?:as an ai(?: language model)?|i hope this helps|hope this helps|"
    r"let me know if you (?:need|want) anything(?: else)?|based on your current location)"
    r"\b[,.]?\s*"
)
_ECHO_PREFIX_RE = re.compile(
    r"(?i)^\s*(?:you asked|you said|your question was|to answer your question|"
    r"regarding your question)\b[^.!?]*[.!?]\s*"
)

_ABBREVIATIONS = ("Mr", "Mrs", "Ms", "Dr", "Prof", "St", "vs", "etc", "e.g", "i.e")
_DOT = "\x01"


def _protect_abbreviations(text: str) -> str:
    for abbr in _ABBREVIATIONS:
        text = re.sub(rf"\b{re.escape(abbr)}\.", abbr + _DOT, text, flags=re.IGNORECASE)
    return text


def _restore_abbreviations(text: str) -> str:
    return text.replace(_DOT, ".")


def _split_sentences(text: str) -> list[str]:
    if not text.strip():
        return []
    protected = _protect_abbreviations(text)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]
    return [_restore_abbreviations(p) for p in parts] or [text.strip()]


def _spoken_decimal(value: str) -> str:
    negative = value.strip().startswith("-")
    unsigned = value.strip().lstrip("+-")
    if "." in unsigned:
        whole, frac = unsigned.split(".", 1)
        spoken = f"{whole} point {' '.join(frac)}"
    else:
        spoken = unsigned
    return f"minus {spoken}" if negative else spoken


def _coord_to_speech(match: re.Match[str]) -> str:
    lat = f"{match.group(1)}.{match.group(2)}"
    lon = f"{match.group(3)}.{match.group(4)}"
    return f"about latitude {_spoken_decimal(lat)}, longitude {_spoken_decimal(lon)}"


def _join_list_items(items: list[str]) -> str:
    cleaned = [i.strip().rstrip(".;") for i in items if i.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0] + "."
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}."
    return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}."


def lists_to_sentence(text: str) -> str:
    """Turn a markdown/list block into one short spoken sentence."""
    lines = text.splitlines()
    out: list[str] = []
    items: list[str] = []

    def flush() -> None:
        nonlocal items
        if items:
            out.append(_join_list_items(items))
            items = []

    for line in lines:
        match = _LIST_ITEM_RE.match(line)
        if match:
            items.append(match.group(1))
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out)


def drop_filler(text: str) -> str:
    """Remove corporate filler and assistant throat-clearing."""
    cleaned = _FILLER_PREFIX_RE.sub("", text)
    previous = None
    while previous != cleaned:
        previous = cleaned
        cleaned = _FILLER_PREFIX_RE.sub("", cleaned)
    cleaned = _FILLER_INLINE_RE.sub(" ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def remove_question_repetition(text: str, question: str | None = None) -> str:
    """Remove an echoed question or 'you asked ...' preamble from an answer."""
    cleaned = _ECHO_PREFIX_RE.sub("", text)
    if question:
        q = question.strip()
        if q:
            pattern = re.compile(
                rf"^\s*{re.escape(q)}\s*[.!?,:;\-–—]*\s*", re.IGNORECASE
            )
            without = pattern.sub("", cleaned, count=1)
            if without != cleaned:
                cleaned = without
            else:
                # Tolerate punctuation/spacing drift between the question and echo.
                norm_q = re.sub(r"\W+", " ", q).strip().lower()
                norm_c = re.sub(r"\W+", " ", cleaned).strip().lower()
                if norm_q and norm_c.startswith(norm_q):
                    words = norm_q.split()
                    cleaned = " ".join(cleaned.split()[len(words) :])
    return cleaned.lstrip(" .,:;-–—")


def sanitize_spoken(text: str) -> str:
    """Make arbitrary assistant text safe and natural to read aloud."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    cleaned = _CODE_FENCE_RE.sub(" ", cleaned)
    cleaned = _IMAGE_RE.sub(r"\1", cleaned)
    cleaned = _LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _UNIX_PATH_RE.sub(" ", cleaned)
    cleaned = _WIN_PATH_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = _COORD_RE.sub(_coord_to_speech, cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_QUOTE_RE.sub("", cleaned)
    cleaned = lists_to_sentence(cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_UNDERSCORE_RE.sub(r"\1", cleaned)
    cleaned = _MD_EMPH_RE.sub("", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = drop_filler(cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def _limit_sentences(text: str, limit: int) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    return " ".join(sentences[: max(1, limit)]).strip()


def _short_version(text: str) -> str:
    return _limit_sentences(text, 1)


def _chunk_for_slow(text: str, *, max_chunks: int = 4) -> str:
    """Break sentences into short clauses with clear TTS pauses."""
    sentences = _split_sentences(text)[:2]
    chunks: list[str] = []
    for sentence in sentences:
        pieces = re.split(
            r"[,;:]\s+|\s+(?:and|but|so|then|because|which|while)\s+",
            sentence,
            flags=re.IGNORECASE,
        )
        for piece in pieces:
            piece = piece.strip(" ,;:")
            if piece:
                chunks.append(piece[0].upper() + piece[1:] if piece else piece)
    if not chunks:
        return text
    joined = ". ".join(chunks[:max_chunks])
    return joined if joined.endswith((".", "!", "?")) else joined + "."


def _evidence_phrase(evidence: Any) -> str:
    if evidence is None:
        return "I don't have a fresh source for that; it's from what I already know."
    if isinstance(evidence, str):
        items: Iterable[Any] = [evidence] if evidence.strip() else []
    elif isinstance(evidence, Mapping):
        items = [f"{k}: {v}" for k, v in evidence.items()]
    elif isinstance(evidence, Iterable):
        items = list(evidence)
    else:
        items = [evidence]
    clean = [sanitize_spoken(str(item)) for item in items if str(item).strip()]
    clean = [item for item in clean if item]
    if not clean:
        return "I don't have a fresh source for that; it's from what I already know."
    return "Based on " + _join_list_items(clean[:2])


def _argue(text: str) -> str:
    target = re.sub(
        r"(?i)^\s*(?:argue|argue against|what's the case against)\s+(?:that|this)?\s*",
        "",
        text,
    ).strip(" .?!")
    if not target:
        return "What should I argue against?"
    return f"The strongest case against it: {target}."


def _step(text: str) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    first = re.sub(r"(?i)^you (?:should|need to|can) ", "", sentences[0]).strip()
    out = f"Do this: {first}"
    if len(sentences) > 1:
        out += " " + sentences[1]
    return out


def _detail(text: str) -> str:
    return text


def shape_spoken(
    text: str,
    *,
    mode: str = "default",
    evidence: Any = None,
    tone: str = DEFAULT_TONE,
) -> str:
    """Shape assistant text for speech in the requested mode.

    ``tone`` is accepted for callers that carry a voice profile; the bundled
    personality is already relaxed UK and no other tone is currently defined.
    """
    del tone  # reserved for future voice profiles; no behavioural change today
    raw = sanitize_spoken(text)
    key = _MODE_ALIASES.get((mode or "default").strip().lower(), "default")

    if not raw:
        if key == "argue":
            return _argue("")
        return ""
    if key == "short":
        return _short_version(raw)
    if key in {"explain", "numbers"}:
        return _detail(raw)
    if key == "how":
        return _evidence_phrase(evidence)
    if key == "argue":
        return _argue(raw)
    if key == "step":
        return _step(raw)
    if key == "slow":
        return _chunk_for_slow(raw)
    if key == "repeat":
        return raw
    return _limit_sentences(raw, DEFAULT_VERBOSITY)
