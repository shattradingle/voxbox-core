"""Deterministic signal extraction for the walking-prompt brief compiler.

Pure regexes and cue tables: filler removal, scratch/replacement corrections,
sentence classification, ambiguous-reference flags and completion detection.
"""

from __future__ import annotations

import re
from typing import Any

_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:um+|uh+|erm+|hmm+|okay|ok|so|right|well|yeah|anyway)[,.\s]+|like[,\s]+)+",
    re.IGNORECASE,
)
_INLINE_FILLER_RE = re.compile(
    r"\b(?:you know|i mean|sort of|kind of|basically|like,)\b[,]?\s*", re.IGNORECASE
)
_SCRATCH_RE = re.compile(
    r"^(?:scratch|ignore|drop|forget|never\s*mind|strike)\s+"
    r"(?:that\s+)?(?:last\s+)?(?:bit|part|sentence|line|one|thing)?$",
    re.IGNORECASE,
)
_PRIMARY_RE = re.compile(
    r"^(?:actually|no|wait|rather|hold\s+on)[,\s]+"
    r"(?:make|use|pick|go\s+with|take)\s+(?:the\s+)?"
    r"(?P<ord>first|second|third|fourth|1st|2nd|3rd|4th|\d+)\s+"
    r"(?P<noun>approach|option|idea|plan|version|one)"
    r"(?:\s+(?:the\s+)?(?:main|primary|default)(?:\s+one)?)?$",
    re.IGNORECASE,
)
_REPLACE_RE = re.compile(
    r"^(?:actually|no|wait|rather|i\s+mean)[,\s]+"
    r"(?:make|set|change|use)\s+(?:it|that|this)\s+(?:to\s+|into\s+)?(?P<body>.+)$",
    re.IGNORECASE,
)
_OBJECTIVE_RE = re.compile(
    r"\b(i\s+want|i\s+need|i'd\s+like|we\s+need|the\s+goal\s+is|"
    r"build|create|make|set\s+up|write|design|add)\b",
    re.IGNORECASE,
)
_CONSTRAINT_CUES = (
    "only", "must not", "mustn't", "without", "no more than", "at most",
    "at least", "budget", "within", "offline", "under £", "max ", "cannot",
    "can't", "never", "zero cost", "free",
)
_ACCEPTANCE_CUES = (
    "make sure", "verify", "test", "prove", "acceptance", "check that",
    "works when", "should return", "so that i can see", "confirm it",
)
_QUESTION_CUES = (
    "?", "not sure", "maybe", "should i", "do we", "what about",
    "whether", "unsure", "wondering", "which one",
)
_EXISTING_CUES = (
    "already", "currently", "right now", "we have", "is built", "existing",
    "is using", "i have a", "there is a",
)
_BACKGROUND_CUES = (
    "because", "the problem", "there's", "at the moment", "background",
    "context", "last time", "previously",
)
_REQUIREMENT_CUES = (
    "need", "should", "want", "make", "build", "add", "support", "allow",
    "keep", "run", "use", "must", "has to", "have to", "i'd like", "let it",
)
_UNIT_WORDS = frozenset(
    {
        "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days",
        "pound", "pounds", "quid", "percent", "file", "files", "line", "lines",
        "word", "words", "agent", "agents", "worker", "workers", "card", "cards",
        "gb", "mb", "kb", "ms", "tokens", "chars", "characters", "people",
        "times", "items", "steps", "tries", "attempts",
    }
)
_NUMBER_WORD_RE = re.compile(
    r"\b(?P<num>\d+(?:\.\d+)?|two|three|four|five|six|seven|eight|nine|ten|"
    r"dozen|couple|few|several)\b(?!\s*(?P<unit>" + "|".join(sorted(_UNIT_WORDS)) + r")\b)",
    re.IGNORECASE,
)
_DEICTIC_RE = re.compile(
    r"\b(?:that|this|the\s+other|the\s+second|the\s+first)\s+"
    r"(?:thing|one|stuff|project|place|approach|option|file|version)\b",
    re.IGNORECASE,
)
_NAME_RE = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b")
_COMPLETION_RE = re.compile(
    r"(?:save\s+and\s+run\s+(?:that|the)\s+prompt"
    r"|go\s+ahead\s+and\s+run(?:\s+(?:it|that))?"
    r"|run\s+(?:it|that|the\s+prompt)"
    r"|ship\s+it"
    r"|save\s+(?:that|the)\s+prompt"
    r"|do\s+it"
    r"|execute\s+it)",
    re.IGNORECASE,
)
_AFFIRM_RE = re.compile(
    r"^(?:yeah|yes|yep|yup|ok|okay|sure|correct|right|alright|go\s+ahead)"
    r"[\s.!]*$",
    re.IGNORECASE,
)
_RUN_RE = re.compile(
    r"\b(run|go\s+ahead|do\s+it|ship|save\s+and\s+run|start|execute|build)\b",
    re.IGNORECASE,
)

_GROUP_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("acceptance", _ACCEPTANCE_CUES),
    ("constraints", _CONSTRAINT_CUES),
    ("open_questions", _QUESTION_CUES),
    ("existing", _EXISTING_CUES),
    ("background", _BACKGROUND_CUES),
)
_GROUP_NAMES = (
    "background",
    "requirements",
    "constraints",
    "open_questions",
    "acceptance",
    "existing",
)


def _contains(text: str, cues: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(cue in low for cue in cues)


def strip_filler(text: str) -> str:
    out = _LEADING_FILLER_RE.sub("", text.strip())
    out = _INLINE_FILLER_RE.sub("", out)
    return re.sub(r"\s+", " ", out).strip(" ,")


def dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def detect_completion(text: str) -> str | None:
    """Return the explicit run/save phrase, or ``None``."""
    match = _COMPLETION_RE.search(str(text or ""))
    return match.group(0).lower() if match else None


def context_list(context: dict[str, Any], key: str) -> list[str]:
    value = context.get(key) or []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value if str(item).strip()]


def scope_for(text: str) -> str:
    low = text.lower()
    if any(cue in low for cue in ("test", "verify", "check", "prove")):
        return "verification"
    if any(cue in low for cue in ("research", "compare", "find out", "look up")):
        return "research"
    return "implementation"


def confirm_flags(sentences: list[str], projects: list[str]) -> list[dict[str, str]]:
    known = {project.lower() for project in projects}
    flags: list[dict[str, str]] = []
    for sentence in sentences:
        for match in _DEICTIC_RE.finditer(sentence):
            flags.append(
                {
                    "text": match.group(0),
                    "reason": "ambiguous reference",
                    "kind": "reference",
                }
            )
        for match in _NUMBER_WORD_RE.finditer(sentence):
            flags.append(
                {
                    "text": match.group("num"),
                    "reason": "number without a stated unit",
                    "kind": "number",
                }
            )
        for match in _NAME_RE.finditer(sentence):
            name = match.group(1)
            if name.lower() in known or name in {"I", "Okay", "Yes"}:
                continue
            flags.append(
                {
                    "text": name,
                    "reason": "name not in known context",
                    "kind": "name",
                }
            )
    seen: set[tuple[str, str]] = set()
    unique = []
    for flag in flags:
        key = (flag["text"].lower(), flag["kind"])
        if key not in seen:
            seen.add(key)
            unique.append(flag)
    return unique


def process_sentences(raw_sentences: list[str]) -> tuple[list[str], list[str]]:
    """Apply scratch/replacement corrections and filler removal."""
    kept: list[str] = []
    corrections: list[str] = []
    for raw in raw_sentences:
        sentence = strip_filler(raw)
        if not sentence:
            continue
        low = sentence.lower().strip(" .,!")
        if _SCRATCH_RE.match(low):
            if kept:
                corrections.append(f"dropped: {kept.pop()}")
            continue
        match = _PRIMARY_RE.match(low)
        if match:
            ordinal = match.group("ord").lower()
            noun = match.group("noun").lower()
            corrections.append(f"primary: {ordinal} {noun}")
            kept.append(f"use the {ordinal} {noun} as the main one")
            continue
        match = _REPLACE_RE.match(low)
        if match:
            replacement = match.group("body").strip(" .")
            if kept:
                corrections.append(f"replaced: {kept.pop()} -> {replacement}")
            kept.append(replacement)
            continue
        kept.append(sentence)
    return kept, corrections


def _group_for(sentence: str) -> str:
    for name, cues in _GROUP_CUES:
        if _contains(sentence, cues):
            return name
    return "requirements"


def classify(kept: list[str]) -> tuple[str, dict[str, list[str]]]:
    groups: dict[str, list[str]] = {name: [] for name in _GROUP_NAMES}
    objective = ""
    for sentence in kept:
        if not objective and _OBJECTIVE_RE.search(sentence.lower()):
            objective = sentence
            continue
        groups[_group_for(sentence)].append(sentence)
    if not objective:
        objective = kept[0]
    return objective, groups
