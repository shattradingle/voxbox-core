"""Inbox data model: events, decisions, items and resolved preferences."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

DEFAULT_MAX_ITEMS = 200
DEFAULT_MIN_CONFIDENCE = 0.7
DEFAULT_MIN_URGENCY = 0.0
DEFAULT_SPEAK_SCORE = 0.55

# reason -> (speak, inbox_only)
REASON_OUTCOMES: dict[str, tuple[bool, bool]] = {
    "expired": (False, False),
    "already_delivered": (False, False),
    "duplicate": (False, False),
    "muted": (False, False),
    "quiet_mode": (False, True),
    "not_worth_an_interruption": (False, False),
    "silent_inbox": (False, True),
    "low_confidence": (False, True),
    "queued_non_urgent": (False, True),
    "no_material_change": (False, False),
    "below_urgency_threshold": (False, True),
    "headphones_untrusted": (False, True),
    "in_call": (False, True),
    "quiet_hours": (False, True),
    "watch_disabled": (False, True),
    "attention_unavailable": (False, True),
    "too_disruptive": (False, True),
    "low_value": (False, True),
    "earned_interruption": (True, False),
}

IGNORE_KINDS = {"notification", "generic", "generic_notification", "social", "marketing"}
INBOX_KINDS = {
    "background_job",
    "background_coding_complete",
    "coding_agent_complete",
    "job_complete",
    "agent_result",
    "build_complete",
}
QUEUE_KINDS = {"agent_decision", "reminder", "deadline", "schedule_change", "email", "message"}
MATERIAL_KINDS = {"weather", "transit", "traffic", "calendar"}
IMMEDIATE_KINDS = {"navigation", "wrong_turn", "safety", "emergency", "hazard", "task_failure"}
SAFETY_KINDS = frozenset({"safety", "emergency", "hazard"})

# Kinds that may speak even when the change itself looks routine, because acting
# late is worse than a short interruption.
ALWAYS_MATERIAL_KINDS = IMMEDIATE_KINDS | SAFETY_KINDS


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


@dataclass(slots=True)
class InboxItem:
    """One durable, silent notification."""

    id: str
    kind: str
    title: str
    body: str = ""
    priority: float = 0.0
    source: str = ""
    evidence: str = ""
    topic: str = ""
    created_at: float = 0.0
    expires_at: float | None = None
    read_at: float | None = None
    spoken_at: float | None = None
    dedupe_key: str = ""

    @property
    def unread(self) -> bool:
        return self.read_at is None


@dataclass(slots=True)
class NotificationEvent:
    """A candidate proactive alert handed to the interruption budget."""

    kind: str = "notification"
    urgency: float = 0.0
    importance: float = 0.0
    confidence: float = 1.0
    actionability: float = 0.0
    disruption: float = 0.0
    material_change: bool = False
    already_known: bool = False
    dismissed: bool = False
    expires_at: float | None = None
    source: str = ""
    topic: str = ""
    title: str = ""
    body: str = ""
    evidence: str = ""
    dedupe_key: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def key(self) -> str:
        if self.dedupe_key:
            return self.dedupe_key
        raw = f"{self.kind}|{self.topic}|{self.title}|{self.source}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"{self.kind}:{digest}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "urgency": self.urgency,
            "importance": self.importance,
            "confidence": self.confidence,
            "actionability": self.actionability,
            "disruption": self.disruption,
            "material_change": self.material_change,
            "already_known": self.already_known,
            "dismissed": self.dismissed,
            "expires_at": self.expires_at,
            "source": self.source,
            "topic": self.topic,
            "title": self.title,
            "body": self.body,
            "evidence": self.evidence,
            "dedupe_key": self.dedupe_key,
            "meta": self.meta,
        }


@dataclass(slots=True)
class InterruptionContext:
    """Everything the budget needs to know about the current moment."""

    headphones_trusted: bool = True
    in_call: bool = False
    music_playing: bool = False
    quiet_hours: bool = False
    attention_available: bool = True
    watch_enabled: bool = True
    preferences: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Decision:
    """Outcome of one interruption-budget evaluation."""

    speak: bool
    inbox_only: bool
    reason: str
    item_id: str | None = None
    log_id: int | None = None


@dataclass(slots=True)
class PreferenceChange:
    """Result of parsing and persisting a natural-language preference."""

    applied: bool
    key: str = ""
    description: str = ""
    expires_at: float | None = None


@dataclass(slots=True)
class ActivePreferences:
    """Concrete thresholds and mutes resolved from the preferences table."""

    muted_kinds: dict[str, float | None] = field(default_factory=dict)
    muted_topics: dict[str, float | None] = field(default_factory=dict)
    min_urgency: float = DEFAULT_MIN_URGENCY
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    quiet_until: float | None = None
    frequency: dict[str, float] = field(default_factory=dict)

    def mute_active(self, expires_at: float | None, now: float) -> bool:
        return expires_at is None or expires_at > now
