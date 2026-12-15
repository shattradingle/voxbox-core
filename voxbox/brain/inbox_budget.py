"""Interruption budget: decide whether an event may speak or only queue."""

from __future__ import annotations

from voxbox.brain.inbox_model import (
    ALWAYS_MATERIAL_KINDS,
    DEFAULT_SPEAK_SCORE,
    IGNORE_KINDS,
    IMMEDIATE_KINDS,
    INBOX_KINDS,
    MATERIAL_KINDS,
    QUEUE_KINDS,
    REASON_OUTCOMES,
    SAFETY_KINDS,
    ActivePreferences,
    Decision,
    InterruptionContext,
    NotificationEvent,
    clamp,
)


def speak_score(event: NotificationEvent) -> float:
    raw = (
        0.40 * clamp(event.urgency)
        + 0.25 * clamp(event.importance)
        + 0.20 * clamp(event.confidence)
        + 0.15 * clamp(event.actionability)
    )
    return raw * (1.0 - 0.6 * clamp(event.disruption))


class InboxBudget:
    """Checks, context gates and the final speak/inbox-only decision."""

    def evaluate(
        self,
        event: NotificationEvent,
        context: InterruptionContext | None = None,
        *,
        now: float | None = None,
    ) -> Decision:
        """Decide whether an event may interrupt; record it in the shadow log."""
        self._ensure_open()
        stamp = self._now() if now is None else float(now)
        ctx = context or InterruptionContext()
        prefs = self._load_preferences(stamp)
        reason = (
            self._precheck(event, prefs, stamp)
            or self._policy_check(event, prefs)
            or self._context_check(event, ctx)
            or "earned_interruption"
        )
        speak, inbox_only = REASON_OUTCOMES[reason]
        return self._finish(event, speak, inbox_only, reason, stamp)

    def _precheck(
        self, event: NotificationEvent, prefs: ActivePreferences, stamp: float
    ) -> str | None:
        safety = event.kind.lower() in SAFETY_KINDS
        if event.expires_at is not None and event.expires_at <= stamp:
            return "expired"
        if event.already_known or event.dismissed:
            return "already_delivered"
        if self._seen_key(event.key()):
            return "duplicate"
        if self._muted(event, prefs, stamp):
            return "muted"
        if prefs.quiet_until is not None and prefs.quiet_until > stamp and not safety:
            return "quiet_mode"
        return None

    @staticmethod
    def _policy_check(event: NotificationEvent, prefs: ActivePreferences) -> str | None:
        policy = InboxBudget._policy(event, prefs)
        if policy == "ignore":
            return "not_worth_an_interruption"
        if policy == "inbox":
            return "silent_inbox"
        if clamp(event.confidence) < prefs.min_confidence:
            return "low_confidence"
        if policy == "queue":
            return "queued_non_urgent"
        if not event.material_change and event.kind.lower() not in ALWAYS_MATERIAL_KINDS:
            return "no_material_change"
        if clamp(event.urgency) < prefs.min_urgency:
            return "below_urgency_threshold"
        return None

    @staticmethod
    def _context_check(event: NotificationEvent, ctx: InterruptionContext) -> str | None:
        safety = event.kind.lower() in SAFETY_KINDS
        urgency = clamp(event.urgency)
        if not ctx.headphones_trusted:
            return "headphones_untrusted"
        if ctx.in_call:
            return "in_call"
        if ctx.quiet_hours and not safety:
            return "quiet_hours"
        if not ctx.watch_enabled and not safety:
            return "watch_disabled"
        if not ctx.attention_available and not safety and urgency < 0.9:
            return "attention_unavailable"
        if clamp(event.disruption) > 0.7 and not safety and urgency < 0.9:
            return "too_disruptive"
        if speak_score(event) < DEFAULT_SPEAK_SCORE:
            return "low_value"
        return None

    def _finish(
        self,
        event: NotificationEvent,
        speak: bool,
        inbox_only: bool,
        reason: str,
        stamp: float,
    ) -> Decision:
        decision = Decision(speak=speak, inbox_only=inbox_only, reason=reason)
        decision.log_id = self._log_decision(event, decision, stamp)
        if not (speak or inbox_only):
            return decision
        fallback = reason if inbox_only else event.kind
        decision.item_id = self.add(
            event.kind,
            event.title or fallback.replace("_", " "),
            event.body,
            priority=max(event.urgency, event.importance),
            source=event.source,
            evidence=event.evidence,
            topic=event.topic,
            expires_at=event.expires_at,
            dedupe_key=event.key(),
            now=stamp,
        )
        if speak and decision.item_id and self.speaking_enabled:
            self.mark_spoken(decision.item_id, stamp)
        return decision

    @staticmethod
    def _muted(event: NotificationEvent, prefs: ActivePreferences, now: float) -> bool:
        kind = event.kind.lower()
        if kind in prefs.muted_kinds and prefs.mute_active(prefs.muted_kinds[kind], now):
            return True
        topic = (event.topic or "").strip().lower()
        for muted_topic, expires in prefs.muted_topics.items():
            if expires is not None and expires <= now:
                continue
            if muted_topic and (muted_topic == topic or muted_topic in topic):
                return True
        return False

    @staticmethod
    def _policy(event: NotificationEvent, prefs: ActivePreferences) -> str:
        kind = event.kind.lower()
        if kind in prefs.frequency:
            # Lower frequency: only genuinely urgent items get through.
            return "speak" if clamp(event.urgency) >= 0.9 else "queue"
        if kind in IGNORE_KINDS:
            return "ignore"
        if kind in INBOX_KINDS:
            return "inbox"
        if kind in IMMEDIATE_KINDS:
            if kind == "task_failure" and clamp(event.actionability) < 0.5:
                return "queue"
            return "speak"
        if kind == "weather" or kind in MATERIAL_KINDS:
            if not event.material_change:
                return "ignore"
            return "speak" if clamp(event.urgency) >= 0.5 else "inbox"
        if kind == "deadline":
            return "speak" if clamp(event.urgency) >= 0.8 else "queue"
        if kind in QUEUE_KINDS:
            return "speak" if clamp(event.urgency) >= 0.85 else "queue"
        return "speak" if event.material_change else "ignore"
