"""Silent inbox + interruption-budget engine.

Every proactive utterance must be earned: a notification is only spoken when it
is material, confident, actionable and allowed by the current context. Everything
else lands in a durable sqlite inbox (or nowhere at all) so it can be reviewed
later. Speaking itself is an explicit opt-in; until then the engine runs in
shadow mode and only records what it *would* have said.

Self-contained: no daemon wiring, no network, no new dependencies.
"""

from __future__ import annotations

from voxbox.brain.inbox_budget import InboxBudget
from voxbox.brain.inbox_items import InboxItems
from voxbox.brain.inbox_model import (
    DEFAULT_MAX_ITEMS,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_URGENCY,
    DEFAULT_SPEAK_SCORE,
    ActivePreferences,
    Decision,
    InboxItem,
    InterruptionContext,
    NotificationEvent,
    PreferenceChange,
)
from voxbox.brain.inbox_prefs import InboxPrefs
from voxbox.brain.inbox_shadow import InboxShadow
from voxbox.brain.inbox_store import InboxStore


class SilentInbox(
    InboxStore, InboxItems, InboxShadow, InboxPrefs, InboxBudget
):
    """Durable silent inbox plus interruption budget, shadow log and preferences."""


class InterruptionBudget:
    """Thin façade over a SilentInbox's budget so callers can depend on just this."""

    def __init__(self, inbox: SilentInbox) -> None:
        self.inbox = inbox

    def evaluate(
        self,
        event: NotificationEvent,
        context: InterruptionContext | None = None,
        *,
        now: float | None = None,
    ) -> Decision:
        return self.inbox.evaluate(event, context, now=now)


# Convenience aliases used by the roadmap / integration layer later on.
InboxEngine = SilentInbox


__all__ = [
    "ActivePreferences",
    "DEFAULT_MAX_ITEMS",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MIN_URGENCY",
    "DEFAULT_SPEAK_SCORE",
    "Decision",
    "InboxEngine",
    "InboxItem",
    "InterruptionBudget",
    "InterruptionContext",
    "NotificationEvent",
    "PreferenceChange",
    "SilentInbox",
]
