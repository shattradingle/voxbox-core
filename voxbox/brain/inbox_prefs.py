"""Natural-language interruption preferences: parse, persist and describe."""

from __future__ import annotations

import json
import re
from typing import Any

from voxbox.brain.inbox_model import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_URGENCY,
    ActivePreferences,
    PreferenceChange,
    clamp,
)
from voxbox.brain.inbox_phrases import (
    GLOBAL_QUIET_RE,
    LESS_OFTEN_RE,
    LESS_OF_THAT_RE,
    MUTE_FOR_RE,
    ONLY_IF_RE,
    STOP_TOPIC_RE,
    UNMUTE_RE,
    URGENT_WORDS,
    parse_duration,
    redact,
)


class InboxPrefs:
    """Thresholds, mutes and quiet mode stated in plain English."""

    def _load_preferences(self, now: float) -> ActivePreferences:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM preferences WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            )
            rows = self._conn.execute(
                "SELECT key, value_json, expires_at FROM preferences"
            ).fetchall()
        prefs = ActivePreferences()
        for row in rows:
            key = str(row["key"])
            expires = None if row["expires_at"] is None else float(row["expires_at"])
            data = json.loads(str(row["value_json"]) or "{}")
            if key.startswith("mute_kind:"):
                prefs.muted_kinds[key.split(":", 1)[1]] = expires
                continue
            if key.startswith("mute_topic:"):
                prefs.muted_topics[key.split(":", 1)[1]] = expires
                continue
            if key == "threshold:min_urgency":
                prefs.min_urgency = float(data.get("value", DEFAULT_MIN_URGENCY))
                continue
            if key == "threshold:min_confidence":
                prefs.min_confidence = float(data.get("value", DEFAULT_MIN_CONFIDENCE))
                continue
            if key.startswith("rate:"):
                prefs.frequency[key.split(":", 1)[1]] = float(data.get("hours", 4.0))
                continue
            if key == "global_quiet":
                prefs.quiet_until = expires
        return prefs

    def _put_preference(
        self,
        key: str,
        value: dict[str, Any],
        description: str,
        now: float,
        expires_at: float | None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO preferences("
                "key, value_json, description, created_at, expires_at"
                ") VALUES (?, ?, ?, ?, ?)",
                (key, json.dumps(value, default=str), description, now, expires_at),
            )

    def apply_preference(
        self,
        text: str,
        now: float | None = None,
        *,
        kind: str | None = None,
        topic: str | None = None,
    ) -> PreferenceChange:
        """Parse a simple English preference command and persist it."""
        self._ensure_open()
        stamp = self._now() if now is None else float(now)
        command = re.sub(r"\s+", " ", text.strip().rstrip(".!"))
        if not command:
            return PreferenceChange(False)
        parsers = (
            self._pref_only_if,
            self._pref_mute_for,
            self._pref_global_quiet,
            self._pref_less_of_that,
            self._pref_less_often,
            self._pref_stop_topic,
            self._pref_unmute,
        )
        for parser in parsers:
            change = parser(command, stamp, kind, topic)
            if change is not None:
                return change
        return PreferenceChange(False)

    def _pref_only_if(
        self, command: str, stamp: float, kind: str | None, topic: str | None
    ) -> PreferenceChange | None:
        _ = (kind, topic)
        match = ONLY_IF_RE.match(command)
        if not match:
            return None
        what = match.group("what").strip().lower()
        threshold = 0.8
        for word, value in URGENT_WORDS.items():
            if word in what:
                threshold = max(threshold, value)
                break
        key = "threshold:min_urgency"
        self._put_preference(
            key,
            {"value": threshold, "text": command},
            f"only interrupt when urgency >= {threshold:.2f}",
            stamp,
            None,
        )
        return PreferenceChange(True, key, f"only interrupt for urgency >= {threshold:.2f}", None)

    def _pref_mute_for(
        self, command: str, stamp: float, kind: str | None, topic: str | None
    ) -> PreferenceChange | None:
        _ = (kind, topic)
        match = MUTE_FOR_RE.match(command)
        if not match:
            return None
        target = match.group("kind").strip().lower()
        duration = parse_duration(match.group("dur"))
        expires = None if duration is None else stamp + duration
        if target in {"everything", "all", "alerts", "notifications"}:
            key = "global_quiet"
            description = "quiet for a while"
        else:
            key = f"mute_kind:{target}"
            description = f"muted {target}"
        self._put_preference(key, {"text": command}, description, stamp, expires)
        return PreferenceChange(True, key, description, expires)

    def _pref_global_quiet(
        self, command: str, stamp: float, kind: str | None, topic: str | None
    ) -> PreferenceChange | None:
        _ = (kind, topic)
        match = GLOBAL_QUIET_RE.match(command)
        if not match:
            return None
        duration = parse_duration(match.group("dur") or "")
        expires = None if duration is None else stamp + duration
        self._put_preference("global_quiet", {"text": command}, "quiet mode", stamp, expires)
        return PreferenceChange(True, "global_quiet", "quiet mode", expires)

    def _pref_less_of_that(
        self, command: str, stamp: float, kind: str | None, topic: str | None
    ) -> PreferenceChange | None:
        _ = topic
        match = LESS_OF_THAT_RE.match(command)
        if not match:
            return None
        target = (match.group("kind") or kind or "").strip().lower()
        if not target:
            return None
        expires = stamp + 2 * 3600
        key = f"mute_kind:{target}"
        self._put_preference(
            key, {"text": command}, f"less {target} for 2 hours", stamp, expires
        )
        return PreferenceChange(True, key, f"less {target} for 2 hours", expires)

    def _pref_less_often(
        self, command: str, stamp: float, kind: str | None, topic: str | None
    ) -> PreferenceChange | None:
        _ = (kind, topic)
        if not LESS_OFTEN_RE.match(command):
            return None
        key = "threshold:min_urgency"
        current = self._load_preferences(stamp).min_urgency
        bumped = clamp(max(current, 0.6) + 0.1)
        self._put_preference(
            key, {"value": bumped}, f"only interrupt when urgency >= {bumped:.2f}", stamp, None
        )
        return PreferenceChange(True, key, f"less often (urgency >= {bumped:.2f})", None)

    def _pref_stop_topic(
        self, command: str, stamp: float, kind: str | None, topic: str | None
    ) -> PreferenceChange | None:
        _ = kind
        match = STOP_TOPIC_RE.match(command)
        if not match:
            return None
        target = (match.group("topic") or topic or "").strip().lower()
        if not target:
            return None
        key = f"mute_topic:{target}"
        self._put_preference(key, {"text": command}, f"never mention {target}", stamp, None)
        return PreferenceChange(True, key, f"never mention {target}", None)

    def _pref_unmute(
        self, command: str, stamp: float, kind: str | None, topic: str | None
    ) -> PreferenceChange | None:
        _ = (stamp, kind, topic)
        match = UNMUTE_RE.match(command)
        if not match:
            return None
        target = (match.group("kind") or "").strip().lower()
        with self._lock, self._conn:
            if not target or target in {"everything", "all"}:
                self._conn.execute("DELETE FROM preferences")
                return PreferenceChange(True, "*", "all preferences cleared", None)
            if target in {"quiet", "quiet mode", "do not disturb"}:
                self._conn.execute("DELETE FROM preferences WHERE key = 'global_quiet'")
                return PreferenceChange(True, "global_quiet", "quiet mode cleared", None)
            key = f"mute_kind:{target}"
            self._conn.execute(
                "DELETE FROM preferences WHERE key = ? OR key = ?",
                (key, f"mute_topic:{target}"),
            )
        return PreferenceChange(True, key, f"{target} unmuted", None)

    def describe_preferences(self, now: float | None = None) -> str:
        self._ensure_open()
        stamp = self._now() if now is None else float(now)
        prefs = self._load_preferences(stamp)
        lines: list[str] = []
        if prefs.quiet_until is not None:
            minutes = max(1, int(round((prefs.quiet_until - stamp) / 60)))
            lines.append(f"Quiet for another {minutes} minutes.")
        if prefs.muted_kinds:
            kinds = ", ".join(sorted(prefs.muted_kinds))
            lines.append(f"Not speaking about: {kinds}.")
        if prefs.muted_topics:
            topics = ", ".join(sorted(prefs.muted_topics))
            lines.append(f"Never mentioning: {topics}.")
        if prefs.min_urgency > DEFAULT_MIN_URGENCY:
            lines.append(f"Only interrupting at urgency {prefs.min_urgency:.2f} or above.")
        if prefs.min_confidence < DEFAULT_MIN_CONFIDENCE:
            lines.append(f"Confidence bar lowered to {prefs.min_confidence:.2f}.")
        if prefs.frequency:
            kinds = ", ".join(sorted(prefs.frequency))
            lines.append(f"Lower frequency for: {kinds}.")
        if not lines:
            return "No preferences saved. Normal interruption rules apply."
        return redact(" ".join(lines))
