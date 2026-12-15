"""Voice memory commands with provenance, forget and untrusted-fact isolation."""

from __future__ import annotations

import datetime as dt
import re

_REMEMBER_RE = re.compile(
    r"^remember\s+(?:this(?:\s+fact)?|fact)\s*[:,]?\s*(.+)$",
    re.I,
)
_FORGET_RE = re.compile(
    r"^forget\s+(?:that\s+|what\s+i\s+said\s+about\s+|what\s+i\s+told\s+you\s+about\s+|my\s+)(.+)$",
    re.I,
)
_LOOKUP_RE = re.compile(
    r"^(?:(?:what|which)\s+do\s+you\s+remember\s+about|"
    r"where\s+did\s+you\s+learn(?:\s+about)?|"
    r"why\s+do\s+you\s+know\s+about|provenance\s+of)\s+(.+)$",
    re.I,
)
_PROTECTED_RE = re.compile(
    r"^(?:the\s+)?(?:word|name|place|person|correction|last\s+brief|latest\s+brief|brief)\b",
    re.I,
)


def _saved_date(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, tz=dt.UTC).strftime("%Y-%m-%d")


class DeskMemory:
    """Editable owner memory commands; refuses unsafe facts and shows provenance."""

    def _memory_control(self, text: str) -> str | None:
        memory = getattr(self, "memory", None)
        if memory is None:
            return None
        if match := _REMEMBER_RE.match(text.strip()):
            return self._remember_fact(memory, match.group(1).strip(), text)
        if match := _FORGET_RE.match(text.strip()):
            if _PROTECTED_RE.match(match.group(1).strip()):
                return None
            return self._forget_fact(memory, match.group(1).strip())
        if match := _LOOKUP_RE.match(text.strip()):
            return self._memory_lookup(memory, match.group(1).strip())
        return None

    def _remember_fact(self, memory, fact_text: str, original: str) -> str:
        if not fact_text:
            return "What should I remember?"
        if _PROTECTED_RE.match(fact_text):
            return None
        fact = memory.write_fact(
            fact_text,
            source="voice",
            category="fact",
            metadata={"transcript": original, "entry": "voice_memory_command"},
        )
        if fact.quarantined:
            return "I didn't save that because it looked unsafe."
        return f"Remembered: {fact.text} (source: {fact.source})"

    def _forget_fact(self, memory, query: str) -> str:
        hits = memory.search(query, limit=3)
        if not hits:
            return "I don't have that in memory."
        target = hits[0]
        if not memory.delete_fact(target.fact_id):
            return "I couldn't forget that."
        return f"Forgot: {target.text}"

    def _memory_lookup(self, memory, topic: str) -> str:
        hits = memory.search(topic, limit=3)
        if not hits:
            return f"I don't have anything about {topic}."
        lines = [
            f"{hit.text} (source: {hit.source}, trust: {hit.trust}, saved {_saved_date(hit.created_ts)})"
            for hit in hits[:2]
        ]
        return "; ".join(lines)


__all__ = ["DeskMemory"]
