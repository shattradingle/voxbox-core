"""Voice-desk mixin for private vocabulary lookup, learning and forgetting."""

from __future__ import annotations

import logging
import re
import sqlite3

from voxbox.brain.vocabulary_store import clean

logger = logging.getLogger(__name__)
_ERRORS = (sqlite3.Error, OSError, RuntimeError, ValueError)

_LEARN_RE = re.compile(
    r"^(?:learn|remember)\s+(?:correction\s*[,:]?\s+|(?:the\s+|a\s+)?(?:word|name|place|person)\s+)"
    r"(?P<heard>.+?)\s+(?:as|means|->|is\s+spelled)\s+(?P<meant>.+)$",
    re.I,
)
_CALL_RE = re.compile(r"^what\s+do\s+you\s+call\s+(?P<word>.+)$", re.I)
_FORGET_WORD_RE = re.compile(
    r"^(?:forget|remove)\s+(?:the\s+|my\s+)?(?:word|name|place|person)\s+(?P<word>.+)$",
    re.I,
)
_LIST_RE = re.compile(
    r"^(?:what'?s\s+in\s+my\s+vocabulary|list\s+my\s+vocabulary|"
    r"what\s+words\s+do\s+you\s+know)$",
    re.I,
)


class DeskVocabulary:
    """Deterministic local commands over the private speech vocabulary."""

    def _vocab_control(self, text, command):
        del command
        raw = str(text or "").strip()
        try:
            if match := _LEARN_RE.match(raw):
                return self._vocab_learn(match)
            if match := _CALL_RE.match(raw):
                return self._vocab_call(match.group("word"))
            if match := _FORGET_WORD_RE.match(raw):
                return self._vocab_forget(match.group("word"))
            if _LIST_RE.match(raw.lower().strip(" .!?")):
                return self._vocab_list()
        except _ERRORS as exc:
            logger.debug("Vocabulary command skipped: %s", exc)
        return None

    def _vocab_learn(self, match):
        heard = clean(match.group("heard")).strip(" .!?")
        meant = clean(match.group("meant")).strip(" .!?")
        if not heard or not meant:
            return None
        if heard.casefold() == meant.casefold():
            return "Those are already the same word."
        confidence = self.vocabulary.learn_correction(heard, meant)
        if confidence >= 1.0:
            return f"Got it. I'll use '{meant}' when I hear '{heard}'."
        threshold = max(1, int(getattr(self.vocabulary, "confidence_threshold", 3)))
        evidence = round(confidence * threshold)
        remaining = max(1, threshold - evidence)
        return (
            f"Noted '{heard}' means '{meant}'. "
            f"I'll need to hear it {remaining} more time(s) before I use it."
        )

    def _vocab_call(self, word):
        target = clean(word).strip(" .!?")
        info = self.vocabulary.lookup(target)
        if info is None:
            return None
        kind = "word" if info["kind"] == "term" else info["kind"]
        return f"'{target}' is your {kind}: '{info['term']}'."

    def _vocab_forget(self, word):
        target = clean(word).strip(" .!?")
        if not target:
            return None
        removed = self.vocabulary.forget(target)
        if removed:
            return f"Forgot '{target}' from your vocabulary."
        return f"'{target}' wasn't in your vocabulary."

    def _vocab_list(self):
        dump = self.vocabulary.export()
        terms = dump.get("terms", [])
        aliases = dump.get("aliases", [])
        return f"Your vocabulary has {len(terms)} terms and {len(aliases)} aliases."
