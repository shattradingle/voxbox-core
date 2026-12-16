"""Voice-desk mixin for walking-prompt briefs over live dictation."""

from __future__ import annotations

import logging
import re
import sqlite3

from voxbox.brain.brief import compile_brief, read_back

logger = logging.getLogger(__name__)
_ERRORS = (sqlite3.Error, OSError, RuntimeError, ValueError)

_DRAFT_READ_RE = re.compile(
    r"^(?:read\s+back\s+(?:the\s+|my\s+)?(?:brief|goal|prompt|plan)|"
    r"what(?:'s|\s+is)\s+(?:the\s+|my\s+)?(?:brief|goal)(?:\s+so\s+far)?)$",
    re.I,
)
_DRAFT_SAVE_RE = re.compile(
    r"^(?:save|store|keep)\s+(?:the\s+|this\s+|my\s+)?(?:brief|goal|prompt)"
    r"(?:\s+as\s+(?P<title>.+))?$",
    re.I,
)
_SAVED_READ_RE = re.compile(
    r"^(?:read\s+back\s+(?:the\s+|my\s+)?(?:(?:last|latest|saved)\s+)?(?:brief|prompt|goal)|"
    r"what\s+(?:was|is)\s+(?:the\s+|my\s+)?(?:(?:last|latest|saved)\s+)?(?:brief|prompt|goal))$",
    re.I,
)
_SAVED_FORGET_RE = re.compile(
    r"^(?:forget|delete)\s+(?:the\s+|my\s+)?(?:(?:last|latest|saved)\s+)?brief$", re.I
)


class DeskBrief:
    """Compiles dictated speech into persistent briefs and reads them back."""

    def _brief_command(self, text, command, *, draft):
        del text
        try:
            if draft is not None:
                return self._draft_brief_command(command, draft)
            if _SAVED_READ_RE.match(command):
                row = self.briefs.latest()
                if row is None:
                    return "No saved brief yet."
                return row["spoken"] or row["objective"] or "Nothing to run yet."
            if _SAVED_FORGET_RE.match(command):
                row = self.briefs.latest()
                if row is None:
                    return "No saved brief to forget."
                self.briefs.forget(row["id"])
                return "Forgot the last brief."
        except _ERRORS as exc:
            logger.debug("Brief command skipped: %s", exc)
        return None

    def _draft_brief_command(self, command, draft):
        if _DRAFT_READ_RE.match(command):
            if not draft.strip():
                return "The draft is empty."
            return read_back(compile_brief(draft, self._brief_context()))
        match = _DRAFT_SAVE_RE.match(command)
        if match is None:
            return None
        if not draft.strip():
            return "The draft is empty."
        title = self._save_draft_brief(draft, title=(match.group("title") or "").strip(" .!?"))
        if title is None:
            return "I couldn't save the brief."
        self.organizer.handle("save dictation")
        return f"Saved brief '{title}'."

    def _save_draft_brief(self, draft, *, title=""):
        try:
            brief = compile_brief(draft, self._brief_context(), save_transcript=True)
            clean_title = title or self._brief_title(brief, draft)
            self.briefs.save(brief, title=clean_title)
            return clean_title
        except _ERRORS as exc:
            logger.debug("Brief save skipped: %s", exc)
            return None

    def _brief_context(self):
        try:
            terms = self.vocabulary.export().get("terms", [])
        except _ERRORS:
            return {}
        projects = [
            str(item["term"])
            for item in terms
            if item.get("kind") == "project" and item.get("term")
        ]
        return {"projects": projects[:200]} if projects else {}

    @staticmethod
    def _brief_title(brief, draft):
        objective = " ".join(brief.objective.split())[:60].strip(" .!?")
        if objective:
            return objective
        words = draft.split()[:8]
        return " ".join(words).strip(" .!?")[:60] or "Walking brief"
