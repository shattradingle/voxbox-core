"""Local command handling for the voice desk: control phrases, preferences, drafts."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from voxbox.brain import language
from voxbox.brain.world import anything_before_i_go, have_i_got_time, what_now


class DeskControls:
    """Answers deterministic local control phrases without a brain round-trip."""

    def _local_control(self, text, command):
        if command in {
            "flag that interaction",
            "flag this interaction",
            "that was wrong",
            "that was wrong flag that interaction",
            "flag that",
        }:
            turn_id = self.diagnostics.flag_last()
            return f"Flagged {turn_id} for review." if turn_id else "No recent interaction to flag."
        if command in {
            "what have you learned",
            "what are your preferences",
            "what do you know about my preferences",
            "how should you interrupt me",
        }:
            return self.inbox.describe_preferences()
        if (pref := self._preference(text)) is not None:
            return pref
        if (rewritten := language.rewrite_correction(text)) is not None:
            written = self.organizer.handle(rewritten)
            if written is not None:
                return written
        if command in {"send the result to my desktop", "save result to desktop", "send it to my desktop"}:
            return self._desktop()
        if command in ("tell me when to leave", "remind me when to leave", "set a leave reminder"):
            return self._leave_reply()
        if command == "stop talking":
            return ""
        if command in {"what did i miss", "read my inbox", "what's in my inbox", "what have i missed"}:
            return self._missed()
        return self._extra_control(command)

    def _extra_control(self, command):
        if command in {"what were we talking about", "resume our conversation", "where were we"}:
            return self._resume_reply()
        if command in {"forget this conversation", "clear this conversation", "start a new conversation"}:
            self.threads.clear("current")
            self.threads.update(
                "current",
                title="Conversation",
                state="",
                decisions=[],
                unresolved_questions=[],
                last_result="",
                next_action="",
            )
            return "Conversation cleared."
        if match := re.fullmatch(
            r"(?:have|do) i (?:got|have) time(?: for)? (\d+)\s*(?:minutes?|mins?|min)?", command
        ):
            return have_i_got_time(self._world.situation(), int(match.group(1)))
        if command in {"anything i should know before i go", "anything to know before i go", "anything i should know"}:
            return anything_before_i_go(self._world.situation())
        if command in {"what should i do now", "what now"}:
            return what_now(self._world.situation())
        if command in {"what's my situation", "what do you know about right now", "where am i at"}:
            return self._world.context_line()
        return None

    def _preference(self, text):
        command = text.lower().strip().rstrip(".!")
        kind = None
        if command in {"less of that", "less of it", "that's too much", "tone it down", "quieter"}:
            recent = self.inbox.list_all(limit=1)
            if recent:
                kind = recent[0].kind
        change = self.inbox.apply_preference(text, kind=kind)
        if not change.applied and command in {"less of that", "less of it"}:
            change = self.inbox.apply_preference("less often")
        return change.description if change.applied else None

    def _leave_reply(self):
        when = self.trips.reminder()
        if not when:
            return "I need a confirmed future leave time first."
        self.trips.leave_at = None
        return self.organizer.handle(when)

    def _missed(self):
        jobs_reply = self.jobs.handle("what did i miss") or "No finished jobs yet."
        summary = self.inbox.summary()
        parts = []
        if jobs_reply != "No finished jobs yet.":
            parts.append(jobs_reply)
        if summary != "Nothing while you were away.":
            parts.append(summary)
        return " ".join(parts) if parts else "Nothing while you were away."

    def _run_draft(self, draft, request):
        if not draft:
            return "The draft is empty."
        if len(draft) > 6000:
            return "That draft is too long. Save it or split it before running."
        self._save_draft_brief(draft)
        reply = self.jobs.handle("prompt: " + draft, request)
        self.organizer.handle("save dictation")
        return reply

    def _desktop(self):
        result = self.jobs.latest()
        if result is None:
            return "No finished result yet."
        number, text = result
        folder = Path(os.getenv("VOXBOX_DESKTOP", Path.home() / "Desktop"))
        try:
            folder.mkdir(mode=0o700, exist_ok=True)
            path = folder / f"Voice job {number} {time.time_ns()}.md"
            with path.open("x", encoding="utf-8") as f:
                path.chmod(0o600)
                f.write(text + "\n")
        except OSError:
            return "I couldn't save the result on your desktop."
        return f"Saved job {number} to your desktop."
