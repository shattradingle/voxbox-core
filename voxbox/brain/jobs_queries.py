"""Spoken job commands: start, read, edit, list and summaries."""

from __future__ import annotations

import re

from voxbox.brain.evidence import load_evidence, source_line
from voxbox.brain.spoken_time import parse_spoken_number

_START = re.compile(
    r"^(?:work on|background task|prompt|run (?:a |this )?prompt|in the background|"
    r"start (?:a )?(?:job|task)|research in the background)\b[,: ]+(.+)",
    re.I | re.S,
)
_EDIT = re.compile(
    r"^(cancel|retry|read|status of|add to) (?:the |that |my )?(?:job|task)(?: (\d+))?[,: ]*(.*)$",
    re.I,
)


class JobsQueries:
    """Command handling and read-only reporting over the jobs table."""

    @staticmethod
    def _with_sources(text: str, evidence_json: str | None) -> str:
        line = source_line(load_evidence(evidence_json))
        if not line or line in text:
            return text
        return f"{text.rstrip()} {line}"

    def handle(self, text: str, request: str | None = None) -> str | None:
        clean = text.strip().rstrip("?.!")
        if (command := self._interpret(clean)) is not None:
            return command
        if m := _START.match(clean) or re.fullmatch(
            r"(.+?) in the background(?: and tell me when done)?", clean, re.I
        ):
            cur = self.db.execute(
                "INSERT OR IGNORE INTO jobs(request,prompt,status) VALUES(?,?,'queued')",
                (request or None, m[1][:6000]),
            )
            if not cur.rowcount:
                return "Already received that job."
            self._wake()
            return f"Job {cur.lastrowid} queued. I'll leave the result in your inbox."
        if re.fullmatch(
            r"what(?:'s| is) running|(?:list |show )?(?:my )?(?:jobs|tasks)|job status", clean, re.I
        ):
            rows = self.db.execute(
                "SELECT id,status,prompt FROM jobs ORDER BY status IN ('running','queued') DESC,id DESC LIMIT 4"
            )
            return ". ".join(f"Job {i}, {s}, {p[:48]}" for i, s, p in rows) or "No jobs yet."
        if re.fullmatch(
            r"what did i miss|read (?:my )?(?:last |latest )?(?:result|inbox)|job results",
            clean,
            re.I,
        ):
            return self._read(None)
        if m := _EDIT.match(clean):
            action, number, extra = m[1].lower(), m[2], m[3]
            if not number and extra and action != "add to":
                spoken = parse_spoken_number(extra)
                if spoken is not None and 0 < spoken < 1_000_000 and spoken == int(spoken):
                    number, extra = int(spoken), ""
            if number and len(str(number)) > 15:
                return "I can't find that job."
            return self._edit(action, int(number) if number else None, extra)
        return None

    def _read(self, number):
        row = self.db.execute(
            """SELECT id,status,result,evidence_json FROM jobs
            WHERE status IN ('done','failed','needs_approval','approved','rejected')
            AND (? IS NULL OR id=?) ORDER BY unread DESC,updated DESC,id DESC LIMIT 1""",
            (number, number),
        ).fetchone()
        if not row:
            return "No finished jobs yet."
        number, status, result, evidence_json = row
        self.db.execute("UPDATE jobs SET unread=0,delivered=1 WHERE id=?", (number,))
        if status == "needs_approval":
            return f"Job {number} needs approval. Say show the diff to read the proposal."
        if status == "approved":
            return f"Job {number} is approved. Say show the diff for the exact changes."
        if status == "rejected":
            return f"Job {number} was rejected."
        return f"Job {number}. {self._with_sources(result, evidence_json)}"

    def _edit(self, action, number, extra):
        if extra and action != "add to":
            return "Which job number?"
        if action == "cancel" and number is None:
            return self._cancel_single()
        return self._apply_edit(action, number, extra)

    def _cancel_single(self):
        active = self.db.execute(
            "SELECT id FROM jobs WHERE status IN ('running','queued') LIMIT 2"
        ).fetchall()
        if len(active) > 1:
            return "Which job number?"
        if not active:
            return "No jobs are running."
        return self._apply_edit("cancel", active[0][0], "")

    def _apply_edit(self, action, number, extra):
        row = self.db.execute(
            "SELECT id,status FROM jobs WHERE ? IS NULL OR id=? ORDER BY id DESC LIMIT 1",
            (number, number),
        ).fetchone()
        if not row:
            return "I can't find that job."
        number, status = row
        if action == "read":
            return self._read(number)
        if action == "add to" and extra:
            self.db.execute(
                """UPDATE jobs SET prompt=prompt||char(10)||?,status='queued',result='',
                delivered=0,unread=1,evidence_json='',snapshot='',snapshot_id='',verified=0,
                proposal='',proposal_hash='',updated=unixepoch() WHERE id=?""",
                (extra[:3000], number),
            )
            reply = f"Updated job {number}."
        elif action == "retry" and status in ("failed", "cancelled", "rejected"):
            self.db.execute(
                """UPDATE jobs SET status='queued',delivered=0,unread=1,result='',
                evidence_json='',snapshot='',snapshot_id='',verified=0,
                proposal='',proposal_hash='',updated=unixepoch() WHERE id=?""",
                (number,),
            )
            reply = f"Job {number} queued again."
        elif action == "cancel" and status in (
            "queued",
            "running",
            "needs_approval",
            "approved",
        ):
            self.db.execute("UPDATE jobs SET status='cancelled' WHERE id=?", (number,))
            reply = f"Job {number} cancelled."
        else:
            return f"Job {number} is {status}."
        if self.running == number and self.active:
            self.active.cancel()
        self._wake()
        return reply

    def situation_summary(self):
        """Compact counts for the personal world model; no prompts or results leak."""
        rows = self.db.execute(
            "SELECT status, prompt FROM jobs WHERE status IN ('queued','running','needs_approval')"
        ).fetchall()
        running = sum(1 for status, _ in rows if status in ('running', 'queued'))
        decisions = [str(prompt).splitlines()[0][:60] for status, prompt in rows if status == 'needs_approval']
        out = {}
        if running:
            out['running_agents'] = running
        if decisions:
            out['outstanding_decisions'] = decisions[:3]
        return out

    def latest(self):
        row = self.db.execute(
            """SELECT id,result,evidence_json FROM jobs WHERE status='done'
            ORDER BY updated DESC, id DESC LIMIT 1"""
        ).fetchone()
        if not row:
            return None
        return row[0], self._with_sources(row[1], row[2])

    def pending(self):
        rows = self.db.execute(
            """SELECT id,status,result,evidence_json FROM jobs
            WHERE delivered=0 AND status IN ('done','failed') ORDER BY id"""
        ).fetchall()
        return [(number, status, self._with_sources(result, evidence)) for number, status, result, evidence in rows]

    def delivered(self, number):
        self.db.execute("UPDATE jobs SET delivered=1 WHERE id=?", (number,))
