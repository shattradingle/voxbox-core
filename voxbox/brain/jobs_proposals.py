"""Proposal reading/approval and snapshot comparison for jobs."""

from __future__ import annotations

import json
import re

from voxbox.brain.evidence import compare_snapshots, load_evidence, proposal_hash

# One constant statement per status set so no SQL is assembled at call time.
_PENDING_PROPOSAL_QUERY = """SELECT id,status,proposal,proposal_hash FROM jobs
    WHERE status IN ('needs_approval','approved') ORDER BY id DESC LIMIT 1"""
_WAITING_PROPOSAL_QUERY = """SELECT id,status,proposal,proposal_hash FROM jobs
    WHERE status IN ('needs_approval') ORDER BY id DESC LIMIT 1"""
_CLOSED_PROPOSAL_QUERY = """SELECT id,status,proposal,proposal_hash FROM jobs
    WHERE status IN ('approved','rejected') ORDER BY id DESC LIMIT 1"""
_ONE_PROPOSAL_QUERY = "SELECT id,status,proposal,proposal_hash FROM jobs WHERE id=?"


class JobsProposals:
    """Natural-language diff/proposal handling and source comparisons."""

    def _interpret(self, clean: str) -> str | None:
        if re.search(
            r"\bcompare\b.*\b(?:previous|last|earlier|yesterday|before|older)\b", clean, re.I
        ):
            number = re.search(r"\b(?:job\s*)?(\d+)\b", clean)
            return self._compare(int(number[1]) if number else None)
        if m := re.fullmatch(
            r"(?:show|read|give me) (?:me )?(?:the )?(?:exact )?"
            r"(?:diff|patch|proposal|changes)(?: for| of| on)?(?: job)? ?(\d+)?",
            clean,
            re.I,
        ):
            return self._show_proposal(int(m[1]) if m[1] else None)
        if m := re.fullmatch(
            r"(?:approve|accept)(?: (?:that|it|this|the (?:diff|proposal|change)))?"
            r"(?: job)? ?(\d+)?",
            clean,
            re.I,
        ):
            return self._approve(int(m[1]) if m[1] else None)
        if m := re.fullmatch(
            r"(?:reject|decline|discard)(?: (?:that|it|this|the (?:diff|proposal|change)))?"
            r"(?: job)? ?(\d+)?",
            clean,
            re.I,
        ):
            return self._reject(int(m[1]) if m[1] else None)
        return None

    def _proposal_row(self, number, query: str):
        if number is None:
            return self.db.execute(query).fetchone()
        return self.db.execute(_ONE_PROPOSAL_QUERY, (number,)).fetchone()

    def _show_proposal(self, number):
        row = self._proposal_row(number, _PENDING_PROPOSAL_QUERY)
        if not row:
            return "No proposal is waiting."
        number, status, proposal, digest = row
        if not proposal:
            return f"Job {number} has no stored proposal."
        self.db.execute("UPDATE jobs SET unread=0,delivered=1 WHERE id=?", (number,))
        return f"Proposal for job {number} ({status}, sha256 {digest[:12]}):\n{proposal}"

    def _approve(self, number):
        row = self._proposal_row(number, _WAITING_PROPOSAL_QUERY)
        if row is None:
            row = self._proposal_row(number, _CLOSED_PROPOSAL_QUERY)
            if row:
                return f"Job {row[0]} is {row[1]}."
            return "No proposal is waiting."
        number, _, proposal, digest = row
        if not proposal or proposal_hash(proposal) != digest:
            return "That proposal no longer matches its approval hash. Say show the diff."
        self.db.execute(
            "UPDATE jobs SET status='approved',updated=unixepoch() WHERE id=?", (number,)
        )
        return f"Job {number} approved. Nothing ran. Say show the diff for the exact changes."

    def _reject(self, number):
        row = self._proposal_row(number, _PENDING_PROPOSAL_QUERY)
        if not row:
            return "No proposal is waiting."
        number, status, _, _ = row
        if status == "rejected":
            return f"Job {number} was already rejected."
        self.db.execute(
            "UPDATE jobs SET status='rejected',updated=unixepoch() WHERE id=?", (number,)
        )
        return f"Job {number} rejected. Nothing will run."

    def _compare_row(self, number):
        if number is not None:
            return self.db.execute(
                "SELECT id,snapshot,evidence_json FROM jobs WHERE id=?", (number,)
            ).fetchone()
        return self.db.execute(
            "SELECT id,snapshot,evidence_json FROM jobs WHERE snapshot != '' ORDER BY id DESC LIMIT 1"
        ).fetchone()

    def _compare(self, number):
        row = self._compare_row(number)
        if not row:
            return "No source snapshot to compare yet."
        current_id, current_raw, current_evidence = row
        try:
            current = json.loads(current_raw)
        except (TypeError, ValueError):
            return "Job has no usable snapshot."
        if not isinstance(current, dict) or not current.get("project"):
            return "Job has no usable snapshot."
        project = current["project"]
        rows = self.db.execute(
            """SELECT id,snapshot,evidence_json FROM jobs
            WHERE id<? AND snapshot != '' ORDER BY id DESC""",
            (current_id,),
        ).fetchall()
        for candidate in rows:
            old_id, old_raw, old_evidence = candidate
            try:
                older = json.loads(old_raw)
            except (TypeError, ValueError):
                continue
            if isinstance(older, dict) and older.get("project") == project:
                break
        else:
            return "No earlier snapshot for this project to compare with."
        changes = compare_snapshots(
            older,
            current,
            load_evidence(old_evidence).get("sources") or [],
            load_evidence(current_evidence).get("sources") or [],
        )
        return self._format_changes(changes, old_id, older)

    @staticmethod
    def _format_changes(changes, old_id, older):
        parts = []
        for key, label in (("added", "added"), ("removed", "removed"), ("changed", "changed")):
            items = changes[key]
            if not items:
                continue
            refs = []
            for item in items[:6]:
                if key == "changed":
                    refs.append(
                        f"{item['ref']} (was {item['old_sha256'][:8]}, now {item['sha256'][:8]})"
                    )
                else:
                    refs.append(f"{item['ref']} ({item['sha256'][:8]})")
            more = f" and {len(items) - 6} more" if len(items) > 6 else ""
            parts.append(f"{label}: {', '.join(refs)}{more}")
        if not parts:
            return f"No changes since job {old_id} ({older.get('id', 'unknown')})."
        return f"Against job {old_id} ({older.get('id', 'unknown')}): " + "; ".join(parts) + "."
