"""Background job drain loop and worker invocation."""

from __future__ import annotations

import asyncio
import inspect
import json

import httpx

from voxbox.brain.evidence import looks_like_proposal, proposal_hash
from voxbox.brain.speech_gate import redact_secrets


class JobsRunner:
    """Runs queued jobs one at a time and records evidence/proposals."""

    def _wake(self):
        if self.loop.done():
            self.loop = asyncio.create_task(self._drain())

    async def _evidence(self, prompt: str) -> dict:
        fn = getattr(self.worker, "evidence", None)
        if not callable(fn):
            return {}
        try:
            if inspect.iscoroutinefunction(fn):
                value = await asyncio.wait_for(fn(prompt), 20)
            else:
                value = await asyncio.wait_for(asyncio.to_thread(fn, prompt), 20)
        except (TimeoutError, OSError, ValueError, RuntimeError, TypeError, KeyError):
            return {}
        return value if isinstance(value, dict) else {}

    async def _drain(self):
        while row := self.db.execute(
            "SELECT id,prompt FROM jobs WHERE status='queued' ORDER BY id LIMIT 1"
        ).fetchone():
            self.running, prompt = row
            self.db.execute(
                "UPDATE jobs SET status='running',updated=unixepoch() WHERE id=?", (self.running,)
            )
            self.active = asyncio.create_task(self.worker(prompt))
            evidence = {}
            proposal = ""
            try:
                result = await asyncio.wait_for(self.active, 180)
                if not result.strip():
                    raise ValueError("empty result")
                result = redact_secrets(result)[0][:12000]
                evidence = await self._evidence(prompt)
                proposal = result if looks_like_proposal(result) else ""
                status = "needs_approval" if proposal else "done"
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
                continue
            except (
                TimeoutError,
                httpx.HTTPError,
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                TypeError,
            ):
                status, result = (
                    "failed",
                    "The local worker couldn't finish. Say retry job " + str(self.running) + ".",
                )
            finally:
                self.active = None
            sources = evidence.get("sources") or []
            snapshot = evidence.get("snapshot") if sources else None
            verified = int(status == "done" and bool(sources) and bool(evidence.get("verified")))
            self.db.execute(
                """UPDATE jobs SET status=?,result=?,evidence_json=?,snapshot=?,snapshot_id=?,
                verified=?,proposal=?,proposal_hash=?,updated=unixepoch()
                WHERE id=? AND status='running'""",
                (
                    status,
                    result,
                    json.dumps(evidence, sort_keys=True) if sources else "",
                    json.dumps(snapshot, sort_keys=True) if snapshot else "",
                    str(snapshot.get("id", "")) if snapshot else "",
                    verified,
                    proposal,
                    proposal_hash(proposal) if proposal else "",
                    self.running,
                ),
            )
        self.running = None

    async def idle(self):
        await asyncio.shield(self.loop)

    async def close(self):
        self.loop.cancel()
        await asyncio.gather(self.loop, return_exceptions=True)
        self.db.close()
