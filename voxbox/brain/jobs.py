"""Durable, single-owner jobs. Only read-only work may be replayed after restart."""

from __future__ import annotations

from voxbox.brain.jobs_proposals import JobsProposals
from voxbox.brain.jobs_queries import JobsQueries
from voxbox.brain.jobs_runner import JobsRunner
from voxbox.brain.jobs_store import JobsStore
from voxbox.brain.jobs_worker import ReviewWorker


class Jobs(JobsStore, JobsRunner, JobsQueries, JobsProposals):
    """Persistent background jobs: queue, run, report, approve or reject."""

    _READ_STATUSES = ("done", "failed", "needs_approval", "approved", "rejected")
    _PROPOSAL_STATUSES = ("needs_approval", "approved", "rejected")


__all__ = ["Jobs", "ReviewWorker"]
