"""Seeded silent virtual walk regression (offline loopback only)."""

from __future__ import annotations

import asyncio

from bench.virtual_walk import run_virtual_walk


def test_silent_virtual_walk_passes_without_live_evidence() -> None:
    summary = asyncio.run(run_virtual_walk())
    assert summary["checks_failed"] == 0, summary["failures"]
    assert summary["checks_total"] >= 70
    assert summary["requests"] >= 30
    assert summary["duplicates"] == 0
    assert summary["lost_tasks"] == 0
    assert summary["route_errors"] == 0
    assert summary["wrong_actions"] == 0
    assert summary["live_evidence"] is False
