"""Orchestrates the silent virtual walk phases."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from bench.walk_scenarios_a import (
    phase_active_journey,
    phase_branch_choices,
    phase_call_gate,
    phase_handshake_and_jobs,
    phase_release_job,
)
from bench.walk_scenarios_b import (
    phase_clock_and_llm,
    phase_duplicate_and_offline_job,
    phase_offline_reminder,
    phase_restart,
    phase_retry_and_mid_reply,
)


async def run_scenario(walk: Any) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="voxbox-walk-") as td:
        walk.data_dir = Path(td)
        await walk.start_daemon()
        try:
            await walk.connect()
            assert walk.daemon is not None and walk.daemon.desk is not None
            await phase_handshake_and_jobs(walk)
            await phase_branch_choices(walk)
            await phase_call_gate(walk)
            await phase_release_job(walk)
            await phase_active_journey(walk)
            await phase_clock_and_llm(walk)
            await phase_retry_and_mid_reply(walk)
            await phase_offline_reminder(walk)
            match2 = await phase_duplicate_and_offline_job(walk)
            await phase_restart(walk, match2)
            await walk.disconnect()
        finally:
            await walk.disconnect()
            await walk.stop_daemon()
    return walk.summary()
