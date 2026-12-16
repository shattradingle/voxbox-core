"""Shutdown helpers for VoxboxDaemon (keeps daemon orchestration inside deslop limits)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from voxbox.brain.vocabulary_live import close_vocabulary
from voxbox.daemon_types import ApprovalDecision

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon


async def _cancel_outbox(daemon: VoxboxDaemon) -> None:
    task = daemon._outbox_task
    if task:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _close_desk(daemon: VoxboxDaemon) -> None:
    await daemon.trigger_barge_in("daemon", reason="shutdown")
    if daemon.desk:
        await daemon.desk.close()
        daemon.desk = None
    daemon.vocabulary = close_vocabulary(daemon.vocabulary)
    livekit = daemon.components.livekit
    if livekit is not None and livekit.running:
        await livekit.stop()


def _resolve_approvals(daemon: VoxboxDaemon) -> None:
    for aid, fut in list(daemon._pending_approvals.items()):
        if not fut.done():
            fut.set_result(ApprovalDecision(approval_id=aid, approved=False, timed_out=True))
    daemon._pending_approvals.clear()


async def _close_components(daemon: VoxboxDaemon) -> None:
    if daemon.components.mcp_host is not None:
        await daemon.components.mcp_host.close()
    for name in ("stt", "tts"):
        close = getattr(getattr(daemon.components, name, None), "close", None)
        if callable(close):
            close()
    memory = daemon.components.memory
    if memory is not None and hasattr(memory, "close"):
        memory.close()
    close_gateway = getattr(daemon.gateway, "close", None)
    if callable(close_gateway):
        close_gateway()


async def shutdown_daemon(daemon: VoxboxDaemon) -> None:
    await _cancel_outbox(daemon)
    await _close_desk(daemon)
    _resolve_approvals(daemon)
    await _close_components(daemon)
