"""Delta streaming helpers for VoxboxDaemon turns."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from voxbox.brain.speech_gate import redact_secrets
from voxbox.daemon_playback import broadcast_control
from voxbox.protocol.bus import AbortSignal

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon


def _delta_streamer(
    daemon: VoxboxDaemon, turn_id: str, abort_sig: AbortSignal
) -> tuple[Any, list[asyncio.Task[Any]], list[str]]:
    tasks: list[asyncio.Task[Any]] = []
    chunks: list[str] = []
    opened = {"value": False}

    def on_delta(delta: str) -> None:
        if abort_sig.aborted or not delta:
            return
        safe_delta = redact_secrets(delta)[0]
        if not safe_delta:
            return
        if not opened["value"]:
            opened["value"] = True
            tasks.append(asyncio.create_task(broadcast_control(daemon, {"type": "reply_open", "turn_id": turn_id})))
        chunks.append(safe_delta)
        tasks.append(
            asyncio.create_task(
                broadcast_control(daemon, {"type": "reply_delta", "turn_id": turn_id, "text": safe_delta})
            )
        )

    return on_delta, tasks, chunks


__all__ = ["_delta_streamer"]
