"""Client playback, interruption, and delivery of turn events."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
import time
from typing import TYPE_CHECKING, Any

from voxbox.daemon_types import ApprovalDecision
from voxbox.protocol.frames import (
    ApprovalRequestFrame,
    ApprovalResponseFrame,
    CardFrame,
    InterruptionFrame,
)
from voxbox.protocol.transport_ws import StreamDirection

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon

logger = logging.getLogger(__name__)

BARGE_IN_MIN_FRAMES = 3
BARGE_IN_MIN_MS = 120.0
PLAYBACK_TIMEOUT_GRACE_S = 0.5
ONSET_BUFFER_MS = 300


def _session_dict(daemon: VoxboxDaemon, attr: str) -> dict[str, Any]:
    mapping = getattr(daemon, attr, None)
    if mapping is None:
        mapping = {}
        setattr(daemon, attr, mapping)
    return mapping


def _trim_lead_in(buf: bytearray, sample_rate: int) -> None:
    del buf[: -(sample_rate * 2 * ONSET_BUFFER_MS // 1000)]


def _reset_barge_in_gate(daemon: VoxboxDaemon, session_id: str | None = None) -> None:
    frames = _session_dict(daemon, "_barge_in_frames")
    ms = _session_dict(daemon, "_barge_in_ms")
    if session_id is None:
        frames.clear()
        ms.clear()
    else:
        frames.pop(session_id, None)
        ms.pop(session_id, None)


def _call_echo_hook(daemon: VoxboxDaemon, method_name: str, *args: Any) -> None:
    hook = getattr(daemon.components.echo_gate, method_name, None)
    if callable(hook):
        hook(*args)


def _cancel_playback_timeout(daemon: VoxboxDaemon) -> asyncio.Task[None] | None:
    task: asyncio.Task[None] | None = getattr(daemon, "_playback_timeout_task", None)
    daemon._playback_timeout_task = None
    if task is not None and not task.done() and task is not asyncio.current_task():
        task.cancel()
        return task
    return None


def _clear_playback_state(daemon: VoxboxDaemon, *, notify_echo: bool) -> None:
    was_active = bool(getattr(daemon, "_playback_active", False))
    daemon._playback_active = False
    daemon._playback_streaming = False
    daemon._playback_turn_id = ""
    daemon._playback_session_id = ""
    _cancel_playback_timeout(daemon)
    if notify_echo and was_active:
        _call_echo_hook(daemon, "mark_playback_end")


async def _playback_timeout_worker(
    daemon: VoxboxDaemon, session_id: str, turn_id: str, timeout_s: float
) -> None:
    await asyncio.sleep(timeout_s)
    await finish_playback(daemon, session_id, turn_id)


def _schedule_playback_timeout(
    daemon: VoxboxDaemon, session_id: str, turn_id: str, timeout_s: float
) -> None:
    _cancel_playback_timeout(daemon)
    task = asyncio.create_task(_playback_timeout_worker(daemon, session_id, turn_id, timeout_s))
    daemon._playback_timeout_task = task

    def _on_timeout_done(done_task: asyncio.Task[None]) -> None:
        if getattr(daemon, "_playback_timeout_task", None) is done_task:
            daemon._playback_timeout_task = None
        if not done_task.cancelled():
            exc = done_task.exception()
            if exc is not None:
                logger.warning("Playback timeout task failed for turn %s: %s", turn_id, exc)

    task.add_done_callback(_on_timeout_done)


async def broadcast_control(daemon: VoxboxDaemon, payload: dict[str, Any]) -> None:
    await daemon.gateway.broadcast_json(payload)
    if daemon.components.livekit is not None and daemon.components.livekit.running:
        await daemon.components.livekit.send_control_out(payload)


async def broadcast_audio(daemon: VoxboxDaemon, pcm: bytes, sample_rate: int = 16000) -> None:
    await daemon.gateway.broadcast_audio(
        pcm, sample_rate=sample_rate, direction=StreamDirection.SERVER_PCM
    )
    if daemon.components.livekit is not None and daemon.components.livekit.running:
        await daemon.components.livekit.send_audio_out(pcm, sample_rate=sample_rate)


async def publish_card(daemon: VoxboxDaemon, card: dict[str, Any]) -> CardFrame:
    """Publish a rich CardFrame via DashBus and broadcast to connected clients."""
    frame = CardFrame(
        id=str(card.get("id") or f"card-{secrets.token_hex(4)}"),
        kind=str(card.get("kind", "info")),
        title=str(card.get("title", "")),
        summary=str(card.get("summary", "")),
        payload=dict(card.get("payload", {})),
        actions=list(card.get("actions", [])),
        turn_id=daemon._current_turn_id or None,
    )
    daemon.dash_bus.publish(frame)
    await broadcast_control(
        daemon,
        {
            "type": "card",
            "id": frame.id,
            "kind": frame.kind,
            "title": frame.title,
            "summary": frame.summary,
            "payload": frame.payload,
            "actions": frame.actions,
        },
    )
    return frame


async def request_approval(
    daemon: VoxboxDaemon,
    approval_id: str,
    tool: str,
    summary: str,
    sha256: str = "",
    timeout_s: float = 60.0,
) -> ApprovalDecision:
    """Emit an ApprovalRequestFrame to FrameBus + clients and await approve/deny."""
    fut: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()
    daemon._pending_approvals[approval_id] = fut
    expires_at = time.time() + timeout_s
    daemon.frame_bus.put_nowait(
        ApprovalRequestFrame(
            id=approval_id,
            tool_name=tool,
            summary=summary,
            token_hash=sha256,
            expires_at=expires_at,
            turn_id=daemon._current_turn_id or None,
        )
    )
    await broadcast_control(
        daemon,
        {
            "type": "approval_request",
            "approval_id": approval_id,
            "tool": tool,
            "summary": summary,
            "sha256": sha256,
            "expires_at": int(expires_at),
        },
    )
    try:
        return await asyncio.wait_for(fut, timeout=timeout_s)
    except TimeoutError:
        return ApprovalDecision(approval_id=approval_id, approved=False, timed_out=True)
    finally:
        daemon._pending_approvals.pop(approval_id, None)


async def resolve_approval(
    daemon: VoxboxDaemon,
    _session_id: str,
    approval_id: str,
    approved: bool,
    token: str | None = None,
) -> bool:
    """Resolve a pending approval_request from Web HUD or Android."""
    fut = daemon._pending_approvals.pop(approval_id, None)
    if fut is None or fut.done():
        return False
    daemon.frame_bus.put_nowait(
        ApprovalResponseFrame(
            id=approval_id,
            approved=approved,
            token_hash=token or "",
            turn_id=daemon._current_turn_id or None,
        )
    )
    fut.set_result(ApprovalDecision(approval_id=approval_id, approved=approved, token=token))
    await broadcast_control(
        daemon,
        {"type": "approval_response", "approval_id": approval_id, "approved": approved, "resolved": True},
    )
    return True


async def finish_playback(daemon: VoxboxDaemon, session_id: str, turn_id: str) -> bool:
    """Complete active playback on client playback_done ack or timeout, guarding against stale acks."""
    if not getattr(daemon, "_playback_active", False):
        return False
    active_sid = getattr(daemon, "_playback_session_id", "")
    if active_sid and session_id and session_id != active_sid:
        return False
    active_turn = getattr(daemon, "_playback_turn_id", "")
    if turn_id:
        if turn_id != active_turn:
            return False
    elif getattr(daemon, "_playback_streaming", False):
        return False

    _clear_playback_state(daemon, notify_echo=True)
    _reset_barge_in_gate(daemon, session_id or None)
    await broadcast_control(daemon, {"type": "state", "state": "listening"})
    return True


def _reset_audio_if_idle(daemon: VoxboxDaemon) -> None:
    if not daemon.gateway.active_session_ids:
        for component in (daemon.components.frontend, daemon.components.echo_gate):
            reset = getattr(component, "reset", None)
            if callable(reset):
                reset()


async def cleanup_session(daemon: VoxboxDaemon, session_id: str) -> None:
    """Cancel background tasks and clear per-session buffers when a client disconnects."""
    daemon._audio_buffers.pop(session_id, None)
    daemon._speech_started.pop(session_id, None)
    daemon._silence_ms.pop(session_id, None)
    _reset_barge_in_gate(daemon, session_id)

    _session_dict(daemon, "_recognition_locks").pop(session_id, None)
    stt_tasks = _session_dict(daemon, "_stt_tasks").pop(session_id, None) or set()
    to_await: list[asyncio.Task[None]] = []
    cur = asyncio.current_task()
    for task in stt_tasks:
        if not task.done() and task is not cur:
            task.cancel()
            to_await.append(task)

    playback_sid = getattr(daemon, "_playback_session_id", "")
    if playback_sid == session_id or (not playback_sid and not daemon.gateway.active_session_ids):
        timeout_task = getattr(daemon, "_playback_timeout_task", None)
        _clear_playback_state(daemon, notify_echo=True)
        if timeout_task is not None and not timeout_task.done() and timeout_task is not cur:
            to_await.append(timeout_task)

    turn_sid = getattr(daemon, "_active_turn_session_id", "")
    if turn_sid == session_id or (not turn_sid and not daemon.gateway.active_session_ids):
        daemon._abort_signal.abort("session_closed")
        turn_task = daemon._active_turn_task
        if turn_task is not None and not turn_task.done() and turn_task is not cur:
            turn_task.cancel()
            to_await.append(turn_task)
        daemon._active_turn_session_id = ""

    _reset_audio_if_idle(daemon)
    for task in to_await:
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def trigger_barge_in(daemon: VoxboxDaemon, session_id: str, reason: str = "barge_in") -> int:
    """Push InterruptionFrame (SYSTEM_PRIORITY=10), fire AbortSignal (<10 ms), flush playback."""
    daemon._last_barge_in_reason = reason
    _clear_playback_state(daemon, notify_echo=True)
    _reset_barge_in_gate(daemon, None if reason == "shutdown" else session_id)
    if reason == "shutdown":
        stt_map = _session_dict(daemon, "_stt_tasks")
        for tasks in list(stt_map.values()):
            for stt_task in list(tasks):
                if not stt_task.done():
                    stt_task.cancel()
        stt_map.clear()
    flushed = daemon.frame_bus.put_nowait(
        InterruptionFrame(
            reason=reason,
            spoken_prefix=daemon._last_spoken,
            turn_id=daemon._current_turn_id or None,
        )
    )
    daemon._abort_signal.abort(reason)
    task = daemon._active_turn_task
    if task is not None and not task.done():
        task.cancel()
    await broadcast_control(
        daemon, {"type": "barge_in", "reason": reason, "turn_id": daemon._current_turn_id}
    )
    await broadcast_control(daemon, {"type": "state", "state": "listening"})
    return flushed


def _schedule_playback_fallback(
    daemon: VoxboxDaemon,
    *,
    session_id: str,
    turn_id: str,
    total_pcm_bytes: int,
    sample_rate: int,
    stream_elapsed_s: float,
) -> None:
    if getattr(daemon, "_playback_turn_id", "") != turn_id:
        return
    audio_duration_s = total_pcm_bytes / max(1, sample_rate * 2)
    remaining_s = max(0.0, audio_duration_s - stream_elapsed_s)
    grace_s = float(getattr(daemon, "_playback_timeout_grace_s", PLAYBACK_TIMEOUT_GRACE_S))
    _schedule_playback_timeout(
        daemon,
        session_id=session_id,
        turn_id=turn_id,
        timeout_s=max(0.05, remaining_s + grace_s),
    )
