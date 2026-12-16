"""Deliver a completed brain reply to sessions and persist local continuity."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from voxbox.brain.speech_gate import redact_secrets
from voxbox.daemon_playback import broadcast_control, publish_card
from voxbox.daemon_turn_context import gate_reply, is_forget_command, persist_exchange

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon


async def deliver_reply(
    daemon: VoxboxDaemon,
    transcript: str,
    raw_reply: Any,
    is_local: bool,
    turn_id: str,
    *,
    streamed: bool = False,
) -> str:
    reply_text = redact_secrets(str(getattr(raw_reply, "text", raw_reply)))[0]
    full_candidate = getattr(raw_reply, "full_text", None)
    context_text = redact_secrets(str(full_candidate or reply_text))[0]
    reply_cards: list[dict[str, Any]] = list(getattr(raw_reply, "cards", []) or [])
    persist_exchange(daemon, transcript, context_text, is_local)
    spoken_text, gated_cards = gate_reply(daemon, reply_text, transcript)
    if not streamed:
        await broadcast_control(daemon, {"type": "reply_open", "turn_id": turn_id})
        await broadcast_control(daemon, {"type": "reply_delta", "turn_id": turn_id, "text": reply_text})
    await broadcast_control(daemon, {"type": "say", "turn_id": turn_id, "text": spoken_text})
    for card in [*reply_cards, *gated_cards]:
        await publish_card(daemon, card)
    if not is_forget_command(transcript) and context_text:
        daemon._history.append({"role": "user", "content": transcript})
        daemon._history.append({"role": "assistant", "content": context_text})
        del daemon._history[:-10]
    if daemon.desk and spoken_text:
        daemon.components.brain.router.tier0.remember_reply(spoken=spoken_text, full_text=context_text)
    if daemon.desk:
        daemon.desk.persist_state()
    daemon._last_spoken = spoken_text
    return spoken_text
