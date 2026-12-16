"""Tests for voxbox.protocol.frames and voxbox.protocol.bus."""

from __future__ import annotations

import asyncio
import time

import pytest

from voxbox_core.protocol.bus import AbortSignal, DashBus, FrameBus
from voxbox_core.protocol.frames import (
    CONTROL_PRIORITY,
    DATA_PRIORITY,
    SYSTEM_PRIORITY,
    ApprovalRequestFrame,
    AudioFrame,
    CancelFrame,
    CardFrame,
    EndFrame,
    InterruptionFrame,
    TextFrame,
    TranscriptFrame,
    TTSAudioFrame,
)


def test_frame_priorities_and_positional_card_contract() -> None:
    assert SYSTEM_PRIORITY == 10
    assert CONTROL_PRIORITY == 5
    assert DATA_PRIORITY == 1

    assert InterruptionFrame().priority == SYSTEM_PRIORITY
    assert CancelFrame().priority == SYSTEM_PRIORITY
    assert EndFrame().priority == SYSTEM_PRIORITY

    card = CardFrame(
        "card-1",
        "route",
        "Walk to Station",
        "14 minutes walking",
        {"eta_min": 14},
        [{"id": "open_map", "label": "Open Map"}],
    )
    assert card.priority == CONTROL_PRIORITY
    assert card.id == "card-1"
    assert card.kind == "route"
    assert card.title == "Walk to Station"
    assert card.summary == "14 minutes walking"
    assert card.payload == {"eta_min": 14}
    assert card.actions == [{"id": "open_map", "label": "Open Map"}]
    as_dict = card.to_dict()
    assert as_dict["type"] == "CardFrame"
    assert as_dict["id"] == "card-1"

    approval = ApprovalRequestFrame(
        "appr-1", "safe_shell", "Run git status", "deadbeef", time.time() + 60.0
    )
    assert approval.priority == CONTROL_PRIORITY

    assert AudioFrame(b"\x00\x01").priority == DATA_PRIORITY
    assert TranscriptFrame("hello").priority == DATA_PRIORITY
    assert TextFrame("hi").priority == DATA_PRIORITY
    assert TTSAudioFrame(b"\x00\x01").priority == DATA_PRIORITY


@pytest.mark.asyncio
async def test_frame_bus_priority_and_fifo_ordering() -> None:
    bus = FrameBus()
    await bus.put(AudioFrame(b"a1"))
    await bus.put(TextFrame("t1"))
    await bus.put(CardFrame("c1", "info", "T", "S", {}, []))
    await bus.put(EndFrame(reason="eof"))
    await bus.put(TranscriptFrame("tr1"))

    got = [await bus.get() for _ in range(5)]
    assert isinstance(got[0], EndFrame)
    assert isinstance(got[1], CardFrame)
    assert isinstance(got[2], AudioFrame)
    assert isinstance(got[3], TextFrame)
    assert isinstance(got[4], TranscriptFrame)


@pytest.mark.asyncio
async def test_interruption_flushes_lower_priority_preserving_end_and_cancel() -> None:
    bus = FrameBus()
    await bus.put(AudioFrame(b"pcm1"))
    await bus.put(TextFrame("reply chunk 1"))
    await bus.put(TTSAudioFrame(b"tts1"))
    await bus.put(CardFrame("c1", "note", "N", "S", {}, []))
    await bus.put(EndFrame(reason="stream_end"))
    await bus.put(CancelFrame(reason="shutdown"))

    flushed = await bus.put(InterruptionFrame(reason="user_barge_in", spoken_prefix="I have set"))
    assert flushed == 4
    assert bus.abort_signal.aborted is True

    bus2 = FrameBus()
    await bus2.put(TextFrame("pending"))
    await bus2.put(InterruptionFrame(reason="user_barge_in", spoken_prefix="I have set"))
    assert bus2.abort_signal.aborted is True
    assert bus2.abort_signal.reason == "user_barge_in"

    remaining = []
    while not bus.empty():
        remaining.append(bus.get_nowait())
    types = [type(f) for f in remaining]
    assert EndFrame in types
    assert CancelFrame in types
    assert InterruptionFrame in types
    assert len(remaining) == 3
    for f in remaining:
        assert f.priority == SYSTEM_PRIORITY


@pytest.mark.asyncio
async def test_abort_signal_propagation_under_10ms_and_any_composition() -> None:
    bus = FrameBus()
    secondary = AbortSignal()
    combined = AbortSignal.any(bus.abort_signal, secondary)

    woke_at: list[float] = []

    async def waiter() -> None:
        await combined.wait()
        woke_at.append(time.perf_counter())

    task = asyncio.create_task(waiter())
    await asyncio.sleep(0)

    t0 = time.perf_counter()
    await bus.put(InterruptionFrame(reason="barge_in"))
    await asyncio.wait_for(task, timeout=0.1)
    elapsed_ms = (woke_at[0] - t0) * 1000.0

    assert combined.aborted is True
    assert combined.is_set() is True
    assert combined.reason == "barge_in"
    assert elapsed_ms < 10.0, f"Abort propagation too slow: {elapsed_ms:.2f} ms"
    combined.close()

    next_sig = bus.reset_turn()
    assert next_sig.aborted is False
    assert bus.abort_signal is next_sig


@pytest.mark.asyncio
async def test_dash_bus_nonblocking_broadcast_and_slow_subscriber_isolation() -> None:
    dash = DashBus(history_size=5)
    async with dash.subscribe(max_queue=2) as slow_sub, dash.subscribe(max_queue=16) as fast_sub:
        t0 = time.perf_counter()
        for idx in range(6):
            card = CardFrame(f"c-{idx}", "status", f"Title {idx}", f"Summary {idx}", {"i": idx}, [])
            delivered = dash.publish(card)
            assert delivered == 2
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 20.0

        fast_cards = [await asyncio.wait_for(fast_sub.get(), timeout=0.1) for _ in range(6)]
        assert [c.id for c in fast_cards] == [f"c-{i}" for i in range(6)]

        slow_cards = [await asyncio.wait_for(slow_sub.get(), timeout=0.1) for _ in range(2)]
        assert [c.id for c in slow_cards] == ["c-4", "c-5"]
        assert dash.dropped_count == 4

    assert [c.id for c in dash.recent(3)] == ["c-3", "c-4", "c-5"]
