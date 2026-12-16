"""Turn metrics construction and handset broadcast helpers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from voxbox.daemon_factory import read_rss_mb
from voxbox.daemon_playback import broadcast_control
from voxbox.daemon_types import TurnMetrics
from voxbox.protocol.frames import MetricsFrame

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon


def build_turn_metrics(
    *,
    turn_id: str,
    vad_ms: float,
    stt_ms: float,
    llm_ttft_ms: float,
    tts_ttfa_ms: float,
    t_start: float,
) -> TurnMetrics:
    return TurnMetrics(
        turn_id=turn_id,
        vad_ms=vad_ms,
        stt_ms=stt_ms,
        llm_ttft_ms=llm_ttft_ms,
        tts_ttfa_ms=tts_ttfa_ms,
        total_ms=(time.perf_counter() - t_start) * 1000.0 + vad_ms + stt_ms,
        rss_mb=read_rss_mb(),
    )


async def announce_turn_metrics(daemon: VoxboxDaemon, metrics: TurnMetrics, turn_id: str) -> None:
    daemon.frame_bus.put_nowait(MetricsFrame(metrics=metrics.to_dict(), turn_id=turn_id))
    await broadcast_control(daemon, metrics.to_frame())
    await broadcast_control(daemon, {"type": "playback_done", "turn_id": turn_id})
    if not getattr(daemon, "_playback_active", False):
        await broadcast_control(daemon, {"type": "state", "state": "listening"})
