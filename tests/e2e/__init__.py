"""E2E test suite markers and threshold contracts for voxbox."""
from __future__ import annotations

E2E_MARKERS: tuple[str, ...] = (
    "e2e_tier1",
    "e2e_tier2",
    "e2e_tier3",
    "e2e_tier4",
    "e2e_self_test",
)

TIER_THRESHOLDS: dict[str, int] = {
    "1": 115,
    "2": 115,
    "3": 23,
    "4": 12,
}

__all__ = ["E2E_MARKERS", "TIER_THRESHOLDS"]
