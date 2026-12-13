"""Compatibility alias re-exporting MultimodalArbiter & events (Phase 4 Section 5)."""

from handsfree.arbiter.engine import (
    ArbiterEvent,
    ArbiterHudState,
    ArbiterStats,
    MultimodalArbiter,
    PendingConfirmation,
)

__all__ = [
    "ArbiterEvent",
    "ArbiterHudState",
    "ArbiterStats",
    "MultimodalArbiter",
    "PendingConfirmation",
]
