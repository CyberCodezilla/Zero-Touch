"""Operating modes and deterministic Mode Gating Matrix (PRD Section 5)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class OperatingMode(str, Enum):
    PAUSED = "PAUSED"
    HELD = "HELD"
    POINT = "POINT"
    SCROLL = "SCROLL"
    DRAG = "DRAG"
    DICTATION = "DICTATION"


@dataclass(frozen=True, slots=True)
class ModeCapabilities:
    head_pointer: bool
    head_scroll: bool
    cursor_frozen: bool
    eye_brow_policy: str  # "none", "wake_only", "all", "exit_only", "release_only"
    mouth_policy: str  # "none", "all_vad_gated", "exit_only", "hold_release"
    voice_policy: str  # "wake_only", "hold_only", "all", "drop_only", "exit_only"
    dictation_active: bool


MODE_GATING_MATRIX: dict[OperatingMode, ModeCapabilities] = {
    OperatingMode.PAUSED: ModeCapabilities(
        head_pointer=False,
        head_scroll=False,
        cursor_frozen=True,
        eye_brow_policy="wake_only",
        mouth_policy="none",
        voice_policy="wake_only",
        dictation_active=False,
    ),
    OperatingMode.HELD: ModeCapabilities(
        head_pointer=False,
        head_scroll=False,
        cursor_frozen=True,
        eye_brow_policy="wake_only",
        mouth_policy="none",
        voice_policy="hold_only",
        dictation_active=False,
    ),
    OperatingMode.POINT: ModeCapabilities(
        head_pointer=True,
        head_scroll=False,
        cursor_frozen=False,
        eye_brow_policy="all",
        mouth_policy="all_vad_gated",
        voice_policy="all",
        dictation_active=False,
    ),
    OperatingMode.SCROLL: ModeCapabilities(
        head_pointer=False,
        head_scroll=True,
        cursor_frozen=True,
        eye_brow_policy="exit_only",
        mouth_policy="exit_only",
        voice_policy="all",
        dictation_active=False,
    ),
    OperatingMode.DRAG: ModeCapabilities(
        head_pointer=True,
        head_scroll=False,
        cursor_frozen=False,
        eye_brow_policy="release_only",
        mouth_policy="hold_release",
        voice_policy="drop_only",
        dictation_active=False,
    ),
    OperatingMode.DICTATION: ModeCapabilities(
        head_pointer=False,
        head_scroll=False,
        cursor_frozen=True,
        eye_brow_policy="none",
        mouth_policy="none",
        voice_policy="exit_only",
        dictation_active=True,
    ),
}
