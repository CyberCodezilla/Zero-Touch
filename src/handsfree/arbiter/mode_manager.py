"""Thread-safe 5-mode FSM and safe drag cleanup manager (FR-4.1, FR-4.2)."""

from __future__ import annotations

import threading
from typing import Callable

from handsfree.arbiter.state import MODE_GATING_MATRIX, ModeCapabilities, OperatingMode


class ModeManager:
    """Single source of truth for OperatingMode transitions with safe DRAG exit guarantees."""

    def __init__(self, initial_mode: OperatingMode = OperatingMode.POINT) -> None:
        self._lock = threading.RLock()
        self._mode: OperatingMode = initial_mode
        self._paused_by_face_loss: bool = False

    @property
    def mode(self) -> OperatingMode:
        with self._lock:
            return self._mode

    @property
    def capabilities(self) -> ModeCapabilities:
        with self._lock:
            return MODE_GATING_MATRIX[self._mode]

    @property
    def paused_by_face_loss(self) -> bool:
        with self._lock:
            return self._paused_by_face_loss

    def transition_to(
        self,
        target: OperatingMode,
        on_exit_drag: Callable[[], None] | None = None,
        on_exit_dictation: Callable[[], None] | None = None,
        paused_by_face_loss: bool = False,
    ) -> OperatingMode:
        """Transition safely, guaranteeing drag mouse_up and dictation cleanup when leaving."""
        exit_drag = False
        exit_dict = False
        with self._lock:
            prev = self._mode
            if prev == OperatingMode.DRAG and target != OperatingMode.DRAG:
                exit_drag = True
            if prev == OperatingMode.DICTATION and target != OperatingMode.DICTATION:
                exit_dict = True
            self._mode = target
            self._paused_by_face_loss = paused_by_face_loss if target == OperatingMode.PAUSED else False

        if exit_drag and on_exit_drag is not None:
            on_exit_drag()
        if exit_dict and on_exit_dictation is not None:
            on_exit_dictation()
        return target


__all__ = ["ModeManager", "OperatingMode", "ModeCapabilities", "MODE_GATING_MATRIX"]
