"""Global keyboard hotkeys (kill switch exit, emergency pause, recenter, pause toggle)."""

from __future__ import annotations

import logging
from typing import Callable

from pynput import keyboard

logger = logging.getLogger(__name__)


class GlobalHotkeyManager:
    """Manages non-blocking global hotkeys via pynput GlobalHotKeys."""

    def __init__(
        self,
        kill_switch_combo: str,
        recenter_combo: str,
        pause_toggle_combo: str,
        on_kill_switch: Callable[[], None],
        on_recenter: Callable[[], None],
        on_toggle_pause: Callable[[], None],
        emergency_stop_combo: str | None = None,
        on_emergency_stop: Callable[[], None] | None = None,
    ) -> None:
        mapping: dict[str, Callable[[], None]] = {}
        if kill_switch_combo:
            mapping[kill_switch_combo] = on_kill_switch
        if recenter_combo:
            mapping[recenter_combo] = on_recenter
        if pause_toggle_combo:
            mapping[pause_toggle_combo] = on_toggle_pause
        if emergency_stop_combo and on_emergency_stop and emergency_stop_combo not in mapping:
            mapping[emergency_stop_combo] = on_emergency_stop

        self._mapping = mapping
        self._listener: keyboard.GlobalHotKeys | None = None

    def start(self) -> None:
        if self._listener is not None or not self._mapping:
            return
        try:
            self._listener = keyboard.GlobalHotKeys(self._mapping)
            self._listener.daemon = True
            self._listener.start()
            logger.info("Global hotkeys registered: %s", list(self._mapping.keys()))
        except Exception as exc:
            logger.warning("Could not start global hotkey listener: %s", exc)
            self._listener = None

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
