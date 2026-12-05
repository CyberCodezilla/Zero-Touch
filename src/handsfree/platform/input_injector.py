"""OS input injection layer wrapping pynput with safe drag tracking and allowlisted app launching."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from typing import Protocol

from pynput import keyboard, mouse

logger = logging.getLogger(__name__)


class InputBackend(Protocol):
    """Protocol for deterministic unit testing of actions without touching real OS cursor."""

    def get_cursor_pos(self) -> tuple[int, int]: ...
    def move_to(self, x: int, y: int) -> None: ...
    def click(self, button: str = "left", count: int = 1) -> None: ...
    def mouse_down(self, button: str = "left") -> None: ...
    def mouse_up(self, button: str = "left") -> None: ...
    def scroll(self, dx: int = 0, dy: int = 0) -> None: ...
    def press_key(self, key_name: str) -> None: ...
    def hotkey(self, keys: list[str]) -> None: ...
    def type_text(self, text: str) -> None: ...
    def launch_app(self, target_cmd: list[str]) -> bool: ...
    def release_all(self) -> None: ...


_SPECIAL_KEYS: dict[str, keyboard.Key | str] = {
    "ctrl": keyboard.Key.ctrl_l,
    "control": keyboard.Key.ctrl_l,
    "alt": keyboard.Key.alt_l,
    "shift": keyboard.Key.shift_l,
    "win": keyboard.Key.cmd,
    "super": keyboard.Key.cmd,
    "enter": keyboard.Key.enter,
    "return": keyboard.Key.enter,
    "esc": keyboard.Key.esc,
    "escape": keyboard.Key.esc,
    "tab": keyboard.Key.tab,
    "space": keyboard.Key.space,
    "backspace": keyboard.Key.backspace,
    "delete": keyboard.Key.delete,
    "del": keyboard.Key.delete,
    "up": keyboard.Key.up,
    "down": keyboard.Key.down,
    "left": keyboard.Key.left,
    "right": keyboard.Key.right,
    "home": keyboard.Key.home,
    "end": keyboard.Key.end,
    "pageup": keyboard.Key.page_up,
    "pagedown": keyboard.Key.page_down,
    "f1": keyboard.Key.f1,
    "f2": keyboard.Key.f2,
    "f3": keyboard.Key.f3,
    "f4": keyboard.Key.f4,
    "f5": keyboard.Key.f5,
    "f6": keyboard.Key.f6,
    "f7": keyboard.Key.f7,
    "f8": keyboard.Key.f8,
    "f9": keyboard.Key.f9,
    "f10": keyboard.Key.f10,
    "f11": keyboard.Key.f11,
    "f12": keyboard.Key.f12,
    "grave": "`",
    "slash": "/",
}


def resolve_key(name: str) -> keyboard.Key | keyboard.KeyCode:
    lowered = name.strip().lower()
    if lowered in _SPECIAL_KEYS:
        mapped = _SPECIAL_KEYS[lowered]
        if isinstance(mapped, str):
            return keyboard.KeyCode.from_char(mapped)
        return mapped
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"Unsupported key name: {name!r}")


class PynputInputInjector:
    """Thread-safe OS input injector tracking pressed buttons so release_all is always reliable."""

    def __init__(self) -> None:
        self._mouse = mouse.Controller()
        self._keyboard = keyboard.Controller()
        self._lock = threading.Lock()
        self._held_buttons: set[mouse.Button] = set()

    @staticmethod
    def _button(name: str) -> mouse.Button:
        mapping = {
            "left": mouse.Button.left,
            "right": mouse.Button.right,
            "middle": mouse.Button.middle,
        }
        if name not in mapping:
            raise ValueError(f"Unknown mouse button: {name!r}")
        return mapping[name]

    def get_cursor_pos(self) -> tuple[int, int]:
        try:
            pos = self._mouse.position
            if pos is not None:
                return (int(round(pos[0])), int(round(pos[1])))
        except Exception:
            pass
        return (0, 0)

    def move_to(self, x: int, y: int) -> None:
        with self._lock:
            self._mouse.position = (int(x), int(y))

    def click(self, button: str = "left", count: int = 1) -> None:
        btn = self._button(button)
        with self._lock:
            self._mouse.click(btn, count)

    def mouse_down(self, button: str = "left") -> None:
        btn = self._button(button)
        with self._lock:
            if btn not in self._held_buttons:
                self._mouse.press(btn)
                self._held_buttons.add(btn)

    def mouse_up(self, button: str = "left") -> None:
        btn = self._button(button)
        with self._lock:
            if btn in self._held_buttons:
                self._mouse.release(btn)
                self._held_buttons.discard(btn)

    def scroll(self, dx: int = 0, dy: int = 0) -> None:
        if dx == 0 and dy == 0:
            return
        with self._lock:
            self._mouse.scroll(int(dx), int(dy))

    def press_key(self, key_name: str) -> None:
        key_obj = resolve_key(key_name)
        with self._lock:
            self._keyboard.press(key_obj)
            self._keyboard.release(key_obj)

    def hotkey(self, keys: list[str]) -> None:
        if not keys:
            return
        resolved = [resolve_key(k) for k in keys]
        with self._lock:
            pressed: list[keyboard.Key | keyboard.KeyCode] = []
            try:
                for k in resolved:
                    self._keyboard.press(k)
                    pressed.append(k)
            finally:
                for k in reversed(pressed):
                    try:
                        self._keyboard.release(k)
                    except Exception:
                        pass

    def type_text(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._keyboard.type(text)

    def launch_app(self, target_cmd: list[str]) -> bool:
        if not target_cmd:
            return False
        try:
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            subprocess.Popen(
                target_cmd,
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to launch app %s: %s", target_cmd, exc)
            return False

    def release_all(self) -> None:
        """Safely release all held mouse buttons (critical for emergency stop & face loss)."""
        with self._lock:
            for btn in list(self._held_buttons):
                try:
                    self._mouse.release(btn)
                except Exception:
                    pass
                self._held_buttons.discard(btn)
