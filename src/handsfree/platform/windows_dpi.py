"""Windows Process DPI Awareness and virtual screen geometry helpers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys


@dataclass(frozen=True, slots=True)
class ScreenBounds:
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)

    def clamp(self, px: float, py: float) -> tuple[int, int]:
        cx = max(self.x, min(self.x + self.width - 1, int(round(px))))
        cy = max(self.y, min(self.y + self.height - 1, int(round(py))))
        return cx, cy


def set_high_resolution_timer(enabled: bool) -> None:
    """Request 1 ms Windows multimedia timer precision for 200+ Hz cursor smoothing."""
    if sys.platform != "win32":
        return
    try:
        winmm = ctypes.windll.winmm
        if enabled:
            winmm.timeBeginPeriod(1)
        else:
            winmm.timeEndPeriod(1)
    except Exception:
        pass


def enable_dpi_awareness() -> str:
    """Enable highest available Windows Process DPI Awareness before UI/mouse work."""
    if sys.platform != "win32":
        return "non-windows"

    user32 = ctypes.windll.user32
    # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == -4
    try:
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return "per_monitor_v2"
    except Exception:
        pass

    try:
        shcore = ctypes.windll.shcore
        # PROCESS_PER_MONITOR_DPI_AWARE == 2
        if shcore.SetProcessDpiAwareness(2) == 0:
            return "per_monitor_v1"
    except Exception:
        pass

    try:
        if user32.SetProcessDPIAware():
            return "system_aware"
    except Exception:
        pass

    return "unaware"


def get_screen_bounds(virtual: bool = True) -> ScreenBounds:
    """Return physical pixel screen bounds (multi-monitor virtual screen by default)."""
    if sys.platform != "win32":
        return ScreenBounds(0, 0, 1920, 1080)

    user32 = ctypes.windll.user32
    if virtual:
        vx = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
        vy = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
        vw = int(user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
        vh = int(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
        if vw > 0 and vh > 0:
            return ScreenBounds(vx, vy, vw, vh)

    w = int(user32.GetSystemMetrics(0)) or 1920
    h = int(user32.GetSystemMetrics(1)) or 1080
    return ScreenBounds(0, 0, w, h)
