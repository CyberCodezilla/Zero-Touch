"""Windows Process DPI Awareness and virtual screen geometry helpers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
import threading


_timer_lock = threading.Lock()
_timer_active = False


class _DEVMODEW(ctypes.Structure):
    _fields_ = [
        ("dmDeviceName", ctypes.c_wchar * 32),
        ("dmSpecVersion", ctypes.c_uint16),
        ("dmDriverVersion", ctypes.c_uint16),
        ("dmSize", ctypes.c_uint16),
        ("dmDriverExtra", ctypes.c_uint16),
        ("dmFields", ctypes.c_uint32),
        ("_pad1", ctypes.c_byte * 16),
        ("dmColor", ctypes.c_int16),
        ("dmDuplex", ctypes.c_int16),
        ("dmYResolution", ctypes.c_int16),
        ("dmTTOption", ctypes.c_int16),
        ("dmCollate", ctypes.c_int16),
        ("dmFormName", ctypes.c_wchar * 32),
        ("dmLogPixels", ctypes.c_uint16),
        ("dmBitsPerPel", ctypes.c_uint32),
        ("dmPelsWidth", ctypes.c_uint32),
        ("dmPelsHeight", ctypes.c_uint32),
        ("dmDisplayFlags", ctypes.c_uint32),
        ("dmDisplayFrequency", ctypes.c_uint32),
    ]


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
    """Toggle 1 ms Windows multimedia timer only while active (matched pairs)."""
    global _timer_active
    if sys.platform != "win32":
        return
    with _timer_lock:
        if enabled == _timer_active:
            return
        try:
            winmm = ctypes.windll.winmm
            if enabled:
                winmm.timeBeginPeriod(1)
                _timer_active = True
            else:
                winmm.timeEndPeriod(1)
                _timer_active = False
        except Exception:
            pass


def get_display_refresh_hz(default: int = 60) -> int:
    """Return active Windows display refresh rate in Hz (fallback to `default`)."""
    if sys.platform != "win32":
        return int(default)
    try:
        dm = _DEVMODEW()
        dm.dmSize = ctypes.sizeof(_DEVMODEW)
        if ctypes.windll.user32.EnumDisplaySettingsW(None, -1, ctypes.byref(dm)):
            hz = int(dm.dmDisplayFrequency)
            if 30 <= hz <= 240:
                return hz
    except Exception:
        pass
    return int(default)


def compute_adaptive_pump_hz(
    refresh_hz: int | None = None,
    cap_hz: int = 144,
    floor_hz: int = 90,
) -> int:
    """Clamp cursor pump frequency to ~2x display refresh cleanly inside [floor_hz, cap_hz]."""
    hz = get_display_refresh_hz() if refresh_hz is None else int(refresh_hz)
    low = max(30, int(floor_hz))
    high = max(low, int(cap_hz))
    return max(low, min(high, 2 * max(30, hz)))


def trim_working_set() -> bool:
    """Ask Windows kernel to reclaim idle freed heap pages from process working set."""
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        return bool(
            kernel32.SetProcessWorkingSetSize(
                handle,
                ctypes.c_size_t(-1),
                ctypes.c_size_t(-1),
            )
        )
    except Exception:
        return False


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
