"""Windows Process DPI Awareness and virtual screen geometry helpers."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import sys
import threading
from typing import Sequence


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


@dataclass(frozen=True, slots=True)
class MonitorInfo:
    """Physical pixel monitor descriptor supporting negative multi-monitor origins."""

    monitor_id: str
    device_name: str
    bounds: ScreenBounds
    is_primary: bool = False


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", ctypes.c_wchar * 32),
    ]


def list_monitors() -> list[MonitorInfo]:
    """Enumerate attached physical monitors cleanly (preserving negative virtual origins)."""
    if sys.platform != "win32":
        b = get_screen_bounds(virtual=False)
        return [MonitorInfo(monitor_id="DISPLAY1", device_name="DISPLAY1", bounds=b, is_primary=True)]

    monitors: list[MonitorInfo] = []
    try:
        user32 = ctypes.windll.user32
        proc_type = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )

        def _cb(hmon: int, _hdc: int, _rect: Any, _lparam: int) -> bool:
            info = _MONITORINFOEXW()
            info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
                rc = info.rcMonitor
                w = max(1, int(rc.right - rc.left))
                h = max(1, int(rc.bottom - rc.top))
                dev = str(info.szDevice or "").strip() or f"DISPLAY{len(monitors) + 1}"
                clean_id = dev.split("\\")[-1] or dev
                monitors.append(
                    MonitorInfo(
                        monitor_id=clean_id,
                        device_name=dev,
                        bounds=ScreenBounds(int(rc.left), int(rc.top), w, h),
                        is_primary=bool(info.dwFlags & 1),
                    )
                )
            return True

        cb = proc_type(_cb)
        user32.EnumDisplayMonitors(0, 0, cb, 0)
    except Exception:
        pass

    if not monitors:
        b = get_screen_bounds(virtual=False)
        monitors.append(MonitorInfo(monitor_id="DISPLAY1", device_name="DISPLAY1", bounds=b, is_primary=True))
    return monitors


def select_monitor_bounds(
    monitor_id: str | None = None,
    monitors: Sequence[MonitorInfo] | None = None,
    *,
    virtual_fallback: bool = True,
) -> tuple[ScreenBounds, MonitorInfo | None, bool]:
    """Resolve `monitor_id` onto physical bounds; indicates if chosen monitor is still present."""
    avail = list(monitors) if monitors is not None else list_monitors()
    if monitor_id == "virtual" or (monitor_id is None and virtual_fallback):
        return (get_screen_bounds(virtual=True), None, monitor_id in (None, "virtual"))

    if monitor_id is not None:
        for m in avail:
            if m.monitor_id == monitor_id or m.device_name == monitor_id:
                return (m.bounds, m, True)
        # Requested monitor disappeared -> fallback cleanly to primary while signaling mismatch
        for m in avail:
            if m.is_primary:
                return (m.bounds, m, False)
        return (avail[0].bounds, avail[0], False) if avail else (get_screen_bounds(virtual=True), None, False)

    for m in avail:
        if m.is_primary:
            return (m.bounds, m, True)
    return (avail[0].bounds, avail[0], True) if avail else (get_screen_bounds(virtual=False), None, True)
