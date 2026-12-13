"""Click-through transparent overlay for Voice OS [1..N] disambiguation badges and click flashes."""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk


_TRANSPARENT_KEY = "#010101"
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_NOACTIVATE = 0x08000000


def _apply_click_through_win32(widget: tk.Misc) -> None:
    if sys.platform != "win32":
        return
    try:
        hwnd = ctypes.windll.user32.GetParent(widget.winfo_id()) or widget.winfo_id()
        style = ctypes.windll.user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
        ctypes.windll.user32.SetWindowLongW(
            hwnd,
            _GWL_EXSTYLE,
            style | _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE,
        )
    except Exception:
        pass


class NumberBadgesOverlay:
    """Full-screen transparent overlay showing numbered UIA target badges and click highlight boxes."""

    def __init__(self, master: tk.Misc) -> None:
        self._master = master
        self._win: tk.Toplevel | None = None
        self._canvas: tk.Canvas | None = None
        self._origin_x = 0
        self._origin_y = 0
        self._width = 1920
        self._height = 1080
        self._last_signature: tuple[object, ...] | None = None

    def _ensure_window(self) -> None:
        if self._win is not None:
            return
        win = tk.Toplevel(self._master)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=_TRANSPARENT_KEY)
        try:
            win.attributes("-transparentcolor", _TRANSPARENT_KEY)
        except tk.TclError:
            win.attributes("-alpha", 0.35)

        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            self._origin_x = int(user32.GetSystemMetrics(76))
            self._origin_y = int(user32.GetSystemMetrics(77))
            self._width = max(320, int(user32.GetSystemMetrics(78)))
            self._height = max(240, int(user32.GetSystemMetrics(79)))
        else:
            self._origin_x = 0
            self._origin_y = 0
            self._width = max(320, int(self._master.winfo_screenwidth()))
            self._height = max(240, int(self._master.winfo_screenheight()))

        win.geometry(f"{self._width}x{self._height}+{self._origin_x}+{self._origin_y}")
        canvas = tk.Canvas(
            win,
            width=self._width,
            height=self._height,
            bg=_TRANSPARENT_KEY,
            highlightthickness=0,
            bd=0,
        )
        canvas.pack(fill="both", expand=True)
        win.update_idletasks()
        _apply_click_through_win32(win)
        win.withdraw()
        self._win = win
        self._canvas = canvas

    def render(
        self,
        badges: tuple[tuple[int, tuple[int, int, int, int], str], ...],
        flash_rect: tuple[int, int, int, int] | None = None,
        flash_active: bool = False,
    ) -> None:
        """Render active [1..N] badges and optional target focus box."""
        active_flash = flash_rect if flash_active else None
        sig = (badges, active_flash)
        if sig == self._last_signature:
            return
        self._last_signature = sig

        if not badges and active_flash is None:
            if self._win is not None:
                try:
                    self._win.withdraw()
                except tk.TclError:
                    pass
            return

        self._ensure_window()
        if self._win is None or self._canvas is None:
            return

        canvas = self._canvas
        canvas.delete("all")

        ox = self._origin_x
        oy = self._origin_y

        if active_flash is not None:
            l, t, r, b = active_flash
            x1, y1 = max(2, l - ox - 3), max(2, t - oy - 3)
            x2, y2 = min(self._width - 2, r - ox + 3), min(self._height - 2, b - oy + 3)
            if x2 > x1 and y2 > y1:
                canvas.create_rectangle(x1, y1, x2, y2, outline="#6366F1", width=3)
                canvas.create_rectangle(
                    max(0, x1 - 2),
                    max(0, y1 - 2),
                    min(self._width, x2 + 2),
                    min(self._height, y2 + 2),
                    outline="#A5B4FC",
                    width=1,
                )

        for num, rect, _label in badges:
            l, t, r, b = rect
            rx1 = max(2, l - ox)
            ry1 = max(2, t - oy)
            rx2 = min(self._width - 2, r - ox)
            ry2 = min(self._height - 2, b - oy)
            if rx2 > rx1 and ry2 > ry1:
                canvas.create_rectangle(rx1, ry1, rx2, ry2, outline="#6366F1", width=2)

            badge_text = f"{num}"
            pill_w = 24 if num < 10 else 30
            pill_h = 20
            bx1 = max(4, min(self._width - pill_w - 4, rx1 - 6))
            by1 = max(4, min(self._height - pill_h - 4, ry1 - 10))
            bx2 = bx1 + pill_w
            by2 = by1 + pill_h
            canvas.create_rectangle(
                bx1,
                by1,
                bx2,
                by2,
                fill="#4F46E5",
                outline="#E0E7FF",
                width=2,
            )
            canvas.create_text(
                (bx1 + bx2) // 2,
                (by1 + by2) // 2,
                text=badge_text,
                fill="#FFFFFF",
                font=("Segoe UI", 10, "bold"),
            )

        try:
            self._win.deiconify()
            self._win.lift()
        except tk.TclError:
            pass

    def destroy(self) -> None:
        if self._win is not None:
            try:
                self._win.destroy()
            except tk.TclError:
                pass
            self._win = None
            self._canvas = None
