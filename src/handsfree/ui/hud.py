"""Minimalist, click-through transparent HUD overlay using built-in Tkinter + Win32 WS_EX_TRANSPARENT."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import time
import tkinter as tk
from typing import Callable

from handsfree.arbiter.engine import ArbiterHudState
from handsfree.arbiter.state import OperatingMode
from handsfree.ui.screen_badges import NumberBadgesOverlay
from handsfree.ui.tutorial import SandboxSnapshot, TutorialWindow


_MODE_COLORS: dict[OperatingMode, tuple[str, str]] = {
    OperatingMode.POINT: ("#10B981", "#06281E"),
    OperatingMode.PAUSED: ("#6B7280", "#1F2937"),
    OperatingMode.HELD: ("#D97706", "#3B2404"),
    OperatingMode.SCROLL: ("#3B82F6", "#0B1E3D"),
    OperatingMode.DRAG: ("#F59E0B", "#3B2404"),
    OperatingMode.DICTATION: ("#A855F7", "#2B1045"),
}


def _apply_win32_window_style(widget: tk.Tk | tk.Toplevel, *, click_through: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetAncestor(widget.winfo_id(), 2) or widget.winfo_id()  # GA_ROOT = 2
        gwl_exstyle = -20
        ws_ex_layered = 0x00080000
        ws_ex_transparent = 0x00000020
        ws_ex_topmost = 0x00000008
        ws_ex_toolwindow = 0x00000080
        ws_ex_noactivate = 0x08000000
        style = user32.GetWindowLongW(hwnd, gwl_exstyle)
        style |= ws_ex_layered | ws_ex_topmost | ws_ex_toolwindow | ws_ex_noactivate
        if click_through:
            style |= ws_ex_transparent
        else:
            style &= ~ws_ex_transparent
        user32.SetWindowLongW(hwnd, gwl_exstyle, style)
    except Exception:
        pass


def _make_click_through_win32(widget: tk.Tk) -> None:
    _apply_win32_window_style(widget, click_through=True)


def _make_topmost_noactivate_win32(widget: tk.Tk) -> None:
    """Keep floating HUD clickable on desktop without stealing foreground focus."""
    _apply_win32_window_style(widget, click_through=False)


def _set_win32_control_text(widget: tk.Widget, label: str) -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetWindowTextW(widget.winfo_id(), label)
    except Exception:
        pass


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


def _get_os_cursor_pos(fallback: tuple[int, int]) -> tuple[int, int]:
    if sys.platform != "win32":
        return fallback
    try:
        pt = _POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except Exception:
        pass
    return fallback


class CursorHaloOverlay:
    """Click-through glowing ring gliding around the real Windows cursor for gesture clarity."""

    _SIZE = 44
    _HALF = 22
    _BG_KEY = "#010101"

    def __init__(self, parent: tk.Tk) -> None:
        self._win = tk.Toplevel(parent)
        win = self._win
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        if sys.platform == "win32":
            win.attributes("-transparentcolor", self._BG_KEY)
        else:
            win.attributes("-alpha", 0.75)
        win.configure(bg=self._BG_KEY)

        self._canvas = tk.Canvas(
            win,
            width=self._SIZE,
            height=self._SIZE,
            bg=self._BG_KEY,
            highlightthickness=0,
        )
        self._canvas.pack()
        self._ring = self._canvas.create_oval(7, 7, 37, 37, outline="#22D3EE", width=3)
        self._dot = self._canvas.create_oval(20, 20, 24, 24, fill="#22D3EE", outline="")
        win.geometry(f"{self._SIZE}x{self._SIZE}+0+0")
        win.update_idletasks()
        _make_click_through_win32(win)  # type: ignore[arg-type]
        self._visible = False
        self._last_geom: tuple[int, int] | None = None
        self._last_style: tuple[str, int, int, tuple[int, ...] | str] | None = None
        win.withdraw()

    def set_visible(self, visible: bool) -> None:
        if visible and not self._visible:
            self._win.deiconify()
            _make_click_through_win32(self._win)  # type: ignore[arg-type]
            self._visible = True
        elif not visible and self._visible:
            self._win.withdraw()
            self._visible = False

    def update(self, state: ArbiterHudState, enabled: bool) -> None:
        if not enabled or not self._visible:
            return
        cx, cy = _get_os_cursor_pos(state.cursor_xy)
        x = cx - self._HALF
        y = cy - self._HALF
        if self._last_geom != (x, y):
            self._win.geometry(f"{self._SIZE}x{self._SIZE}+{x}+{y}")
            self._last_geom = (x, y)

        now = time.perf_counter()
        if (now - state.last_click_ts) < 0.25:
            color = "#FBBF24"
            pad = 11
            width = 4
            dash: tuple[int, ...] | str = ""
        elif state.mode == OperatingMode.DRAG:
            color = "#F59E0B"
            pad = 6
            width = 4
            dash = ""
        elif state.mode == OperatingMode.SCROLL:
            color = "#3B82F6"
            pad = 7
            width = 3
            dash = ""
        elif state.mode == OperatingMode.PAUSED or not state.face_detected:
            color = "#6B7280"
            pad = 8
            width = 2
            dash = (4, 3)
        elif state.mode == OperatingMode.DICTATION:
            color = "#A855F7"
            pad = 7
            width = 3
            dash = ""
        else:
            color = "#22D3EE" if state.tracking_mode == "hand" else "#10B981"
            pad = 7
            width = 3
            dash = ""

        style = (color, pad, width, dash)
        if self._last_style != style:
            self._canvas.coords(self._ring, pad, pad, self._SIZE - pad, self._SIZE - pad)
            self._canvas.itemconfig(self._ring, outline=color, width=width, dash=dash)
            self._canvas.itemconfig(self._dot, fill=color)
            self._last_style = style

    def destroy(self) -> None:
        try:
            self._win.destroy()
        except Exception:
            pass


class HudOverlay:
    """Lightweight non-intrusive status overlay showing Mode, VAD, Warnings, and Telemetry."""

    def __init__(
        self,
        get_state: Callable[[], ArbiterHudState],
        opacity: float = 0.85,
        position: str = "top_right",
        click_through: bool = True,
        poll_ms: int = 80,
        should_stop: Callable[[], bool] | None = None,
        cursor_halo_enabled: bool = True,
        halo_mode: str = "full",
        open_tutorial_on_start: bool = False,
        get_sandbox_snapshot: Callable[[], SandboxSnapshot] | None = None,
        on_tutorial_start_desktop: Callable[[bool], None] | None = None,
        on_tutorial_start_paused: Callable[[bool], None] | None = None,
        on_tutorial_switch_mode: Callable[[str], None] | None = None,
        on_tutorial_recenter: Callable[[], None] | None = None,
        on_tutorial_quit: Callable[[], None] | None = None,
        on_tutorial_feel_change: Callable[[str], None] | None = None,
        on_switch_mode: Callable[[str], None] | None = None,
        on_toggle_pause: Callable[[], None] | None = None,
        on_open_tutorial: Callable[[], None] | None = None,
    ) -> None:
        self._get_state = get_state
        self._opacity = max(0.3, min(1.0, float(opacity)))
        self._position = position
        self._click_through = bool(click_through)
        self._poll_ms = int(poll_ms)
        self._halo_poll_ms = 8
        self._halo_last_move_ts: float = 0.0
        self._halo_last_pos: tuple[int, int] | None = None
        self._should_stop = should_stop
        self._cursor_halo_enabled = bool(cursor_halo_enabled)
        self._halo_mode = halo_mode
        self._open_tutorial_on_start = bool(open_tutorial_on_start)
        self._tutorial_requested = False
        self._get_sandbox_snapshot = get_sandbox_snapshot
        self._on_tutorial_start_desktop = on_tutorial_start_desktop
        self._on_tutorial_start_paused = on_tutorial_start_paused
        self._on_tutorial_switch_mode = on_tutorial_switch_mode
        self._on_tutorial_recenter = on_tutorial_recenter
        self._on_tutorial_quit = on_tutorial_quit
        self._on_tutorial_feel_change = on_tutorial_feel_change
        self._on_switch_mode = on_switch_mode
        self._on_toggle_pause = on_toggle_pause
        self._on_open_tutorial = on_open_tutorial
        self._root: tk.Tk | None = None
        self._halo: CursorHaloOverlay | None = None
        self._badges: NumberBadgesOverlay | None = None
        self._tutorial: TutorialWindow | None = None
        self._mode_buttons: dict[str, tk.Button] = {}
        self._pause_btn: tk.Button | None = None
        self._collapse_btn: tk.Button | None = None
        self._expanded_frame: tk.Frame | None = None
        self._collapsed_frame: tk.Frame | None = None
        self._icon_canvas: tk.Canvas | None = None
        self._icon_ring_id: int | None = None
        self._icon_glyph_id: int | None = None
        self._icon_dot_id: int | None = None
        self._collapsed: bool = False
        self._expanded_size: tuple[int, int] = (500, 140)
        self._icon_size: tuple[int, int] = (56, 48)
        self._hud_x: int | None = None
        self._hud_y: int | None = None
        self._icon_x: int | None = None
        self._icon_y: int | None = None
        self._drag_origin: tuple[int, int, int, int, bool] | None = None
        self._last_icon_visual: tuple[str, str, str] | None = None
        self._last_pause_label: str = ""
        self._hud_visible: bool = False
        self._running = False

    def _has_interactive_controls(self) -> bool:
        return bool(self._on_switch_mode or self._on_toggle_pause or self._on_open_tutorial)

    def _apply_hud_window_style(self, root: tk.Tk) -> None:
        if self._has_interactive_controls() or not self._click_through:
            _make_topmost_noactivate_win32(root)
        else:
            _make_click_through_win32(root)

    def _clamp_to_screen(self, x: int, y: int, width: int, height: int) -> tuple[int, int]:
        if self._root is None:
            return (max(0, int(x)), max(0, int(y)))
        scr_w = max(width, int(self._root.winfo_screenwidth()))
        scr_h = max(height, int(self._root.winfo_screenheight()))
        cx = max(0, min(scr_w - width, int(x)))
        cy = max(0, min(scr_h - height, int(y)))
        return (cx, cy)

    def _sync_anchors_after_drag(self, nx: int, ny: int) -> None:
        if self._root is None:
            return
        scr_w = max(1, int(self._root.winfo_screenwidth()))
        exp_w, exp_h = self._expanded_size
        icon_w, icon_h = self._icon_size
        if self._collapsed:
            self._icon_x, self._icon_y = nx, ny
            raw_hx = (nx + icon_w - exp_w) if (nx + icon_w / 2.0) > (scr_w / 2.0) else nx
            self._hud_x, self._hud_y = self._clamp_to_screen(raw_hx, ny, exp_w, exp_h)
        else:
            self._hud_x, self._hud_y = nx, ny
            raw_ix = (nx + exp_w - icon_w) if (nx + exp_w / 2.0) > (scr_w / 2.0) else nx
            self._icon_x, self._icon_y = self._clamp_to_screen(raw_ix, ny, icon_w, icon_h)

    def _bind_drag(self, widget: tk.Widget, *, expand_on_click: bool = False) -> None:
        def _on_press(event: tk.Event) -> None:
            if self._root is None:
                return
            try:
                win_x = int(self._root.winfo_x())
                win_y = int(self._root.winfo_y())
            except Exception:
                win_x = int((self._icon_x if self._collapsed else self._hud_x) or 0)
                win_y = int((self._icon_y if self._collapsed else self._hud_y) or 0)
            self._drag_origin = (int(event.x_root), int(event.y_root), win_x, win_y, False)

        def _on_motion(event: tk.Event) -> None:
            if self._root is None or self._drag_origin is None:
                return
            sx, sy, wx, wy, moved = self._drag_origin
            dx = int(event.x_root) - sx
            dy = int(event.y_root) - sy
            if not moved and (abs(dx) > 4 or abs(dy) > 4):
                moved = True
            self._drag_origin = (sx, sy, wx, wy, moved)
            if not moved:
                return
            cur_w, cur_h = self._icon_size if self._collapsed else self._expanded_size
            nx, ny = self._clamp_to_screen(wx + dx, wy + dy, cur_w, cur_h)
            self._root.geometry(f"{cur_w}x{cur_h}+{nx}+{ny}")
            self._sync_anchors_after_drag(nx, ny)

        def _on_release(_event: tk.Event) -> None:
            origin = self._drag_origin
            self._drag_origin = None
            if expand_on_click and (origin is None or not origin[4]):
                self.set_collapsed(False)

        widget.bind("<ButtonPress-1>", _on_press, add="+")
        widget.bind("<B1-Motion>", _on_motion, add="+")
        widget.bind("<ButtonRelease-1>", _on_release, add="+")

    def set_collapsed(self, collapsed: bool) -> None:
        """Collapse the HUD tab into a compact floating icon or expand it back."""
        target = bool(collapsed)
        self._collapsed = target
        root = self._root
        if root is None or self._expanded_frame is None or self._collapsed_frame is None:
            return
        if target:
            self._expanded_frame.pack_forget()
            self._collapsed_frame.pack(fill="both", expand=True)
            root.update_idletasks()
            icon_w, icon_h = self._icon_size
            if self._icon_x is None or self._icon_y is None:
                hx = int(self._hud_x or 0)
                hy = int(self._hud_y or 0)
                self._sync_anchors_after_drag(hx, hy)
            ix, iy = self._clamp_to_screen(int(self._icon_x or 0), int(self._icon_y or 0), icon_w, icon_h)
            self._icon_x, self._icon_y = ix, iy
            root.geometry(f"{icon_w}x{icon_h}+{ix}+{iy}")
        else:
            self._collapsed_frame.pack_forget()
            self._expanded_frame.pack(fill="both", expand=True)
            root.update_idletasks()
            min_w = 500 if self._has_interactive_controls() else 360
            min_h = 136 if self._has_interactive_controls() else 106
            exp_w = max(min_w, int(root.winfo_reqwidth()))
            exp_h = max(min_h, int(root.winfo_reqheight()))
            self._expanded_size = (exp_w, exp_h)
            hx, hy = self._clamp_to_screen(int(self._hud_x or 0), int(self._hud_y or 0), exp_w, exp_h)
            self._hud_x, self._hud_y = hx, hy
            root.geometry(f"{exp_w}x{exp_h}+{hx}+{hy}")
        self._apply_hud_window_style(root)

    def toggle_collapsed(self) -> bool:
        self.set_collapsed(not self._collapsed)
        return self._collapsed

    def _build_collapsed_icon(self, root: tk.Tk) -> tk.Frame:
        icon_w, icon_h = self._icon_size
        tile = tk.Frame(
            root,
            width=icon_w,
            height=icon_h,
            bg="#0F172A",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        tile.pack_propagate(False)
        canvas = tk.Canvas(
            tile,
            width=icon_w - 2,
            height=icon_h - 2,
            bg="#0F172A",
            highlightthickness=0,
            cursor="hand2",
        )
        canvas.pack(fill="both", expand=True)
        cx, cy = (icon_w - 2) / 2.0, (icon_h - 2) / 2.0
        self._icon_ring_id = canvas.create_oval(7, 4, icon_w - 9, icon_h - 6, outline="#0284C7", width=2.5, fill="#1E293B")
        self._icon_glyph_id = canvas.create_text(
            cx,
            cy + 0.5,
            text="HAND",
            font=("Segoe UI", 7, "bold"),
            fill="#F8FAFC",
        )
        self._icon_dot_id = canvas.create_oval(icon_w - 14, 4, icon_w - 6, 12, fill="#10B981", outline="#0F172A")
        self._icon_canvas = canvas
        self._bind_drag(canvas, expand_on_click=True)
        return tile

    def _build_mode_controls(self, parent: tk.Frame) -> None:
        if not self._has_interactive_controls():
            return
        mode_bar = tk.Frame(parent, bg="#0F172A", padx=6, pady=4)
        mode_bar.pack(fill="x", pady=(0, 6))
        self._bind_drag(mode_bar)

        grip = tk.Label(
            mode_bar,
            text="::",
            font=("Consolas", 9, "bold"),
            fg="#64748B",
            bg="#0F172A",
            padx=2,
            cursor="fleur",
        )
        grip.pack(side="left", padx=(0, 4))
        self._bind_drag(grip)

        mode_prefix = tk.Label(
            mode_bar,
            text="Mode:",
            font=("Segoe UI", 8, "bold"),
            fg="#94A3B8",
            bg="#0F172A",
            cursor="fleur",
        )
        mode_prefix.pack(side="left", padx=(0, 6))
        self._bind_drag(mode_prefix)

        if self._on_switch_mode is not None:
            mode_specs = (
                ("hand", "Hand Gestures", "hand_control"),
                ("voice", "Voice Control", "voice_control"),
                ("face", "Head + Face", "default"),
            )
            for key, label, profile_name in mode_specs:
                btn = tk.Button(
                    mode_bar,
                    text=label,
                    font=("Segoe UI", 8, "bold"),
                    fg="#CBD5E1",
                    bg="#1E293B",
                    activeforeground="#FFFFFF",
                    activebackground="#334155",
                    relief="flat",
                    bd=0,
                    padx=7,
                    pady=2,
                    cursor="hand2",
                    command=lambda p=profile_name: self._on_switch_mode and self._on_switch_mode(p),
                )
                btn.pack(side="left", padx=(0, 4))
                self._mode_buttons[key] = btn

        collapse_btn = tk.Button(
            mode_bar,
            text="—",
            font=("Segoe UI", 8, "bold"),
            fg="#CBD5E1",
            bg="#1E293B",
            activeforeground="#FFFFFF",
            activebackground="#334155",
            relief="flat",
            bd=0,
            padx=7,
            pady=2,
            cursor="hand2",
            command=lambda: self.set_collapsed(True),
        )
        collapse_btn.pack(side="right", padx=(4, 0))
        self._collapse_btn = collapse_btn

        if self._on_open_tutorial is not None:
            tut_btn = tk.Button(
                mode_bar,
                text="Tutorial",
                font=("Segoe UI", 8, "bold"),
                fg="#E2E8F0",
                bg="#1E293B",
                activeforeground="#FFFFFF",
                activebackground="#334155",
                relief="flat",
                bd=0,
                padx=7,
                pady=2,
                cursor="hand2",
                command=lambda: self._on_open_tutorial and self._on_open_tutorial(),
            )
            tut_btn.pack(side="right", padx=(4, 0))
            self._mode_buttons["_tutorial"] = tut_btn

        if self._on_toggle_pause is not None:
            pause_btn = tk.Button(
                mode_bar,
                text="Pause",
                font=("Segoe UI", 8, "bold"),
                fg="#E2E8F0",
                bg="#334155",
                activeforeground="#FFFFFF",
                activebackground="#475569",
                relief="flat",
                bd=0,
                padx=8,
                pady=2,
                cursor="hand2",
                command=lambda: self._on_toggle_pause and self._on_toggle_pause(),
            )
            pause_btn.pack(side="right")
            self._pause_btn = pause_btn
            self._last_pause_label = "Pause"

    def request_tutorial(self) -> None:
        """Thread-safe trigger (e.g. from System Tray) to open the practice tutorial."""
        self._tutorial_requested = True

    def set_cursor_halo_enabled(self, enabled: bool) -> None:
        self._cursor_halo_enabled = bool(enabled)

    def run_mainloop(self) -> None:
        self._root = tk.Tk()
        root = self._root
        root.title("Hands-Free HUD")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", self._opacity)
        root.configure(bg="#111827")

        frame = tk.Frame(root, bg="#111827", padx=10, pady=8, highlightthickness=1, highlightbackground="#374151")
        frame.pack(fill="both", expand=True)
        self._expanded_frame = frame

        self._build_mode_controls(frame)

        top_row = tk.Frame(frame, bg="#111827")
        top_row.pack(fill="x")

        self._mode_lbl = tk.Label(
            top_row,
            text="POINT",
            font=("Segoe UI", 10, "bold"),
            fg="#FFFFFF",
            bg="#10B981",
            padx=8,
            pady=2,
        )
        self._mode_lbl.pack(side="left")

        self._vad_lbl = tk.Label(
            top_row,
            text="VAD: IDLE",
            font=("Segoe UI", 9, "bold"),
            fg="#9CA3AF",
            bg="#1F2937",
            padx=6,
            pady=2,
        )
        self._vad_lbl.pack(side="left", padx=(6, 0))

        self._profile_lbl = tk.Label(
            top_row,
            text="default",
            font=("Segoe UI", 8),
            fg="#9CA3AF",
            bg="#111827",
            padx=4,
        )
        self._profile_lbl.pack(side="right")

        self._event_lbl = tk.Label(
            frame,
            text="Ready",
            font=("Segoe UI", 9, "bold"),
            fg="#E5E7EB",
            bg="#111827",
            anchor="w",
        )
        self._event_lbl.pack(fill="x", pady=(4, 0))

        self._transcript_lbl = tk.Label(
            frame,
            text="Voice-to-Text: Listening...",
            font=("Segoe UI", 9),
            fg="#22D3EE",
            bg="#111827",
            anchor="w",
        )
        self._transcript_lbl.pack(fill="x", pady=(1, 0))

        self._warn_lbl = tk.Label(
            frame,
            text="",
            font=("Segoe UI", 9, "bold"),
            fg="#FCA5A5",
            bg="#111827",
            anchor="w",
        )
        self._warn_lbl.pack(fill="x")

        self._metrics_lbl = tk.Label(
            frame,
            text="FPS: -- | CPU: --% | RAM: -- MB",
            font=("Consolas", 8),
            fg="#9CA3AF",
            bg="#111827",
            anchor="w",
        )
        self._metrics_lbl.pack(fill="x", pady=(2, 0))

        for drag_w in (
            frame,
            top_row,
            self._mode_lbl,
            self._vad_lbl,
            self._profile_lbl,
            self._event_lbl,
            self._transcript_lbl,
            self._warn_lbl,
            self._metrics_lbl,
        ):
            drag_w.configure(cursor="fleur")
            self._bind_drag(drag_w)

        self._collapsed_frame = self._build_collapsed_icon(root)

        root.update_idletasks()
        for btn in self._mode_buttons.values():
            _set_win32_control_text(btn, str(btn.cget("text") or ""))
        if self._pause_btn is not None:
            _set_win32_control_text(self._pause_btn, self._last_pause_label)
        if self._collapse_btn is not None:
            _set_win32_control_text(self._collapse_btn, "Collapse HUD to icon")

        min_w = 500 if self._has_interactive_controls() else 360
        min_h = 136 if self._has_interactive_controls() else 106
        win_w = max(min_w, root.winfo_reqwidth())
        win_h = max(min_h, root.winfo_reqheight())
        self._expanded_size = (win_w, win_h)
        scr_w = root.winfo_screenwidth()
        scr_h = root.winfo_screenheight()

        margin = 16
        if self._position == "top_left":
            x, y = margin, margin
        elif self._position == "bottom_right":
            x, y = max(8, scr_w - win_w - margin), max(8, scr_h - win_h - 48)
        elif self._position == "bottom_left":
            x, y = margin, max(8, scr_h - win_h - 48)
        else:  # top_right
            x, y = max(8, scr_w - win_w - margin), margin

        self._sync_anchors_after_drag(x, y)
        root.geometry(f"{win_w}x{win_h}+{x}+{y}")
        self._apply_hud_window_style(root)

        self._halo = CursorHaloOverlay(root)
        self._badges = NumberBadgesOverlay(root)
        self._running = True

        if self._open_tutorial_on_start and self._get_sandbox_snapshot is not None:
            root.withdraw()
            self._hud_visible = False
            self._open_tutorial_window()
        else:
            self._hud_visible = True
            self._halo.set_visible(self._cursor_halo_enabled)

        self._schedule_refresh()
        self._schedule_halo_refresh()
        try:
            root.mainloop()
        finally:
            self._running = False
            if self._tutorial is not None:
                self._tutorial.close()
            if self._badges is not None:
                self._badges.destroy()
            if self._halo is not None:
                self._halo.destroy()
            try:
                root.destroy()
            except Exception:
                pass

    def _open_tutorial_window(self) -> None:
        if self._root is None or self._get_sandbox_snapshot is None:
            return
        if self._halo is not None:
            self._halo.set_visible(False)
        if self._hud_visible:
            self._root.withdraw()
            self._hud_visible = False

        def _finish_desktop(skip_next: bool) -> None:
            if self._on_tutorial_start_desktop:
                self._on_tutorial_start_desktop(skip_next)
            self._restore_hud_after_tutorial()

        def _finish_paused(skip_next: bool) -> None:
            if self._on_tutorial_start_paused:
                self._on_tutorial_start_paused(skip_next)
            self._restore_hud_after_tutorial()

        if self._tutorial is None:
            self._tutorial = TutorialWindow(
                parent=self._root,
                get_snapshot=self._get_sandbox_snapshot,
                on_start_desktop=_finish_desktop,
                on_start_paused=_finish_paused,
                on_switch_mode=self._on_tutorial_switch_mode or (lambda _p: None),
                on_recenter=self._on_tutorial_recenter or (lambda: None),
                on_quit=self._on_tutorial_quit or self.stop,
                on_feel_change=self._on_tutorial_feel_change,
            )
        self._tutorial.show()

    def _restore_hud_after_tutorial(self) -> None:
        if self._root is None:
            return
        self._root.deiconify()
        self.set_collapsed(self._collapsed)
        self._hud_visible = True
        if self._halo is not None:
            self._halo.set_visible(self._cursor_halo_enabled)

    def _schedule_halo_refresh(self) -> None:
        if (
            not self._running
            or self._root is None
            or (self._should_stop is not None and self._should_stop())
        ):
            return
        next_poll_ms = 200
        try:
            tut_open = self._tutorial is not None and self._tutorial.is_open
            if self._halo is not None:
                state = self._get_state()
                now = time.perf_counter()
                flash_active = (now - state.last_click_ts) < 0.25
                should_show_halo = (
                    self._cursor_halo_enabled
                    and (not tut_open)
                    and self._halo_mode != "off"
                    and (self._halo_mode != "click_only" or flash_active)
                    and (state.tracking_mode != "voice" or flash_active)
                )
                self._halo.set_visible(should_show_halo)
                if should_show_halo:
                    self._halo.update(state, enabled=True)
                    cur_xy = _get_os_cursor_pos(state.cursor_xy)
                    if cur_xy != self._halo_last_pos or flash_active or state.mode == OperatingMode.DRAG:
                        self._halo_last_pos = cur_xy
                        self._halo_last_move_ts = now
                    next_poll_ms = 8 if (now - self._halo_last_move_ts) <= 0.4 else 60
        except Exception:
            pass
        if self._running and self._root is not None:
            self._root.after(next_poll_ms, self._schedule_halo_refresh)

    def _schedule_refresh(self) -> None:
        if (
            not self._running
            or self._root is None
            or (self._should_stop is not None and self._should_stop())
        ):
            self._running = False
            if self._root is not None:
                try:
                    self._root.quit()
                except Exception:
                    pass
            return
        try:
            if self._tutorial_requested:
                self._tutorial_requested = False
                self._open_tutorial_window()
            state = self._get_state()
            active_colors = {
                "hand": "#0284C7",
                "voice": "#4F46E5",
                "face": "#059669",
            }
            for key, active_bg in active_colors.items():
                btn = self._mode_buttons.get(key)
                if btn is not None:
                    is_active = state.tracking_mode == key
                    btn.config(
                        bg=active_bg if is_active else "#1E293B",
                        fg="#FFFFFF" if is_active else "#CBD5E1",
                    )
            if self._pause_btn is not None:
                is_paused = state.mode == OperatingMode.PAUSED
                pause_label = "Resume" if is_paused else "Pause"
                self._pause_btn.config(
                    text=pause_label,
                    bg="#16A34A" if is_paused else "#334155",
                    fg="#FFFFFF" if is_paused else "#E2E8F0",
                )
                if pause_label != self._last_pause_label:
                    self._last_pause_label = pause_label
                    _set_win32_control_text(self._pause_btn, pause_label)

            if state.tracking_mode == "voice" and state.mode != OperatingMode.PAUSED:
                self._mode_lbl.config(text="VOICE OS", bg="#6366F1", fg="#FFFFFF")
            else:
                fg_bg = _MODE_COLORS.get(state.mode, ("#6B7280", "#111827"))
                self._mode_lbl.config(text=state.mode.value, bg=fg_bg[0], fg="#FFFFFF")

            if state.vad_speaking:
                self._vad_lbl.config(text="MIC: SPEAKING", bg="#DC2626", fg="#FFFFFF")
            elif state.tracking_mode == "voice" and state.mode != OperatingMode.PAUSED:
                self._vad_lbl.config(text="MIC: LISTENING", bg="#065F46", fg="#6EE7B7")
            else:
                self._vad_lbl.config(text="MIC: IDLE", bg="#1F2937", fg="#9CA3AF")

            app_tag = f" | {state.foreground_app[:24]}" if state.foreground_app else ""
            self._profile_lbl.config(text=f"{state.profile_name} ({state.tracking_mode}){app_tag}")
            self._event_lbl.config(text=state.last_event or "Ready")

            if state.last_transcript:
                is_live = state.last_transcript.endswith("...") or state.last_transcript == "Listening..."
                self._transcript_lbl.config(
                    text=f'Heard: "{state.last_transcript[:48]}"',
                    fg="#22D3EE" if is_live else "#6EE7B7",
                )
            else:
                self._transcript_lbl.config(
                    text="Voice-to-Text: Listening...",
                    fg="#94A3B8",
                )

            warnings: list[str] = []
            if state.warning:
                warnings.append(state.warning)
            if state.vad_speaking:
                warnings.append("MOUTH LOCKED (SPEAKING)")
            if state.critical_low_light:
                warnings.append("LOW LIGHT (BOOST ON)")
            elif state.dim_lighting:
                warnings.append("Dim room (CLAHE active)")
            self._warn_lbl.config(text=" | ".join(warnings))

            idle_tag = " [IDLE]" if state.idle_throttled else ""
            fps_tag = "CAM: OFF" if state.tracking_mode == "voice" else f"FPS: {state.fps:.1f}{idle_tag}"
            self._metrics_lbl.config(
                text=f"{fps_tag} | CPU: {state.cpu_percent:.1f}% | RAM: {state.ram_mb:.0f} MB"
            )

            if self._icon_canvas is not None and self._icon_ring_id is not None and self._icon_glyph_id is not None and self._icon_dot_id is not None:
                glyph = {"hand": "HAND", "voice": "VOICE", "face": "FACE"}.get(state.tracking_mode, "HF")
                if state.mode == OperatingMode.HELD:
                    glyph = "HOLD"
                    ring_color = "#F59E0B"
                    dot_color = "#F59E0B"
                elif state.mode == OperatingMode.PAUSED:
                    ring_color = "#F59E0B"
                    dot_color = "#64748B"
                elif state.vad_speaking:
                    ring_color = "#DC2626"
                    dot_color = "#EF4444"
                else:
                    ring_color = {"hand": "#0284C7", "voice": "#4F46E5", "face": "#059669"}.get(state.tracking_mode, "#10B981")
                    dot_color = "#10B981"
                icon_vis = (glyph, ring_color, dot_color)
                if icon_vis != self._last_icon_visual:
                    self._last_icon_visual = icon_vis
                    self._icon_canvas.itemconfig(self._icon_ring_id, outline=ring_color)
                    self._icon_canvas.itemconfig(self._icon_glyph_id, text=glyph)
                    self._icon_canvas.itemconfig(self._icon_dot_id, fill=dot_color)

            if self._badges is not None:
                now = time.perf_counter()
                flash_active = bool(state.flash_rect is not None and now <= state.flash_until)
                self._badges.render(
                    badges=state.number_badges,
                    flash_rect=state.flash_rect,
                    flash_active=flash_active,
                )
        except Exception:
            pass
        if self._running and self._root is not None:
            self._root.after(self._poll_ms, self._schedule_refresh)

    def stop(self) -> None:
        self._running = False
        if self._root is not None:
            try:
                self._root.after(0, self._root.quit)
            except Exception:
                pass
