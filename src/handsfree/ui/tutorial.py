"""Interactive Welcome & Try-Out Tutorial Popup with live webcam landmarks and safe sandbox."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import sys
import time
import tkinter as tk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

from handsfree.vision.camera import LetterboxTransform, compute_letterbox_geometry, letterbox_frame_bgr
from handsfree.voice_os.personalization import PointerABTrialManager


HAND_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


class FourCornerExercise:
    """Tracks whether pointer reach visits all four normalized screen corners (TL, TR, BR, BL)."""

    CORNERS: tuple[str, ...] = ("TL", "TR", "BR", "BL")

    def __init__(self, corner_margin: float = 0.08) -> None:
        self.corner_margin = max(0.02, min(0.25, float(corner_margin)))
        self.reached: dict[str, bool] = {c: False for c in self.CORNERS}

    def reset(self) -> None:
        for c in self.CORNERS:
            self.reached[c] = False

    def update(self, norm_x: float, norm_y: float) -> dict[str, bool]:
        x = max(0.0, min(1.0, float(norm_x)))
        y = max(0.0, min(1.0, float(norm_y)))
        m = self.corner_margin
        if x <= m and y <= m:
            self.reached["TL"] = True
        if x >= (1.0 - m) and y <= m:
            self.reached["TR"] = True
        if x >= (1.0 - m) and y >= (1.0 - m):
            self.reached["BR"] = True
        if x <= m and y >= (1.0 - m):
            self.reached["BL"] = True
        return dict(self.reached)

    @property
    def all_reached(self) -> bool:
        return all(self.reached.values())


@dataclass(frozen=True, slots=True)
class SandboxSnapshot:
    tracking_mode: str = "hand"
    detected: bool = False
    norm_x: float = 0.5
    norm_y: float = 0.5
    thumb_xy: tuple[float, float] | None = None
    index_xy: tuple[float, float] | None = None
    middle_xy: tuple[float, float] | None = None
    ring_xy: tuple[float, float] | None = None
    pinch_distance: float = 1.0
    middle_pinch_distance: float = 1.0
    ring_pinch_distance: float = 1.0
    vad_speaking: bool = False
    brow_score: float = 0.0
    jaw_score: float = 0.0
    gesture_label: str = "Ready"
    click_seq: int = 0
    drag_active: bool = False
    frame_bgr: np.ndarray | None = None
    frame_seq: int = 0
    voice_transcript: str = ""
    voice_event: str = ""
    foreground_app: str = ""
    mirrored: bool = True
    landmarks_xy: tuple[tuple[float, float], ...] = ()
    ambiguous_fingers: tuple[str, ...] = ()
    active_cue: str = ""
    feel_preset: str = "balanced"
    palm_width_px: float = 0.0
    reach_box: tuple[float, float, float, float] | None = None
    monitor_label: str = ""


class TutorialWindow:
    """Safe interactive practice popup allowing users to try hand/face gestures before Desktop control."""

    _CAM_W = 320
    _CAM_H = 240
    _SANDBOX_W = 460
    _SANDBOX_H = 300

    def __init__(
        self,
        parent: tk.Tk,
        get_snapshot: Callable[[], SandboxSnapshot],
        on_start_desktop: Callable[[bool], None],
        on_start_paused: Callable[[bool], None],
        on_switch_mode: Callable[[str], None],
        on_recenter: Callable[[], None],
        on_quit: Callable[[], None],
        poll_ms: int = 5,
        on_feel_change: Callable[[str], None] | None = None,
        on_skip_calibration: Callable[[], None] | None = None,
        on_use_previous: Callable[[], None] | None = None,
    ) -> None:
        self._parent = parent
        self._get_snapshot = get_snapshot
        self._on_start_desktop = on_start_desktop
        self._on_start_paused = on_start_paused
        self._on_switch_mode = on_switch_mode
        self._on_recenter = on_recenter
        self._on_quit = on_quit
        self._on_feel_change = on_feel_change
        self._on_skip_calibration = on_skip_calibration
        self._on_use_previous = on_use_previous
        self._poll_ms = int(poll_ms)

        self._win: tk.Toplevel | None = None
        self._open = False
        self._cam_photo: ImageTk.PhotoImage | None = None
        self._last_frame_seq: int = -1
        self._last_voice_card_key: tuple[str, str, str] | None = None
        self._last_cam_draw_ts: float = 0.0
        self._vx: float = self._SANDBOX_W * 0.5
        self._vy: float = self._SANDBOX_H * 0.5
        self._last_active_sandbox_ts: float = 0.0
        self._last_tick_ts: float = time.perf_counter()
        self._last_click_seq = 0
        self._moved_done = False
        self._click_count = 0
        self._small_btn_clicks = 0
        self._drag_done = False
        self._dragging_token = False
        self._mouse_dragging = False
        self._token_pos: tuple[float, float] = (95.0, 232.0)
        self._flash_until_frames = 0
        self._dont_show_var: tk.BooleanVar | None = None
        self._corners_exercise = FourCornerExercise()
        self._corner_items: dict[str, int] = {}
        self._feel_buttons: dict[str, tk.Button] = {}
        self._ab_trials = PointerABTrialManager()
        self._ab_trial_lbl: tk.Label | None = None

    @property
    def is_open(self) -> bool:
        return self._open and self._win is not None

    def show(self) -> None:
        if self.is_open:
            assert self._win is not None
            self._win.lift()
            return

        win = tk.Toplevel(self._parent)
        self._win = win
        self._open = True
        win.title("Hands-Free Desktop — Live Gesture Try-Out & Tutorial")
        win.configure(bg="#0F172A")
        win.resizable(False, False)
        win.attributes("-topmost", True)
        win.protocol("WM_DELETE_WINDOW", self._handle_start_desktop)

        snap0 = self._get_snapshot()
        self._last_click_seq = snap0.click_seq
        self._dont_show_var = tk.BooleanVar(value=False)

        # Header
        hdr = tk.Frame(win, bg="#0F172A", padx=16, pady=12)
        hdr.pack(fill="x")

        title_col = tk.Frame(hdr, bg="#0F172A")
        title_col.pack(side="left")
        tk.Label(
            title_col,
            text="Try Hands-Free Control Safely Before Moving Your Desktop",
            font=("Segoe UI", 13, "bold"),
            fg="#F8FAFC",
            bg="#0F172A",
        ).pack(anchor="w")
        tk.Label(
            title_col,
            text="Practice moving, clicking, and dragging here — your real desktop stays safe until you click Start.",
            font=("Segoe UI", 9),
            fg="#94A3B8",
            bg="#0F172A",
        ).pack(anchor="w", pady=(2, 0))

        mode_col = tk.Frame(hdr, bg="#0F172A")
        mode_col.pack(side="right")
        self._hand_btn = tk.Button(
            mode_col,
            text="Hand Gesture",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
            command=lambda: self._switch_profile("hand_control"),
        )
        self._hand_btn.pack(side="left", padx=(0, 6))
        self._face_btn = tk.Button(
            mode_col,
            text="Head + Face",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
            command=lambda: self._switch_profile("default"),
        )
        self._face_btn.pack(side="left", padx=(0, 6))
        self._voice_btn = tk.Button(
            mode_col,
            text="Voice Control",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
            command=lambda: self._switch_profile("voice_control"),
        )
        self._voice_btn.pack(side="left")

        # Main 2-column content
        body = tk.Frame(win, bg="#0F172A", padx=16, pady=4)
        body.pack(fill="both", expand=True)

        # Left column: Live webcam guide
        left = tk.Frame(body, bg="#1E293B", padx=10, pady=10, highlightthickness=1, highlightbackground="#334155")
        left.pack(side="left", fill="y", padx=(0, 12))

        left_hdr = tk.Frame(left, bg="#1E293B")
        left_hdr.pack(fill="x", pady=(0, 6))
        tk.Label(
            left_hdr,
            text="Live Camera Guide",
            font=("Segoe UI", 10, "bold"),
            fg="#E2E8F0",
            bg="#1E293B",
        ).pack(side="left")
        self._detect_lbl = tk.Label(
            left_hdr,
            text="LOOKING...",
            font=("Segoe UI", 8, "bold"),
            fg="#FDE68A",
            bg="#78350F",
            padx=6,
            pady=2,
        )
        self._detect_lbl.pack(side="right")

        self._cam_canvas = tk.Canvas(
            left,
            width=self._CAM_W,
            height=self._CAM_H,
            bg="#020617",
            highlightthickness=1,
            highlightbackground="#475569",
        )
        self._cam_canvas.pack()

        self._guide_lbl = tk.Label(
            left,
            text="",
            font=("Segoe UI", 9),
            fg="#CBD5E1",
            bg="#1E293B",
            justify="left",
            wraplength=310,
        )
        self._guide_lbl.pack(fill="x", pady=(8, 4))

        self._sensor_lbl = tk.Label(
            left,
            text="Sensor: waiting...",
            font=("Consolas", 8),
            fg="#94A3B8",
            bg="#1E293B",
            anchor="w",
        )
        self._sensor_lbl.pack(fill="x")

        self._cue_lbl = tk.Label(
            left,
            text="",
            font=("Segoe UI", 8, "bold"),
            fg="#FDE68A",
            bg="#0F172A",
            anchor="w",
            padx=6,
            pady=3,
            wraplength=308,
        )
        self._cue_lbl.pack(fill="x", pady=(4, 0))

        feel_row = tk.Frame(left, bg="#1E293B")
        feel_row.pack(fill="x", pady=(6, 0))
        tk.Label(
            feel_row,
            text="Pointer Feel:",
            font=("Segoe UI", 8, "bold"),
            fg="#CBD5E1",
            bg="#1E293B",
        ).pack(side="left", padx=(0, 6))
        self._feel_buttons = {}
        for preset_key, preset_label in (("steadier", "Steadier"), ("balanced", "Balanced"), ("faster", "Faster")):
            btn = tk.Button(
                feel_row,
                text=preset_label,
                font=("Segoe UI", 8, "bold"),
                relief="flat",
                padx=7,
                pady=2,
                cursor="hand2",
                command=lambda p=preset_key: self._handle_feel_select(p),
            )
            btn.pack(side="left", padx=(0, 4))
            self._feel_buttons[preset_key] = btn

        ab_row = tk.Frame(left, bg="#1E293B")
        ab_row.pack(fill="x", pady=(4, 0))
        tk.Button(
            ab_row,
            text="Keep this feel?",
            font=("Segoe UI", 8, "bold"),
            fg="#6EE7B7",
            bg="#064E3B",
            relief="flat",
            padx=6,
            pady=2,
            cursor="hand2",
            command=self._handle_keep_feel,
        ).pack(side="left", padx=(0, 4))
        tk.Button(
            ab_row,
            text="Restore Prev",
            font=("Segoe UI", 8),
            fg="#CBD5E1",
            bg="#334155",
            relief="flat",
            padx=6,
            pady=2,
            cursor="hand2",
            command=self._handle_restore_feel,
        ).pack(side="left", padx=(0, 4))
        tk.Button(
            ab_row,
            text="Reset Feel",
            font=("Segoe UI", 8),
            fg="#FCA5A5",
            bg="#334155",
            relief="flat",
            padx=6,
            pady=2,
            cursor="hand2",
            command=self._handle_reset_feel,
        ).pack(side="left")

        # Right column: Interactive practice sandbox
        right = tk.Frame(body, bg="#1E293B", padx=10, pady=10, highlightthickness=1, highlightbackground="#334155")
        right.pack(side="left", fill="both", expand=True)

        right_hdr = tk.Frame(right, bg="#1E293B")
        right_hdr.pack(fill="x", pady=(0, 6))
        tk.Label(
            right_hdr,
            text="Interactive Practice Arena (Safe Virtual Cursor)",
            font=("Segoe UI", 10, "bold"),
            fg="#E2E8F0",
            bg="#1E293B",
        ).pack(side="left")
        self._mic_lbl = tk.Label(
            right_hdr,
            text="MIC: IDLE",
            font=("Segoe UI", 8, "bold"),
            fg="#CBD5E1",
            bg="#334155",
            padx=6,
            pady=2,
        )
        self._mic_lbl.pack(side="right")

        self._sandbox = tk.Canvas(
            right,
            width=self._SANDBOX_W,
            height=self._SANDBOX_H,
            bg="#0B1220",
            highlightthickness=1,
            highlightbackground="#475569",
        )
        self._sandbox.pack()

        # Practice targets inside Sandbox Canvas
        self._move_box = self._sandbox.create_rectangle(
            20, 20, 150, 92, fill="#164E63", outline="#06B6D4", width=2
        )
        self._move_text = self._sandbox.create_text(
            85, 56, text="1. Move Here\n[Pending]", fill="#E0F2FE", font=("Segoe UI", 9, "bold"), justify="center"
        )

        self._click_box = self._sandbox.create_rectangle(
            180, 35, 315, 115, fill="#312E81", outline="#818CF8", width=2
        )
        self._click_text = self._sandbox.create_text(
            247, 75, text="2. Pinch / Click Me\nClicks: 0", fill="#E0E7FF", font=("Segoe UI", 9, "bold"), justify="center"
        )

        # Small precision button for fine motor verification
        self._small_btn_box = self._sandbox.create_rectangle(
            335, 48, 398, 76, fill="#4338CA", outline="#A5B4FC", width=2
        )
        self._small_btn_text = self._sandbox.create_text(
            366, 62, text="Tiny Btn", fill="#E0E7FF", font=("Segoe UI", 8, "bold")
        )

        # 4 extreme screen-corner reach targets (TL, TR, BR, BL)
        pad = 22
        corner_coords = {
            "TL": (2, 2, pad, pad),
            "TR": (self._SANDBOX_W - pad, 2, self._SANDBOX_W - 2, pad),
            "BR": (self._SANDBOX_W - pad, self._SANDBOX_H - pad, self._SANDBOX_W - 2, self._SANDBOX_H - 2),
            "BL": (2, self._SANDBOX_H - pad, pad, self._SANDBOX_H - 2),
        }
        self._corner_items = {}
        for cid, (x0, y0, x1, y1) in corner_coords.items():
            rect = self._sandbox.create_rectangle(x0, y0, x1, y1, fill="#1E293B", outline="#38BDF8", width=1)
            self._sandbox.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=cid, fill="#E0F2FE", font=("Segoe UI", 7, "bold"))
            self._corner_items[cid] = rect

        self._drop_box = self._sandbox.create_rectangle(
            325, 190, 440, 275, fill="#0C4A6E", outline="#38BDF8", width=2, dash=(6, 4)
        )
        self._sandbox.create_text(
            382, 232, text="Drop Box", fill="#BAE6FD", font=("Segoe UI", 9, "bold")
        )
        self._drag_token = self._sandbox.create_oval(
            71, 208, 119, 256, fill="#F59E0B", outline="#FEF3C7", width=2
        )
        self._drag_label = self._sandbox.create_text(
            95, 272, text="3. Drag Amber Circle -> Drop Box", fill="#FDE68A", font=("Segoe UI", 8, "bold")
        )

        # Virtual cursor ring (always moves directly along with hand/head gesture)
        self._halo_outer = self._sandbox.create_oval(
            215, 135, 245, 165, outline="#22D3EE", width=3
        )
        self._halo_inner = self._sandbox.create_oval(
            226, 146, 234, 154, fill="#10B981", outline="#FFFFFF", width=1
        )
        self._cursor_tag = self._sandbox.create_text(
            230, 178, text="Hand Cursor", fill="#A5F3FC", font=("Segoe UI", 8, "bold")
        )

        # Allow physical mouse testing inside sandbox canvas too
        self._sandbox.bind("<Button-1>", self._on_sandbox_mouse_down)
        self._sandbox.bind("<B1-Motion>", self._on_sandbox_mouse_drag)
        self._sandbox.bind("<ButtonRelease-1>", self._on_sandbox_mouse_up)

        voice_row = tk.Frame(right, bg="#1E293B")
        voice_row.pack(fill="x", pady=(6, 0))
        tk.Label(
            voice_row,
            text="Voice Practice:",
            font=("Segoe UI", 8, "bold"),
            fg="#C7D2FE",
            bg="#1E293B",
        ).pack(side="left", padx=(0, 6))
        self._voice_sandbox_lbl = tk.Label(
            voice_row,
            text='Say "select Test Alpha" or "show numbers"',
            font=("Segoe UI", 8),
            fg="#94A3B8",
            bg="#1E293B",
            anchor="e",
        )
        self._voice_alpha_btn = tk.Button(
            voice_row,
            text="Test Alpha",
            font=("Segoe UI", 8, "bold"),
            bg="#312E81",
            fg="#E0E7FF",
            activebackground="#4338CA",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
            command=lambda: self._on_voice_practice_click("Test Alpha"),
        )
        self._voice_alpha_btn.pack(side="left", padx=(0, 4))
        self._voice_beta_btn = tk.Button(
            voice_row,
            text="Test Beta",
            font=("Segoe UI", 8, "bold"),
            bg="#312E81",
            fg="#E0E7FF",
            activebackground="#4338CA",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
            command=lambda: self._on_voice_practice_click("Test Beta"),
        )
        self._voice_beta_btn.pack(side="left", padx=(0, 6))
        self._voice_sandbox_lbl.pack(side="right", fill="x", expand=True)

        self._voice_heard_lbl = tk.Label(
            right,
            text="Voice-to-Text: Listening... speak any command",
            font=("Segoe UI", 9, "bold"),
            fg="#22D3EE",
            bg="#0F172A",
            padx=8,
            pady=4,
            anchor="w",
        )
        self._voice_heard_lbl.pack(fill="x", pady=(6, 0))

        self._checklist_lbl = tk.Label(
            right,
            text="[ ] Move   [ ] Click   [ ] Drag   (Emergency Stop anytime: Ctrl+Shift+Q | Pause: Ctrl+Shift+P)",
            font=("Segoe UI", 8),
            fg="#94A3B8",
            bg="#1E293B",
            anchor="w",
        )
        self._checklist_lbl.pack(fill="x", pady=(8, 0))

        # Footer action bar
        ftr = tk.Frame(win, bg="#0F172A", padx=16, pady=12)
        ftr.pack(fill="x")

        tk.Checkbutton(
            ftr,
            text="Don't show this tutorial automatically next time",
            variable=self._dont_show_var,
            font=("Segoe UI", 9),
            fg="#CBD5E1",
            bg="#0F172A",
            selectcolor="#1E293B",
            activebackground="#0F172A",
            activeforeground="#FFFFFF",
        ).pack(side="left")

        tk.Button(
            ftr,
            text="Start Using on Desktop ->",
            font=("Segoe UI", 10, "bold"),
            fg="#FFFFFF",
            bg="#10B981",
            activebackground="#059669",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=7,
            cursor="hand2",
            command=self._handle_start_desktop,
        ).pack(side="right", padx=(8, 0))

        tk.Button(
            ftr,
            text="Start Paused",
            font=("Segoe UI", 9, "bold"),
            fg="#E2E8F0",
            bg="#334155",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=10,
            pady=7,
            cursor="hand2",
            command=self._handle_start_paused,
        ).pack(side="right", padx=(8, 0))

        tk.Button(
            ftr,
            text="Recenter",
            font=("Segoe UI", 9),
            fg="#CBD5E1",
            bg="#1E293B",
            relief="flat",
            padx=10,
            pady=7,
            cursor="hand2",
            command=self._on_recenter,
        ).pack(side="right", padx=(8, 0))

        if self._on_use_previous is not None:
            tk.Button(
                ftr,
                text="Use Previous",
                font=("Segoe UI", 9),
                fg="#CBD5E1",
                bg="#1E293B",
                relief="flat",
                padx=8,
                pady=7,
                cursor="hand2",
                command=self._on_use_previous,
            ).pack(side="right", padx=(6, 0))

        if self._on_skip_calibration is not None:
            tk.Button(
                ftr,
                text="Skip Calibration",
                font=("Segoe UI", 9),
                fg="#CBD5E1",
                bg="#1E293B",
                relief="flat",
                padx=8,
                pady=7,
                cursor="hand2",
                command=self._on_skip_calibration,
            ).pack(side="right", padx=(6, 0))

        tk.Button(
            ftr,
            text="Quit",
            font=("Segoe UI", 9),
            fg="#FCA5A5",
            bg="#1E293B",
            relief="flat",
            padx=10,
            pady=7,
            cursor="hand2",
            command=self._handle_quit,
        ).pack(side="right")

        win.update_idletasks()
        self._expose_uia_button_labels(win)
        w = win.winfo_reqwidth()
        h = win.winfo_reqheight()
        sw = win.winfo_screenwidth()
        sh = win.winfo_screenheight()
        win.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(20, (sh - h) // 2)}")
        self._schedule_tick()

    def _switch_profile(self, profile_name: str) -> None:
        self._dragging_token = False
        self._on_switch_mode(profile_name)

    def _handle_feel_select(self, preset: str) -> None:
        self._ab_trials.start_comparison(preset, in_sandbox=True)
        if self._on_feel_change is not None:
            self._on_feel_change(preset)

    def _handle_keep_feel(self) -> None:
        kept = self._ab_trials.keep_candidate()
        if self._on_feel_change is not None:
            self._on_feel_change(kept)

    def _handle_restore_feel(self) -> None:
        restored = self._ab_trials.restore_previous()
        if self._on_feel_change is not None:
            self._on_feel_change(restored)

    def _handle_reset_feel(self) -> None:
        reset_p = self._ab_trials.reset_default()
        if self._on_feel_change is not None:
            self._on_feel_change(reset_p)

    def _on_voice_practice_click(self, label: str) -> None:
        self._click_count += 1
        self._flash_until_frames = 8
        self._voice_sandbox_lbl.config(text=f"Selected: {label}", fg="#6EE7B7")

    @staticmethod
    def _expose_uia_button_labels(widget: tk.Misc) -> None:
        """Populate native Win32 button HWND titles so Windows UIA reads Tkinter buttons."""
        if sys.platform != "win32":
            return
        try:
            if isinstance(widget, tk.Button):
                label = str(widget.cget("text") or "").strip()
                if label:
                    ctypes.windll.user32.SetWindowTextW(widget.winfo_id(), label)
            for child in widget.winfo_children():
                TutorialWindow._expose_uia_button_labels(child)
        except Exception:
            pass

    def _dont_show_flag(self) -> bool:
        return bool(self._dont_show_var.get()) if self._dont_show_var is not None else False

    def _handle_start_desktop(self) -> None:
        skip_next = self._dont_show_flag()
        self.close()
        self._on_start_desktop(skip_next)

    def _handle_start_paused(self) -> None:
        skip_next = self._dont_show_flag()
        self.close()
        self._on_start_paused(skip_next)

    def _handle_quit(self) -> None:
        self.close()
        self._on_quit()

    def close(self) -> None:
        self._open = False
        self._cam_photo = None
        self._last_frame_seq = -1
        self._last_voice_card_key = None
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
            self._win = None

    def _on_sandbox_mouse_down(self, event: tk.Event) -> None:
        px, py = float(event.x), float(event.y)
        if 180 <= px <= 315 and 35 <= py <= 115:
            self._record_click()
        tx, ty = self._token_pos
        if math.hypot(px - tx, py - ty) <= 32.0:
            self._mouse_dragging = True

    def _on_sandbox_mouse_drag(self, event: tk.Event) -> None:
        if self._mouse_dragging:
            self._move_token(float(event.x), float(event.y))

    def _on_sandbox_mouse_up(self, event: tk.Event) -> None:
        del event
        if self._mouse_dragging:
            self._mouse_dragging = False
            self._check_drop()

    def _record_click(self, label: str = "Clicked!") -> None:
        self._click_count += 1
        self._flash_until_frames = 24
        self._sandbox.itemconfig(self._click_box, fill="#065F46", outline="#34D399")
        self._sandbox.itemconfig(
            self._click_text,
            text=f"2. {label}\nCount: {self._click_count}",
        )

    def _move_token(self, x: float, y: float) -> None:
        clamped_x = max(28.0, min(self._SANDBOX_W - 28.0, x))
        clamped_y = max(28.0, min(self._SANDBOX_H - 28.0, y))
        self._token_pos = (clamped_x, clamped_y)
        self._sandbox.coords(
            self._drag_token,
            clamped_x - 24,
            clamped_y - 24,
            clamped_x + 24,
            clamped_y + 24,
        )

    def _check_drop(self) -> None:
        tx, ty = self._token_pos
        if 325 <= tx <= 440 and 190 <= ty <= 275:
            self._drag_done = True
            self._sandbox.itemconfig(self._drop_box, fill="#065F46", outline="#34D399")
            self._sandbox.itemconfig(self._drag_label, text="3. Drag Complete!", fill="#6EE7B7")
        else:
            self._move_token(95.0, 232.0)

    def _render_camera(self, snap: SandboxSnapshot) -> None:
        if snap.tracking_mode == "voice":
            card_key = ("voice", snap.voice_transcript, snap.voice_event)
            if card_key == self._last_voice_card_key:
                return
            self._last_voice_card_key = card_key
            self._cam_photo = None
            self._last_frame_seq = -1
            self._cam_canvas.delete("all")
            self._cam_canvas.create_rectangle(
                10, 10, self._CAM_W - 10, self._CAM_H - 10,
                fill="#111827", outline="#6366F1", width=2, tags="overlay",
            )
            self._cam_canvas.create_text(
                self._CAM_W // 2,
                self._CAM_H // 2 - 42,
                text="CAMERA OFF (VOICE MODE)",
                fill="#A5B4FC",
                font=("Segoe UI", 10, "bold"),
                tags="overlay",
            )
            self._cam_canvas.create_text(
                self._CAM_W // 2,
                self._CAM_H // 2 - 18,
                text="Mic Listening Live (0% Camera CPU)",
                fill="#94A3B8",
                font=("Segoe UI", 8),
                tags="overlay",
            )
            heard_line = f'Heard: "{snap.voice_transcript[:36]}"' if snap.voice_transcript else 'Heard: (speak now...)'
            self._cam_canvas.create_text(
                self._CAM_W // 2,
                self._CAM_H // 2 + 16,
                text=heard_line,
                fill="#22D3EE" if snap.voice_transcript else "#CBD5E1",
                font=("Segoe UI", 9, "bold"),
                tags="overlay",
            )
            if snap.voice_event:
                self._cam_canvas.create_text(
                    self._CAM_W // 2,
                    self._CAM_H // 2 + 44,
                    text=snap.voice_event[:40],
                    fill="#6EE7B7",
                    font=("Segoe UI", 8),
                    tags="overlay",
                )
            return

        self._last_voice_card_key = None
        self._cam_canvas.delete("overlay")
        geom: LetterboxTransform
        if snap.frame_bgr is not None and snap.frame_bgr.size > 0:
            if self._cam_photo is None or snap.frame_seq == 0 or snap.frame_seq != self._last_frame_seq:
                self._last_frame_seq = snap.frame_seq
                letterboxed, geom = letterbox_frame_bgr(snap.frame_bgr, self._CAM_W, self._CAM_H)
                rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                self._cam_photo = ImageTk.PhotoImage(image=img)
            else:
                fh, fw = snap.frame_bgr.shape[:2]
                geom = compute_letterbox_geometry(fw, fh, self._CAM_W, self._CAM_H)
            self._cam_canvas.create_image(0, 0, anchor="nw", image=self._cam_photo, tags="overlay")
        else:
            geom = compute_letterbox_geometry(self._CAM_W, self._CAM_H, self._CAM_W, self._CAM_H)

        mirror_tag = "MIRRORED 1x (L=Left, R=Right)" if snap.mirrored else "UNMIRRORED"
        self._cam_canvas.create_text(8, 10, anchor="nw", text="LEFT", fill="#94A3B8", font=("Segoe UI", 7, "bold"), tags="overlay")
        self._cam_canvas.create_text(self._CAM_W - 8, 10, anchor="ne", text="RIGHT", fill="#94A3B8", font=("Segoe UI", 7, "bold"), tags="overlay")
        self._cam_canvas.create_text(self._CAM_W // 2, 10, anchor="n", text=mirror_tag, fill="#CBD5E1", font=("Segoe UI", 7), tags="overlay")

        if snap.tracking_mode == "hand":
            rx0, ry0, rx1, ry1 = snap.reach_box if snap.reach_box is not None else (0.16, 0.16, 0.84, 0.84)
            bx0, by0 = geom.norm_to_canvas(rx0, ry0)
            bx1, by1 = geom.norm_to_canvas(rx1, ry1)
            self._cam_canvas.create_rectangle(
                bx0, by0, bx1, by1,
                outline="#22D3EE", dash=(4, 4), width=1, tags="overlay",
            )
            if snap.detected and len(snap.landmarks_xy) >= 21:
                pts = [geom.norm_to_canvas(pt[0], pt[1]) for pt in snap.landmarks_xy[:21]]
                for a, b in HAND_SKELETON_EDGES:
                    self._cam_canvas.create_line(
                        pts[a][0], pts[a][1], pts[b][0], pts[b][1],
                        fill="#475569", width=1.5, tags="overlay",
                    )

            px, py = geom.norm_to_canvas(
                rx0 + snap.norm_x * max(0.05, rx1 - rx0),
                ry0 + snap.norm_y * max(0.05, ry1 - ry0),
            )
            if snap.detected and snap.index_xy is not None and snap.thumb_xy is not None:
                ix, iy = geom.norm_to_canvas(snap.index_xy[0], snap.index_xy[1])
                tx, ty = geom.norm_to_canvas(snap.thumb_xy[0], snap.thumb_xy[1])
                amb = set(snap.ambiguous_fingers)
                idx_amb = "index" in amb
                mid_amb = "middle" in amb
                ring_amb = "ring" in amb
                pinch_color = "#EF4444" if idx_amb else ("#FBBF24" if snap.pinch_distance < 0.070 else "#22D3EE")
                self._cam_canvas.create_line(tx, ty, ix, iy, fill=pinch_color, width=2, tags="overlay")
                self._cam_canvas.create_oval(px - 6, py - 6, px + 6, py + 6, outline="#10B981", width=2, tags="overlay")
                self._cam_canvas.create_oval(ix - 5, iy - 5, ix + 5, iy + 5, outline="#EF4444" if idx_amb else "#22D3EE", width=2, tags="overlay")
                self._cam_canvas.create_oval(tx - 4, ty - 4, tx + 4, ty + 4, fill="#F59E0B", outline="", tags="overlay")
                if snap.middle_xy is not None:
                    mxp, myp = geom.norm_to_canvas(snap.middle_xy[0], snap.middle_xy[1])
                    mid_color = "#EF4444" if mid_amb else ("#F59E0B" if snap.middle_pinch_distance < 0.070 else "#A855F7")
                    if snap.middle_pinch_distance < 0.075 or mid_amb:
                        self._cam_canvas.create_line(tx, ty, mxp, myp, fill=mid_color, width=2, tags="overlay")
                    self._cam_canvas.create_oval(mxp - 4, myp - 4, mxp + 4, myp + 4, fill=mid_color, outline="", tags="overlay")
                if snap.ring_xy is not None:
                    rxp, ryp = geom.norm_to_canvas(snap.ring_xy[0], snap.ring_xy[1])
                    ring_color = "#EF4444" if ring_amb else "#EC4899"
                    if snap.ring_pinch_distance < 0.075 or ring_amb:
                        self._cam_canvas.create_line(tx, ty, rxp, ryp, fill=ring_color, width=2, tags="overlay")
                    self._cam_canvas.create_oval(rxp - 3, ryp - 3, rxp + 3, ryp + 3, fill=ring_color, outline="", tags="overlay")
                if amb:
                    self._cam_canvas.create_text(
                        self._CAM_W // 2, self._CAM_H - 12,
                        text=f"Hold back: {' + '.join(sorted(amb))} overlapping",
                        fill="#FCA5A5", font=("Segoe UI", 8, "bold"), tags="overlay",
                    )
        else:
            cx, cy = geom.norm_to_canvas(snap.norm_x, snap.norm_y)
            if snap.detected:
                self._cam_canvas.create_oval(cx - 8, cy - 8, cx + 8, cy + 8, outline="#10B981", width=2, tags="overlay")

    def _schedule_tick(self) -> None:
        if not self._open or self._win is None:
            return
        try:
            now = time.perf_counter()
            dt = max(0.001, min(0.05, now - self._last_tick_ts))
            self._last_tick_ts = now

            snap = self._get_snapshot()
            is_voice = snap.tracking_mode == "voice"
            is_hand = snap.tracking_mode == "hand"
            is_face = (not is_voice) and (not is_hand)

            # Smooth 200+ FPS sandbox cursor interpolation toward live hand/head target
            target_vx = max(8.0, min(self._SANDBOX_W - 8.0, snap.norm_x * self._SANDBOX_W))
            target_vy = max(8.0, min(self._SANDBOX_H - 8.0, snap.norm_y * self._SANDBOX_H))
            alpha = 1.0 - math.exp(-42.0 * dt)
            prev_vx, prev_vy = self._vx, self._vy
            self._vx += alpha * (target_vx - self._vx)
            self._vy += alpha * (target_vy - self._vy)
            vx, vy = self._vx, self._vy
            if (
                not is_voice
                and (abs(vx - prev_vx) >= 0.35 or abs(vy - prev_vy) >= 0.35 or self._flash_until_frames > 0 or self._dragging_token)
            ):
                self._last_active_sandbox_ts = now

            if (now - self._last_cam_draw_ts) >= 0.030:
                self._last_cam_draw_ts = now
                self._hand_btn.config(
                    bg="#10B981" if is_hand else "#1E293B",
                    fg="#FFFFFF" if is_hand else "#94A3B8",
                )
                self._face_btn.config(
                    bg="#10B981" if is_face else "#1E293B",
                    fg="#FFFFFF" if is_face else "#94A3B8",
                )
                self._voice_btn.config(
                    bg="#6366F1" if is_voice else "#1E293B",
                    fg="#FFFFFF" if is_voice else "#94A3B8",
                )

                if is_voice:
                    self._detect_lbl.config(
                        text="VOICE OS READY",
                        bg="#312E81",
                        fg="#C7D2FE",
                    )
                elif snap.detected:
                    self._detect_lbl.config(
                        text="HAND LOCKED" if is_hand else "FACE LOCKED",
                        bg="#065F46",
                        fg="#6EE7B7",
                    )
                else:
                    self._detect_lbl.config(
                        text="SHOW HAND TO CAM" if is_hand else "LOOK AT CAM",
                        bg="#78350F",
                        fg="#FDE68A",
                    )

                if snap.vad_speaking:
                    self._mic_lbl.config(text="MIC: SPEAKING", bg="#DC2626", fg="#FFFFFF")
                elif is_voice:
                    self._mic_lbl.config(text="MIC: LISTENING", bg="#065F46", fg="#6EE7B7")
                else:
                    self._mic_lbl.config(text="MIC: IDLE", bg="#334155", fg="#CBD5E1")

                if snap.voice_transcript:
                    is_live = snap.voice_transcript.endswith("...") or snap.voice_transcript == "Listening..."
                    ev_txt = f"  ->  {snap.voice_event}" if snap.voice_event and not is_live else ""
                    self._voice_heard_lbl.config(
                        text=f'Voice-to-Text: "{snap.voice_transcript}"{ev_txt}',
                        fg="#22D3EE" if is_live else "#6EE7B7",
                    )
                else:
                    self._voice_heard_lbl.config(
                        text="Voice-to-Text: Listening... speak any command",
                        fg="#94A3B8",
                    )

                if is_voice:
                    self._guide_lbl.config(
                        text='Voice OS (Camera OFF):\n• "open notepad" | "switch to explorer"\n• "select Test Alpha" | "show numbers" -> "pick 1"\n• "close this tab" | "minimize" | "hand mode"'
                    )
                    heard = snap.voice_transcript or "--"
                    ev = snap.voice_event or snap.gesture_label
                    self._sensor_lbl.config(text=f'Heard: "{heard[:36]}" | {ev}')
                elif is_hand:
                    self._guide_lbl.config(
                        text="Hand Gestures (Palm stabilizes cursor):\n• Thumb + Index Pinch = Click (Pinch x2 = Double-Click)\n• Thumb + Middle Pinch (Hold) = Drag -> Release = Drop\n• Thumb + Ring Pinch = Right-Click"
                    )
                    self._sensor_lbl.config(
                        text=f"Palm:{snap.palm_width_px:.0f}px | Idx:{snap.pinch_distance:.3f} | {snap.gesture_label}"
                    )
                else:
                    self._guide_lbl.config(
                        text="Head + Facial Gestures:\n• Tilt/turn head gently -> moves cursor\n• Raise eyebrows -> Left-Click | Open mouth -> Drag\n• Recenter anytime: Ctrl+Shift+R"
                    )
                    self._sensor_lbl.config(
                        text=f"Brow: {snap.brow_score:.2f} | Jaw: {snap.jaw_score:.2f} | {snap.gesture_label}"
                    )

                self._cue_lbl.config(
                    text=snap.active_cue or "No camera/tracking warnings",
                    fg="#FCA5A5" if snap.active_cue else "#64748B",
                )
                for pkey, pbtn in self._feel_buttons.items():
                    pbtn.config(
                        bg="#0284C7" if snap.feel_preset == pkey else "#334155",
                        fg="#FFFFFF" if snap.feel_preset == pkey else "#CBD5E1",
                    )

                self._render_camera(snap)

            if self._flash_until_frames > 0:
                self._flash_until_frames -= 1
                ring_color = "#FBBF24"
                ring_r = 12
            elif snap.drag_active or self._dragging_token:
                ring_color = "#F59E0B"
                ring_r = 16
            elif snap.detected:
                ring_color = "#22D3EE" if is_hand else "#10B981"
                ring_r = 15
            else:
                ring_color = "#64748B"
                ring_r = 14

            self._sandbox.coords(self._halo_outer, vx - ring_r, vy - ring_r, vx + ring_r, vy + ring_r)
            self._sandbox.itemconfig(self._halo_outer, outline=ring_color)
            self._sandbox.coords(self._halo_inner, vx - 4, vy - 4, vx + 4, vy + 4)
            self._sandbox.coords(self._cursor_tag, vx, min(self._SANDBOX_H - 10, vy + 24))
            self._sandbox.itemconfig(
                self._cursor_tag,
                text="Hand Cursor" if is_hand else "Head Cursor",
            )

            # Check Move Zone hover
            if 20 <= vx <= 150 and 20 <= vy <= 92:
                self._moved_done = True
                self._sandbox.itemconfig(self._move_box, fill="#065F46", outline="#34D399")
                self._sandbox.itemconfig(self._move_text, text="1. Moved!\n[Done]")

            # Check Click Button hover feedback & new click events
            in_click = (180 <= vx <= 315 and 35 <= vy <= 115)
            if in_click and self._click_count == 0:
                self._sandbox.itemconfig(self._click_box, outline="#FBBF24", width=3)
            elif self._click_count == 0:
                self._sandbox.itemconfig(self._click_box, outline="#818CF8", width=2)

            if snap.click_seq > self._last_click_seq:
                self._last_click_seq = snap.click_seq
                self._flash_until_frames = 24
                if in_click:
                    self._record_click(snap.gesture_label if "CLICK" in snap.gesture_label else "Clicked!")
                if 335 <= vx <= 398 and 48 <= vy <= 76:
                    self._small_btn_clicks += 1
                    self._sandbox.itemconfig(self._small_btn_box, fill="#065F46", outline="#34D399")
                    self._sandbox.itemconfig(self._small_btn_text, text=f"Hit ({self._small_btn_clicks})")

            # 4-Corner screen reach verification
            corners = self._corners_exercise.update(snap.norm_x, snap.norm_y)
            for cid, rect in self._corner_items.items():
                hit = corners.get(cid, False)
                self._sandbox.itemconfig(
                    rect,
                    fill="#065F46" if hit else "#1E293B",
                    outline="#34D399" if hit else "#38BDF8",
                )

            # Check Drag Token via hold-pinch / mouth drag
            tx, ty = self._token_pos
            if snap.drag_active and not self._dragging_token:
                if math.hypot(vx - tx, vy - ty) <= 52.0:
                    self._dragging_token = True
            if self._dragging_token:
                self._move_token(vx, vy)
                if not snap.drag_active:
                    self._dragging_token = False
                    self._check_drop()

            m_tag = "[x]" if self._moved_done else "[ ]"
            c_tag = "[x]" if self._click_count > 0 else "[ ]"
            d_tag = "[x]" if self._drag_done else "[ ]"
            corn_done = sum(1 for v in corners.values() if v)
            k_tag = "[x]" if corn_done == 4 else f"[{corn_done}/4]"
            self._checklist_lbl.config(
                text=f"{m_tag} Move  {c_tag} Click ({self._click_count})  {d_tag} Drag  {k_tag} Corners  |  Stop: Ctrl+Shift+Q | Pause: Ctrl+Shift+P"
            )
        except Exception:
            pass

        if self._open and self._win is not None:
            next_ms = 50 if is_voice or (now - self._last_active_sandbox_ts) > 0.35 else max(8, self._poll_ms)
            self._win.after(next_ms, self._schedule_tick)
