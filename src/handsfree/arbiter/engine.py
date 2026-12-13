"""Central Multimodal Arbiter resolving head, facial gesture, VAD, and voice conflicts."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
import math
import threading
import time
from typing import Any, Callable

from handsfree.arbiter.state import MODE_GATING_MATRIX, ModeCapabilities, OperatingMode
from handsfree.audio.intent_parser import VoiceIntent
from handsfree.config import AppConfig
from handsfree.platform.app_indexer import AppIndexerProtocol
from handsfree.platform.input_injector import InputBackend
from handsfree.platform.screen_grounder import ElementGrounder
from handsfree.platform.ui_automation import ScreenElementProviderProtocol, UIElement
from handsfree.vision.filters import CursorRingBuffer
from handsfree.vision.gestures import GestureEvent
from handsfree.voice_os.action_catalog import ACTION_BY_ID, ClassifiedAction
from handsfree.voice_os.capability_broker import ActionProposal, CapabilityBroker
from handsfree.voice_os.pipeline import (
    ActiveDesktopContext,
    ActiveNumberSelection as PendingNumberPick,
    PendingActionConfirmation as PendingConfirmation,
    VoiceOSOrchestrator,
    VoicePipelineTrace,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ArbiterHudState:
    mode: OperatingMode
    vad_speaking: bool
    face_detected: bool
    warning: str
    last_event: str
    pending_confirm_phrase: str | None
    dim_lighting: bool
    critical_low_light: bool
    idle_throttled: bool
    fps: float
    cpu_percent: float
    ram_mb: float
    profile_name: str
    tracking_mode: str
    cursor_xy: tuple[int, int] = (0, 0)
    last_click_ts: float = 0.0
    foreground_app: str = ""
    last_transcript: str = ""
    number_badges: tuple[tuple[int, tuple[int, int, int, int], str], ...] = ()
    flash_rect: tuple[int, int, int, int] | None = None
    flash_until: float = 0.0


@dataclass(slots=True)
class ArbiterStats:
    clicks_executed: int = 0
    mouth_suppressed_by_vad: int = 0
    gestures_blocked_by_mode: int = 0
    commands_blocked_by_mode: int = 0
    clicks_blocked_by_channel_lock: int = 0
    pause_release_ms: float = 0.0
    pointer_capture_to_injection_ms: float | None = None
    emergency_stops: int = 0
    face_loss_pauses: int = 0
    confirmations_prompted: int = 0
    confirmations_executed: int = 0
    dictations_typed: int = 0
    voice_apps_opened: int = 0
    voice_windows_switched: int = 0
    voice_elements_clicked: int = 0
    voice_tabs_closed: int = 0
    voice_number_badges_shown: int = 0


@dataclass(frozen=True, slots=True)
class ArbiterEvent:
    """Typed event envelope used by `resolve_batch` to enforce FR-4.3 priority order."""

    kind: str  # "emergency_stop", "voice_command", "gesture", "dictation_text", "face_tracking"
    payload: Any
    timestamp: float = 0.0


class MultimodalArbiter:
    """Single source of truth coordinating modes, cursor latching, VAD gating, and actions."""

    def __init__(
        self,
        cfg: AppConfig,
        input_backend: InputBackend,
        cursor_buffer: CursorRingBuffer,
        on_recenter: Callable[[], tuple[int, int]] | None = None,
        on_enter_scroll: Callable[[], None] | None = None,
        on_cursor_synced: Callable[[float, float], None] | None = None,
        on_dictation_enter: Callable[[], None] | None = None,
        on_dictation_exit: Callable[[], None] | None = None,
        on_resume_from_face_loss: Callable[[], None] | None = None,
        app_indexer: AppIndexerProtocol | None = None,
        screen_reader: ScreenElementProviderProtocol | None = None,
        element_grounder: ElementGrounder | None = None,
        on_switch_profile: Callable[[str], None] | None = None,
        on_speak: Callable[[str, int], None] | None = None,
        on_invalidate_speech: Callable[[int], None] | None = None,
        personalization: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.input = input_backend
        self.cursor_buffer = cursor_buffer
        self._on_recenter = on_recenter
        self._on_enter_scroll = on_enter_scroll
        self._on_cursor_synced = on_cursor_synced
        self._on_dictation_enter = on_dictation_enter
        self._on_dictation_exit = on_dictation_exit
        self._on_resume_from_face_loss = on_resume_from_face_loss
        self.app_indexer = app_indexer
        self.screen_reader = screen_reader
        self.element_grounder = element_grounder or ElementGrounder(
            accept_threshold=cfg.voice_os.grounding_accept_threshold,
            reject_threshold=cfg.voice_os.grounding_reject_threshold,
            ambiguity_margin=cfg.voice_os.grounding_ambiguity_margin,
        )
        self._on_switch_profile = on_switch_profile
        self._on_invalidate_speech = on_invalidate_speech

        self._lock = threading.RLock()
        self.mode: OperatingMode = OperatingMode.POINT
        self.stats = ArbiterStats()
        self.generation = 0
        self._practice_numbers_until = 0.0
        self._vad_speaking_until: float = 0.0
        self._vad_raw_speaking: bool = False
        self._facial_click_locked_until: float = 0.0
        self._voice_click_locked_until: float = 0.0
        self._face_detected: bool = True
        self._frame_cutoff = float("-inf")
        self._neutral_seen_at = float("-inf")
        self._paused_by_face_loss: bool = False
        self._dim_lighting: bool = False
        self._critical_low_light: bool = False
        self._idle_throttled: bool = False
        self._warning: str = ""
        self._warning_until: float = 0.0
        self._last_event: str = "Ready"
        self._fps: float = 0.0
        self._cpu_percent: float = 0.0
        self._ram_mb: float = 0.0
        self._cursor_xy: tuple[int, int] = self.input.get_cursor_pos()
        self._last_click_ts: float = 0.0
        self._last_hand_click_ts: float = -1e9
        self._last_hand_click_xy: tuple[int, int] | None = None
        self.voice_context = ActiveDesktopContext(cursor_xy=self._cursor_xy)
        self.voice_broker = CapabilityBroker(
            input_backend=input_backend,
            app_indexer=app_indexer,
            screen_reader=screen_reader,
            get_generation=lambda: self.generation,
            is_gate_closed=lambda: self.mode in {OperatingMode.PAUSED, OperatingMode.HELD},
            allowed_yaml_commands=lambda: self.cfg.audio.commands.keys(),
            allowed_shortcuts=lambda: self.cfg.audio.app_shortcuts,
            allowed_launch_cmds=self._allowed_yaml_launch_cmds,
            require_trusted_ui_for_external_send=cfg.voice_os.require_trusted_ui_for_external_send,
        )
        self.voice_orchestrator = VoiceOSOrchestrator(
            cfg=cfg,
            input_backend=input_backend,
            app_indexer=app_indexer,
            screen_reader=screen_reader,
            element_grounder=self.element_grounder,
            context=self.voice_context,
            speak=on_speak,
            personalization=personalization,
            broker=self.voice_broker,
            on_hold=lambda reason, now_ts: self.hold_pending_action(reason, now=now_ts),
            on_resume_hold=lambda now_ts: self.resume_from_hold(now=now_ts),
            on_cancel_hold=lambda now_ts: self.cancel_from_hold(now=now_ts),
            is_held=lambda: self.mode == OperatingMode.HELD,
        )

    def _allowed_yaml_launch_cmds(self) -> set[tuple[str, ...]]:
        out: set[tuple[str, ...]] = set()
        for spec in self.cfg.audio.commands.values():
            if spec.get("type") == "launch" and "cmd" in spec:
                raw_cmd = spec["cmd"]
                cmd_t = (str(raw_cmd),) if isinstance(raw_cmd, str) else tuple(str(x) for x in raw_cmd)
                if cmd_t:
                    out.add(cmd_t)
        return out

    @property
    def _pending_confirmation(self) -> PendingConfirmation | None:
        return self.voice_context.pending_confirmation

    @_pending_confirmation.setter
    def _pending_confirmation(self, value: PendingConfirmation | None) -> None:
        self.voice_context.pending_confirmation = value

    @property
    def _pending_numbers(self) -> PendingNumberPick | None:
        return self.voice_context.pending_numbers

    @_pending_numbers.setter
    def _pending_numbers(self, value: PendingNumberPick | None) -> None:
        self.voice_context.pending_numbers = value

    @property
    def _foreground_app(self) -> str:
        return self.voice_context.foreground_app

    @_foreground_app.setter
    def _foreground_app(self, value: str) -> None:
        self.voice_context.foreground_app = value

    @property
    def _last_transcript(self) -> str:
        return self.voice_context.last_transcript

    @_last_transcript.setter
    def _last_transcript(self, value: str) -> None:
        self.voice_context.last_transcript = value

    @property
    def _flash_rect(self) -> tuple[int, int, int, int] | None:
        return self.voice_context.flash_rect

    @_flash_rect.setter
    def _flash_rect(self, value: tuple[int, int, int, int] | None) -> None:
        self.voice_context.flash_rect = value

    @property
    def _flash_until(self) -> float:
        return self.voice_context.flash_until

    @_flash_until.setter
    def _flash_until(self, value: float) -> None:
        self.voice_context.flash_until = value

    @property
    def last_voice_trace(self) -> VoicePipelineTrace | None:
        return self.voice_orchestrator.last_trace

    def update_voice_os_config(
        self,
        new_cfg: AppConfig,
        *,
        element_grounder: ElementGrounder | None = None,
    ) -> None:
        self.cfg = new_cfg
        if element_grounder is not None:
            self.element_grounder = element_grounder
        self.voice_orchestrator.update_config(new_cfg, element_grounder=self.element_grounder)

    @property
    def capabilities(self) -> ModeCapabilities:
        return MODE_GATING_MATRIX[self.mode]

    def update_runtime_metrics(
        self,
        fps: float,
        cpu_percent: float,
        ram_mb: float,
        idle_throttled: bool,
        dim_lighting: bool,
        critical_low_light: bool = False,
    ) -> None:
        with self._lock:
            self._fps = fps
            self._cpu_percent = cpu_percent
            self._ram_mb = ram_mb
            self._idle_throttled = idle_throttled
            self._dim_lighting = dim_lighting
            self._critical_low_light = critical_low_light

    def set_vad_state(self, is_speaking_or_tail: bool, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._vad_raw_speaking = bool(is_speaking_or_tail)
            if is_speaking_or_tail:
                self._vad_speaking_until = ts + (self.cfg.audio.vad_tail_ms / 1000.0)

    def is_mouth_suppressed(self, now: float | None = None) -> bool:
        if not self.cfg.arbiter.vad_mouth_suppression_enabled:
            return False
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            return self._vad_raw_speaking or (ts <= self._vad_speaking_until)

    def set_warning(self, message: str, duration_sec: float = 3.0, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._warning = message
            self._warning_until = ts + duration_sec

    def set_transcript(self, text: str) -> None:
        with self._lock:
            self._last_transcript = " ".join((text or "").split())

    def set_foreground_app(self, title: str) -> None:
        with self._lock:
            title = " ".join((title or "").split())
            if title != self._foreground_app:
                self._foreground_app = title
                self.voice_orchestrator.notify_focus_changed(title)

    @property
    def is_clarifying(self) -> bool:
        with self._lock:
            return self.voice_context.pending_clarification is not None

    def anchor_deictic_pointer(self, ts: float | None = None) -> None:
        now = time.perf_counter() if ts is None else float(ts)
        with self._lock:
            self.voice_orchestrator.anchor_deictic_pointer(self._cursor_xy[0], self._cursor_xy[1], now)

    def is_number_mode_active(self, now: float | None = None) -> bool:
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            if self._pending_numbers is not None and ts > self._pending_numbers.expires_at:
                self._pending_numbers = None
            return self._pending_numbers is not None or 0 < ts < self._practice_numbers_until

    @property
    def has_active_number_badges(self) -> bool:
        return self.is_number_mode_active(now=None)

    def get_prompt_bias_context(self, max_labels: int = 40) -> tuple[list[str], list[str]]:
        """Collect foreground UI element labels + installed app names to bias Whisper."""
        labels: list[str] = []
        apps: list[str] = []
        if self.screen_reader is not None:
            try:
                elems = self.screen_reader.read_foreground_elements(force_refresh=False)
                labels = [el.name for el in elems[:max(1, int(max_labels))]]
            except Exception:
                labels = []
        if self.app_indexer is not None:
            try:
                apps = self.app_indexer.top_app_names(limit=20)
            except Exception:
                apps = []
        return labels, apps

    def hud_state(self, now: float | None = None) -> ArbiterHudState:
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            if self._pending_confirmation and ts > self._pending_confirmation.expires_at:
                self._pending_confirmation = None
            if self._pending_numbers and ts > self._pending_numbers.expires_at:
                self._pending_numbers = None
            warning = self._warning if ts <= self._warning_until else ""
            if self._pending_confirmation is not None:
                warning = f'CONFIRM: "{self._pending_confirmation.phrase}"?'
            elif not self._face_detected and self.cfg.tracking_mode != "voice" and not warning:
                if self.cfg.tracking_mode == "hand" and not self._paused_by_face_loss:
                    warning = "Show open hand"
                else:
                    warning = "FACE LOST"
            badges = (
                tuple(
                    (idx + 1, el.rect, el.name)
                    for idx, el in enumerate(self._pending_numbers.candidates)
                )
                if self._pending_numbers is not None
                else ()
            )
            return ArbiterHudState(
                mode=self.mode,
                vad_speaking=self.is_mouth_suppressed(ts),
                face_detected=self._face_detected,
                warning=warning,
                last_event=self._last_event,
                pending_confirm_phrase=(
                    self._pending_confirmation.phrase if self._pending_confirmation else None
                ),
                dim_lighting=self._dim_lighting,
                critical_low_light=self._critical_low_light,
                idle_throttled=self._idle_throttled,
                fps=self._fps,
                cpu_percent=self._cpu_percent,
                ram_mb=self._ram_mb,
                profile_name=self.cfg.profile_name,
                tracking_mode=self.cfg.tracking_mode,
                cursor_xy=self._cursor_xy,
                last_click_ts=self._last_click_ts,
                foreground_app=self._foreground_app,
                last_transcript=self._last_transcript,
                number_badges=badges,
                flash_rect=self._flash_rect,
                flash_until=self._flash_until,
            )

    def set_mode(self, mode: OperatingMode, event_label: str | None = None, warning: str = "") -> None:
        with self._lock:
            self.generation += 1
            self._practice_numbers_until = 0.0
            self.mode = mode
            self._paused_by_face_loss = False
            if event_label:
                self._last_event = event_label
            if warning:
                self.set_warning(warning, duration_sec=5.0)

    def hold_pending_action(self, reason: str = "HELD — Say 'I'm ready' to continue", now: float | None = None) -> None:
        """Stop speech & close dispatch gate immediately while preserving pending draft."""
        ts = time.perf_counter() if now is None else float(now)
        was_dictation = False
        new_gen = 0
        with self._lock:
            was_dictation = self.mode == OperatingMode.DICTATION
            self.generation += 1
            new_gen = self.generation
            if self.mode != OperatingMode.PAUSED:
                self.mode = OperatingMode.HELD
            self._practice_numbers_until = 0.0
            self.input.release_all()
            self.cursor_buffer.unlatch()
            self.voice_orchestrator.hold_active_work(reason, ts)
            self._last_event = reason
            self.set_warning(reason, duration_sec=6.0, now=ts)
        if self._on_invalidate_speech is not None:
            try:
                self._on_invalidate_speech(new_gen)
            except Exception:
                pass
        if was_dictation and self._on_dictation_exit:
            self._on_dictation_exit()

    def resume_from_hold(self, now: float | None = None) -> bool:
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            if self.mode != OperatingMode.HELD:
                return False
            self.generation += 1
            self.mode = OperatingMode.POINT
            self._warning = ""
            self._last_event = self.voice_orchestrator.resume_from_hold(ts)
            return True

    def cancel_from_hold(self, now: float | None = None) -> None:
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            self.generation += 1
            if self.mode == OperatingMode.HELD:
                self.mode = OperatingMode.POINT
            self.voice_orchestrator.clear_pending_dialogue()
            self.voice_context.pending_draft = None
            self.voice_context.pending_hold_summary = ""
            self._last_event = "Cancelled"
            self.set_warning("Cancelled", duration_sec=2.0, now=ts)

    def emergency_stop(self, reason: str = "Emergency stop", now: float | None = None) -> None:
        """Always-on kill switch: release held buttons/latches and enter PAUSED."""
        new_gen = 0
        with self._lock:
            started = time.perf_counter()
            was_dictation = self.mode == OperatingMode.DICTATION
            self.mode = OperatingMode.PAUSED
            self.generation += 1
            new_gen = self.generation
            self._practice_numbers_until = 0.0
            self.input.release_all()
            self.stats.pause_release_ms = (time.perf_counter() - started) * 1000
            self.cursor_buffer.unlatch()
            self.voice_orchestrator.clear_pending_dialogue()
            self.stats.emergency_stops += 1
            self._last_event = reason
            self.set_warning(reason, duration_sec=4.0, now=now)
        if self._on_invalidate_speech is not None:
            try:
                self._on_invalidate_speech(new_gen)
            except Exception:
                pass
        if was_dictation and self._on_dictation_exit:
            self._on_dictation_exit()

    def _resume(self, label: str) -> bool:
        if self.mode not in {OperatingMode.PAUSED, OperatingMode.HELD}:
            return False
        if self.mode == OperatingMode.HELD:
            self.generation += 1
            self._warning = ""
            self.mode = OperatingMode.POINT
            self._last_event = self.voice_orchestrator.resume_from_hold(time.perf_counter())
            return True
        if self._paused_by_face_loss:
            if not self._face_detected or time.perf_counter() - self._neutral_seen_at > self.cfg.camera.face_loss_pause_sec:
                return False
            self._frame_cutoff = time.perf_counter()
            if self._on_resume_from_face_loss:
                self._on_resume_from_face_loss()
        self._paused_by_face_loss = False
        self._warning = ""
        self.generation += 1
        self.mode = OperatingMode.POINT
        self._last_event = label
        return True

    def toggle_pause(self, now: float | None = None) -> OperatingMode:
        with self._lock:
            if self.mode in {OperatingMode.PAUSED, OperatingMode.HELD}:
                self._resume("Resumed -> POINT")
                return self.mode
            self.emergency_stop("Paused by user", now=now)
            return self.mode

    def recenter_pointer(self) -> None:
        with self._lock:
            if self._on_recenter is not None:
                cx, cy = self._on_recenter()
                self.input.move_to(cx, cy)
                self.cursor_buffer.clear()
                self.cursor_buffer.push(time.monotonic(), cx, cy)
                self._last_event = "Recentered"

    def inject_pointer(self, x: int, y: int, generation: int, capture_ts: float | None) -> bool:
        """Serialize the final movement with pause, release and gesture latching."""
        with self._lock:
            if generation != self.generation or self.mode not in {OperatingMode.POINT, OperatingMode.DRAG}:
                return False
            if self.cursor_buffer.is_latched:
                return False
            self.input.move_to(x, y)
            injected = time.perf_counter()
            if capture_ts is not None:
                self.stats.pointer_capture_to_injection_ms = (injected - capture_ts) * 1000
            self.voice_orchestrator.notify_pointer_moved(x, y, injected)
            self.record_cursor_position(x, y, now=injected)
            return True

    def record_cursor_position(self, px: int, py: int, now: float | None = None) -> None:
        """Update cached cursor position & ring buffer from high-frequency interpolator."""
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            self._cursor_xy = (int(px), int(py))
            self.cursor_buffer.push(ts, px, py)

    @contextmanager
    def tracking_frame(self, capture_ts: float | None, detected: bool, neutral: Callable[[], bool]):
        """Order an entire vision decision against camera loss, pause and resume."""
        with self._lock:
            if capture_ts is None and self._frame_cutoff != float("-inf"):
                yield False
                return
            if capture_ts is not None:
                if capture_ts <= self._frame_cutoff:
                    yield False
                    return
                self._frame_cutoff = capture_ts
            if self._paused_by_face_loss:
                self._face_detected = detected
                ready = detected and neutral()
                self._neutral_seen_at = capture_ts if ready and capture_ts is not None else float("-inf")
                self._last_event = ("Paused. Neutral pose ready. Press Ctrl+Shift+P or say wake."
                                    if ready else "Paused. Show a relaxed face or an open hand.")
                self._warning = self._last_event
                yield False
                return
            yield True

    def handle_face_tracking(
        self,
        face_detected: bool,
        face_lost_timeout: bool,
        timestamp: float,
        cursor_xy: tuple[int, int] | None = None,
        scroll_ticks: int = 0,
        inject_move: bool = True,
    ) -> None:
        """Route pointer movement or scroll ticks according to Mode Gating Matrix."""
        with self._lock:
            self._face_detected = face_detected
            if not face_detected:
                self._neutral_seen_at = float("-inf")
                self._frame_cutoff = max(self._frame_cutoff, time.perf_counter())
                if self.mode == OperatingMode.DRAG or (face_lost_timeout and self.mode != OperatingMode.PAUSED):
                    # Safely release held drag if tracking was lost mid-drag!
                    was_dict = self.mode == OperatingMode.DICTATION
                    self.mode = OperatingMode.PAUSED
                    self.generation += 1
                    self._pending_numbers = None
                    self.input.release_all()
                    self.cursor_buffer.unlatch()
                    self.voice_orchestrator.clear_pending_dialogue()
                    self._paused_by_face_loss = True
                    self.stats.face_loss_pauses += 1
                    logger.info("FACE_LOST -> PAUSED")
                    self._last_event = "Paused. Tracking lost. Show a relaxed face or an open hand."
                    self.set_warning(self._last_event, duration_sec=4.0, now=timestamp)
                    if was_dict and self._on_dictation_exit:
                        self._on_dictation_exit()
                return

            if self.mode == OperatingMode.PAUSED and self._paused_by_face_loss:
                self._last_event = "Tracking recovered. Resume when ready."
                return

            caps = MODE_GATING_MATRIX[self.mode]
            if caps.head_pointer and cursor_xy is not None:
                if self.cursor_buffer.is_latched:
                    # Keep pointer frozen at latched coordinate while gesture is held
                    latched = self.cursor_buffer.latched_position
                    if latched is not None:
                        lx, ly = int(round(latched[0])), int(round(latched[1]))
                        self.input.move_to(lx, ly)
                        if self._on_cursor_synced:
                            self._on_cursor_synced(lx, ly)
                else:
                    px, py = int(cursor_xy[0]), int(cursor_xy[1])
                    self._cursor_xy = (px, py)
                    self.cursor_buffer.push(timestamp, px, py)
                    if inject_move:
                        self.input.move_to(px, py)
            elif caps.head_scroll and scroll_ticks != 0:
                self.input.scroll(dx=0, dy=int(scroll_ticks))

    def _is_gesture_allowed(self, ev: GestureEvent) -> bool:
        caps = MODE_GATING_MATRIX[self.mode]
        action = ev.action

        if ev.channel == "hand":
            return self.mode in {OperatingMode.POINT, OperatingMode.DRAG}

        if ev.channel == "eye_brow":
            policy = caps.eye_brow_policy
            if policy == "none":
                return False
            if policy == "wake_only":
                return action == "pause_toggle"
            if policy == "exit_only":
                return action in {"scroll_toggle", "scroll_exit", "pause_toggle"}
            if policy == "release_only":
                return action in {"drag_toggle", "drag_end", "pause_toggle"}
            return True

        if ev.channel == "mouth":
            # Critical Conflict Fix #1: suppress all mouth gestures while speaking + 300ms tail
            if self.is_mouth_suppressed(ev.timestamp):
                if ev.phase in {"onset", "trigger"}:
                    self.stats.mouth_suppressed_by_vad += 1
                return False

            policy = caps.mouth_policy
            if policy == "none":
                return False
            if policy == "exit_only":
                return action in {"scroll_toggle", "scroll_exit"}
            if policy == "hold_release":
                return action in {"drag_toggle", "drag_end"}
            return True

        return False

    def _latch_config_for(self, ev: GestureEvent) -> tuple[bool, float]:
        if not self.cfg.cursor_latch.enabled:
            return (False, 0.0)
        if ev.channel != "hand":
            return (True, float(self.cfg.cursor_latch.rewind_ms))
        if self.cfg.hand.gesture_scheme == "pinch_click" and self.cfg.hand.rewind_ms > 0.0:
            return (True, float(self.cfg.hand.rewind_ms))
        return (False, 0.0)

    def _double_pinch_anchor(self, ev: GestureEvent) -> tuple[float, float] | None:
        if ev.channel != "hand" or ev.action != "left_click" or self._last_hand_click_xy is None:
            return None
        win_sec = float(self.cfg.hand.double_tap_window_ms) / 1000.0
        if (ev.timestamp - self._last_hand_click_ts) > win_sec:
            return None
        lx, ly = self._last_hand_click_xy
        if math.hypot(self._cursor_xy[0] - lx, self._cursor_xy[1] - ly) <= 45.0:
            return (float(lx), float(ly))
        return None

    def handle_gesture_event(self, ev: GestureEvent) -> bool:
        """Process a gesture onset/trigger/release/cancel under Mode Gating and Cursor Latch."""
        with self._lock:
            if ev.phase == "cancel":
                self.cursor_buffer.unlatch()
                return False

            if ev.phase == "release":
                # Support hold-to-drag on release (both configured mouth hold and hand pinch-drag)
                item_cfg = self.cfg.gestures.items.get(ev.gesture_name)
                is_hold_release = (item_cfg is not None and item_cfg.trigger_mode == "hold") or (
                    ev.channel == "hand" and ev.gesture_name in {"hand_pinch_drag", "hand_middle_pinch_drag"}
                )
                if (
                    self.mode == OperatingMode.DRAG
                    and is_hold_release
                    and ev.action in {"drag_toggle", "drag_end"}
                ):
                    self.input.mouse_up("left")
                    self.mode = OperatingMode.POINT
                    self._last_event = "Dropped -> POINT"
                self.cursor_buffer.unlatch()
                return True

            if not self._is_gesture_allowed(ev):
                if ev.phase == "trigger":
                    self.stats.gestures_blocked_by_mode += 1
                return False

            if ev.phase == "onset":
                # Freeze cursor on facial/hand pinch onset so click motion cannot pull pointer off-target.
                allow_latch, rewind_ms = self._latch_config_for(ev)
                if allow_latch and ev.action in {
                    "left_click",
                    "right_click",
                    "double_click",
                    "drag_toggle",
                }:
                    rewound = self.cursor_buffer.latch(
                        ev.onset_timestamp,
                        rewind_ms=rewind_ms,
                        override_pos=self._double_pinch_anchor(ev),
                    )
                    if rewound is not None:
                        rx, ry = int(round(rewound[0])), int(round(rewound[1]))
                        self._cursor_xy = (rx, ry)
                        self.input.move_to(rx, ry)
                        if self._on_cursor_synced:
                            self._on_cursor_synced(rx, ry)
                return True

            if ev.phase == "trigger":
                return self._execute_gesture_action(ev)

            return False

    def _apply_rewound_cursor(self, ev: GestureEvent) -> None:
        allow_latch, rewind_ms = self._latch_config_for(ev)
        if not allow_latch:
            return
        pos = self.cursor_buffer.latched_position
        if pos is None:
            pos = self.cursor_buffer.get_rewound_position(
                ev.onset_timestamp,
                rewind_ms=rewind_ms,
            )
        if pos is not None:
            rx, ry = int(round(pos[0])), int(round(pos[1]))
            self._cursor_xy = (rx, ry)
            self.input.move_to(rx, ry)
            if self._on_cursor_synced:
                self._on_cursor_synced(rx, ry)

    def _execute_gesture_action(self, ev: GestureEvent) -> bool:
        action = ev.action

        if action == "pause_toggle":
            if self.mode == OperatingMode.PAUSED:
                return self._resume("Woke via eye closure -> POINT")
            else:
                self.emergency_stop("Paused via eye closure", now=ev.timestamp)
            return True

        if action == "left_click":
            if ev.timestamp < self._facial_click_locked_until:
                self.stats.clicks_blocked_by_channel_lock += 1
                return False
            self._apply_rewound_cursor(ev)
            self.input.click("left", 1)
            self._last_click_ts = time.perf_counter()
            if ev.channel == "hand":
                self._last_hand_click_ts = ev.timestamp
                self._last_hand_click_xy = self._cursor_xy
            self._voice_click_locked_until = ev.timestamp + (
                self.cfg.arbiter.cross_modality_click_lock_ms / 1000.0
            )
            self.stats.clicks_executed += 1
            self._last_event = "Pinch click" if ev.channel == "hand" else "Left click"
            return True

        if action == "right_click":
            if ev.timestamp < self._facial_click_locked_until:
                self.stats.clicks_blocked_by_channel_lock += 1
                return False
            self._apply_rewound_cursor(ev)
            self.input.click("right", 1)
            self._last_click_ts = time.perf_counter()
            self._voice_click_locked_until = ev.timestamp + (
                self.cfg.arbiter.cross_modality_click_lock_ms / 1000.0
            )
            self.stats.clicks_executed += 1
            self._last_event = "Right click"
            return True

        if action == "double_click":
            if ev.timestamp < self._facial_click_locked_until:
                self.stats.clicks_blocked_by_channel_lock += 1
                return False
            self._apply_rewound_cursor(ev)
            self.input.click("left", 2)
            self._last_click_ts = time.perf_counter()
            self._voice_click_locked_until = ev.timestamp + (
                self.cfg.arbiter.cross_modality_click_lock_ms / 1000.0
            )
            self.stats.clicks_executed += 1
            self._last_event = "Double click"
            return True

        if action in {"drag_toggle", "drag_end"}:
            if self.mode == OperatingMode.DRAG:
                if ev.gesture_name == "hand_pinch_drag":
                    return True
                self._apply_rewound_cursor(ev)
                self.input.mouse_up("left")
                self.cursor_buffer.unlatch()
                self.mode = OperatingMode.POINT
                self._last_event = "Drop -> POINT"
            elif action == "drag_toggle":
                self._apply_rewound_cursor(ev)
                self.input.mouse_down("left")
                self.cursor_buffer.unlatch()  # Allow head movement while dragging!
                self.mode = OperatingMode.DRAG
                self._last_event = "Drag started"
            return True

        if action in {"scroll_toggle", "scroll_exit"}:
            if self.mode == OperatingMode.SCROLL:
                self.mode = OperatingMode.POINT
                self._last_event = "Exit scroll -> POINT"
            elif action == "scroll_toggle":
                self.mode = OperatingMode.SCROLL
                if self._on_enter_scroll:
                    self._on_enter_scroll()
                self._last_event = "Scroll mode"
            return True

        return False

    def handle_voice_command(self, phrase: str, now: float | None = None, *, expected_generation: int | None = None) -> bool:
        """Process a recognized closed-grammar voice command under Mode Gating Matrix."""
        ts = time.monotonic() if now is None else float(now)
        clean = " ".join(phrase.lower().strip().split())
        if not clean:
            return False

        with self._lock:
            if expected_generation is not None and expected_generation != self.generation:
                return False
            # Expire stale destructive confirmations
            if self._pending_confirmation and ts > self._pending_confirmation.expires_at:
                self._pending_confirmation = None

            # Emergency "sleep" ALWAYS overrides any mode or active drag/dictation
            if clean == self.cfg.audio.sleep_phrase:
                self.emergency_stop("Sleep command -> PAUSED", now=ts)
                return True

            # Soft-hold interruption works across active modes without wiping draft context
            if clean in {"wait", "wait wait", "wait wait wait", "hold on", "stop"}:
                self.hold_pending_action(f"Interrupted ('{clean}')", now=ts)
                return True

            caps = MODE_GATING_MATRIX[self.mode]

            # Strict mode gating for PAUSED
            if caps.voice_policy == "wake_only":
                if clean == self.cfg.audio.wake_phrase:
                    return self._resume("Voice wake -> POINT")
                self.stats.commands_blocked_by_mode += 1
                return False

            # Strict mode gating for HELD
            if caps.voice_policy == "hold_only":
                if clean in {
                    "i'm ready",
                    "im ready",
                    "i am ready",
                    "ready",
                    "continue",
                    "resume",
                    "go ahead",
                    "go on",
                    self.cfg.audio.wake_phrase,
                }:
                    return self._resume("Resumed from hold -> POINT")
                if clean in {
                    "cancel the whole thing",
                    "cancel all",
                    "forget it",
                    "never mind",
                    self.cfg.audio.cancel_phrase.lower(),
                }:
                    self.cancel_from_hold(ts)
                    return True
                self.stats.commands_blocked_by_mode += 1
                return False

            # Strict mode gating for DICTATION (exit phrase only!)
            if caps.voice_policy == "exit_only":
                if clean == self.cfg.audio.exit_dictation_phrase:
                    self.mode = OperatingMode.POINT
                    self._last_event = "Exit dictation -> POINT"
                    if self._on_dictation_exit:
                        self._on_dictation_exit()
                    return True
                self.stats.commands_blocked_by_mode += 1
                return False

            # Strict mode gating for DRAG ("drop" only!)
            if caps.voice_policy == "drop_only":
                spec = self.cfg.audio.commands.get(clean)
                if clean == "drop" or (spec and spec.get("action") == "drag_end"):
                    res = self.voice_broker.execute(
                        ActionProposal(
                            action_id="drag_end",
                            operation="mouse_up",
                            mouse_button="left",
                            target_identity=clean,
                            generation=self.generation,
                            foreground_identity=self.voice_orchestrator.foreground_identity(),
                        ),
                        now=ts,
                        skip_dedup=True,
                    )
                    if not res.ok:
                        self.set_warning(res.detail, now=ts)
                        return False
                    self.cursor_buffer.unlatch()
                    self.mode = OperatingMode.POINT
                    self._last_event = "Voice drop -> POINT"
                    return True
                self.stats.commands_blocked_by_mode += 1
                return False

            # Handle confirmation flow for destructive commands (FR-3.4):
            # Confirm ("confirm" or "yes") executes; any other phrase or timeout cancels safely.
            if self._pending_confirmation is not None:
                pending = self._pending_confirmation
                self._pending_confirmation = None
                if clean in {self.cfg.audio.confirm_phrase.lower(), "confirm", "yes"}:
                    if not self.voice_orchestrator.confirmation_target_matches(pending):
                        self.voice_broker.invalidate_all_approvals()
                        return False
                    self.stats.confirmations_executed += 1
                    if pending.ui_element is not None:
                        return self._invoke_ui_element(
                            pending.ui_element,
                            button=pending.ui_button,
                            count=pending.ui_count,
                            ts=ts,
                            action_id=pending.action_id or "select_left",
                            approval_id=pending.approval_id,
                            target_identity=pending.target_identity or pending.ui_element.name,
                        )
                    if pending.command_spec is not None:
                        return self._execute_command_spec(
                            pending.phrase,
                            pending.command_spec,
                            ts,
                            generation=self.generation,
                            approval_id=pending.approval_id,
                        )
                    return False
                self.voice_broker.invalidate_all_approvals()
                self._last_event = "Cancelled"
                self.set_warning(f"Cancelled '{pending.phrase}'", duration_sec=2.0, now=ts)
                return clean in {self.cfg.audio.cancel_phrase.lower(), "cancel"}

            spec = self.cfg.audio.commands.get(clean)
            if spec is None:
                return False

            destructive_set = {c.lower().strip() for c in self.cfg.audio.destructive_commands}
            if bool(spec.get("confirm", False)) or (clean in destructive_set):
                fg = self.voice_orchestrator.foreground_identity()
                action_id = (
                    "close_window"
                    if clean == "close window"
                    else ("press_delete" if clean in {"delete", "press delete"} else "yaml_command")
                )
                appr = self.voice_broker.issue_approval(
                    action_id=action_id,
                    target_identity=clean,
                    foreground_identity=fg,
                    draft_revision=0,
                    generation=self.generation,
                    ttl_sec=self.cfg.audio.confirmation_timeout_sec,
                    now=ts,
                )
                self._pending_confirmation = PendingConfirmation(
                    phrase=clean,
                    foreground=fg,
                    command_spec=spec,
                    expires_at=ts + self.cfg.audio.confirmation_timeout_sec,
                    action_id=action_id,
                    target_identity=clean,
                    approval_id=appr.approval_id,
                )
                self.stats.confirmations_prompted += 1
                self._last_event = f"Confirm '{clean}'?"
                self.set_warning(
                    f"Say '{self.cfg.audio.confirm_phrase}' or 'yes' to {clean} (or 'cancel')",
                    duration_sec=self.cfg.audio.confirmation_timeout_sec,
                    now=ts,
                )
                return True

            return self._execute_command_spec(clean, spec, ts, generation=self.generation)

    def _execute_command_spec(
        self,
        phrase: str,
        spec: dict[str, Any],
        ts: float,
        *,
        generation: int | None = None,
        approval_id: str | None = None,
    ) -> bool:
        gen = self.generation if generation is None else int(generation)
        fg = self.voice_orchestrator.foreground_identity()
        phrase_clean = phrase.lower().strip()
        cmd_type = spec.get("type", "")
        if cmd_type == "mouse":
            action = spec.get("action", "")
            if action in {"left_click", "right_click", "double_click"}:
                if ts < self._voice_click_locked_until:
                    self.stats.clicks_blocked_by_channel_lock += 1
                    return False
                cand_id = {"left_click": "raw_left_click", "right_click": "raw_right_click", "double_click": "raw_double_click"}[action]
                res = self.voice_broker.execute(
                    ActionProposal(
                        action_id=cand_id if cand_id in ACTION_BY_ID else "yaml_command",
                        operation="mouse_click",
                        mouse_button="right" if action == "right_click" else "left",
                        click_count=2 if action == "double_click" else 1,
                        target_identity=phrase_clean,
                        generation=gen,
                        foreground_identity=fg,
                    ),
                    now=ts,
                    skip_dedup=True,
                )
                if not res.ok:
                    self.set_warning(res.detail, now=ts)
                    return False
                self._facial_click_locked_until = ts + (
                    self.cfg.arbiter.cross_modality_click_lock_ms / 1000.0
                )
                self._last_click_ts = time.perf_counter()
                self.stats.clicks_executed += 1
            elif action in {"scroll_down", "scroll_up"}:
                cand_id = "scroll_down" if action == "scroll_down" else "scroll_up"
                res = self.voice_broker.execute(
                    ActionProposal(
                        action_id=cand_id if cand_id in ACTION_BY_ID else "yaml_command",
                        operation="scroll",
                        scroll_dx=0,
                        scroll_dy=-4 if action == "scroll_down" else 4,
                        target_identity=phrase_clean,
                        generation=gen,
                        foreground_identity=fg,
                    ),
                    now=ts,
                    skip_dedup=True,
                )
                if not res.ok:
                    self.set_warning(res.detail, now=ts)
                    return False
            self._last_event = f"Voice: {phrase}"
            return True

        if cmd_type == "scroll":
            dx = int(spec.get("dx", 0))
            dy = int(spec.get("dy", 0))
            cand_id = "scroll_down" if dy < 0 else ("scroll_up" if dy > 0 else ("scroll_left" if dx < 0 else "scroll_right"))
            res = self.voice_broker.execute(
                ActionProposal(
                    action_id=cand_id if cand_id in ACTION_BY_ID else "yaml_command",
                    operation="scroll",
                    scroll_dx=dx,
                    scroll_dy=dy,
                    target_identity=phrase_clean,
                    generation=gen,
                    foreground_identity=fg,
                ),
                now=ts,
                skip_dedup=True,
            )
            if not res.ok:
                self.set_warning(res.detail, now=ts)
                return False
            self._last_event = f"Voice: {phrase}"
            return True

        if cmd_type == "pointer":
            if spec.get("action") == "recenter":
                self.recenter_pointer()
                return True
            return False

        if cmd_type == "key":
            key_name = str(spec.get("key", ""))
            if key_name:
                key_low = key_name.lower().strip()
                cand_id = {
                    "enter": "press_enter",
                    "return": "press_enter",
                    "esc": "press_escape",
                    "escape": "press_escape",
                    "backspace": "press_backspace",
                    "delete": "press_delete",
                    "del": "press_delete",
                    "pageup": "page_up",
                    "pagedown": "page_down",
                    "f5": "refresh",
                }.get(key_low, phrase_clean.replace(" ", "_"))
                act_id = cand_id if cand_id in ACTION_BY_ID else "yaml_command"
                res = self.voice_broker.execute(
                    ActionProposal(
                        action_id=act_id,
                        operation="key",
                        key_name=key_name,
                        target_identity=phrase_clean,
                        generation=gen,
                        foreground_identity=fg,
                        approval_id=approval_id,
                    ),
                    now=ts,
                    skip_dedup=True,
                )
                if not res.ok:
                    self.set_warning(res.detail, now=ts)
                    return False
                self._last_event = f"Key: {phrase}"
                return True
            return False

        if cmd_type == "hotkey":
            keys = tuple(str(k) for k in spec.get("keys", []))
            if keys:
                norm = tuple(k.lower().strip() for k in keys)
                cand_id = {
                    ("alt", "f4"): "close_window",
                    ("ctrl", "w"): "close_tab",
                    ("ctrl", "t"): "new_tab",
                    ("ctrl", "shift", "t"): "reopen_tab",
                    ("ctrl", "tab"): "next_tab",
                    ("ctrl", "shift", "tab"): "prev_tab",
                    ("ctrl", "s"): "save",
                    ("ctrl", "shift", "s"): "save_as",
                    ("ctrl", "f"): "find_text",
                    ("ctrl", "c"): "copy",
                    ("ctrl", "v"): "paste",
                    ("ctrl", "x"): "cut",
                    ("ctrl", "z"): "undo",
                    ("ctrl", "y"): "redo",
                    ("ctrl", "a"): "select_all",
                    ("ctrl", "l"): "address_bar",
                }.get(norm, phrase_clean.replace(" ", "_"))
                act_id = cand_id if cand_id in ACTION_BY_ID else "yaml_command"
                res = self.voice_broker.execute(
                    ActionProposal(
                        action_id=act_id,
                        operation="hotkey",
                        keys=keys,
                        target_identity=phrase_clean,
                        generation=gen,
                        foreground_identity=fg,
                        approval_id=approval_id,
                    ),
                    now=ts,
                    skip_dedup=True,
                )
                if res.modal_detected:
                    self._last_event = res.detail
                    self.set_warning(res.detail, duration_sec=3.5, now=ts)
                    return True
                if not res.ok:
                    self.set_warning(res.detail, now=ts)
                    return False
                self._last_event = f"Hotkey: {phrase}"
                return True
            return False

        if cmd_type == "launch":
            if "cmd" in spec:
                raw_cmd = spec["cmd"]
                cmd_t = (str(raw_cmd),) if isinstance(raw_cmd, str) else tuple(str(x) for x in raw_cmd)
                res = self.voice_broker.execute(
                    ActionProposal(
                        action_id="yaml_command",
                        operation="launch_app",
                        target_identity=phrase_clean,
                        shortcut_cmd=cmd_t,
                        generation=gen,
                        foreground_identity=fg,
                    ),
                    now=ts,
                    skip_dedup=True,
                )
                self._last_event = f"Launch: {phrase}" if res.ok else res.detail
                if not res.ok:
                    self.set_warning(res.detail, now=ts)
                return res.ok
            target = str(spec.get("target", ""))
            cmd_list = self.cfg.audio.app_shortcuts.get(target)
            if cmd_list:
                res = self.voice_broker.execute(
                    ActionProposal(
                        action_id="open_app",
                        operation="launch_app",
                        target_identity=target,
                        shortcut_cmd=tuple(str(x) for x in cmd_list),
                        generation=gen,
                        foreground_identity=fg,
                    ),
                    now=ts,
                    skip_dedup=True,
                )
                self._last_event = f"Launch: {target}" if res.ok else res.detail
                if not res.ok:
                    self.set_warning(res.detail, now=ts)
                return res.ok
            return False

        if cmd_type == "mode":
            target_mode = str(spec.get("target", "")).lower().strip()
            action = str(spec.get("action", ""))
            if not action and target_mode:
                action = {
                    "paused": "sleep",
                    "point": "wake",
                    "dictation": "dictation_start",
                    "scroll": "scroll_toggle",
                    "drag": "drag_start",
                }.get(target_mode, "")
            if action == "drag_start":
                res = self.voice_broker.execute(
                    ActionProposal(
                        action_id="drag_start",
                        operation="mouse_down",
                        mouse_button="left",
                        target_identity=phrase_clean,
                        generation=gen,
                        foreground_identity=fg,
                    ),
                    now=ts,
                    skip_dedup=True,
                )
                if not res.ok:
                    self.set_warning(res.detail, now=ts)
                    return False
                self.mode = OperatingMode.DRAG
                self._last_event = "Voice drag"
                return True
            if action == "drag_end":
                res = self.voice_broker.execute(
                    ActionProposal(
                        action_id="drag_end",
                        operation="mouse_up",
                        mouse_button="left",
                        target_identity=phrase_clean,
                        generation=gen,
                        foreground_identity=fg,
                    ),
                    now=ts,
                    skip_dedup=True,
                )
                if not res.ok:
                    self.set_warning(res.detail, now=ts)
                    return False
                self.mode = OperatingMode.POINT
                self._last_event = "Voice drop"
                return True
            if action == "scroll_toggle":
                if self.mode == OperatingMode.SCROLL:
                    self.mode = OperatingMode.POINT
                    self._last_event = "Exit scroll"
                else:
                    self.mode = OperatingMode.SCROLL
                    if self._on_enter_scroll:
                        self._on_enter_scroll()
                    self._last_event = "Scroll mode"
                return True
            if action == "scroll_exit":
                if self.mode == OperatingMode.SCROLL:
                    self.mode = OperatingMode.POINT
                    self._last_event = "Exit scroll"
                return True
            if action == "dictation_start":
                if not self.cfg.audio.dictation_enabled:
                    return False
                self.input.release_all()
                self.cursor_buffer.unlatch()
                self.mode = OperatingMode.DICTATION
                self._last_event = "Dictation ON"
                if self._on_dictation_enter:
                    self._on_dictation_enter()
                return True
            if action == "dictation_stop":
                self.mode = OperatingMode.POINT
                if self._on_dictation_exit:
                    self._on_dictation_exit()
                self._last_event = "Dictation OFF"
                return True
            if action == "wake":
                return self._resume("Wake -> POINT")
            if action == "sleep":
                self.emergency_stop("Sleep command -> PAUSED", now=ts)
                return True

        return False

    def handle_dictation_text(self, text: str, now: float | None = None, *, expected_generation: int | None = None, allow_insert: bool = True) -> bool:
        """Handle free-form transcribed text ONLY in DICTATION mode.

        Hard-separated from Command mode: only exit_dictation_phrase or emergency sleep
        can transition out of DICTATION; phrases like 'open chrome' are typed verbatim.
        """
        ts = time.monotonic() if now is None else float(now)
        raw = " ".join(text.strip().split())
        if not raw:
            return False
        lowered = raw.lower().strip(".,!? ")

        with self._lock:
            if expected_generation is not None and expected_generation != self.generation:
                return False
            if lowered == self.cfg.audio.sleep_phrase:
                self.emergency_stop("Sleep command -> PAUSED", now=ts)
                return True

            if self.mode != OperatingMode.DICTATION:
                return False

            if lowered == self.cfg.audio.exit_dictation_phrase:
                self.mode = OperatingMode.POINT
                self._last_event = "Exit dictation -> POINT"
                if self._on_dictation_exit:
                    self._on_dictation_exit()
                return True

            if not allow_insert:
                self.set_warning("Dictation cancelled: check the focused text field", now=ts)
                return False
            res = self.voice_broker.execute(
                ActionProposal(
                    action_id="type_text",
                    operation="type_text",
                    payload_text=raw + " ",
                    submit=False,
                    target_identity="dictation_focus",
                    generation=self.generation,
                    foreground_identity=self.voice_orchestrator.foreground_identity(),
                ),
                now=ts,
                skip_dedup=True,
            )
            if not res.ok:
                self.set_warning(res.detail, now=ts)
                return False
            self.stats.dictations_typed += 1
            self._last_event = f"Typed: {raw[:24]}"
            return True

    def _stats_hooks(self) -> dict[str, Callable[[], None]]:
        return {
            "clicks_executed": lambda: setattr(self.stats, "clicks_executed", self.stats.clicks_executed + 1),
            "confirmations_prompted": lambda: setattr(self.stats, "confirmations_prompted", self.stats.confirmations_prompted + 1),
            "confirmations_executed": lambda: setattr(self.stats, "confirmations_executed", self.stats.confirmations_executed + 1),
            "dictations_typed": lambda: setattr(self.stats, "dictations_typed", self.stats.dictations_typed + 1),
            "voice_apps_opened": lambda: setattr(self.stats, "voice_apps_opened", self.stats.voice_apps_opened + 1),
            "voice_windows_switched": lambda: setattr(self.stats, "voice_windows_switched", self.stats.voice_windows_switched + 1),
            "voice_elements_clicked": lambda: setattr(self.stats, "voice_elements_clicked", self.stats.voice_elements_clicked + 1),
            "voice_tabs_closed": lambda: setattr(self.stats, "voice_tabs_closed", self.stats.voice_tabs_closed + 1),
            "voice_number_badges_shown": lambda: setattr(self.stats, "voice_number_badges_shown", self.stats.voice_number_badges_shown + 1),
        }

    def _invoke_ui_element(
        self,
        element: UIElement,
        *,
        button: str = "left",
        count: int = 1,
        ts: float | None = None,
        action_id: str = "select_left",
        approval_id: str | None = None,
        target_identity: str = "",
    ) -> bool:
        ok = self.voice_orchestrator._invoke_ui_element(
            element,
            button=button,
            count=count,
            _bump=lambda key: self._stats_hooks()[key](),
            action_id=action_id,
            generation=self.generation,
            approval_id=approval_id,
            target_identity=target_identity or element.name,
            now=ts,
        )
        if ok:
            self._cursor_xy = self.voice_context.cursor_xy
            self._last_click_ts = self.voice_context.last_click_ts
            self._last_event = self.voice_context.last_event
        return ok

    def handle_voice_intent(
        self,
        intent: VoiceIntent | None,
        now: float | None = None,
        *,
        classified: ClassifiedAction | None = None,
        source: str = "voice",
        sandbox_practice: bool = False,
        expected_generation: int | None = None,
        utterance_id: str | None = None,
        asr_confidence: float | None = None,
    ) -> bool:
        """Route a Stage-1/2 Voice OS command through Stage-3 target search and Stage-4 execution."""
        ts = time.perf_counter() if now is None else float(now)
        if classified is not None:
            action = classified
        elif intent is not None:
            action = self.voice_orchestrator.from_legacy_intent(intent)
        else:
            return False
        switch_target: str | None = None

        generation = self.generation if expected_generation is None else expected_generation
        if action.action_canon == "wait_hold" and not sandbox_practice:
            with self._lock:
                if self.generation != generation:
                    return False
                if action.raw_text:
                    self._last_transcript = " ".join(action.raw_text.split())
            self.hold_pending_action("Interrupted ('wait')", now=ts)
            return True

        if sandbox_practice:
            with self._lock:
                if self.generation != generation:
                    return False
                targets = ("Test Alpha", "Test Beta")
                if action.action_canon == "show_numbers":
                    self._practice_numbers_until = ts + self.cfg.audio.confirmation_timeout_sec
                    self._last_event = "1. Test Alpha   2. Test Beta"
                    return True
                if action.kind == "pick_number" and ts < self._practice_numbers_until and action.count in (1, 2):
                    target = targets[action.count - 1]
                elif action.kind == "select_element":
                    target = next((name for name in targets if name.lower() == action.target.lower()), "")
                else:
                    target = ""
                self._practice_numbers_until = 0.0
                if target:
                    self._last_event = f"Selected: {target}"
                return bool(target)

        # Pre-fetch foreground UIA tree outside lock only for interactive/grounded intents
        prefetched_elements: list[UIElement] | None = None
        if action.kind in {"select_element", "overlay", "search", "chat", "focus_field", "send_action"} and self.screen_reader is not None:
            if action.kind != "overlay" or action.action_canon == "show_numbers":
                prefetched_elements = self.screen_reader.read_foreground_elements(force_refresh=True)

        with self._lock:
            if generation != self.generation:
                return False
            self.voice_orchestrator.expire_stale(ts)
            if action.raw_text:
                self._last_transcript = " ".join(action.raw_text.split())

            # Handle mode & profile transitions first
            if action.kind == "mode":
                act = action.action_canon
                if act == "sleep":
                    self.emergency_stop("Sleep command -> PAUSED", now=ts)
                    return True
                if act == "wake":
                    return self._resume("Voice wake -> POINT")
                if self.mode in {OperatingMode.PAUSED, OperatingMode.HELD}:
                    self.stats.commands_blocked_by_mode += 1
                    return False
                profile_map = {
                    "voice_mode": ("voice_control", "Mode -> Voice Control"),
                    "hand_mode": ("hand_control", "Mode -> Hand Control"),
                    "face_mode": ("default", "Mode -> Head + Face"),
                }
                if act in profile_map:
                    switch_target, label = profile_map[act]
                    self._pending_numbers = None
                    self._paused_by_face_loss = False
                    if self.mode == OperatingMode.PAUSED:
                        self.mode = OperatingMode.POINT
                    self._last_event = label
                else:
                    if act == "drag_end":
                        self.cursor_buffer.unlatch()
                    if act == "recenter":
                        self.recenter_pointer()
                        return True
                    return self._execute_command_spec(act, {"type": "mode", "action": act}, ts)

            if switch_target is None and self.mode == OperatingMode.PAUSED:
                self.stats.commands_blocked_by_mode += 1
                return False

            if switch_target is None:
                self.voice_context.last_event = self._last_event
                ok = self.voice_orchestrator.execute_staged(
                    action,
                    ts=ts,
                    source=source,
                    prefetched_elements=prefetched_elements,
                    stats_hooks=self._stats_hooks(),
                    set_warning=lambda msg, dur, t: self.set_warning(msg, duration_sec=dur, now=t),
                    execute_raw_command=lambda phrase, t: self.handle_voice_command(
                        phrase,
                        now=t,
                        expected_generation=generation,
                    ),
                    execute_command_spec=self._execute_command_spec,
                    utterance_id=utterance_id,
                    generation=self.generation,
                    asr_confidence=asr_confidence,
                )
                self._last_event = self.voice_context.last_event
                if self.voice_context.last_click_ts > self._last_click_ts:
                    self._cursor_xy = self.voice_context.cursor_xy
                    self._last_click_ts = self.voice_context.last_click_ts
                return ok

        if switch_target is not None and self._on_switch_profile is not None:
            self._on_switch_profile(switch_target)
            return True
        return switch_target is not None

    def _event_priority(self, event: ArbiterEvent) -> int:
        """FR-4.3 priority: 1 Emergency > 2 Mode > 3 Confirm > 4 Action > 5 Pointer/Scroll."""
        if event.kind == "emergency_stop":
            return 1
        if event.kind == "face_tracking":
            payload = event.payload
            if isinstance(payload, dict) and payload.get("face_lost_timeout"):
                return 1
            return 5
        if event.kind == "voice_command":
            phrase = str(event.payload).lower().strip()
            if phrase == self.cfg.audio.sleep_phrase:
                return 1
            if phrase in {
                self.cfg.audio.wake_phrase,
                self.cfg.audio.exit_dictation_phrase,
                "drop",
                "stop scrolling",
            }:
                return 2
            if phrase in {self.cfg.audio.confirm_phrase, "confirm", "yes", self.cfg.audio.cancel_phrase, "cancel"}:
                return 3
            return 4
        if event.kind == "gesture":
            ev = event.payload
            if isinstance(ev, GestureEvent) and ev.action == "pause_toggle":
                return 1
            if isinstance(ev, GestureEvent) and ev.action in {"drag_toggle", "drag_end", "scroll_toggle", "scroll_exit"}:
                return 2
            return 4
        return 4

    def resolve_batch(self, events: list[ArbiterEvent]) -> list[bool]:
        """Process simultaneous multimodal events strictly in FR-4.3 priority order."""
        ordered = sorted(events, key=self._event_priority)
        results: list[bool] = []
        for event in ordered:
            if event.kind == "emergency_stop":
                self.emergency_stop(str(event.payload or "Emergency stop"), now=event.timestamp)
                results.append(True)
            elif event.kind == "voice_command":
                results.append(self.handle_voice_command(str(event.payload), now=event.timestamp))
            elif event.kind == "gesture":
                results.append(self.handle_gesture_event(event.payload))
            elif event.kind == "dictation_text":
                results.append(self.handle_dictation_text(str(event.payload), now=event.timestamp))
            elif event.kind == "face_tracking":
                p = event.payload
                self.handle_face_tracking(
                    face_detected=bool(p.get("face_detected", True)),
                    face_lost_timeout=bool(p.get("face_lost_timeout", False)),
                    timestamp=float(p.get("timestamp", event.timestamp)),
                    cursor_xy=p.get("cursor_xy"),
                    scroll_ticks=int(p.get("scroll_ticks", 0)),
                )
                results.append(True)
        return results
