"""Top-level application orchestrator unifying vision, audio, arbiter, HUD, and tray."""

from __future__ import annotations

import gc
import logging
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any

if sys.platform == "win32":
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.audio.commands import (
    CommandRecognizerBackend,
    VoskClosedGrammarRecognizer,
    VoskStopWordWatcher,
    build_grammar_phrases,
    create_command_recognizer,
)
from handsfree.audio.dictation import LazyDictationEngine
from handsfree.audio.mic import MicrophoneStream
from handsfree.audio.tts import LocalSpeechOutput
from handsfree.audio.vad import SileroVadONNX, VadGate
from handsfree.audio.voice_os_asr import (
    VOICE_OS_GRAMMAR_PHRASES,
    VoiceCommandPipeline,
    build_dynamic_voice_phrases,
)
from handsfree.voice_os.personalization import LocalPersonalizationStore
from handsfree.config import (
    USER_CALIBRATION_PATH,
    AppConfig,
    list_profiles,
    load_config,
    save_preferences_patch,
    save_ui_preferences,
)
from handsfree.paths import resolve_app_path
from handsfree.platform.app_indexer import WindowsAppIndexer
from handsfree.platform.hotkeys import GlobalHotkeyManager
from handsfree.platform.input_injector import InputBackend, PynputInputInjector
from handsfree.platform.screen_grounder import ElementGrounder
from handsfree.platform.ui_automation import WindowsUIAutomationReader, _get_foreground_hwnd_win32
from handsfree.platform.windows_dpi import (
    compute_adaptive_pump_hz,
    enable_dpi_awareness,
    get_screen_bounds,
    select_monitor_bounds,
    set_high_resolution_timer,
    trim_working_set,
)
from handsfree.telemetry.metrics import TelemetryTracker
from handsfree.ui.hud import HudOverlay
from handsfree.ui.tray import TrayController
from handsfree.ui.tutorial import SandboxSnapshot
from handsfree.vision.calibration import CalibrationEngine
from handsfree.vision.camera import AdaptiveFpsController, VisualCueDebouncer, WebcamCapture
from handsfree.vision.face_tracker import FaceFrameOutput, FaceLandmarkerRunner, HeadPointerMapper
from handsfree.vision.filters import CursorRingBuffer
from handsfree.vision.gestures import FaceGestureEngine, HandGestureEngine, HandPinchDetector
from handsfree.vision.hand_tracker import HandLandmarkerRunner, HandObservation, HandPointerMapper
from handsfree.vision.orientation import CanonicalFaceObservation

logger = logging.getLogger(__name__)


class HandsFreeApp:
    """Lifecycle manager for the multimodal hands-free desktop control engine."""

    def __init__(
        self,
        profile: str = "default",
        no_hud: bool = False,
        no_voice: bool = False,
        phase1_only: bool = False,
        config_path: Path | None = None,
        start_paused: bool = False,
        no_tutorial: bool = False,
        force_tutorial: bool = False,
        no_halo: bool = False,
        *,
        input_backend: InputBackend | None = None,
    ) -> None:
        self.profile = profile
        self.no_hud = no_hud
        self.no_voice = no_voice or phase1_only
        self.phase1_only = phase1_only
        self.start_paused = bool(start_paused)

        enable_dpi_awareness()
        self.cfg: AppConfig = load_config(profile, strict_config_path=config_path)
        self.bounds, mon_info, mon_preserved = select_monitor_bounds(
            self.cfg.hand.monitor_id if self.cfg.tracking_mode == "hand" else None,
            virtual_fallback=self.cfg.pointer.virtual_screen,
        )
        self._monitor_label: str = mon_info.monitor_id if mon_info is not None else "virtual"
        self._monitor_changed_warning: bool = not mon_preserved
        self._cue_debouncer = VisualCueDebouncer()
        self._camera_error_msg: str = ""

        self.input_injector = input_backend if input_backend is not None else PynputInputInjector()
        self.cursor_buffer = CursorRingBuffer(
            buffer_ms=self.cfg.cursor_latch.buffer_duration_ms,
            rewind_ms=self.cfg.cursor_latch.rewind_ms,
        )
        self.pointer_mapper = HeadPointerMapper(self.cfg.pointer, self.bounds)
        self.hand_mapper = HandPointerMapper(self.cfg.hand, self.cfg.pointer, self.bounds)
        self.gesture_engine = FaceGestureEngine(self.cfg.gestures)
        self.hand_gestures = HandGestureEngine(self.cfg.hand)
        self.pinch_detector = HandPinchDetector(self.cfg.hand)
        self._latest_face_obs: CanonicalFaceObservation | None = None

        self._cursor_target_lock = threading.Lock()
        self._cursor_wake_event = threading.Event()
        self._cursor_target_xy: tuple[float, float] = (
            float(self.bounds.center[0]),
            float(self.bounds.center[1]),
        )
        self._cursor_render_xy: tuple[float, float] = self._cursor_target_xy
        self._cursor_generation = 0
        self._cursor_capture_ts: float | None = None
        self._has_cursor_target: bool = False
        self._cursor_thread: threading.Thread | None = None

        self.app_indexer = WindowsAppIndexer(app_shortcuts=self.cfg.audio.app_shortcuts)
        self.screen_reader = WindowsUIAutomationReader(
            max_depth=self.cfg.voice_os.ui_automation_max_depth,
            max_elements=self.cfg.voice_os.ui_automation_max_elements,
            cache_ttl_ms=self.cfg.voice_os.ui_automation_cache_ttl_ms,
        )
        self.element_grounder = ElementGrounder(
            accept_threshold=self.cfg.voice_os.grounding_accept_threshold,
            reject_threshold=self.cfg.voice_os.grounding_reject_threshold,
            ambiguity_margin=self.cfg.voice_os.grounding_ambiguity_margin,
        )

        self.speech_output = LocalSpeechOutput(
            enabled=(not self.phase1_only and not self.no_voice and self.cfg.voice_os.tts_enabled),
            captions_only=self.cfg.voice_os.captions_only,
            echo_tail_ms=self.cfg.voice_os.tts_echo_tail_ms,
            start_worker=(not self.phase1_only and not self.no_voice and self.cfg.voice_os.enabled and self.cfg.voice_os.tts_enabled),
        )
        self.personalization = LocalPersonalizationStore()
        self._hardware_changed_prompt = self.personalization.check_hardware_change(
            camera_id=str(self.cfg.camera.device_index),
            monitor_id=self._monitor_label,
        )

        self.arbiter = MultimodalArbiter(
            cfg=self.cfg,
            input_backend=self.input_injector,
            cursor_buffer=self.cursor_buffer,
            on_recenter=self._recenter_active_mapper,
            on_enter_scroll=self._enter_scroll_cb,
            on_cursor_synced=self._sync_active_mapper,
            on_dictation_enter=self._on_dictation_enter,
            on_dictation_exit=self._on_dictation_exit,
            on_resume_from_face_loss=self._on_resume_from_tracking_loss,
            app_indexer=self.app_indexer,
            screen_reader=self.screen_reader,
            element_grounder=self.element_grounder,
            on_switch_profile=self._switch_profile_async,
            on_speak=lambda text, gen: self.speech_output.speak(text, generation=gen),
            on_invalidate_speech=lambda gen: self.speech_output.invalidate(gen),
            personalization=self.personalization,
        )
        self._stop_watcher: VoskStopWordWatcher | None = None
        if no_halo:
            self.cfg.ui.cursor_halo_enabled = False
        self.tutorial_enabled = (
            (not phase1_only)
            and (not no_hud)
            and (force_tutorial or (not no_tutorial and self.cfg.ui.show_tutorial_on_startup))
        )

        self._sandbox_lock = threading.Lock()
        self._sandbox_active: bool = bool(self.tutorial_enabled)
        self._latest_frame_bgr: np.ndarray | None = None
        self._sandbox_click_seq: int = 0
        self._sandbox_drag_active: bool = False
        self._sandbox_last_label: str = "Smooth Hand Track"
        self._sandbox_label_until: float = 0.0
        self._sandbox_snapshot = SandboxSnapshot(tracking_mode=self.cfg.tracking_mode)

        if self.start_paused:
            self.arbiter.set_mode(
                OperatingMode.PAUSED,
                "Started PAUSED (Ctrl+Shift+P or 'wake')",
                warning="Paused — press Ctrl+Shift+P or say 'wake' to start",
            )
        elif self.cfg.tracking_mode == "voice":
            self.arbiter.set_mode(OperatingMode.POINT, "Voice OS Listening")
        elif self._sandbox_active:
            self.arbiter.set_mode(OperatingMode.PAUSED, "Tutorial Sandbox Active")

        log_path = (
            resolve_app_path(self.cfg.telemetry.log_file)
            if self.cfg.telemetry.enabled
            else None
        )
        self.telemetry = TelemetryTracker(
            log_path=log_path,
            log_interval_sec=self.cfg.telemetry.log_interval_sec,
        )
        self.fps_controller = AdaptiveFpsController(
            target_fps=self.cfg.camera.target_fps,
            idle_fps=self.cfg.camera.idle_fps,
            paused_fps=self.cfg.camera.paused_fps,
            idle_timeout_sec=self.cfg.camera.idle_timeout_sec,
            idle_motion_threshold_px=self.cfg.camera.idle_motion_threshold_px,
            enabled=self.cfg.camera.adaptive_fps_enabled,
        )

        self._stop_event = threading.Event()
        self._vision_lock = threading.Lock()
        self._profile_switch_lock = threading.Lock()
        self._camera: WebcamCapture | None = None
        self._face_runner: FaceLandmarkerRunner | None = None
        self._hand_runner: HandLandmarkerRunner | None = None

        self._mic: MicrophoneStream | None = None
        self._vad_gate: VadGate | None = None
        self._cmd_recognizer: CommandRecognizerBackend | None = None
        self._voice_pipeline: VoiceCommandPipeline | None = None
        self._audio_cmd_queue: queue.Queue[tuple[str, Any, OperatingMode, bool, float, int, int]] = queue.Queue(maxsize=512)
        self._context_cache_lock = threading.Lock()
        self._cached_screen_labels: list[str] = []
        self._cached_app_names: list[str] = []
        self._last_grammar_key: tuple[str, int, int] = ("", -1, -1)
        self._last_ctx_hwnd: int = 0
        self._last_full_ctx_ts: float = 0.0
        self._last_voice_transcript: str = ""
        self._last_voice_event: str = ""
        self._foreground_app_title: str = ""
        self._frame_seq: int = 0
        self._dictation = LazyDictationEngine(
            backend=self.cfg.audio.dictation_backend,
            model_name=self.cfg.audio.dictation_model,
            compute_type=self.cfg.audio.dictation_compute_type,
            idle_unload_sec=self.cfg.audio.dictation_idle_unload_sec,
            cpu_threads=self.cfg.audio.dictation_cpu_threads,
        )
        if not self.phase1_only and not self.no_voice and self.cfg.voice_os.enabled:
            self.app_indexer.refresh_async()
            if (
                self.cfg.tracking_mode == "voice"
                and self.cfg.voice_os.keep_whisper_hot_in_voice_mode
                and self.cfg.voice_os.open_vocabulary_enabled
            ):
                threading.Thread(
                    target=self._dictation.ensure_loaded,
                    name="VoiceOSWarmWhisperThread",
                    daemon=True,
                ).start()

        self._hotkeys: GlobalHotkeyManager | None = None
        self._hud: HudOverlay | None = None
        self._tray: TrayController | None = None
        self._vision_thread: threading.Thread | None = None
        self._audio_thread: threading.Thread | None = None
        self._audio_worker_thread: threading.Thread | None = None
        self._last_capture_ms: float = 0.0
        self._last_capture_ts: float = 0.0
        self._last_tracking_result = time.perf_counter()
        self._last_dim_lighting: bool = False
        self._last_critical_low_light: bool = False
        self._prev_cursor_xy: tuple[int, int] = self.bounds.center
        self._hand_needs_neutral_reentry: bool = False
        self._calibrating_lock = threading.Lock()
        self._is_calibrating: bool = False

    def get_sandbox_snapshot(self) -> SandboxSnapshot:
        with self._sandbox_lock:
            snap = self._sandbox_snapshot
            frame = self._latest_frame_bgr
        return SandboxSnapshot(
            tracking_mode=snap.tracking_mode,
            detected=snap.detected,
            norm_x=snap.norm_x,
            norm_y=snap.norm_y,
            thumb_xy=snap.thumb_xy,
            index_xy=snap.index_xy,
            middle_xy=snap.middle_xy,
            ring_xy=snap.ring_xy,
            pinch_distance=snap.pinch_distance,
            middle_pinch_distance=snap.middle_pinch_distance,
            ring_pinch_distance=snap.ring_pinch_distance,
            vad_speaking=self.arbiter.is_mouth_suppressed(),
            brow_score=snap.brow_score,
            jaw_score=snap.jaw_score,
            gesture_label=snap.gesture_label,
            click_seq=snap.click_seq,
            drag_active=snap.drag_active,
            frame_bgr=frame,
            frame_seq=snap.frame_seq,
            voice_transcript=self._last_voice_transcript,
            voice_event=self._last_voice_event,
            foreground_app=self._foreground_app_title,
            mirrored=snap.mirrored,
            landmarks_xy=snap.landmarks_xy,
            ambiguous_fingers=snap.ambiguous_fingers,
            active_cue=snap.active_cue,
            feel_preset=snap.feel_preset,
            palm_width_px=snap.palm_width_px,
            reach_box=snap.reach_box,
            monitor_label=self._monitor_label,
        )

    def _active_reach_box(self) -> tuple[float, float, float, float] | None:
        h = self.cfg.hand
        vals = (h.reach_left, h.reach_up, h.reach_right, h.reach_down)
        if all(v is not None for v in vals):
            return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))
        return None

    def set_hand_feel_preset(self, preset: str) -> bool:
        """Change hand feel preset ('steadier'|'balanced'|'faster') cleanly between actions."""
        action_active = self.hand_gestures.is_pinching or (self.arbiter.mode == OperatingMode.DRAG)
        applied = self.hand_mapper.request_feel_preset(preset, action_active=action_active)
        try:
            save_preferences_patch({"hand": {"feel_preset": preset}})
        except Exception as exc:
            logger.warning("Could not save feel preset preference: %s", exc)
        return applied

    def _finish_tutorial_desktop(self, skip_next: bool) -> None:
        if skip_next:
            try:
                save_ui_preferences(show_tutorial_on_startup=False)
            except Exception as exc:
                logger.warning("Could not save UI tutorial preference: %s", exc)
        with self._sandbox_lock:
            self._sandbox_active = False
            self._sandbox_drag_active = False
            self._latest_frame_bgr = None
        self.start_paused = False
        self._hand_needs_neutral_reentry = False
        self._last_tracking_result = time.perf_counter()
        if self._hand_runner is not None:
            self._hand_runner.reset_loss_timer()
        self.gesture_engine.reset()
        self.hand_gestures.reset()
        self.pinch_detector.reset()
        if self.cfg.tracking_mode != "voice":
            self._recenter_active_mapper()
        label = "Voice OS Listening" if self.cfg.tracking_mode == "voice" else "Active -> POINT"
        self.arbiter.set_mode(OperatingMode.POINT, label)
        self.fps_controller.mark_active()
        self._cursor_wake_event.set()

    def _finish_tutorial_paused(self, skip_next: bool) -> None:
        if skip_next:
            try:
                save_ui_preferences(show_tutorial_on_startup=False)
            except Exception as exc:
                logger.warning("Could not save UI tutorial preference: %s", exc)
        with self._sandbox_lock:
            self._sandbox_active = False
            self._sandbox_drag_active = False
            self._latest_frame_bgr = None
        self._hand_needs_neutral_reentry = False
        if self._hand_runner is not None:
            self._hand_runner.reset_loss_timer()
        self.arbiter.set_mode(
            OperatingMode.PAUSED,
            "Paused — Ctrl+Shift+P to start",
            warning="Paused — press Ctrl+Shift+P or say 'wake' to start",
        )
        self._cursor_wake_event.set()

    def _toggle_pause_from_hud(self) -> None:
        with self._sandbox_lock:
            if self._sandbox_active:
                return
        mode = self.arbiter.toggle_pause()
        self._hand_needs_neutral_reentry = False
        if self._hand_runner is not None:
            self._hand_runner.reset_loss_timer()
        if mode == OperatingMode.POINT:
            self.fps_controller.mark_active()
        self._cursor_wake_event.set()

    def open_tutorial(self) -> None:
        """Open the safe interactive practice tutorial from System Tray anytime."""
        self.arbiter.emergency_stop("Tutorial sandbox")
        with self._sandbox_lock:
            self._sandbox_active = True
            self._sandbox_drag_active = False
        self.arbiter.set_mode(OperatingMode.PAUSED, "Tutorial Sandbox Active")
        if self._hud is not None:
            self._hud.request_tutorial()

    def _norm_from_bounds(self, px: float, py: float) -> tuple[float, float]:
        nx = max(0.0, min(1.0, (float(px) - self.bounds.x) / max(1, self.bounds.width - 1)))
        ny = max(0.0, min(1.0, (float(py) - self.bounds.y) / max(1, self.bounds.height - 1)))
        return (nx, ny)

    def _on_resume_from_tracking_loss(self) -> None:
        self.gesture_engine.reset()
        self.hand_gestures.reset()
        self.pinch_detector.reset()
        self.pointer_mapper.on_resume_from_face_loss()
        self.hand_mapper.on_resume_from_loss()

    def _set_cursor_target(self, x: float, y: float, snap: bool = False, *, capture_ts: float | None = None) -> None:
        with self._cursor_target_lock:
            self._cursor_generation = self.arbiter.generation
            self._cursor_capture_ts = capture_ts
            self._cursor_target_xy = (float(x), float(y))
            if snap or not self._has_cursor_target:
                self._cursor_render_xy = (float(x), float(y))
            self._has_cursor_target = True
        self._cursor_wake_event.set()

    def _recenter_active_mapper(self) -> tuple[int, int]:
        pos = (
            self.hand_mapper.recenter()
            if self.cfg.tracking_mode == "hand"
            else self.pointer_mapper.recenter(self._latest_face_obs)
        )
        self._set_cursor_target(pos[0], pos[1], snap=True)
        return pos

    def _sync_active_mapper(self, x: float, y: float) -> None:
        if self.cfg.tracking_mode == "hand":
            self.hand_mapper.sync_cursor(x, y)
        else:
            self.pointer_mapper.sync_cursor(x, y)
        self._set_cursor_target(x, y, snap=True)

    def _enter_scroll_cb(self) -> None:
        self.pointer_mapper.enter_scroll_mode(self._latest_face_obs)

    def _on_dictation_enter(self) -> None:
        if not self._dictation.is_loaded:
            threading.Thread(
                target=self._dictation.ensure_loaded,
                name="DictationPreloadThread",
                daemon=True,
            ).start()

    def _on_dictation_exit(self) -> None:
        self._dictation.mark_idle_start()

    def _merged_grammar_phrases(self, cfg: AppConfig) -> list[str]:
        base = build_grammar_phrases(cfg.audio)
        if not cfg.voice_os.enabled:
            return base
        return sorted(set(base) | set(VOICE_OS_GRAMMAR_PHRASES))

    def _switch_profile_async(self, profile_name: str, *, resume_if_paused: bool = False) -> None:
        threading.Thread(
            target=self.switch_profile,
            args=(profile_name,),
            kwargs={"resume_if_paused": resume_if_paused},
            name="ProfileSwitchThread",
            daemon=True,
        ).start()

    def _on_camera_error(self, message: str) -> None:
        self._camera_error_msg = str(message or "Camera disconnected")
        self._cue_debouncer.update({"device_disconnected": self._camera_error_msg}, now=time.perf_counter())
        self.arbiter.handle_face_tracking(False, True, time.perf_counter())
        self.arbiter.set_warning(f"Paused. {message}", duration_sec=4.0)

    def _start_vision_pipeline(self) -> None:
        with self._vision_lock:
            if self.cfg.tracking_mode == "voice":
                logger.info("Voice Control mode active: webcam and vision pipeline disabled.")
                return
            if self.cfg.tracking_mode == "hand":
                w = max(int(self.cfg.hand.width), int(self.cfg.hand.wide_capture_width))
                h = max(int(self.cfg.hand.height), int(self.cfg.hand.wide_capture_height))
                fps = max(int(self.cfg.camera.target_fps), int(self.cfg.hand.wide_capture_fps))
            else:
                w = self.cfg.camera.width
                h = self.cfg.camera.height
                fps = self.cfg.camera.target_fps
            self._camera = WebcamCapture(
                device_index=self.cfg.camera.device_index,
                width=w,
                height=h,
                target_fps=fps,
                mirror_horizontal=self.cfg.camera.mirror_horizontal,
                on_error=self._on_camera_error,
            )
            if not self._camera.start():
                raise RuntimeError("Could not start webcam capture.")

            if self.cfg.tracking_mode == "hand":
                self._hand_runner = HandLandmarkerRunner(
                    model_path=resolve_app_path(self.cfg.models.hand_landmarker),
                    camera_cfg=self.cfg.camera,
                    on_result=self._on_hand_result,
                )
                self._hand_runner.start()
            else:
                self._face_runner = FaceLandmarkerRunner(
                    model_path=resolve_app_path(self.cfg.mediapipe.model_path or self.cfg.models.face_landmarker),
                    camera_cfg=self.cfg.camera,
                    on_result=self._on_face_result,
                    mediapipe_cfg=self.cfg.mediapipe,
                    anchor_landmark_id=self.cfg.pointer.anchor_landmark_id,
                )
                self._face_runner.start()

    def _stop_vision_pipeline(self) -> None:
        with self._vision_lock:
            if self._face_runner is not None:
                self._face_runner.close()
                self._face_runner = None
            if self._hand_runner is not None:
                self._hand_runner.close()
                self._hand_runner = None
            if self._camera is not None:
                self._camera.stop()
                self._camera = None
        with self._sandbox_lock:
            self._latest_frame_bgr = None
        gc.collect()
        trim_working_set()

    def _start_audio_pipeline(self) -> None:
        if self.no_voice or not self.cfg.audio.enabled:
            logger.info("Voice pipeline disabled.")
            return

        vad_path = resolve_app_path(self.cfg.models.silero_vad)
        if not vad_path.exists():
            logger.warning("Silero VAD model missing at %s; voice pipeline skipped.", vad_path)
            self.arbiter.set_warning("Voice offline: missing silero_vad.onnx", duration_sec=5.0)
            return

        vad_backend = SileroVadONNX(vad_path, sample_rate=self.cfg.audio.sample_rate)
        self._vad_gate = VadGate(
            backend=vad_backend,
            threshold=self.cfg.audio.vad_threshold,
            tail_ms=self.cfg.audio.vad_tail_ms,
            silence_duration_ms=self.cfg.audio.command_silence_ms,
            pre_roll_ms=self.cfg.audio.pre_roll_ms,
            chunk_samples=self.cfg.audio.chunk_samples,
            sample_rate=self.cfg.audio.sample_rate,
        )
        try:
            self._cmd_recognizer = create_command_recognizer(self.cfg.audio, self.cfg.models)
            if self._cmd_recognizer is not None and hasattr(self._cmd_recognizer, "update_phrases"):
                self._cmd_recognizer.update_phrases(self._merged_grammar_phrases(self.cfg))
            if isinstance(self._cmd_recognizer, VoskClosedGrammarRecognizer):
                self._stop_watcher = VoskStopWordWatcher(self._cmd_recognizer)
            else:
                self._stop_watcher = None
        except Exception as exc:
            logger.warning("Command recognizer unavailable (%s); VAD gating still active.", exc)
            self.arbiter.set_warning("ASR model missing; VAD-only active", duration_sec=5.0)
            self._cmd_recognizer = None
            self._stop_watcher = None

        use_v2 = self.cfg.voice_os.enabled and self.cfg.voice_os.engine_version != "legacy"
        if use_v2:
            self._voice_pipeline = VoiceCommandPipeline(
                command_recognizer=self._cmd_recognizer,
                dictation_engine=(
                    self._dictation if self.cfg.voice_os.open_vocabulary_enabled else None
                ),
                yaml_commands=self.cfg.audio.commands.keys(),
                min_whisper_avg_logprob=self.cfg.voice_os.whisper_min_avg_logprob,
                max_whisper_no_speech_prob=self.cfg.voice_os.whisper_max_no_speech_prob,
            )
        else:
            self._voice_pipeline = None

        self._mic = MicrophoneStream(
            sample_rate=self.cfg.audio.sample_rate,
            chunk_samples=self.cfg.audio.chunk_samples,
            on_error=lambda msg: self.arbiter.set_warning(msg, duration_sec=4.0),
        )
        if not self._mic.start():
            self._mic = None
            return

        self._audio_worker_thread = threading.Thread(
            target=self._audio_worker_loop,
            name="VoiceCommandWorkerThread",
            daemon=True,
        )
        self._audio_worker_thread.start()

        self._audio_thread = threading.Thread(
            target=self._audio_loop,
            name="AudioCaptureVadThread",
            daemon=True,
        )
        self._audio_thread.start()

    def _refresh_live_audio_context(self, *, force: bool = False) -> None:
        """Refresh foreground title, UIA elements, and streaming Vosk dynamic grammar off capture thread."""
        try:
            now_ctx = time.perf_counter()
            cur_hwnd = _get_foreground_hwnd_win32()
            if (
                not force
                and cur_hwnd > 0
                and cur_hwnd == self._last_ctx_hwnd
                and (now_ctx - self._last_full_ctx_ts) < 4.0
            ):
                return
            self._last_ctx_hwnd = cur_hwnd
            self._last_full_ctx_ts = now_ctx

            title = self.screen_reader.get_foreground_title()
            self._foreground_app_title = title
            self.arbiter.set_foreground_app(title)

            elems = self.screen_reader.read_foreground_elements(force_refresh=force)
            apps = self.app_indexer.top_app_names(limit=60)
            wins = [w.title for w in self.app_indexer.list_running_windows()[:15]]
            labels = [el.name for el in elems[: max(1, int(self.cfg.voice_os.max_prompt_labels))]]

            with self._context_cache_lock:
                self._cached_screen_labels = labels
                self._cached_app_names = apps

            ctx_key = (title, len(elems), len(apps) + len(wins))
            if (
                force or ctx_key != self._last_grammar_key
            ) and self._cmd_recognizer is not None and hasattr(self._cmd_recognizer, "update_phrases"):
                self._last_grammar_key = ctx_key
                dynamic_phrases = build_dynamic_voice_phrases(
                    self._merged_grammar_phrases(self.cfg),
                    screen_elements=elems[:35],
                    app_names=apps,
                    open_windows=wins,
                )
                self._cmd_recognizer.update_phrases(dynamic_phrases)
        except Exception as exc:
            logger.debug("Context grammar refresh skipped: %s", exc)

    def _audio_loop(self) -> None:
        """Producer thread: continuously drains MicrophoneStream + Silero VAD (< 1ms/frame, never blocks)."""
        assert self._mic is not None and self._vad_gate is not None

        utterance_id = 0
        utterance_generation = self.arbiter.generation
        prev_chunk_ts = 0.0
        was_gated = False
        while not self._stop_event.is_set():
            item = self._mic.read_chunk(timeout=0.025)
            if item is None:
                continue

            now = time.perf_counter()
            chunk_ts, chunk = item
            gated = self.speech_output.is_recognition_gated(now)

            # Run stop-word watcher upstream of TTS echo gate so 'wait wait wait' interrupts anytime
            if self._stop_watcher is not None:
                stop_hit = self._stop_watcher.feed_chunk(chunk)
                if stop_hit == "wait_hold":
                    self.arbiter.hold_pending_action("Interrupted ('wait')", now=now)
                    self.speech_output.stop_speaking()
                    self._vad_gate.reset()
                    self._stop_watcher.reset()
                    utterance_id += 1
                    utterance_generation = self.arbiter.generation
                    prev_chunk_ts = chunk_ts
                    continue
                if stop_hit == "sleep" and not gated:
                    self.arbiter.emergency_stop("Sleep command -> PAUSED", now=now)
                    self.speech_output.stop_speaking()
                    self._vad_gate.reset()
                    self._stop_watcher.reset()
                    utterance_id += 1
                    utterance_generation = self.arbiter.generation
                    prev_chunk_ts = chunk_ts
                    continue

            if gated:
                was_gated = True
                prev_chunk_ts = chunk_ts
                continue
            if was_gated:
                was_gated = False
                if self._stop_watcher is not None:
                    self._stop_watcher.reset()

            # Drop corrupted / discontinuous microphone chunks inside an active utterance
            chunk_gap_sec = (chunk_ts - prev_chunk_ts) if prev_chunk_ts > 0.0 else 0.0
            prev_chunk_ts = chunk_ts
            if self._vad_gate.in_speech and chunk_gap_sec > 0.25:
                self._vad_gate.reset()
                if self._stop_watcher is not None:
                    self._stop_watcher.reset()
                try:
                    self._audio_cmd_queue.put_nowait(("abort", None, self.arbiter.mode, False, now, utterance_generation, utterance_id))
                except queue.Full:
                    pass
                utterance_id += 1
                utterance_generation = self.arbiter.generation
                self.arbiter.set_warning("Audio interrupted — please repeat", duration_sec=2.0, now=now)
                continue

            cur_mode = self.arbiter.mode
            silence_ms = (
                self.cfg.audio.dictation_silence_ms
                if cur_mode == OperatingMode.DICTATION
                else self.cfg.audio.command_silence_ms
            )
            vad_res = self._vad_gate.process_chunk(
                chunk,
                timestamp=chunk_ts,
                silence_duration_ms=silence_ms,
            )
            self.arbiter.set_vad_state(vad_res.is_speaking_or_tail, now=vad_res.timestamp)
            if vad_res.is_speaking_or_tail:
                self.fps_controller.mark_active(vad_res.timestamp)

            with self._sandbox_lock:
                in_sandbox = self._sandbox_active

            def _enqueue(tag: str, payload: Any) -> None:
                nonlocal utterance_id
                pkt = (tag, payload, cur_mode, in_sandbox, now, utterance_generation, utterance_id)
                try:
                    self._audio_cmd_queue.put_nowait(pkt)
                except queue.Full:
                    utterance_id += 1
                    self.arbiter.set_warning("Please repeat", duration_sec=2.0)

            if vad_res.speech_started:
                utterance_id += 1
                utterance_generation = self.arbiter.generation
                _enqueue("start", vad_res.pre_roll_audio)
            if vad_res.speech_aborted:
                _enqueue("abort", None)
            elif vad_res.completed_utterance is not None:
                _enqueue("end", (vad_res.completed_utterance, chunk))
            elif vad_res.in_utterance:
                _enqueue("chunk", chunk)

    def _audio_worker_loop(self) -> None:
        """Consumer thread: streams Open-Vocab Vosk live (~13-65ms) and runs Stage 2-4 actions cleanly."""
        self._refresh_live_audio_context(force=False)
        dictation_target = None
        active_utterance = None
        last_ctx_refresh = time.perf_counter()
        last_unload_check = last_ctx_refresh
        cmd_rec = self._cmd_recognizer
        has_open_stream = cmd_rec is not None and hasattr(cmd_rec, "start_open_stream")
        has_closed_stream = cmd_rec is not None and hasattr(cmd_rec, "start_stream")

        while not self._stop_event.is_set():
            now = time.perf_counter()
            try:
                ev_tag, payload, cur_mode, in_sandbox, pkt_ts, generation, utterance_id = self._audio_cmd_queue.get(timeout=0.10)
            except queue.Empty:
                if (now - last_ctx_refresh) >= 0.75:
                    last_ctx_refresh = now
                    self._refresh_live_audio_context(force=False)
                if (now - last_unload_check) >= 2.0:
                    last_unload_check = now
                    keep_hot = (
                        self.cfg.tracking_mode == "voice"
                        and self.cfg.voice_os.enabled
                        and self.cfg.voice_os.keep_whisper_hot_in_voice_mode
                    )
                    if self.arbiter.mode != OperatingMode.DICTATION and not keep_hot:
                        self._dictation.maybe_unload(now=now)
                continue

            if generation != self.arbiter.generation or now - pkt_ts > 2.0:
                if cmd_rec is not None and hasattr(cmd_rec, "cancel_stream") and getattr(cmd_rec, "is_streaming", False):
                    cmd_rec.cancel_stream()
                active_utterance = None
                continue
            if ev_tag == "start":
                active_utterance = utterance_id
                if cur_mode == OperatingMode.DICTATION:
                    dictation_target = self.screen_reader.dictation_target()
            elif active_utterance != utterance_id:
                continue

            use_v2 = self.cfg.voice_os.enabled and self.cfg.voice_os.engine_version != "legacy"
            # Stream closed grammar (~6 ms, zero tiny open-vocab Vosk gibberish); open speech goes to Whisper
            prefer_whisper_tier2 = bool(use_v2 and self.cfg.voice_os.open_vocabulary_enabled)
            use_open_stream = (
                has_open_stream
                and use_v2
                and self.cfg.voice_os.open_vocabulary_enabled
                and not has_closed_stream
                and cur_mode != OperatingMode.DICTATION
            )

            if ev_tag == "start":
                if cur_mode != OperatingMode.DICTATION:
                    self._last_voice_transcript = "Listening..."
                    self.arbiter.set_transcript("Listening...")
                if use_open_stream and cmd_rec is not None:
                    cmd_rec.start_open_stream(payload or ())
                elif has_closed_stream and cmd_rec is not None and cur_mode != OperatingMode.DICTATION:
                    cmd_rec.start_stream(payload or ())
                continue

            if ev_tag == "abort":
                if cmd_rec is not None and hasattr(cmd_rec, "cancel_stream"):
                    cmd_rec.cancel_stream()
                if self._last_voice_transcript == "Listening...":
                    self._last_voice_transcript = ""
                    self.arbiter.set_transcript("")
                continue

            if ev_tag == "chunk":
                if cmd_rec is not None and cur_mode != OperatingMode.DICTATION and getattr(cmd_rec, "is_streaming", False):
                    live_partial = cmd_rec.accept_stream_chunk(payload, emit_partial=True)
                    if live_partial:
                        low_part = " ".join(live_partial.lower().split())
                        if (
                            not re.match(r"^(?:type|write|draft|dictate|insert)\b", low_part)
                            and re.search(r"(?:^|\b)(?:wait(?:\s+wait)+|hold on)\b", low_part)
                        ):
                            cmd_rec.cancel_stream()
                            active_utterance = None
                            self.arbiter.hold_pending_action("Interrupted ('wait')", now=pkt_ts)
                            self.speech_output.stop_speaking()
                            continue
                        if not prefer_whisper_tier2:
                            self._last_voice_transcript = f"{live_partial}..."
                            self.arbiter.set_transcript(f"{live_partial}...")
                continue

            if ev_tag != "end":
                continue

            utterance, last_chunk = payload

            if cur_mode == OperatingMode.DICTATION:
                if cmd_rec is not None and hasattr(cmd_rec, "cancel_stream"):
                    cmd_rec.cancel_stream()
                self._last_voice_transcript = "Transcribing..."
                self.arbiter.set_transcript("Transcribing...")
                text = self._dictation.transcribe(utterance, now=pkt_ts)
                if text:
                    self.arbiter.set_transcript(text)
                    self._last_voice_transcript = text
                    if not in_sandbox:
                        target_matches = dictation_target is not None and self.screen_reader.dictation_target() == dictation_target
                        self.arbiter.handle_dictation_text(text, now=pkt_ts, expected_generation=generation, allow_insert=target_matches)
                else:
                    self._last_voice_transcript = ""
                    self.arbiter.set_transcript("")
                continue

            held_now = self.arbiter.mode == OperatingMode.HELD
            if use_v2 and self._voice_pipeline is not None:
                heard = ""
                source = "vosk"
                asr_conf: float | None = None
                has_unk = False
                if use_open_stream and cmd_rec is not None and getattr(cmd_rec, "is_streaming", False):
                    cmd_rec.accept_stream_chunk(last_chunk, emit_partial=False)
                    heard = cmd_rec.finish_open_stream()
                    raw_conf = getattr(cmd_rec, "last_open_confidence", None)
                    asr_conf = float(raw_conf) if isinstance(raw_conf, (int, float)) else None
                    has_unk = bool(getattr(cmd_rec, "last_open_has_unk", False))
                elif has_closed_stream and cmd_rec is not None and getattr(cmd_rec, "is_streaming", False):
                    cmd_rec.accept_stream_chunk(last_chunk, emit_partial=False)
                    m = cmd_rec.finish_stream()
                    heard = m.phrase if m is not None else ""
                    if m is not None and getattr(m, "confidence", 0.0) > 0.0:
                        asr_conf = float(m.confidence)

                # Closed grammar hits accept immediately only when short & high-confidence (>= 0.85);
                # every sentence, chat/search payload, accent variation, or word >= 150ms goes to Whisper tiny.en!
                fast_tier1_ok = bool(
                    heard
                    and not has_unk
                    and asr_conf is not None
                    and asr_conf >= 0.85
                    and len(utterance) <= 24000
                )
                need_whisper = (not fast_tier1_ok) and len(utterance) >= 2400 and self.cfg.voice_os.open_vocabulary_enabled

                if need_whisper:
                    self._last_voice_transcript = "Transcribing..."
                    self.arbiter.set_transcript("Transcribing...")
                    with self._context_cache_lock:
                        labels = list(self._cached_screen_labels)
                        apps = list(self._cached_app_names)
                    try:
                        voice_res = self._voice_pipeline.process_utterance(
                            utterance,
                            screen_labels=labels,
                            app_names=apps,
                            number_mode=self.arbiter.has_active_number_badges,
                            clarify_mode=self.arbiter.is_clarifying,
                            held_mode=held_now,
                            now=pkt_ts,
                            utterance_id=f"u_{utterance_id}_{generation}",
                            is_cancelled=lambda g=generation: g != self.arbiter.generation,
                            skip_tier1=True,
                        )
                    except Exception as exc:
                        logger.warning("Whisper Tier-2 decode unavailable (%s); falling back.", exc)
                        voice_res = self._voice_pipeline.classify_transcript("", source=source)
                    if not voice_res.raw_text and heard and asr_conf is not None and asr_conf >= 0.72:
                        voice_res = self._voice_pipeline.classify_transcript(
                            heard,
                            source=source,
                            number_mode=self.arbiter.has_active_number_badges,
                            clarify_mode=self.arbiter.is_clarifying,
                            held_mode=held_now,
                            started_ts=pkt_ts,
                            asr_confidence=asr_conf,
                            utterance_id=f"u_{utterance_id}_{generation}",
                        )
                elif heard:
                    voice_res = self._voice_pipeline.classify_transcript(
                        heard,
                        source=source,
                        number_mode=self.arbiter.has_active_number_badges,
                        clarify_mode=self.arbiter.is_clarifying,
                        held_mode=held_now,
                        started_ts=pkt_ts,
                        asr_confidence=asr_conf,
                        utterance_id=f"u_{utterance_id}_{generation}",
                    )
                else:
                    voice_res = self._voice_pipeline.classify_transcript("", source=source)

                if voice_res.raw_text and generation == self.arbiter.generation:
                    # Optional shared-room guard: require explicit wake prefix when enabled and not replying
                    raw_check = voice_res.raw_text.lower().strip()
                    wake_prefix = self.cfg.audio.wake_phrase.lower().strip() + " "
                    if (
                        self.cfg.voice_os.require_wake_in_noise
                        and not self.arbiter.is_clarifying
                        and not held_now
                        and not raw_check.startswith(wake_prefix)
                        and raw_check != self.cfg.audio.wake_phrase.lower().strip()
                        and raw_check != self.cfg.audio.sleep_phrase.lower().strip()
                        and not re.match(r"^(?:wait(?:\s+wait)*|hold on)\b", raw_check)
                    ):
                        continue
                    if self.cfg.voice_os.require_wake_in_noise and raw_check.startswith(wake_prefix):
                        trimmed = voice_res.raw_text[len(wake_prefix):].strip()
                        voice_res = self._voice_pipeline.classify_transcript(
                            trimmed,
                            source=voice_res.source,
                            number_mode=self.arbiter.has_active_number_badges,
                            clarify_mode=self.arbiter.is_clarifying,
                            held_mode=held_now,
                            started_ts=pkt_ts,
                            asr_confidence=voice_res.asr_confidence,
                            utterance_id=voice_res.utterance_id,
                        )
                    self._last_voice_transcript = voice_res.raw_text
                    self.arbiter.set_transcript(voice_res.raw_text)
                    logger.debug("Voice recognition completed in %.1f ms", (time.perf_counter() - pkt_ts) * 1000.0)
                    if voice_res.intent is not None or voice_res.classified is not None:
                        handled = self.arbiter.handle_voice_intent(
                            voice_res.intent,
                            now=pkt_ts,
                            classified=voice_res.classified,
                            source=voice_res.source,
                            sandbox_practice=in_sandbox,
                            expected_generation=generation,
                            utterance_id=voice_res.utterance_id,
                            asr_confidence=voice_res.asr_confidence,
                        )
                        outcome = (
                            self.arbiter.hud_state(now=time.perf_counter()).last_event
                            if handled
                            else f'Blocked/Not Found: "{voice_res.raw_text[:28]}"'
                        )
                        self._last_voice_event = outcome
                        if handled:
                            self._refresh_live_audio_context(force=True)
                            last_ctx_refresh = time.perf_counter()
                    else:
                        msg = f'Heard "{voice_res.raw_text[:28]}" (no command)'
                        self._last_voice_event = msg
                        self.arbiter.set_warning(msg, duration_sec=2.0, now=pkt_ts)
                else:
                    self._last_voice_transcript = ""
                    self.arbiter.set_transcript("")
                continue

            # Legacy closed-grammar mode when voice_os.enabled is False
            match = None
            if has_closed_stream and cmd_rec is not None and getattr(cmd_rec, "is_streaming", False):
                cmd_rec.accept_stream_chunk(last_chunk, emit_partial=False)
                match = cmd_rec.finish_stream()
            elif cmd_rec is not None:
                match = cmd_rec.recognize(utterance)
            if match is not None:
                self._last_voice_transcript = match.phrase
                self.arbiter.set_transcript(match.phrase)
                if not in_sandbox:
                    self.arbiter.handle_voice_command(match.phrase, now=pkt_ts, expected_generation=generation)

    def _on_face_result(self, result: FaceFrameOutput) -> None:
        with self.arbiter.tracking_frame(result.capture_ts, result.face_detected and result.observation is not None, lambda: self.gesture_engine.is_neutral(result.observation)) as accepted:
            if accepted:
                self._last_tracking_result = time.perf_counter()
                self._process_face_result(result)

    def _process_face_result(self, result: FaceFrameOutput) -> None:
        t_filter_start = time.perf_counter()
        self._last_dim_lighting = result.lighting.clahe_applied
        self._last_critical_low_light = result.lighting.severely_dark
        now = t_filter_start

        if not result.face_detected or result.observation is None:
            with self._sandbox_lock:
                in_sandbox = self._sandbox_active
                if in_sandbox:
                    self._sandbox_snapshot = SandboxSnapshot(
                        tracking_mode="face",
                        detected=False,
                        norm_x=self._sandbox_snapshot.norm_x,
                        norm_y=self._sandbox_snapshot.norm_y,
                        click_seq=self._sandbox_click_seq,
                        drag_active=self._sandbox_drag_active,
                        gesture_label="No face detected",
                    )
            if in_sandbox:
                return
            self.arbiter.handle_face_tracking(
                face_detected=False,
                face_lost_timeout=result.face_lost_timeout,
                timestamp=now,
            )
            filter_ms = (time.perf_counter() - t_filter_start) * 1000.0
            self.telemetry.record_frame(
                capture_ms=self._last_capture_ms,
                inference_ms=result.inference_ms,
                filter_ms=filter_ms,
                injection_ms=0.0,
                end_to_end_ms=(now - self._last_capture_ts) * 1000.0 if self._last_capture_ts else 0.0,
                idle_throttled=self.fps_controller.is_idle(now),
                now=now,
            )
            return

        obs = result.observation
        self._latest_face_obs = obs
        with self._calibrating_lock:
            if self._is_calibrating:
                return
        with self._sandbox_lock:
            in_sandbox = self._sandbox_active
        cursor_xy: tuple[int, int] | None = None
        scroll_ticks = 0

        if not in_sandbox and self.arbiter.mode == OperatingMode.SCROLL:
            scroll_ticks = self.pointer_mapper.compute_scroll_ticks(obs)
            if scroll_ticks != 0:
                self.fps_controller.mark_active(now)
        elif in_sandbox or self.arbiter.mode in {OperatingMode.POINT, OperatingMode.DRAG}:
            px, py, moved = self.pointer_mapper.update(obs)
            cursor_xy = (px, py)
            if moved:
                disp = math.hypot(px - self._prev_cursor_xy[0], py - self._prev_cursor_xy[1])
                self._prev_cursor_xy = (px, py)
                self.fps_controller.record_motion(disp, now)

        events = [] if self.phase1_only else self.gesture_engine.process(obs)
        if events:
            self.fps_controller.mark_active(now)

        if in_sandbox:
            nx, ny = (
                self._norm_from_bounds(cursor_xy[0], cursor_xy[1])
                if cursor_xy is not None
                else (self._sandbox_snapshot.norm_x, self._sandbox_snapshot.norm_y)
            )
            label = "Moving with Head"
            with self._sandbox_lock:
                for ev in events:
                    if ev.phase == "trigger":
                        if ev.action in {"left_click", "right_click", "double_click"}:
                            self._sandbox_click_seq += 1
                            label = ev.action.replace("_", " ").upper()
                        elif ev.action == "drag_toggle":
                            self._sandbox_drag_active = not self._sandbox_drag_active
                            label = "DRAG ON" if self._sandbox_drag_active else "DROP"
                self._sandbox_snapshot = SandboxSnapshot(
                    tracking_mode="face",
                    detected=True,
                    norm_x=nx,
                    norm_y=ny,
                    brow_score=obs.brow_raise_score,
                    jaw_score=obs.jaw_open,
                    gesture_label=label,
                    click_seq=self._sandbox_click_seq,
                    drag_active=self._sandbox_drag_active,
                    frame_seq=self._frame_seq,
                )
            return

        filter_ms = (time.perf_counter() - t_filter_start) * 1000.0
        if cursor_xy is not None:
            self._set_cursor_target(cursor_xy[0], cursor_xy[1], capture_ts=result.capture_ts)

        t_inj = time.perf_counter()
        self.arbiter.handle_face_tracking(
            face_detected=True,
            face_lost_timeout=False,
            timestamp=obs.timestamp,
            cursor_xy=cursor_xy,
            scroll_ticks=scroll_ticks,
            inject_move=(self._cursor_thread is None),
        )
        for ev in events:
            self.arbiter.handle_gesture_event(ev)
        t_end = time.perf_counter()
        injection_ms = (t_end - t_inj) * 1000.0

        e2e_ms = (t_end - self._last_capture_ts) * 1000.0 if self._last_capture_ts else 0.0
        self.telemetry.record_frame(
            capture_ms=self._last_capture_ms,
            inference_ms=result.inference_ms,
            filter_ms=filter_ms,
            injection_ms=injection_ms,
            end_to_end_ms=e2e_ms,
            idle_throttled=self.fps_controller.is_idle(t_end),
            now=t_end,
        )

    def _is_hand_neutral(self, obs: HandObservation) -> bool:
        cfg = self.cfg.hand
        separated = (
            obs.pinch_distance >= cfg.pinch_off_threshold
            and obs.middle_pinch_distance >= cfg.drag_pinch_off_threshold
            and obs.ring_pinch_distance >= cfg.pinch_off_threshold
        )
        return separated and (
            cfg.gesture_scheme != "curl_tap"
            or max(obs.index_curl_score, obs.middle_curl_score) < cfg.tap_off_threshold
        )

    def _on_hand_result(self, obs: HandObservation) -> None:
        def neutral() -> bool:
            return self._is_hand_neutral(obs)

        with self.arbiter.tracking_frame(obs.capture_ts, obs.hand_detected, neutral) as accepted:
            if accepted:
                self._last_tracking_result = time.perf_counter()
                self._process_hand_result(obs)

    def _process_hand_result(self, obs: HandObservation) -> None:
        t_filter_start = time.perf_counter()
        self._last_dim_lighting = obs.lighting.clahe_applied
        self._last_critical_low_light = obs.lighting.severely_dark
        now = t_filter_start
        self._camera_error_msg = ""

        action_active = self.hand_gestures.is_pinching or (self.arbiter.mode == OperatingMode.DRAG)
        self.hand_mapper.apply_pending_feel_if_safe(action_active=action_active)

        if not obs.hand_detected:
            cue_res = self._cue_debouncer.update(
                {
                    "device_disconnected": self._camera_error_msg or None,
                    "identity_lost": obs.hand_lost_timeout,
                    "poor_lighting": obs.lighting.severely_dark,
                },
                now=now,
            )
            cue_msg = cue_res[1] if cue_res else ""
            with self._sandbox_lock:
                in_sandbox = self._sandbox_active
                if in_sandbox:
                    self._sandbox_snapshot = SandboxSnapshot(
                        tracking_mode="hand",
                        detected=False,
                        norm_x=self._sandbox_snapshot.norm_x,
                        norm_y=self._sandbox_snapshot.norm_y,
                        click_seq=self._sandbox_click_seq,
                        drag_active=self._sandbox_drag_active,
                        gesture_label="Show hand to camera",
                        mirrored=self.cfg.camera.mirror_horizontal,
                        active_cue=cue_msg,
                        feel_preset=self.hand_mapper.active_feel_preset,
                        reach_box=self._active_reach_box(),
                        monitor_label=self._monitor_label,
                    )
            if in_sandbox:
                return
            in_drag = self.arbiter.mode == OperatingMode.DRAG
            # Only lock into permanent PAUSED when tracking drops mid-DRAG (or camera disconnects).
            # Idle lowering/resting of the hand in POINT freezes cursor and resumes cleanly on open hand.
            self.arbiter.handle_face_tracking(
                face_detected=False,
                face_lost_timeout=(obs.hand_lost_timeout and in_drag),
                timestamp=now,
            )
            if not in_drag and self.arbiter.mode != OperatingMode.PAUSED:
                self._hand_needs_neutral_reentry = True
                self.hand_gestures.reset()
                self.pinch_detector.reset()
                self.hand_mapper.on_resume_from_loss()
            return

        with self._sandbox_lock:
            in_sandbox_now = self._sandbox_active
        if not in_sandbox_now and self._hand_needs_neutral_reentry:
            if not self._is_hand_neutral(obs):
                self.hand_mapper.on_resume_from_loss()
                self.hand_gestures.reset()
                self.pinch_detector.reset()
                self.arbiter.handle_face_tracking(
                    face_detected=True,
                    face_lost_timeout=False,
                    timestamp=obs.timestamp,
                    inject_move=False,
                )
                self.arbiter.set_warning("Open hand cleanly to resume control", duration_sec=0.8, now=now)
                return
            self._hand_needs_neutral_reentry = False
            self.hand_gestures.reset()
            self.pinch_detector.reset()
            self.hand_mapper.on_resume_from_loss()

        px, py, moved = self.hand_mapper.update(obs)
        if moved:
            disp = math.hypot(px - self._prev_cursor_xy[0], py - self._prev_cursor_xy[1])
            self._prev_cursor_xy = (px, py)
            self.fps_controller.record_motion(disp, now)
        events = self.hand_gestures.process(obs)
        if events:
            self.fps_controller.mark_active(now)
        amb_fingers = self.hand_gestures.last_ambiguous_fingers
        cue_res = self._cue_debouncer.update(
            {
                "device_disconnected": self._camera_error_msg or None,
                "clipped_hand": obs.hand_clipped,
                "too_small": obs.hand_too_small,
                "poor_lighting": obs.lighting.severely_dark,
                "gesture_ambiguity": (
                    f"Overlapping pinch ({' + '.join(amb_fingers)}) — keep extra fingers relaxed"
                    if amb_fingers
                    else None
                ),
            },
            now=now,
        )
        cue_msg = cue_res[1] if cue_res else ""

        with self._sandbox_lock:
            in_sandbox = self._sandbox_active
        if in_sandbox:
            nx, ny = self._norm_from_bounds(px, py)
            with self._sandbox_lock:
                label = (
                    "Middle Pinch Hold -> DRAG"
                    if self._sandbox_drag_active
                    else (
                        self._sandbox_last_label
                        if now <= self._sandbox_label_until
                        else "Smooth Hand Track"
                    )
                )
                for ev in events:
                    if ev.phase == "trigger":
                        if ev.action == "left_click":
                            self._sandbox_click_seq += 1
                            label = "THUMB + INDEX PINCH -> LEFT CLICK!"
                            self._sandbox_last_label = label
                            self._sandbox_label_until = now + 0.70
                        elif ev.action == "double_click":
                            self._sandbox_click_seq += 1
                            label = "2x PINCH -> DOUBLE CLICK!"
                            self._sandbox_last_label = label
                            self._sandbox_label_until = now + 0.70
                        elif ev.action == "right_click":
                            self._sandbox_click_seq += 1
                            label = "THUMB + RING PINCH -> RIGHT CLICK!"
                            self._sandbox_last_label = label
                            self._sandbox_label_until = now + 0.70
                        elif ev.action == "drag_toggle":
                            self._sandbox_drag_active = True
                            label = "MIDDLE PINCH HOLD -> DRAGGING"
                            self._sandbox_last_label = label
                            self._sandbox_label_until = now + 0.70
                    elif ev.phase == "release" and ev.action == "drag_toggle":
                        self._sandbox_drag_active = False
                        label = "MIDDLE PINCH RELEASED -> DROPPED"
                        self._sandbox_last_label = label
                        self._sandbox_label_until = now + 0.70
                self._sandbox_snapshot = SandboxSnapshot(
                    tracking_mode="hand",
                    detected=True,
                    norm_x=nx,
                    norm_y=ny,
                    thumb_xy=(obs.thumb_x, obs.thumb_y),
                    index_xy=(obs.index_x, obs.index_y),
                    middle_xy=(obs.middle_x, obs.middle_y),
                    ring_xy=(obs.ring_x, obs.ring_y),
                    pinch_distance=obs.pinch_distance,
                    middle_pinch_distance=obs.middle_pinch_distance,
                    ring_pinch_distance=obs.ring_pinch_distance,
                    gesture_label=label,
                    click_seq=self._sandbox_click_seq,
                    drag_active=self._sandbox_drag_active,
                    frame_seq=self._frame_seq,
                    mirrored=self.cfg.camera.mirror_horizontal,
                    landmarks_xy=obs.landmarks_xy,
                    ambiguous_fingers=amb_fingers,
                    active_cue=cue_msg,
                    feel_preset=self.hand_mapper.active_feel_preset,
                    palm_width_px=obs.palm_width_px,
                    reach_box=self._active_reach_box(),
                    monitor_label=self._monitor_label,
                )
            return

        filter_ms = (time.perf_counter() - t_filter_start) * 1000.0
        if not self.cursor_buffer.is_latched:
            self._set_cursor_target(px, py, capture_ts=obs.capture_ts)

        t_inj = time.perf_counter()
        self.arbiter.handle_face_tracking(
            face_detected=True,
            face_lost_timeout=False,
            timestamp=obs.timestamp,
            cursor_xy=(px, py),
            inject_move=(self._cursor_thread is None),
        )
        for ev in events:
            self.arbiter.handle_gesture_event(ev)
        t_end = time.perf_counter()
        injection_ms = (t_end - t_inj) * 1000.0
        e2e_ms = (t_end - self._last_capture_ts) * 1000.0 if self._last_capture_ts else 0.0
        self.telemetry.record_frame(
            capture_ms=self._last_capture_ms,
            inference_ms=obs.inference_ms,
            filter_ms=filter_ms,
            injection_ms=injection_ms,
            end_to_end_ms=e2e_ms,
            idle_throttled=self.fps_controller.is_idle(t_end),
            now=t_end,
        )

    def _vision_loop(self) -> None:
        last_seq = -1
        last_metrics_update = time.perf_counter()
        self.fps_controller.mark_active()

        while not self._stop_event.is_set():
            now = time.perf_counter()
            with self._sandbox_lock:
                in_sandbox = self._sandbox_active
            is_paused = (self.arbiter.mode == OperatingMode.PAUSED) and not in_sandbox
            target_interval = (
                1.0 / max(1.0, float(self.cfg.camera.target_fps))
                if self.phase1_only
                else self.fps_controller.target_interval_sec(now, is_paused=is_paused)
            )
            t_iter = now

            with self._vision_lock:
                cam = self._camera
                face_r = self._face_runner
                hand_r = self._hand_runner
                track_mode = self.cfg.tracking_mode

            if cam is None:
                if now - last_metrics_update >= 0.5:
                    last_metrics_update = now
                    snap = self.telemetry.snapshot()
                    self.arbiter.update_runtime_metrics(
                        fps=0.0,
                        cpu_percent=snap.cpu_percent,
                        ram_mb=snap.ram_mb,
                        idle_throttled=False,
                        dim_lighting=False,
                        critical_low_light=False,
                    )
                time.sleep(0.20)
                continue

            if self.arbiter.mode == OperatingMode.DRAG and now - self._last_tracking_result >= self.cfg.camera.face_loss_pause_sec:
                self.arbiter.handle_face_tracking(False, True, now)
            sample = cam.get_latest()
            if sample is not None and sample[0] != last_seq:
                seq, cap_ts, frame, cap_ms = sample
                last_seq = seq
                self._last_capture_ms = cap_ms
                self._last_capture_ts = cap_ts
                with self._sandbox_lock:
                    if self._sandbox_active:
                        self._latest_frame_bgr = frame
                    self._frame_seq = int(seq)
                try:
                    if track_mode == "hand" and hand_r is not None:
                        hand_r.submit_frame(frame, cap_ts)
                    elif face_r is not None:
                        face_r.submit_frame(frame, cap_ts)
                except Exception as exc:
                    logger.debug("Frame inference submit error: %s", exc)

                if self.cfg.ui.show_preview:
                    cv2.imshow("Hands-Free Preview (press q to hide)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.cfg.ui.show_preview = False
                        cv2.destroyAllWindows()

            if now - last_metrics_update >= 0.4:
                last_metrics_update = now
                snap = self.telemetry.snapshot()
                self.arbiter.update_runtime_metrics(
                    fps=snap.fps,
                    cpu_percent=snap.cpu_percent,
                    ram_mb=snap.ram_mb,
                    idle_throttled=snap.idle_throttled,
                    dim_lighting=self._last_dim_lighting,
                    critical_low_light=self._last_critical_low_light,
                )

            elapsed = time.perf_counter() - t_iter
            sleep_for = target_interval - elapsed
            if sleep_for > 0:
                time.sleep(min(sleep_for, 0.1))

    def _cursor_loop(self) -> None:
        """Event-driven adaptive cursor pump (zero CPU when idle/paused/voice/settled)."""
        last_ts = time.perf_counter()
        last_move_ts = last_ts
        last_active_ts = last_ts
        last_sent: tuple[int, int] | None = None

        while not self._stop_event.is_set():
            now = time.perf_counter()
            dt = max(0.0005, min(0.05, now - last_ts))
            last_ts = now

            with self._sandbox_lock:
                in_sandbox = self._sandbox_active

            mode = self.arbiter.mode
            can_glide = (
                (not in_sandbox)
                and (self.cfg.tracking_mode != "voice")
                and (mode in {OperatingMode.POINT, OperatingMode.DRAG})
                and (not self.cursor_buffer.is_latched)
            )
            with self._cursor_target_lock:
                generation = self._cursor_generation
                capture_ts = self._cursor_capture_ts
                has_target = self._has_cursor_target and generation == self.arbiter.generation
                tx, ty = self._cursor_target_xy
                rx, ry = self._cursor_render_xy

            settled = (
                (not can_glide)
                or (not has_target)
                or (abs(tx - rx) < 0.25 and abs(ty - ry) < 0.25 and (now - last_move_ts) >= 0.15)
            )
            if settled:
                self._cursor_wake_event.clear()
                with self._sandbox_lock:
                    sb2 = self._sandbox_active
                can_glide2 = (
                    (not sb2)
                    and (self.cfg.tracking_mode != "voice")
                    and (self.arbiter.mode in {OperatingMode.POINT, OperatingMode.DRAG})
                    and (not self.cursor_buffer.is_latched)
                )
                with self._cursor_target_lock:
                    tx2, ty2 = self._cursor_target_xy
                    has2 = self._has_cursor_target and self._cursor_generation == self.arbiter.generation
                if (
                    (not can_glide2)
                    or (not has2)
                    or (abs(tx2 - rx) < 0.25 and abs(ty2 - ry) < 0.25)
                ):
                    last_sent = None
                    if (now - last_active_ts) >= 2.0:
                        set_high_resolution_timer(False)
                    self._cursor_wake_event.wait(timeout=0.5)
                    last_ts = time.perf_counter()
                    continue

            set_high_resolution_timer(True)
            last_active_ts = now
            pump_hz = (
                compute_adaptive_pump_hz(cap_hz=self.cfg.pointer.pump_hz_cap)
                if self.cfg.pointer.adaptive_pump
                else 245
            )
            step_sec = 1.0 / max(30, pump_hz)

            iter_start = time.perf_counter()
            alpha = 1.0 - math.exp(-42.0 * dt)
            new_rx = rx + alpha * (tx - rx)
            new_ry = ry + alpha * (ty - ry)
            if abs(tx - new_rx) >= 0.25 or abs(ty - new_ry) >= 0.25:
                last_move_ts = iter_start
            with self._cursor_target_lock:
                if self._cursor_target_xy == (tx, ty):
                    self._cursor_render_xy = (new_rx, new_ry)
            ix, iy = self.bounds.clamp(new_rx, new_ry)
            if (ix, iy) != last_sent and self.arbiter.inject_pointer(ix, iy, generation, capture_ts):
                last_sent = (ix, iy)
                last_move_ts = iter_start

            rem = step_sec - (time.perf_counter() - iter_start)
            if rem > 0.0005:
                self._stop_event.wait(timeout=rem)

    def switch_profile(self, profile_name: str, *, resume_if_paused: bool = False) -> None:
        with self._profile_switch_lock:
            logger.info("Switching profile -> %s", profile_name)
            self.input_injector.release_all()
            self.cursor_buffer.unlatch()
            prev_mode = self.cfg.tracking_mode
            new_cfg = load_config(
                profile_name,
                profiles_dir=Path(self.cfg.profiles.directory),
            )
            if prev_mode != new_cfg.tracking_mode:
                self._stop_vision_pipeline()
            with self._vision_lock:
                self.cfg = new_cfg
                self.profile = profile_name

            self.pointer_mapper = HeadPointerMapper(new_cfg.pointer, self.bounds)
            self.hand_mapper = HandPointerMapper(new_cfg.hand, new_cfg.pointer, self.bounds)
            self.gesture_engine = FaceGestureEngine(new_cfg.gestures)
            self.hand_gestures = HandGestureEngine(new_cfg.hand)
            self.pinch_detector = HandPinchDetector(new_cfg.hand)
            self.arbiter.cfg = new_cfg
            self.fps_controller.enabled = bool(new_cfg.camera.adaptive_fps_enabled)
            self.fps_controller.target_fps = float(new_cfg.camera.target_fps)
            self.fps_controller.idle_fps = float(new_cfg.camera.idle_fps)
            self.fps_controller.paused_fps = float(new_cfg.camera.paused_fps)
            self.fps_controller.idle_timeout_sec = float(new_cfg.camera.idle_timeout_sec)
            self.fps_controller.idle_motion_threshold_px = float(new_cfg.camera.idle_motion_threshold_px)

            # FR-4.5: Hot-reload voice commands without reloading Vosk or restarting webcam
            self.screen_reader.max_depth = new_cfg.voice_os.ui_automation_max_depth
            self.screen_reader.max_elements = new_cfg.voice_os.ui_automation_max_elements
            self.screen_reader.cache_ttl_sec = max(0.0, new_cfg.voice_os.ui_automation_cache_ttl_ms / 1000.0)
            self.element_grounder = ElementGrounder(
                accept_threshold=new_cfg.voice_os.grounding_accept_threshold,
                reject_threshold=new_cfg.voice_os.grounding_reject_threshold,
                ambiguity_margin=new_cfg.voice_os.grounding_ambiguity_margin,
            )
            self.arbiter.update_voice_os_config(new_cfg, element_grounder=self.element_grounder)
            if self._vad_gate is not None:
                self._vad_gate.default_silence_sec = max(0.05, float(new_cfg.audio.command_silence_ms) / 1000.0)
                self._vad_gate.tail_sec = max(0.0, float(new_cfg.audio.vad_tail_ms) / 1000.0)
            if self._cmd_recognizer is not None and hasattr(self._cmd_recognizer, "update_phrases"):
                self._last_grammar_key = ("", -1, -1)
                self._cmd_recognizer.update_phrases(self._merged_grammar_phrases(new_cfg))
            if new_cfg.voice_os.enabled and new_cfg.voice_os.engine_version != "legacy":
                self._voice_pipeline = VoiceCommandPipeline(
                    command_recognizer=self._cmd_recognizer,
                    dictation_engine=(
                        self._dictation if new_cfg.voice_os.open_vocabulary_enabled else None
                    ),
                    yaml_commands=new_cfg.audio.commands.keys(),
                    min_whisper_avg_logprob=new_cfg.voice_os.whisper_min_avg_logprob,
                    max_whisper_no_speech_prob=new_cfg.voice_os.whisper_max_no_speech_prob,
                )
            else:
                self._voice_pipeline = None

            self._hand_needs_neutral_reentry = False
            if prev_mode != new_cfg.tracking_mode or (resume_if_paused and not self._sandbox_active):
                if new_cfg.tracking_mode == "voice":
                    with self._cursor_target_lock:
                        self._has_cursor_target = False
                    if resume_if_paused or not self.start_paused:
                        self.start_paused = False
                        self.arbiter.set_mode(OperatingMode.POINT, "Voice OS Listening")
                elif self._sandbox_active:
                    self.arbiter.set_mode(OperatingMode.PAUSED, "Tutorial Sandbox Active")
                elif resume_if_paused or not self.start_paused:
                    self.start_paused = False
                    self._recenter_active_mapper()
                    self.arbiter.set_mode(OperatingMode.POINT, f"Active -> {new_cfg.tracking_mode}")
                    self.fps_controller.mark_active()
                    self._cursor_wake_event.set()
                if prev_mode != new_cfg.tracking_mode:
                    self._start_vision_pipeline()
                    if (
                        new_cfg.tracking_mode == "voice"
                        and new_cfg.voice_os.enabled
                        and new_cfg.voice_os.keep_whisper_hot_in_voice_mode
                        and new_cfg.voice_os.open_vocabulary_enabled
                        and not self.no_voice
                        and not self.phase1_only
                    ):
                        threading.Thread(
                            target=self._dictation.ensure_loaded,
                            name="VoiceOSWarmWhisperThread",
                            daemon=True,
                        ).start()
            with self._sandbox_lock:
                self._sandbox_drag_active = False
                if self._sandbox_active:
                    self._sandbox_snapshot = SandboxSnapshot(
                        tracking_mode=new_cfg.tracking_mode,
                        detected=(new_cfg.tracking_mode == "voice"),
                        norm_x=0.5,
                        norm_y=0.5,
                        click_seq=self._sandbox_click_seq,
                        voice_transcript=self._last_voice_transcript,
                        voice_event=self._last_voice_event,
                        foreground_app=self._foreground_app_title,
                    )
            self.arbiter.set_warning(f"Profile: {profile_name} ({new_cfg.tracking_mode})", duration_sec=2.5)

    def trigger_live_calibration(self) -> None:
        """FR-4.5: Run sub-60s calibration from Tray using live frames without restarting models."""
        with self._calibrating_lock:
            if self._is_calibrating:
                return
            self._is_calibrating = True

        def _worker() -> None:
            try:
                self.input_injector.release_all()
                self.cursor_buffer.unlatch()
                engine = CalibrationEngine(config=self.cfg.calibration)
                for step in engine.steps:
                    if self._stop_event.is_set():
                        return
                    self.arbiter.set_warning(f"Calibrate: {step.title}", duration_sec=step.duration_sec + 1.0)
                    time.sleep(0.5)
                    end_ts = time.perf_counter() + step.duration_sec
                    while time.perf_counter() < end_ts and not self._stop_event.is_set():
                        obs = self._latest_face_obs
                        if obs is not None:
                            engine.add_sample(step.step_id, obs)
                        time.sleep(0.03)
                saved_path, _ = engine.save(output_path=USER_CALIBRATION_PATH)
                reloaded = load_config(self.profile, profiles_dir=Path(self.cfg.profiles.directory))
                self.cfg = reloaded
                self.gesture_engine = FaceGestureEngine(reloaded.gestures)
                self.arbiter.cfg = reloaded
                self.arbiter.set_warning(f"Calibration saved -> {saved_path.name}", duration_sec=3.0)
            except Exception as exc:
                logger.warning("Live calibration error: %s", exc)
                self.arbiter.set_warning("Calibration failed", duration_sec=3.0)
            finally:
                with self._calibrating_lock:
                    self._is_calibrating = False

        threading.Thread(target=_worker, name="LiveCalibrationThread", daemon=True).start()

    def kill_switch_exit(self) -> None:
        """FR-1.7 / Exit Test 3: immediately stop injection and terminate cleanly."""
        logger.info("Kill switch triggered -> shutting down cleanly.")
        self.arbiter.emergency_stop("Kill switch triggered -> exiting")
        self.stop()

    def run(self) -> None:
        self._start_vision_pipeline()
        if self._stop_event.is_set():
            self.stop()
            return
        self._start_audio_pipeline()
        if self._stop_event.is_set():
            self.stop()
            return

        self._hotkeys = GlobalHotkeyManager(
            kill_switch_combo=self.cfg.hotkeys.kill_switch,
            recenter_combo=self.cfg.hotkeys.recenter,
            pause_toggle_combo=self.cfg.hotkeys.pause_toggle,
            on_kill_switch=self.kill_switch_exit,
            on_recenter=self.arbiter.recenter_pointer,
            on_toggle_pause=lambda: self.arbiter.toggle_pause(),
            emergency_stop_combo=self.cfg.hotkeys.emergency_stop,
            on_emergency_stop=lambda: self.arbiter.emergency_stop("Emergency pause"),
        )
        self._hotkeys.start()

        self._vision_thread = threading.Thread(
            target=self._vision_loop,
            name="VisionTrackingThread",
            daemon=True,
        )
        self._vision_thread.start()

        self._cursor_thread = threading.Thread(
            target=self._cursor_loop,
            name="CursorAdaptiveThread",
            daemon=True,
        )
        self._cursor_thread.start()

        if not self.phase1_only and not self._stop_event.is_set():
            self._tray = TrayController(
                profiles=list_profiles(Path(self.cfg.profiles.directory)),
                active_profile=self.cfg.profile_name,
                on_toggle_pause=lambda: self.arbiter.toggle_pause(),
                on_recenter=self.arbiter.recenter_pointer,
                on_switch_profile=self.switch_profile,
                on_exit=self.stop,
                on_calibrate=self.trigger_live_calibration,
                on_open_tutorial=self.open_tutorial,
            )
            self._tray.start()

        try:
            if self._stop_event.is_set():
                return
            if not self.no_hud and self.cfg.ui.show_hud:
                self._hud = HudOverlay(
                    get_state=self.arbiter.hud_state,
                    opacity=self.cfg.ui.hud_opacity,
                    position=self.cfg.ui.hud_position,
                    click_through=self.cfg.ui.click_through,
                    should_stop=self._stop_event.is_set,
                    cursor_halo_enabled=self.cfg.ui.cursor_halo_enabled,
                    halo_mode=self.cfg.ui.halo_mode,
                    open_tutorial_on_start=self.tutorial_enabled,
                    get_sandbox_snapshot=self.get_sandbox_snapshot,
                    on_tutorial_start_desktop=self._finish_tutorial_desktop,
                    on_tutorial_start_paused=self._finish_tutorial_paused,
                    on_tutorial_switch_mode=self.switch_profile,
                    on_tutorial_recenter=self._recenter_active_mapper,
                    on_tutorial_quit=self.stop,
                    on_tutorial_feel_change=self.set_hand_feel_preset,
                    on_switch_mode=lambda profile_name: self._switch_profile_async(
                        profile_name, resume_if_paused=True
                    ),
                    on_toggle_pause=self._toggle_pause_from_hud,
                    on_open_tutorial=self.open_tutorial,
                )
                self._hud.run_mainloop()
            else:
                while not self._stop_event.is_set():
                    self._stop_event.wait(timeout=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
            set_high_resolution_timer(False)

    def stop(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        self.arbiter.emergency_stop("Shutting down")
        self._cursor_wake_event.set()
        if self._hud is not None:
            self._hud.stop()
        if self._tray is not None:
            self._tray.stop()
        if self._hotkeys is not None:
            self._hotkeys.stop()
        if self._mic is not None:
            self._mic.stop()
        if hasattr(self, "speech_output") and self.speech_output is not None:
            self.speech_output.close()
        self._stop_vision_pipeline()
        if self._cursor_thread is not None:
            self._cursor_thread.join(timeout=1.0)
            self._cursor_thread = None
        if self._vision_thread is not None:
            self._vision_thread.join(timeout=2.0)
            self._vision_thread = None
        if self._audio_thread is not None:
            self._audio_thread.join(timeout=2.0)
            self._audio_thread = None
        if self._audio_worker_thread is not None:
            self._audio_worker_thread.join(timeout=2.0)
            self._audio_worker_thread = None
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def run_interactive_calibration(
    profile: str = "default",
    output_path: Path = USER_CALIBRATION_PATH,
) -> dict[str, dict[str, float]]:
    """Run sub-60-second webcam calibration wizard and write thresholds to YAML."""
    enable_dpi_awareness()
    cfg = load_config(profile)
    engine = CalibrationEngine(config=cfg.calibration)

    latest_lock = threading.Lock()
    latest_obs: dict[str, CanonicalFaceObservation | None] = {"obs": None}

    def _on_res(out: FaceFrameOutput) -> None:
        if out.face_detected and out.observation is not None:
            with latest_lock:
                latest_obs["obs"] = out.observation

    cam = WebcamCapture(
        device_index=cfg.camera.device_index,
        width=cfg.camera.width,
        height=cfg.camera.height,
        target_fps=cfg.camera.target_fps,
        mirror_horizontal=cfg.camera.mirror_horizontal,
    )
    runner = FaceLandmarkerRunner(
        model_path=resolve_app_path(cfg.mediapipe.model_path or cfg.models.face_landmarker),
        camera_cfg=cfg.camera,
        on_result=_on_res,
        mediapipe_cfg=cfg.mediapipe,
        anchor_landmark_id=cfg.pointer.anchor_landmark_id,
    )
    if not cam.start():
        raise RuntimeError("Could not open webcam for calibration.")
    runner.start()

    print(
        f"\n=== Hands-Free Sub-60s Calibration ({engine.total_capture_seconds:.0f}s active capture) ===\n"
    )
    try:
        last_seq = -1
        for idx, step in enumerate(engine.steps, start=1):
            print(f"[{idx}/{len(engine.steps)}] {step.title}: {step.instruction}")
            time.sleep(0.8)
            end_ts = time.perf_counter() + step.duration_sec
            while time.perf_counter() < end_ts:
                sample = cam.get_latest()
                if sample is not None and sample[0] != last_seq:
                    last_seq = sample[0]
                    runner.submit_frame(sample[2], sample[1])
                with latest_lock:
                    obs = latest_obs["obs"]
                if obs is not None:
                    engine.add_sample(step.step_id, obs)
                time.sleep(0.03)
    finally:
        runner.close()
        cam.stop()

    saved_path, results = engine.save(output_path=output_path)
    if engine.last_warnings:
        print("\nWarnings:")
        for w in engine.last_warnings:
            print(f"  [!] {w}")
    print(f"\nCalibration saved to {saved_path}:")
    for name, vals in results.items():
        print(f"  {name}: on={vals['on_threshold']:.3f}, off={vals['off_threshold']:.3f}")
    return results
