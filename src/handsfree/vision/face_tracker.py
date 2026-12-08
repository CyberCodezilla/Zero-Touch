"""MediaPipe Face Landmarker LIVE_STREAM tracking and Head-to-Cursor mapping."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time
from typing import Callable, Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks.python import core, vision
import numpy as np

from handsfree.config import CameraConfig, MediaPipeConfig, PointerConfig
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.vision.filters import OneEuroFilter2D
from handsfree.vision.lighting import LightingEnhancer, LightingStatus
from handsfree.vision.orientation import (
    CanonicalFaceObservation,
    extract_euler_from_matrix,
    normalize_face_observation,
)

logger = logging.getLogger(__name__)

# Rigid nasal-bridge landmarks (168 = glabella/nose bridge, unaffected by brow/mouth motion)
_NASAL_BRIDGE_INDICES = (168, 6, 197, 5)


def select_largest_face_index(face_landmarks_list: Sequence[Sequence[object]]) -> int:
    """Return index of face with largest bounding area so background passersby are ignored."""
    if not face_landmarks_list:
        return -1
    if len(face_landmarks_list) == 1:
        return 0

    best_idx = 0
    best_area = -1.0
    for idx, landmarks in enumerate(face_landmarks_list):
        if not landmarks:
            continue
        xs = [lm.x for lm in landmarks]
        ys = [lm.y for lm in landmarks]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_area:
            best_area = area
            best_idx = idx
    return best_idx


def _compute_face_area(landmarks: Sequence[object]) -> float:
    if not landmarks:
        return 0.0
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return float(max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys))))


def _extract_anchor(landmarks: Sequence[object], anchor_landmark_id: int = 168) -> tuple[float, float]:
    if 0 <= anchor_landmark_id < len(landmarks):
        lm = landmarks[anchor_landmark_id]
        return (float(lm.x), float(lm.y))
    valid = [landmarks[i] for i in _NASAL_BRIDGE_INDICES if i < len(landmarks)]
    if not valid:
        valid = [landmarks[0]]
    ax = sum(float(lm.x) for lm in valid) / len(valid)
    ay = sum(float(lm.y) for lm in valid) / len(valid)
    return (ax, ay)


class HeadPointerMapper:
    """Maps head anchor/pose -> dead zone -> gain/acceleration -> OneEuroFilter -> clamped screen XY."""

    def __init__(self, cfg: PointerConfig, bounds: ScreenBounds) -> None:
        self.cfg = cfg
        self.bounds = bounds
        self._filter = OneEuroFilter2D(
            min_cutoff=cfg.min_cutoff,
            beta=cfg.beta,
            d_cutoff=cfg.d_cutoff,
        )
        cx, cy = bounds.center
        self._cursor_x = float(cx)
        self._cursor_y = float(cy)
        self._settled_pos: tuple[float, float] = (float(cx), float(cy))
        self._neutral_anchor: tuple[float, float] | None = None
        self._prev_signal: tuple[float, float] | None = None
        self._scroll_origin_y: float | None = None
        self._scroll_accum: float = 0.0

    @property
    def cursor_pos(self) -> tuple[int, int]:
        return self.bounds.clamp(self._cursor_x, self._cursor_y)

    def sync_cursor(self, x: float, y: float) -> None:
        """Align internal pointer state after CursorRingBuffer rewind/latch."""
        cx, cy = self.bounds.clamp(x, y)
        self._cursor_x = float(cx)
        self._cursor_y = float(cy)
        self._settled_pos = (float(cx), float(cy))

    def on_resume_from_face_loss(self) -> None:
        """Reset transient derivative state so uncovering camera never causes a jump."""
        self._prev_signal = None
        self._filter.reset()

    def recenter(self, obs: CanonicalFaceObservation | None = None) -> tuple[int, int]:
        cx, cy = self.bounds.center
        self._cursor_x = float(cx)
        self._cursor_y = float(cy)
        self._settled_pos = (float(cx), float(cy))
        self._filter.reset()
        self._prev_signal = None
        self._neutral_anchor = None
        self._scroll_origin_y = None
        self._scroll_accum = 0.0
        if obs is not None:
            sig = self._select_signal(obs)
            self._neutral_anchor = sig
            self._prev_signal = sig
            self._scroll_origin_y = sig[1]
            self._filter.filter(float(cx), float(cy), obs.timestamp)
        return (cx, cy)

    def _select_signal(self, obs: CanonicalFaceObservation) -> tuple[float, float]:
        mode = self.cfg.tracking_mode
        if mode == "pose_matrix" and (abs(obs.head_yaw) > 1e-6 or abs(obs.head_pitch) > 1e-6):
            return (0.5 + obs.head_yaw * 0.35, 0.5 + obs.head_pitch * 0.35)
        if mode == "hybrid" and (abs(obs.head_yaw) > 1e-6 or abs(obs.head_pitch) > 1e-6):
            hx = 0.65 * obs.anchor_x + 0.35 * (0.5 + obs.head_yaw * 0.35)
            hy = 0.65 * obs.anchor_y + 0.35 * (0.5 + obs.head_pitch * 0.35)
            return (hx, hy)
        return (obs.anchor_x, obs.anchor_y)

    def update(self, obs: CanonicalFaceObservation) -> tuple[int, int, bool]:
        """Map head signal through dead zone, nonlinear gain, and OneEuroFilter on cursor XY."""
        sig_x, sig_y = self._select_signal(obs)

        if self._neutral_anchor is None:
            self._neutral_anchor = (sig_x, sig_y)
        if self._prev_signal is None:
            self._prev_signal = (sig_x, sig_y)
            self._filter.filter(self._cursor_x, self._cursor_y, obs.timestamp)
            return (int(round(self._cursor_x)), int(round(self._cursor_y)), False)

        if self.cfg.mode in {"offset", "absolute"}:
            dx_norm = sig_x - self._neutral_anchor[0]
            dy_norm = sig_y - self._neutral_anchor[1]
            base_x = dx_norm * float(self.bounds.width) * self.cfg.sensitivity_x
            base_y = dy_norm * float(self.bounds.height) * self.cfg.sensitivity_y
            mag_px = math.hypot(base_x, base_y)
            if mag_px > 1e-9:
                accel = (mag_px / 250.0) ** (self.cfg.acceleration_power - 1.0)
                raw_tx = float(self.bounds.center[0]) + base_x * accel
                raw_ty = float(self.bounds.center[1]) + base_y * accel
            else:
                raw_tx = float(self.bounds.center[0])
                raw_ty = float(self.bounds.center[1])

            raw_tx, raw_ty = self.bounds.clamp(raw_tx, raw_ty)

            # FR-1.5: Ignore micro-movements below dead_zone_px from settled target,
            # while still letting OneEuroFilter converge smoothly onto _settled_pos.
            disp_from_settled = math.hypot(raw_tx - self._settled_pos[0], raw_ty - self._settled_pos[1])
            if disp_from_settled > self.cfg.dead_zone_px:
                self._settled_pos = (float(raw_tx), float(raw_ty))

            fx, fy = self._filter.filter(self._settled_pos[0], self._settled_pos[1], obs.timestamp)
            clamped_x, clamped_y = self.bounds.clamp(fx, fy)
            moved = (clamped_x != int(round(self._cursor_x))) or (clamped_y != int(round(self._cursor_y)))
            self._cursor_x = float(clamped_x)
            self._cursor_y = float(clamped_y)
            self._prev_signal = (sig_x, sig_y)
            return (clamped_x, clamped_y, moved)

        # Relative displacement mode (continuous mouse-like deltas)
        dx = sig_x - self._prev_signal[0]
        dy = sig_y - self._prev_signal[1]
        self._prev_signal = (sig_x, sig_y)
        mag = math.hypot(dx, dy)
        if mag <= self.cfg.deadzone:
            return (int(round(self._cursor_x)), int(round(self._cursor_y)), False)

        eff = mag - self.cfg.deadzone
        gain = (eff / mag) * (1.0 + self.cfg.acceleration_scale * (eff ** self.cfg.acceleration_power))
        sens_x = self.cfg.sensitivity_x if self.cfg.sensitivity_x > 50.0 else self.cfg.sensitivity_x * 900.0
        sens_y = self.cfg.sensitivity_y if self.cfg.sensitivity_y > 50.0 else self.cfg.sensitivity_y * 700.0
        target_x = self._cursor_x + dx * gain * sens_x
        target_y = self._cursor_y + dy * gain * sens_y
        fx, fy = self._filter.filter(target_x, target_y, obs.timestamp)
        clamped_x, clamped_y = self.bounds.clamp(fx, fy)
        moved = (clamped_x != int(round(self._cursor_x))) or (clamped_y != int(round(self._cursor_y)))
        self._cursor_x = float(clamped_x)
        self._cursor_y = float(clamped_y)
        self._settled_pos = (float(clamped_x), float(clamped_y))
        return (clamped_x, clamped_y, moved)

    def enter_scroll_mode(self, obs: CanonicalFaceObservation | None = None) -> None:
        self._scroll_accum = 0.0
        if obs is not None:
            _, sy = self._select_signal(obs)
            self._scroll_origin_y = sy
        elif self._prev_signal is not None:
            self._scroll_origin_y = self._prev_signal[1]
        else:
            self._scroll_origin_y = None

    def compute_scroll_ticks(self, obs: CanonicalFaceObservation) -> int:
        """Map head vertical tilt relative to scroll origin into integer scroll wheel ticks."""
        _, sy = self._select_signal(obs)
        if self._scroll_origin_y is None:
            self._scroll_origin_y = sy
            return 0
        dy = sy - self._scroll_origin_y
        if abs(dy) <= self.cfg.scroll_deadzone:
            return 0
        eff = math.copysign(abs(dy) - self.cfg.scroll_deadzone, dy)
        self._scroll_accum += -eff * self.cfg.scroll_sensitivity
        ticks = int(self._scroll_accum)
        if ticks != 0:
            self._scroll_accum -= ticks
        return ticks


@dataclass(frozen=True, slots=True)
class FaceFrameOutput:
    observation: CanonicalFaceObservation | None
    face_detected: bool
    face_lost_timeout: bool
    inference_ms: float
    lighting: LightingStatus
    landmarks_count: int = 0
    capture_ts: float | None = None


class FaceLandmarkerRunner:
    """Non-blocking MediaPipe FaceLandmarker in LIVE_STREAM mode with wall-clock timeouts."""

    def __init__(
        self,
        model_path: Path,
        camera_cfg: CameraConfig,
        on_result: Callable[[FaceFrameOutput], None],
        mediapipe_cfg: MediaPipeConfig | None = None,
        anchor_landmark_id: int = 168,
    ) -> None:
        self.model_path = Path(model_path)
        self.camera_cfg = camera_cfg
        self.mp_cfg = mediapipe_cfg or MediaPipeConfig(model_path=str(model_path))
        self.anchor_landmark_id = int(anchor_landmark_id)
        self._on_result = on_result
        self._lighting = LightingEnhancer(
            dim_luma_threshold=camera_cfg.dim_luma_threshold,
            severe_dark_threshold=camera_cfg.critical_dark_threshold,
            clahe_clip_limit=camera_cfg.clahe_clip_limit,
            clahe_grid_size=camera_cfg.clahe_grid_size,
            check_interval_frames=camera_cfg.luminance_check_interval_frames,
            auto_clahe_enabled=camera_cfg.auto_clahe_enabled,
        )
        self._landmarker: vision.FaceLandmarker | None = None
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._closed: bool = False
        self._last_timestamp_ms: int = 0
        self._pending_meta: dict[int, tuple[float, float, LightingStatus]] = {}
        self._last_face_ts: float = time.perf_counter()

    def start(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"FaceLandmarker model not found at {self.model_path}. "
                "Run `python scripts/download_models.py` first."
            )
        options = vision.FaceLandmarkerOptions(
            base_options=core.base_options.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_faces=max(1, int(self.mp_cfg.num_faces)),
            min_face_detection_confidence=float(self.mp_cfg.min_face_detection_confidence),
            min_face_presence_confidence=float(self.mp_cfg.min_face_presence_confidence),
            min_tracking_confidence=float(self.mp_cfg.min_tracking_confidence),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            result_callback=self._handle_callback,
        )
        with self._lifecycle_lock:
            self._closed = False
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._last_face_ts = time.perf_counter()

    def submit_frame(self, bgr_frame: np.ndarray, timestamp_sec: float | None = None) -> LightingStatus:
        if self._closed or self._landmarker is None:
            return LightingStatus(128.0, False, False)

        enhanced_bgr, lighting = self._lighting.process(bgr_frame)
        rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_perf = time.perf_counter()
        ts_val = now_perf if timestamp_sec is None else float(timestamp_sec)
        with self._lifecycle_lock:
            if self._closed or self._landmarker is None:
                return lighting
            with self._lock:
                ts_ms = int(ts_val * 1000.0)
                if ts_ms <= self._last_timestamp_ms:
                    ts_ms = self._last_timestamp_ms + 1
                self._last_timestamp_ms = ts_ms
                if len(self._pending_meta) > 32:
                    oldest = sorted(self._pending_meta.keys())[:-16]
                    for k in oldest:
                        self._pending_meta.pop(k, None)
                self._pending_meta[ts_ms] = (ts_val, now_perf, lighting)
            self._landmarker.detect_async(mp_image, ts_ms)
        return lighting

    def _handle_callback(
        self,
        result: vision.FaceLandmarkerResult,
        output_image: mp.Image,
        timestamp_ms: int,
    ) -> None:
        del output_image
        if self._closed:
            return
        now = time.perf_counter()
        with self._lock:
            meta = self._pending_meta.pop(timestamp_ms, None)
        if meta is not None:
            capture_ts, submit_perf, lighting = meta
            inference_ms = (now - submit_perf) * 1000.0
        else:
            capture_ts = None
            lighting = LightingStatus(128.0, False, False)
            inference_ms = 0.0

        faces = result.face_landmarks or []
        idx = 0 if len(faces) == 1 else -1
        if idx < 0:
            lost_elapsed = now - self._last_face_ts
            timeout_sec = self.mp_cfg.face_loss_timeout_sec or self.camera_cfg.face_loss_pause_sec
            face_lost_timeout = lost_elapsed >= timeout_sec
            self._on_result(
                FaceFrameOutput(
                    observation=None,
                    face_detected=False,
                    face_lost_timeout=face_lost_timeout,
                    capture_ts=capture_ts,
                    inference_ms=inference_ms,
                    lighting=lighting,
                    landmarks_count=0,
                )
            )
            return

        self._last_face_ts = now
        landmarks = faces[idx]
        ax, ay = _extract_anchor(landmarks, anchor_landmark_id=self.anchor_landmark_id)
        area = _compute_face_area(landmarks)

        blend_dict: dict[str, float] = {}
        if result.face_blendshapes and idx < len(result.face_blendshapes):
            for cat in result.face_blendshapes[idx]:
                if cat.category_name:
                    blend_dict[cat.category_name] = float(cat.score)

        raw_yaw, raw_pitch, raw_roll = (0.0, 0.0, 0.0)
        if result.facial_transformation_matrixes and idx < len(result.facial_transformation_matrixes):
            raw_yaw, raw_pitch, raw_roll = extract_euler_from_matrix(
                result.facial_transformation_matrixes[idx]
            )

        obs = normalize_face_observation(
            timestamp=now,
            blendshapes=blend_dict,
            raw_anchor_x=ax,
            raw_anchor_y=ay,
            raw_yaw=raw_yaw,
            raw_pitch=raw_pitch,
            raw_roll=raw_roll,
            face_area=area,
            image_is_mirrored=self.camera_cfg.mirror_horizontal,
        )
        self._on_result(
            FaceFrameOutput(
                observation=obs,
                face_detected=True,
                face_lost_timeout=False,
                inference_ms=inference_ms,
                capture_ts=capture_ts,
                lighting=lighting,
                landmarks_count=len(landmarks),
            )
        )

    def close(self) -> None:
        with self._lifecycle_lock:
            self._closed = True
            lm = self._landmarker
            self._landmarker = None
            with self._lock:
                self._pending_meta.clear()
            if lm is not None:
                try:
                    lm.close()
                except Exception:
                    pass
