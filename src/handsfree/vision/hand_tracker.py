"""Mutually exclusive Hand Landmarker tracker (PRD Phase 5 Stretch Goal, 320x240)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import mediapipe as mp
from mediapipe.tasks.python import core, vision
import numpy as np

from handsfree.config import CameraConfig, HandConfig, PointerConfig
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.vision.filters import OneEuroFilter2D
from handsfree.vision.lighting import LightingEnhancer, LightingStatus


@dataclass(frozen=True, slots=True)
class HandObservation:
    timestamp: float
    pointer_x: float
    pointer_y: float
    pinch_distance: float
    hand_detected: bool
    hand_lost_timeout: bool
    inference_ms: float
    lighting: LightingStatus
    thumb_x: float = 0.5
    thumb_y: float = 0.5
    index_x: float = 0.5
    index_y: float = 0.5
    middle_x: float = 0.5
    middle_y: float = 0.5
    ring_x: float = 0.5
    ring_y: float = 0.5
    middle_pinch_distance: float = 1.0
    ring_pinch_distance: float = 1.0
    hand_scale: float = 0.22
    index_curl_score: float = 0.0
    middle_curl_score: float = 0.0
    capture_ts: float | None = None
    palm_width_px: float = 0.0
    frame_width: int = 0
    frame_height: int = 0
    hand_clipped: bool = False
    hand_too_small: bool = False
    ambiguous_fingers: tuple[str, ...] = ()
    landmarks_xy: tuple[tuple[float, float], ...] = ()


HAND_FEEL_PRESETS: dict[str, tuple[float, float, float, float]] = {
    # preset_name: (min_cutoff, beta, d_cutoff, dead_zone_px)
    "steadier": (0.55, 0.08, 1.0, 2.2),
    "balanced": (0.85, 0.14, 1.0, 1.5),
    "faster": (1.25, 0.24, 1.0, 1.0),
}


def compute_aspect_corrected_distances(
    lms: Any,
    *,
    aspect_ratio: float = 1.0,
    min_scale_eps: float = 0.03,
) -> tuple[float, float, float, float, bool]:
    """Return scale-invariant isotropic (hand_scale, idx_pinch, mid_pinch, ring_pinch, valid).

    Adjusts normalized x by `aspect_ratio` (w/h) before measuring Euclidean distances so
    both 4:3 and 16:9 captures share identical rotation-invariant pinch geometry.
    """
    ar = max(0.25, float(aspect_ratio))
    wrist = lms[0]
    thumb = lms[4]
    index = lms[8]
    mid_mcp = lms[9]
    middle = lms[12]
    ring = lms[16]

    def _dist(a: Any, b: Any) -> float:
        return math.hypot((float(a.x) - float(b.x)) * ar, float(a.y) - float(b.y))

    raw_scale = _dist(wrist, mid_mcp)
    if raw_scale < min_scale_eps:
        return (raw_scale, 1.0, 1.0, 1.0, False)
    scale_norm = 0.22 / raw_scale
    return (
        raw_scale,
        _dist(thumb, index) * scale_norm,
        _dist(thumb, middle) * scale_norm,
        _dist(thumb, ring) * scale_norm,
        True,
    )


def piecewise_reach_axis(val: float, low: float, center: float, high: float) -> float:
    """Asymmetric piecewise-linear axis transform around `center` inside `[low, high]` -> `[0, 1]`."""
    x = float(val)
    c = float(center)
    if x <= c:
        span = max(1e-5, c - float(low))
        out = 0.5 + 0.5 * (x - c) / span
    else:
        span = max(1e-5, float(high) - c)
        out = 0.5 + 0.5 * (x - c) / span
    return max(0.0, min(1.0, out))


class HandPointerMapper:
    """Maps rigid palm anchor cleanly onto screen coordinates with OneEuroFilter."""

    def __init__(self, hand_cfg: HandConfig, ptr_cfg: PointerConfig, bounds: ScreenBounds) -> None:
        self.hand_cfg = hand_cfg
        self.ptr_cfg = ptr_cfg
        self.bounds = bounds
        preset = getattr(hand_cfg, "feel_preset", "balanced")
        min_c, beta, d_c, dz = HAND_FEEL_PRESETS.get(preset, HAND_FEEL_PRESETS["balanced"])
        self._active_feel_preset: str = preset if preset in HAND_FEEL_PRESETS else "balanced"
        self._pending_feel_preset: str | None = None
        self._dead_zone_px: float = dz
        self._filter = OneEuroFilter2D(
            min_cutoff=min_c,
            beta=beta,
            d_cutoff=d_c,
        )
        cx, cy = bounds.center
        self._cursor_x = float(cx)
        self._cursor_y = float(cy)
        self._settled_pos: tuple[float, float] = (float(cx), float(cy))
        self._prev_filtered: tuple[float, float] | None = None

    @property
    def active_feel_preset(self) -> str:
        return self._active_feel_preset

    def request_feel_preset(self, preset: str, *, action_active: bool = False) -> bool:
        """Schedule feel change; applies immediately only between active actions."""
        if preset not in HAND_FEEL_PRESETS:
            raise ValueError(f"Unknown feel preset: {preset!r}")
        if action_active:
            self._pending_feel_preset = preset
            return False
        self._apply_feel_preset(preset)
        return True

    def apply_pending_feel_if_safe(self, *, action_active: bool) -> str | None:
        if action_active or self._pending_feel_preset is None:
            return None
        preset = self._pending_feel_preset
        self._pending_feel_preset = None
        self._apply_feel_preset(preset)
        return preset

    def _apply_feel_preset(self, preset: str) -> None:
        min_c, beta, d_c, dz = HAND_FEEL_PRESETS[preset]
        self._filter.min_cutoff = min_c
        self._filter.beta = beta
        self._filter.d_cutoff = d_c
        self._dead_zone_px = dz
        self._active_feel_preset = preset
        self.hand_cfg.feel_preset = preset

    def _has_calibrated_reach(self) -> bool:
        h = self.hand_cfg
        vals = (
            getattr(h, "reach_left", None),
            getattr(h, "reach_center_x", None),
            getattr(h, "reach_right", None),
            getattr(h, "reach_up", None),
            getattr(h, "reach_center_y", None),
            getattr(h, "reach_down", None),
        )
        if any(v is None for v in vals):
            return False
        return bool(vals[0] < vals[1] < vals[2] and vals[3] < vals[4] < vals[5])

    def recenter(self) -> tuple[int, int]:
        cx, cy = self.bounds.center
        self._cursor_x = float(cx)
        self._cursor_y = float(cy)
        self._settled_pos = (float(cx), float(cy))
        self._filter.reset()
        self._prev_filtered = None
        return (cx, cy)

    def sync_cursor(self, x: float, y: float) -> None:
        cx, cy = self.bounds.clamp(x, y)
        self._cursor_x = float(cx)
        self._cursor_y = float(cy)
        self._settled_pos = (float(cx), float(cy))

    def on_resume_from_loss(self) -> None:
        self._filter.reset()
        self._prev_filtered = None

    def map_to_bounds(self, obs: HandObservation, target_bounds: ScreenBounds | None = None) -> tuple[float, float]:
        """Map normalized hand coordinates into calibrated asymmetric reach or active box."""
        b = target_bounds or self.bounds
        px = float(obs.pointer_x)
        py = float(obs.pointer_y)
        if self.hand_cfg.mapping_mode == "calibrated_reach" and self._has_calibrated_reach():
            u = piecewise_reach_axis(
                px,
                float(self.hand_cfg.reach_left),
                float(self.hand_cfg.reach_center_x),
                float(self.hand_cfg.reach_right),
            )
            v = piecewise_reach_axis(
                py,
                float(self.hand_cfg.reach_up),
                float(self.hand_cfg.reach_center_y),
                float(self.hand_cfg.reach_down),
            )
        else:
            mx = max(0.0, min(0.35, float(self.hand_cfg.active_margin_x)))
            my = max(0.0, min(0.35, float(self.hand_cfg.active_margin_y)))
            span_x = max(0.2, 1.0 - 2.0 * mx)
            span_y = max(0.2, 1.0 - 2.0 * my)
            u = max(0.0, min(1.0, (px - mx) / span_x))
            v = max(0.0, min(1.0, (py - my) / span_y))
        return (b.x + u * max(1, b.width - 1), b.y + v * max(1, b.height - 1))

    def update(self, obs: HandObservation) -> tuple[int, int, bool]:
        if self.hand_cfg.mapping_mode in {"direct", "calibrated_reach"}:
            raw_tx, raw_ty = self.map_to_bounds(obs, self.bounds)
            raw_tx, raw_ty = self.bounds.clamp(raw_tx, raw_ty)
            if self._prev_filtered is None:
                self._settled_pos = (float(raw_tx), float(raw_ty))
                fx, fy = self._filter.filter(float(raw_tx), float(raw_ty), obs.timestamp)
                cx, cy = self.bounds.clamp(fx, fy)
                moved = (cx != int(round(self._cursor_x))) or (cy != int(round(self._cursor_y)))
                self._cursor_x = float(cx)
                self._cursor_y = float(cy)
                self._prev_filtered = (float(raw_tx), float(raw_ty))
                return (cx, cy, moved)

            disp = math.hypot(raw_tx - self._settled_pos[0], raw_ty - self._settled_pos[1])
            dz = max(float(self.hand_cfg.dead_zone_px), float(self._dead_zone_px))
            if disp > dz:
                self._settled_pos = (float(raw_tx), float(raw_ty))

            fx, fy = self._filter.filter(self._settled_pos[0], self._settled_pos[1], obs.timestamp)
            cx, cy = self.bounds.clamp(fx, fy)
            moved = (cx != int(round(self._cursor_x))) or (cy != int(round(self._cursor_y)))
            self._cursor_x = float(cx)
            self._cursor_y = float(cy)
            return (cx, cy, moved)

        fx, fy = self._filter.filter(obs.pointer_x, obs.pointer_y, obs.timestamp)
        if self._prev_filtered is None:
            self._prev_filtered = (fx, fy)
            return (int(round(self._cursor_x)), int(round(self._cursor_y)), False)

        dx = fx - self._prev_filtered[0]
        dy = fy - self._prev_filtered[1]
        self._prev_filtered = (fx, fy)
        mag = math.hypot(dx, dy)
        if mag <= self.ptr_cfg.deadzone:
            return (int(round(self._cursor_x)), int(round(self._cursor_y)), False)

        eff = mag - self.ptr_cfg.deadzone
        gain = (eff / mag) * (
            1.0 + self.ptr_cfg.acceleration_scale * (eff ** self.ptr_cfg.acceleration_power)
        )
        self._cursor_x += dx * gain * self.hand_cfg.sensitivity_x
        self._cursor_y += dy * gain * self.hand_cfg.sensitivity_y
        clamped_x, clamped_y = self.bounds.clamp(self._cursor_x, self._cursor_y)
        self._cursor_x = float(clamped_x)
        self._cursor_y = float(clamped_y)
        return (clamped_x, clamped_y, True)


class HandLandmarkerRunner:
    """MediaPipe HandLandmarker LIVE_STREAM runner at 320x240 for hand-profile mode."""

    def __init__(
        self,
        model_path: Path,
        camera_cfg: CameraConfig,
        on_result: Callable[[HandObservation], None],
    ) -> None:
        self.model_path = Path(model_path)
        self.camera_cfg = camera_cfg
        self._on_result = on_result
        self._lighting = LightingEnhancer(
            dim_luma_threshold=camera_cfg.dim_luma_threshold,
            severe_dark_threshold=camera_cfg.critical_dark_threshold,
            clahe_clip_limit=camera_cfg.clahe_clip_limit,
            clahe_grid_size=camera_cfg.clahe_grid_size,
            check_interval_frames=camera_cfg.luminance_check_interval_frames,
            auto_clahe_enabled=camera_cfg.auto_clahe_enabled,
        )
        self._landmarker: vision.HandLandmarker | None = None
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._closed: bool = False
        self._last_ts_ms: int = 0
        self._pending: dict[int, tuple[float, float, LightingStatus, int, int]] = {}
        self._last_hand_ts: float = time.monotonic()

    def start(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"HandLandmarker model not found at {self.model_path}. "
                "Run `python scripts/download_models.py --with-hand` first."
            )
        options = vision.HandLandmarkerOptions(
            base_options=core.base_options.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=self._handle_callback,
        )
        with self._lifecycle_lock:
            self._closed = False
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._last_hand_ts = time.monotonic()

    def reset_loss_timer(self) -> None:
        """Reset the hand-loss countdown so transitions out of Tutorial don't trip FACE_LOST."""
        with self._lock:
            self._last_hand_ts = time.monotonic()

    def submit_frame(self, bgr_frame: np.ndarray, timestamp_sec: float) -> LightingStatus:
        if self._closed or self._landmarker is None:
            return LightingStatus(128.0, False, False)

        # Keep full 16:9 or 4:3 FOV sharp while bounding inference width <= 640px for low CPU
        h, w = bgr_frame.shape[:2]
        if w > 640:
            target_h = max(180, int(round(h * (640.0 / float(w)))))
            bgr_frame = cv2.resize(bgr_frame, (640, target_h), interpolation=cv2.INTER_AREA)
            h, w = bgr_frame.shape[:2]

        enhanced_bgr, lighting = self._lighting.process(bgr_frame)
        rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lifecycle_lock:
            if self._closed or self._landmarker is None:
                return lighting
            with self._lock:
                ts_ms = int(timestamp_sec * 1000.0)
                if ts_ms <= self._last_ts_ms:
                    ts_ms = self._last_ts_ms + 1
                self._last_ts_ms = ts_ms
                if len(self._pending) >= 32:
                    self._pending.pop(next(iter(self._pending)))
                self._pending[ts_ms] = (timestamp_sec, time.perf_counter(), lighting, int(w), int(h))
            self._landmarker.detect_async(mp_image, ts_ms)
        return lighting

    def _handle_callback(
        self,
        result: vision.HandLandmarkerResult,
        output_image: mp.Image,
        timestamp_ms: int,
    ) -> None:
        del output_image
        if self._closed:
            return
        now = time.monotonic()
        with self._lock:
            meta = self._pending.pop(timestamp_ms, None)
        if meta is not None:
            capture_ts, submit_perf, lighting, infer_w, infer_h = meta
            inference_ms = (time.perf_counter() - submit_perf) * 1000.0
        else:
            capture_ts = None
            lighting = LightingStatus(128.0, False, False)
            inference_ms = 0.0
            infer_w = max(1, int(getattr(self.camera_cfg, "width", 640)))
            infer_h = max(1, int(getattr(self.camera_cfg, "height", 480)))

        hands = result.hand_landmarks or []
        if len(hands) != 1:
            lost = (now - self._last_hand_ts) >= self.camera_cfg.face_loss_pause_sec
            self._on_result(
                HandObservation(
                    timestamp=now,
                    pointer_x=0.5,
                    pointer_y=0.5,
                    pinch_distance=1.0,
                    hand_detected=False,
                    hand_lost_timeout=lost,
                    capture_ts=capture_ts,
                    inference_ms=inference_ms,
                    lighting=lighting,
                )
            )
            return

        self._last_hand_ts = now
        lms = hands[0]
        wrist = lms[0]
        thumb = lms[4]
        index_mcp = lms[5]
        index = lms[8]
        mid_mcp = lms[9]
        middle = lms[12]
        ring = lms[16]
        pinky_mcp = lms[17]

        # Rigid palm core anchor stays rock-still while index/middle/ring fingers pinch!
        raw_palm_x = 0.28 * float(wrist.x) + 0.36 * float(index_mcp.x) + 0.36 * float(mid_mcp.x)
        raw_palm_y = 0.28 * float(wrist.y) + 0.36 * float(index_mcp.y) + 0.36 * float(mid_mcp.y)

        mirror = self.camera_cfg.mirror_horizontal
        px = raw_palm_x if mirror else (1.0 - raw_palm_x)
        py = raw_palm_y
        tx = float(thumb.x) if mirror else (1.0 - float(thumb.x))
        ty = float(thumb.y)
        ix = float(index.x) if mirror else (1.0 - float(index.x))
        iy = float(index.y)
        mx = float(middle.x) if mirror else (1.0 - float(middle.x))
        my = float(middle.y)
        rx = float(ring.x) if mirror else (1.0 - float(ring.x))
        ry = float(ring.y)

        # Clipping check on key landmarks (never extrapolate an edge-clipped fingertip into a click)
        edge_lo = 0.015
        edge_hi = 0.985
        key_idxs = (0, 4, 5, 8, 9, 12, 16, 17, 20)
        hand_clipped = any(
            float(lms[i].x) < edge_lo
            or float(lms[i].x) > edge_hi
            or float(lms[i].y) < edge_lo
            or float(lms[i].y) > edge_hi
            for i in key_idxs
            if i < len(lms)
        )

        # True inference pixel palm width + aspect-corrected biomechanical scale
        palm_width_px = math.hypot(
            (float(index_mcp.x) - float(pinky_mcp.x)) * infer_w,
            (float(index_mcp.y) - float(pinky_mcp.y)) * infer_h,
        )
        aspect_ratio = float(infer_w) / max(1, int(infer_h))
        hand_scale, pinch, middle_pinch, ring_pinch, scale_valid = compute_aspect_corrected_distances(
            lms,
            aspect_ratio=aspect_ratio,
        )
        hand_scale = max(0.03, hand_scale)
        hand_too_small = (not scale_valid) or (palm_width_px > 0.0 and palm_width_px < 26.0)
        landmarks_xy = tuple(
            ((float(pt.x) if mirror else (1.0 - float(pt.x))), float(pt.y))
            for pt in lms[:21]
        )

        # Finger curl / front-back contraction ratio (aspect-corrected isotropic distance)
        idx_wrist_ext = math.hypot(
            (float(index.x) - float(wrist.x)) * aspect_ratio,
            float(index.y) - float(wrist.y),
        ) / hand_scale
        mid_wrist_ext = math.hypot(
            (float(middle.x) - float(wrist.x)) * aspect_ratio,
            float(middle.y) - float(wrist.y),
        ) / hand_scale
        # Combine wrist extension + forward depth push (-delta z relative to MCP)
        idx_z_push = max(0.0, -(float(index.z) - float(index_mcp.z)) / hand_scale - 0.12)
        mid_z_push = max(0.0, -(float(middle.z) - float(mid_mcp.z)) / hand_scale - 0.12)
        idx_curl = max(0.0, min(1.0, ((1.68 - idx_wrist_ext) / 0.65) + 0.35 * idx_z_push))
        mid_curl = max(0.0, min(1.0, ((1.78 - mid_wrist_ext) / 0.70) + 0.35 * mid_z_push))

        self._on_result(
            HandObservation(
                timestamp=now,
                pointer_x=px,
                pointer_y=py,
                pinch_distance=pinch,
                hand_detected=True,
                hand_lost_timeout=False,
                inference_ms=inference_ms,
                capture_ts=capture_ts,
                lighting=lighting,
                thumb_x=tx,
                thumb_y=ty,
                index_x=ix,
                index_y=iy,
                middle_x=mx,
                middle_y=my,
                ring_x=rx,
                ring_y=ry,
                middle_pinch_distance=middle_pinch,
                ring_pinch_distance=ring_pinch,
                hand_scale=hand_scale,
                index_curl_score=idx_curl,
                middle_curl_score=mid_curl,
                palm_width_px=round(palm_width_px, 1),
                frame_width=infer_w,
                frame_height=infer_h,
                hand_clipped=hand_clipped,
                hand_too_small=hand_too_small,
                landmarks_xy=landmarks_xy,
            )
        )

    def close(self) -> None:
        with self._lifecycle_lock:
            self._closed = True
            lm = self._landmarker
            self._landmarker = None
            with self._lock:
                self._pending.clear()
            if lm is not None:
                try:
                    lm.close()
                except Exception:
                    pass
