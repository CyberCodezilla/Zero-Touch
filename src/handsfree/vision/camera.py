"""Threaded webcam capture with single-slot LatestFrameBuffer and adaptive FPS throttling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

if sys.platform == "win32":
    # Prevent 33s OpenCV Windows MSMF hardware transform startup delay while unlocking full 30+ FPS
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

from handsfree.config import load_camera_mode_cache, save_camera_mode_cache

logger = logging.getLogger(__name__)

DEFAULT_SETUP_MODE_SHORTLIST: tuple[tuple[int, int, int], ...] = (
    (640, 360, 30),
    (640, 480, 30),
    (1280, 720, 30),
)

VISUAL_CUE_PRIORITY: tuple[str, ...] = (
    "device_disconnected",
    "identity_lost",
    "clipped_hand",
    "too_small",
    "poor_lighting",
    "gesture_ambiguity",
)

DEFAULT_VISUAL_CUE_TEXT: dict[str, str] = {
    "device_disconnected": "Camera disconnected. Reconnecting...",
    "identity_lost": "Show one face/hand clearly to resume control",
    "clipped_hand": "Keep your whole hand inside the frame",
    "too_small": "Move your hand a little closer",
    "poor_lighting": "Lighting is dim — add light for steadier tracking",
    "gesture_ambiguity": "Relax extra fingers while pinching",
}


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Aspect-preserving preview transform keeping letterboxing outside detector coordinates."""

    src_width: int
    src_height: int
    canvas_width: int
    canvas_height: int
    scaled_width: int
    scaled_height: int
    pad_x: int
    pad_y: int
    scale: float

    def norm_to_canvas(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        """Map normalized detector coords [0, 1] into uncropped canvas pixels."""
        cx = self.pad_x + max(0.0, min(1.0, float(x_norm))) * self.scaled_width
        cy = self.pad_y + max(0.0, min(1.0, float(y_norm))) * self.scaled_height
        return (cx, cy)


def compute_letterbox_geometry(
    src_width: int,
    src_height: int,
    canvas_width: int,
    canvas_height: int,
) -> LetterboxTransform:
    sw = max(1, int(src_width))
    sh = max(1, int(src_height))
    dw = max(1, int(canvas_width))
    dh = max(1, int(canvas_height))
    scale = min(dw / sw, dh / sh)
    scaled_w = max(1, min(dw, int(round(sw * scale))))
    scaled_h = max(1, min(dh, int(round(sh * scale))))
    pad_x = (dw - scaled_w) // 2
    pad_y = (dh - scaled_h) // 2
    return LetterboxTransform(
        src_width=sw,
        src_height=sh,
        canvas_width=dw,
        canvas_height=dh,
        scaled_width=scaled_w,
        scaled_height=scaled_h,
        pad_x=pad_x,
        pad_y=pad_y,
        scale=scale,
    )


def letterbox_frame_bgr(
    frame_bgr: np.ndarray,
    canvas_width: int,
    canvas_height: int,
) -> tuple[np.ndarray, LetterboxTransform]:
    """Resize BGR frame preserving aspect ratio into a padded uncropped canvas."""
    h, w = frame_bgr.shape[:2]
    geom = compute_letterbox_geometry(w, h, canvas_width, canvas_height)
    resized = cv2.resize(
        frame_bgr,
        (geom.scaled_width, geom.scaled_height),
        interpolation=cv2.INTER_AREA if geom.scale < 1.0 else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((geom.canvas_height, geom.canvas_width, 3), dtype=np.uint8)
    canvas[geom.pad_y : geom.pad_y + geom.scaled_height, geom.pad_x : geom.pad_x + geom.scaled_width] = resized
    return canvas, geom


@dataclass(frozen=True, slots=True)
class CameraModeProbeResult:
    device_index: int
    backend: str
    requested_width: int
    requested_height: int
    requested_fps: int
    actual_width: int
    actual_height: int
    reported_fps: float
    measured_fps: float
    frames_captured: int
    dropped_frames: int
    zoom_supported: bool = False
    zoom_requested: float | None = None
    zoom_actual: float | None = None
    landmark_coverage_span: float | None = None
    healthy: bool = False
    error: str = ""

    @property
    def aspect_ratio(self) -> float:
        return round(float(self.actual_width) / max(1, int(self.actual_height)), 4)

    @property
    def mode_key(self) -> str:
        return (
            f"dev{self.device_index}_{self.backend}_"
            f"{self.requested_width}x{self.requested_height}@{self.requested_fps}"
        )


def _backend_candidates() -> list[tuple[str, int | None]]:
    if sys.platform == "win32":
        return [
            ("MSMF", getattr(cv2, "CAP_MSMF", None)),
            ("DSHOW", getattr(cv2, "CAP_DSHOW", None)),
            ("ANY", None),
        ]
    return [("ANY", None)]


def _open_with_factory(
    device_index: int,
    backend_code: int | None,
    capture_factory: Callable[..., Any] | None = None,
) -> Any:
    if capture_factory is not None:
        return capture_factory(device_index, backend_code) if backend_code is not None else capture_factory(device_index)
    if backend_code is not None:
        return cv2.VideoCapture(device_index, backend_code)
    return cv2.VideoCapture(device_index)


def _probe_single_mode(
    device_index: int,
    width: int,
    height: int,
    fps: int,
    *,
    allow_low_zoom: bool = False,
    min_frames: int = 4,
    capture_factory: Callable[..., Any] | None = None,
) -> CameraModeProbeResult:
    last_error = "unable_to_open_camera"
    for backend_name, backend_code in _backend_candidates():
        cap = None
        try:
            cap = _open_with_factory(device_index, backend_code, capture_factory=capture_factory)
            if not cap or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
            cap.set(cv2.CAP_PROP_FPS, int(fps))
            buf_prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
            if buf_prop is not None:
                cap.set(buf_prop, 1)

            zoom_supported = False
            zoom_requested: float | None = None
            zoom_actual: float | None = None
            zoom_prop = getattr(cv2, "CAP_PROP_ZOOM", None)
            if allow_low_zoom and zoom_prop is not None:
                prev_zoom = float(cap.get(zoom_prop))
                if prev_zoom >= 0.0:
                    target_zoom = 0.0 if prev_zoom <= 10.0 else 100.0
                    cap.set(zoom_prop, target_zoom)
                    after_zoom = float(cap.get(zoom_prop))
                    if after_zoom >= 0.0:
                        zoom_supported = True
                        zoom_requested = target_zoom
                        zoom_actual = after_zoom

            timestamps: list[float] = []
            dropped = 0
            actual_w = 0
            actual_h = 0
            attempts = max(6, int(min_frames) + 2)
            for _ in range(attempts):
                ok, frame = cap.read()
                if not ok or frame is None or getattr(frame, "size", 0) == 0:
                    dropped += 1
                    continue
                actual_h, actual_w = frame.shape[:2]
                timestamps.append(time.perf_counter())
                if len(timestamps) >= min_frames:
                    break

            reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            measured_fps = 0.0
            if len(timestamps) >= 2:
                span = timestamps[-1] - timestamps[0]
                if span > 0:
                    measured_fps = round((len(timestamps) - 1) / span, 2)

            healthy = len(timestamps) >= 2 and actual_w > 0 and actual_h > 0
            return CameraModeProbeResult(
                device_index=int(device_index),
                backend=backend_name,
                requested_width=int(width),
                requested_height=int(height),
                requested_fps=int(fps),
                actual_width=int(actual_w),
                actual_height=int(actual_h),
                reported_fps=round(reported_fps, 2),
                measured_fps=measured_fps,
                frames_captured=len(timestamps),
                dropped_frames=dropped,
                zoom_supported=zoom_supported,
                zoom_requested=zoom_requested,
                zoom_actual=zoom_actual,
                healthy=healthy,
                error="" if healthy else "insufficient_valid_frames",
            )
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    return CameraModeProbeResult(
        device_index=int(device_index),
        backend="NONE",
        requested_width=int(width),
        requested_height=int(height),
        requested_fps=int(fps),
        actual_width=0,
        actual_height=0,
        reported_fps=0.0,
        measured_fps=0.0,
        frames_captured=0,
        dropped_frames=0,
        healthy=False,
        error=last_error,
    )


def probe_camera_modes(
    device_index: int = 0,
    shortlist: tuple[tuple[int, int, int], ...] = DEFAULT_SETUP_MODE_SHORTLIST,
    *,
    allow_low_zoom: bool = False,
    min_frames: int = 4,
    capture_factory: Callable[..., Any] | None = None,
    cache_path: Path | None = None,
    use_cache: bool = True,
    fallback_mode: tuple[int, int, int] = (640, 480, 30),
) -> tuple[list[CameraModeProbeResult], CameraModeProbeResult]:
    """Probe setup camera mode shortlist once, cache healthy results, and preserve fallback on error."""
    cached_modes = (load_camera_mode_cache(cache_path).get("modes") or {}) if use_cache else {}
    results: list[CameraModeProbeResult] = []
    for req_w, req_h, req_fps in shortlist:
        cached_hit: CameraModeProbeResult | None = None
        if use_cache and isinstance(cached_modes, dict):
            for key, item in cached_modes.items():
                if (
                    isinstance(item, dict)
                    and item.get("device_index") == int(device_index)
                    and item.get("requested_width") == int(req_w)
                    and item.get("requested_height") == int(req_h)
                    and item.get("requested_fps") == int(req_fps)
                    and item.get("allow_low_zoom", False) == bool(allow_low_zoom)
                    and item.get("healthy") is True
                ):
                    cached_hit = CameraModeProbeResult(
                        device_index=int(item["device_index"]),
                        backend=str(item.get("backend", "CACHED")),
                        requested_width=int(item["requested_width"]),
                        requested_height=int(item["requested_height"]),
                        requested_fps=int(item["requested_fps"]),
                        actual_width=int(item["actual_width"]),
                        actual_height=int(item["actual_height"]),
                        reported_fps=float(item.get("reported_fps", 0.0)),
                        measured_fps=float(item.get("measured_fps", 0.0)),
                        frames_captured=int(item.get("frames_captured", 0)),
                        dropped_frames=int(item.get("dropped_frames", 0)),
                        zoom_supported=bool(item.get("zoom_supported", False)),
                        zoom_requested=item.get("zoom_requested"),
                        zoom_actual=item.get("zoom_actual"),
                        landmark_coverage_span=item.get("landmark_coverage_span"),
                        healthy=True,
                        error="",
                    )
                    break
        if cached_hit is not None:
            results.append(cached_hit)
            continue

        res = _probe_single_mode(
            device_index=device_index,
            width=req_w,
            height=req_h,
            fps=req_fps,
            allow_low_zoom=allow_low_zoom,
            min_frames=min_frames,
            capture_factory=capture_factory,
        )
        results.append(res)
        if res.healthy and use_cache:
            payload = asdict(res)
            payload["allow_low_zoom"] = bool(allow_low_zoom)
            save_camera_mode_cache(res.mode_key, payload, cache_path=cache_path)

    healthy_results = [r for r in results if r.healthy]
    if not healthy_results:
        fw, fh, ffps = fallback_mode
        fallback = CameraModeProbeResult(
            device_index=int(device_index),
            backend="FALLBACK",
            requested_width=int(fw),
            requested_height=int(fh),
            requested_fps=int(ffps),
            actual_width=int(fw),
            actual_height=int(fh),
            reported_fps=float(ffps),
            measured_fps=0.0,
            frames_captured=0,
            dropped_frames=0,
            healthy=False,
            error="all_probes_failed_using_previous_mode",
        )
        return results, fallback

    # Prefer widest returned aspect ratio/area with zero drops (e.g. 640x360 uncropped vs 640x480)
    best = sorted(
        healthy_results,
        key=lambda r: (
            r.dropped_frames,
            0 if r.actual_width == 640 and r.actual_height == 360 else 1,
            -r.aspect_ratio,
            -(r.actual_width * r.actual_height),
        ),
    )[0]
    return results, best


class VisualCueDebouncer:
    """Enforces one prioritized actionable cue at a time without noisy single-frame flashes."""

    def __init__(
        self,
        activate_hold_sec: float = 0.35,
        clear_hold_sec: float = 0.45,
        min_switch_sec: float = 0.55,
    ) -> None:
        self.activate_hold_sec = max(0.0, float(activate_hold_sec))
        self.clear_hold_sec = max(0.0, float(clear_hold_sec))
        self.min_switch_sec = max(0.0, float(min_switch_sec))
        self._active_key: str | None = None
        self._active_msg: str = ""
        self._active_since: float = 0.0
        self._candidate_key: str | None = None
        self._candidate_since: float = 0.0
        self._clear_since: float | None = None

    @property
    def active_cue(self) -> tuple[str, str] | None:
        if self._active_key is None:
            return None
        return (self._active_key, self._active_msg)

    def reset(self) -> None:
        self._active_key = None
        self._active_msg = ""
        self._active_since = 0.0
        self._candidate_key = None
        self._candidate_since = 0.0
        self._clear_since = None

    def update(
        self,
        conditions: dict[str, str | bool | None],
        now: float | None = None,
    ) -> tuple[str, str] | None:
        ts = time.perf_counter() if now is None else float(now)

        chosen_key: str | None = None
        chosen_msg: str = ""
        for key in VISUAL_CUE_PRIORITY:
            val = conditions.get(key)
            if val:
                chosen_key = key
                chosen_msg = val if isinstance(val, str) else DEFAULT_VISUAL_CUE_TEXT.get(key, key)
                break

        if chosen_key is None:
            self._candidate_key = None
            self._candidate_since = 0.0
            if self._active_key is not None:
                if self._clear_since is None:
                    self._clear_since = ts
                elif (ts - self._clear_since) >= self.clear_hold_sec:
                    self._active_key = None
                    self._active_msg = ""
                    self._clear_since = None
            return self.active_cue

        self._clear_since = None
        if chosen_key == self._active_key:
            self._active_msg = chosen_msg
            self._candidate_key = None
            return self.active_cue

        if chosen_key != self._candidate_key:
            self._candidate_key = chosen_key
            self._candidate_since = ts
            return self.active_cue

        held_for = ts - self._candidate_since
        # Higher priority can preempt once stabilized; same/lower priority waits min_switch_sec
        if self._active_key is None:
            can_activate = held_for >= self.activate_hold_sec
        else:
            prio_new = VISUAL_CUE_PRIORITY.index(chosen_key)
            prio_cur = VISUAL_CUE_PRIORITY.index(self._active_key)
            can_activate = held_for >= self.activate_hold_sec and (
                prio_new < prio_cur or (ts - self._active_since) >= self.min_switch_sec
            )

        if can_activate:
            self._active_key = chosen_key
            self._active_msg = chosen_msg
            self._active_since = ts
            self._candidate_key = None
        return self.active_cue


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    seq: int
    timestamp_sec: float
    frame: np.ndarray
    capture_ms: float


class LatestFrameBuffer:
    """Single-slot lock-protected frame buffer ensuring zero queue latency buildup."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest: CapturedFrame | None = None
        self._seq: int = 0

    def put(self, frame: np.ndarray, timestamp_sec: float, capture_ms: float) -> int:
        with self._lock:
            self._seq += 1
            self._latest = CapturedFrame(
                seq=self._seq,
                timestamp_sec=float(timestamp_sec),
                frame=frame,
                capture_ms=float(capture_ms),
            )
            seq = self._seq
        self._event.set()
        return seq

    def get_latest(self) -> CapturedFrame | None:
        with self._lock:
            return self._latest

    def wait_next(self, timeout: float = 0.1) -> CapturedFrame | None:
        if not self._event.wait(timeout=timeout):
            return None
        self._event.clear()
        return self.get_latest()

    def clear(self) -> None:
        with self._lock:
            self._latest = None
        self._event.set()


class AdaptiveFpsController:
    """Dynamically throttles frame processing to `idle_fps` (10) or `paused_fps` (6)."""

    def __init__(
        self,
        target_fps: float = 30.0,
        idle_fps: float = 10.0,
        paused_fps: float = 6.0,
        idle_timeout_sec: float = 3.0,
        idle_motion_threshold_px: float = 2.0,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.target_fps = max(1.0, float(target_fps))
        self.idle_fps = max(1.0, min(self.target_fps, float(idle_fps)))
        self.paused_fps = max(1.0, min(self.idle_fps, float(paused_fps)))
        self.idle_timeout_sec = max(0.2, float(idle_timeout_sec))
        self.idle_motion_threshold_px = max(0.0, float(idle_motion_threshold_px))
        self._last_activity_ts: float | None = None

    def mark_active(self, now: float | None = None) -> None:
        self._last_activity_ts = time.perf_counter() if now is None else float(now)

    def record_motion(self, displacement_px: float, now: float | None = None) -> bool:
        """Mark active only if head/pointer displacement exceeds `idle_motion_threshold_px`."""
        if float(displacement_px) >= self.idle_motion_threshold_px:
            self.mark_active(now)
            return True
        return False

    def is_idle(self, now: float | None = None) -> bool:
        if not self.enabled or self._last_activity_ts is None:
            return False
        ts = time.perf_counter() if now is None else float(now)
        return (ts - self._last_activity_ts) >= self.idle_timeout_sec

    def current_fps(self, now: float | None = None, is_paused: bool = False) -> float:
        if not self.enabled:
            return self.target_fps
        if is_paused and self.is_idle(now):
            return self.paused_fps
        if is_paused:
            return self.paused_fps
        return self.idle_fps if self.is_idle(now) else self.target_fps

    def target_interval_sec(self, now: float | None = None, is_paused: bool = False) -> float:
        return 1.0 / self.current_fps(now, is_paused=is_paused)


class WebcamCapture:
    """Dedicated capture thread always exposing the freshest frame with minimal buffer latency."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        mirror_horizontal: bool = True,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.device_index = int(device_index)
        self.width = int(width)
        self.height = int(height)
        self.target_fps = int(target_fps)
        self.mirror_horizontal = bool(mirror_horizontal)
        self._on_error = on_error

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.buffer = LatestFrameBuffer()
        self._saved_mode: tuple[int, int, int, bool] | None = None

    @property
    def is_mirrored(self) -> bool:
        """Whether captured frames are already horizontally mirrored once."""
        return bool(self.mirror_horizontal)

    def snapshot_mode(self) -> tuple[int, int, int, bool]:
        self._saved_mode = (self.width, self.height, self.target_fps, self.mirror_horizontal)
        return self._saved_mode

    def restore_previous_mode(self) -> bool:
        if self._saved_mode is None:
            return False
        w, h, fps, mir = self._saved_mode
        return self.reconfigure(w, h, fps, mirror_horizontal=mir, save_rollback=False)

    def reconfigure(
        self,
        width: int,
        height: int,
        target_fps: int,
        *,
        mirror_horizontal: bool | None = None,
        save_rollback: bool = True,
    ) -> bool:
        if save_rollback:
            self.snapshot_mode()
        self.width = int(width)
        self.height = int(height)
        self.target_fps = int(target_fps)
        if mirror_horizontal is not None:
            self.mirror_horizontal = bool(mirror_horizontal)
        cap = self._cap
        if cap is not None and cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                self.buffer.clear()
                return True
            except Exception:
                return False
        return True

    def _open_capture(self) -> cv2.VideoCapture:
        if sys.platform == "win32":
            cap = cv2.VideoCapture(self.device_index, cv2.CAP_MSMF)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.device_index)
        else:
            cap = cv2.VideoCapture(self.device_index)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        self._cap = self._open_capture()
        if not self._cap.isOpened():
            msg = f"Unable to open webcam device {self.device_index}"
            logger.error(msg)
            if self._on_error:
                self._on_error(msg)
            self._cap.release()
            self._cap = None
            return False

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="WebcamCaptureThread",
            daemon=True,
        )
        self._thread.start()
        return True

    def _capture_loop(self) -> None:
        try:
            self._read_until_stopped()
        finally:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self.buffer.clear()

    def _read_until_stopped(self) -> None:
        assert self._cap is not None
        retry_delay = 1.0
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                if self._cap is None:
                    self._cap = self._open_capture()
                ok, frame = self._cap.read()
            except cv2.error:
                ok, frame = False, None
            if not ok or frame is None:
                self.buffer.clear()
                if self._on_error:
                    self._on_error("Camera disconnected. Reconnecting.")
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                self._stop_event.wait(retry_delay)
                retry_delay = min(8.0, retry_delay * 2)
                continue
            retry_delay = 1.0
            if self.mirror_horizontal:
                frame = cv2.flip(frame, 1)

            ts = time.perf_counter()
            capture_ms = (ts - t0) * 1000.0
            self.buffer.put(frame=frame, timestamp_sec=ts, capture_ms=capture_ms)

    def wait_next_frame(self, timeout: float = 0.1) -> tuple[int, float, np.ndarray, float] | None:
        item = self.buffer.wait_next(timeout=timeout)
        if item is None:
            return None
        return (item.seq, item.timestamp_sec, item.frame, item.capture_ms)

    def get_latest(self) -> tuple[int, float, np.ndarray, float] | None:
        item = self.buffer.get_latest()
        if item is None:
            return None
        return (item.seq, item.timestamp_sec, item.frame, item.capture_ms)

    def stop(self) -> None:
        self._stop_event.set()
        self.buffer.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if not self._thread.is_alive():
                self._thread = None
