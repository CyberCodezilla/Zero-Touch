"""Threaded webcam capture with single-slot LatestFrameBuffer and adaptive FPS throttling."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import sys
import threading
import time
from typing import Callable

if sys.platform == "win32":
    # Prevent 33s OpenCV Windows MSMF hardware transform startup delay while unlocking full 30+ FPS
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

logger = logging.getLogger(__name__)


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
        assert self._cap is not None
        consecutive_failures = 0
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            ok, frame = self._cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    msg = "Webcam read failed repeatedly; attempting stream check."
                    logger.warning(msg)
                    if self._on_error:
                        self._on_error(msg)
                    consecutive_failures = 0
                time.sleep(0.01)
                continue

            consecutive_failures = 0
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
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
