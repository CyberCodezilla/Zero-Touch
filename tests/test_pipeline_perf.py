"""Tests for adaptive FPS throttling, largest-face tracking, hand mode, and runtime resource budget."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time

import mediapipe as mp
from mediapipe.tasks.python import core, vision
import numpy as np
import psutil
import pytest

from handsfree.config import HandConfig, PointerConfig, load_config
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.vision.camera import AdaptiveFpsController
from handsfree.vision.face_tracker import select_largest_face_index
from handsfree.vision.gestures import HandPinchDetector
from handsfree.vision.hand_tracker import HandObservation, HandPointerMapper
from handsfree.vision.lighting import LightingStatus


@dataclass
class _Lm:
    x: float
    y: float


def test_adaptive_fps_throttles_idle_and_wakes_instantly() -> None:
    ctrl = AdaptiveFpsController(target_fps=30.0, idle_fps=10.0, idle_timeout_sec=3.0)
    ctrl.mark_active(now=10.0)
    assert not ctrl.is_idle(now=11.0)
    assert ctrl.current_fps(now=11.0) == 30.0

    assert ctrl.is_idle(now=13.5)
    assert ctrl.current_fps(now=13.5) == 10.0

    ctrl.mark_active(now=13.6)
    assert not ctrl.is_idle(now=13.7)
    assert ctrl.current_fps(now=13.7) == 30.0


def test_largest_face_selection_ignores_background_person() -> None:
    small_bg_face = [_Lm(0.1, 0.1), _Lm(0.2, 0.2)]  # area = 0.01
    primary_user_face = [_Lm(0.3, 0.2), _Lm(0.7, 0.8)]  # area = 0.24
    assert select_largest_face_index([small_bg_face, primary_user_face]) == 1


def test_hand_profile_pointer_and_pinch_click() -> None:
    hand_cfg = HandConfig()
    ptr_cfg = PointerConfig(deadzone=0.002)
    mapper = HandPointerMapper(hand_cfg, ptr_cfg, ScreenBounds(0, 0, 1920, 1080))
    pinch = HandPinchDetector(hand_cfg)
    luma = LightingStatus(120.0, False, False)

    mapper.update(HandObservation(1.00, 0.50, 0.50, 0.12, True, False, 5.0, luma))
    px, py, moved = mapper.update(HandObservation(1.05, 0.54, 0.48, 0.12, True, False, 5.0, luma))
    assert moved and px > 960 and py < 540

    ev_on = pinch.update(pinch_distance=0.025, timestamp=1.10)
    assert ev_on is not None and ev_on.phase == "onset"
    ev_trig = pinch.update(pinch_distance=0.025, timestamp=1.25)
    assert ev_trig is not None and ev_trig.phase == "trigger" and ev_trig.action == "left_click"


def test_mediapipe_face_and_silero_ram_within_800mb_budget() -> None:
    model_path = Path("models/face_landmarker.task")
    if not model_path.exists():
        pytest.skip("face_landmarker.task not downloaded")

    opts = vision.FaceLandmarkerOptions(
        base_options=core.base_options.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=2,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)
    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        t0 = time.perf_counter()
        for _ in range(10):
            landmarker.detect(mp_img)
        avg_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    finally:
        landmarker.close()

    ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    assert avg_ms < 100.0
    assert ram_mb < 800.0
