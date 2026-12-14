"""Phase 5 Hardening tests: adaptive FPS (paused=6), 15-frame CLAHE, low-light HUD, hand exclusion."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from handsfree.arbiter.arbiter import MultimodalArbiter
from handsfree.config import load_config
from handsfree.vision.adaptive_fps import AdaptiveFpsController
from handsfree.vision.cursor_buffer import CursorRingBuffer
from handsfree.vision.hand_tracker import HandLandmarkerRunner
from handsfree.vision.lighting import LightingEnhancer
from tests.conftest import FakeInputBackend


def test_phase5_schema_defaults() -> None:
    cfg = load_config(strict_config_path=Path("config.yaml"))
    assert cfg.performance.adaptive_fps_enabled is True
    assert cfg.performance.active_fps_cap == 30
    assert cfg.performance.idle_fps == 10
    assert cfg.performance.paused_fps == 6
    assert cfg.performance.idle_motion_threshold_px == pytest.approx(2.0)
    assert cfg.lighting.check_interval_frames == 15
    assert cfg.lighting.dark_threshold == 65
    assert cfg.lighting.critical_dark_threshold == 35
    assert cfg.hand_profile.capture_width == 320
    assert cfg.hand_profile.capture_height == 240


def test_adaptive_fps_motion_threshold_idle_paused_and_instant_wake() -> None:
    ctrl = AdaptiveFpsController(
        target_fps=30.0,
        idle_fps=10.0,
        paused_fps=6.0,
        idle_timeout_sec=3.0,
        idle_motion_threshold_px=2.0,
    )
    ctrl.mark_active(now=10.0)
    assert ctrl.current_fps(now=11.0) == 30.0

    # Micro-movement < 2.0 px does NOT reset idle timer
    assert not ctrl.record_motion(1.2, now=12.5)
    assert ctrl.is_idle(now=13.2)
    assert ctrl.current_fps(now=13.2) == 10.0

    # PAUSED drops further to 6 FPS
    assert ctrl.current_fps(now=13.2, is_paused=True) == 6.0

    # Intentional movement >= 2.0 px wakes immediately on next frame!
    assert ctrl.record_motion(2.5, now=13.3)
    assert not ctrl.is_idle(now=13.3)
    assert ctrl.current_fps(now=13.3) == 30.0


def test_lighting_periodic_check_every_15_frames_and_critical_low_light() -> None:
    enhancer = LightingEnhancer(
        dim_luma_threshold=65.0,
        severe_dark_threshold=35.0,
        check_interval_frames=15,
    )
    bright = np.full((240, 320, 3), 150, dtype=np.uint8)
    # Frame 0 checks bright, frames 1..14 skip check (zero-copy fast path)
    for _ in range(15):
        out, st = enhancer.process(bright)
        assert not st.clahe_applied
        assert not st.severely_dark
        assert out is bright

    # Frame 15 re-checks luminance -> detects critical dark (< 35) -> activates CLAHE & severely_dark flag
    rng = np.random.default_rng(1)
    very_dark = np.clip(rng.normal(20, 5, size=(240, 320, 3)), 0, 255).astype(np.uint8)
    enhanced, st_dark = enhancer.process(very_dark)
    assert st_dark.clahe_applied
    assert st_dark.severely_dark
    assert enhanced is not very_dark


def test_hud_low_light_boost_flag(fake_input: FakeInputBackend) -> None:
    cfg = load_config("default")
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=CursorRingBuffer())
    arbiter.update_runtime_metrics(fps=29.5, cpu_percent=5.0, ram_mb=250.0, idle_throttled=False, dim_lighting=True, critical_low_light=True)
    hud = arbiter.hud_state()
    assert hud.dim_lighting is True
    assert hud.critical_low_light is True


def test_hand_landmarker_runner_real_model_initializes_at_320x240() -> None:
    model_path = Path("models/hand_landmarker.task")
    if not model_path.exists():
        pytest.skip("hand_landmarker.task not downloaded")
    cfg = load_config("hand_control")
    assert cfg.tracking_mode == "hand"
    runner = HandLandmarkerRunner(
        model_path=model_path,
        camera_cfg=cfg.camera,
        on_result=lambda obs: None,
    )
    runner.start()
    try:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        runner.submit_frame(frame, timestamp_sec=1.0)
    finally:
        runner.close()
