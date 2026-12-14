"""Milestone 2 tests: camera probing, letterbox preview, reach calibration, feel presets, and 4-corner sandbox."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.config import AppConfig, HandConfig, PointerConfig, load_config
from tests.conftest import FakeInputBackend
from handsfree.platform.windows_dpi import MonitorInfo, ScreenBounds, select_monitor_bounds
from handsfree.ui.tutorial import FourCornerExercise
from handsfree.vision.calibration import HandDistanceCalibrator, HandReachCalibrator
from handsfree.vision.camera import (
    VisualCueDebouncer,
    WebcamCapture,
    compute_letterbox_geometry,
    letterbox_frame_bgr,
    probe_camera_modes,
)
from handsfree.vision.filters import CursorRingBuffer
from handsfree.vision.gestures import HandGestureEngine
from handsfree.vision.hand_tracker import (
    HandObservation,
    HandPointerMapper,
    compute_aspect_corrected_distances,
)
from handsfree.vision.lighting import LightingStatus


@dataclass
class _Pt:
    x: float
    y: float
    z: float = 0.0


class _FakeCapture:
    def __init__(self, width_map: dict[tuple[int, int], tuple[int, int]] | None = None, *, fail_reads: bool = False, zoom_init: float = 100.0) -> None:
        self._width_map = width_map or {}
        self._req_w = 640
        self._req_h = 480
        self._fps = 30.0
        self._zoom = zoom_init
        self._fail_reads = fail_reads
        self._released = False

    def isOpened(self) -> bool:
        return not self._released

    def set(self, prop: int, val: float) -> bool:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self._req_w = int(val)
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self._req_h = int(val)
        elif prop == cv2.CAP_PROP_FPS:
            self._fps = float(val)
        elif prop == getattr(cv2, "CAP_PROP_ZOOM", -999):
            if self._zoom >= 0:
                self._zoom = float(val)
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == getattr(cv2, "CAP_PROP_ZOOM", -999):
            return self._zoom
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._fail_reads:
            return False, None
        aw, ah = self._width_map.get((self._req_w, self._req_h), (self._req_w, self._req_h))
        return True, np.zeros((ah, aw, 3), dtype=np.uint8)

    def release(self) -> None:
        self._released = True


def _obs(
    px: float = 0.5,
    py: float = 0.5,
    *,
    ts: float = 1.0,
    idx: float = 0.20,
    mid: float = 0.22,
    ring: float = 0.24,
    palm_px: float = 52.0,
    fw: int = 640,
    fh: int = 360,
    clipped: bool = False,
    detected: bool = True,
) -> HandObservation:
    return HandObservation(
        timestamp=ts,
        pointer_x=px,
        pointer_y=py,
        pinch_distance=idx,
        hand_detected=detected,
        hand_lost_timeout=not detected,
        inference_ms=4.0,
        lighting=LightingStatus(120.0, False, False),
        middle_pinch_distance=mid,
        ring_pinch_distance=ring,
        palm_width_px=palm_px,
        frame_width=fw,
        frame_height=fh,
        hand_clipped=clipped,
        capture_ts=ts,
    )


def test_camera_probe_shortlist_caching_and_fallback(tmp_path: Path) -> None:
    cache_file = tmp_path / "camera_modes.yaml"
    calls = 0

    def factory(_dev: int, _backend: int | None = None) -> _FakeCapture:
        nonlocal calls
        calls += 1
        return _FakeCapture({(640, 360): (640, 360), (640, 480): (640, 480), (1280, 720): (1280, 720)})

    results, chosen = probe_camera_modes(
        device_index=0,
        allow_low_zoom=True,
        min_frames=3,
        capture_factory=factory,
        cache_path=cache_file,
        use_cache=True,
    )
    assert len(results) == 3
    assert chosen.healthy is True
    assert (chosen.actual_width, chosen.actual_height) == (640, 360)
    assert chosen.zoom_supported is True
    assert cache_file.exists()

    # Second call hits cache with zero capture invocations
    prev_calls = calls
    cached_results, cached_best = probe_camera_modes(
        device_index=0,
        allow_low_zoom=True,
        capture_factory=factory,
        cache_path=cache_file,
        use_cache=True,
    )
    assert calls == prev_calls
    assert len(cached_results) == 3
    assert (cached_best.actual_width, cached_best.actual_height) == (640, 360)

    # All failing probes preserve fallback working mode safely
    def failing_factory(_dev: int, _backend: int | None = None) -> _FakeCapture:
        return _FakeCapture(fail_reads=True)

    _, fb = probe_camera_modes(
        device_index=1,
        capture_factory=failing_factory,
        cache_path=cache_file,
        use_cache=False,
        fallback_mode=(640, 480, 30),
    )
    assert fb.healthy is False
    assert (fb.actual_width, fb.actual_height) == (640, 480)


def test_letterbox_preserves_aspect_and_coordinates_and_mirror_once() -> None:
    src = np.zeros((360, 640, 3), dtype=np.uint8)
    canvas, geom = letterbox_frame_bgr(src, 320, 240)
    assert canvas.shape == (240, 320, 3)
    assert geom.scaled_width == 320
    assert geom.scaled_height == 180
    assert geom.pad_y == 30
    cx, cy = geom.norm_to_canvas(0.5, 0.5)
    assert cx == pytest.approx(160.0)
    assert cy == pytest.approx(120.0)
    top_x, top_y = geom.norm_to_canvas(0.0, 0.0)
    assert (top_x, top_y) == (0.0, 30.0)

    cap = WebcamCapture(width=640, height=480, target_fps=30, mirror_horizontal=True)
    assert cap.is_mirrored is True
    cap.reconfigure(1280, 720, 30, mirror_horizontal=True)
    assert (cap.width, cap.height) == (1280, 720)
    assert cap.restore_previous_mode() is True
    assert (cap.width, cap.height) == (640, 480)


def test_visual_cue_debouncer_priority_and_noise_rejection() -> None:
    deb = VisualCueDebouncer(activate_hold_sec=0.30, clear_hold_sec=0.30, min_switch_sec=0.40)
    # Single noisy frame must not flash instruction
    assert deb.update({"clipped_hand": True}, now=1.00) is None
    # Clearing next frame cancels spike
    assert deb.update({}, now=1.05) is None
    # Sustained lower-priority lighting cue activates after hold
    assert deb.update({"poor_lighting": True}, now=1.10) is None
    res = deb.update({"poor_lighting": True}, now=1.45)
    assert res is not None and res[0] == "poor_lighting"
    # Higher-priority clipped_hand preempts once held >= activate_hold_sec
    deb.update({"clipped_hand": True, "poor_lighting": True}, now=1.50)
    res2 = deb.update({"clipped_hand": True, "poor_lighting": True}, now=1.82)
    assert res2 is not None and res2[0] == "clipped_hand"


def test_aspect_corrected_pinch_invariant_4_3_vs_16_9() -> None:
    # Build identical physical hand rotated 0 deg inside both 4:3 and 16:9 frames
    lms_43 = [_Pt(0.5, 0.5)] * 21
    lms_43[0] = _Pt(0.5, 0.70)
    lms_43[9] = _Pt(0.5, 0.50)  # palm dy=0.20 (aspect invariant)
    lms_43[4] = _Pt(0.5 - 0.03 / (4 / 3), 0.45)  # dx physical = 0.03 height units
    lms_43[8] = _Pt(0.5, 0.45)
    lms_43[12] = _Pt(0.5, 0.30)
    lms_43[16] = _Pt(0.55, 0.32)

    lms_169 = [_Pt(0.5, 0.5)] * 21
    lms_169[0] = _Pt(0.5, 0.70)
    lms_169[9] = _Pt(0.5, 0.50)
    lms_169[4] = _Pt(0.5 - 0.03 / (16 / 9), 0.45)
    lms_169[8] = _Pt(0.5, 0.45)
    lms_169[12] = _Pt(0.5, 0.30)
    lms_169[16] = _Pt(0.55, 0.32)

    s43, p43, _, _, ok43 = compute_aspect_corrected_distances(lms_43, aspect_ratio=4.0 / 3.0)
    s169, p169, _, _, ok169 = compute_aspect_corrected_distances(lms_169, aspect_ratio=16.0 / 9.0)
    assert ok43 and ok169
    assert s43 == pytest.approx(0.20, abs=1e-5)
    assert p43 == pytest.approx(p169, abs=1e-5)

    # Near-zero palm scale safely marks invalid instead of dividing by zero
    zero_lms = [_Pt(0.5, 0.5)] * 21
    _, _, _, _, ok_zero = compute_aspect_corrected_distances(zero_lms, aspect_ratio=16.0 / 9.0)
    assert ok_zero is False


def test_hand_distance_calibrator_retries_once_then_warns_closer() -> None:
    cal = HandDistanceCalibrator(min_palm_width_px=28.0, min_separation_ratio=2.2)
    # Too small palm width triggers one higher-detail trial first, then "Move your hand a little closer"
    for _ in range(4):
        cal.add_sample("open", _obs(idx=0.14, palm_px=18.0))
        cal.add_sample("pinch", _obs(idx=0.05, palm_px=18.0))
    first = cal.evaluate()
    assert not first.passed
    assert first.recommended_action == "retry_higher_detail"

    cal.retried_higher_detail = True
    second = cal.evaluate()
    assert not second.passed
    assert second.recommended_action == "move_closer"
    assert "closer" in second.cue.lower()

    # Clipped hand samples are ignored cleanly
    cal.reset()
    for _ in range(4):
        cal.add_sample("open", _obs(idx=0.22, palm_px=48.0, clipped=False))
        cal.add_sample("pinch", _obs(idx=0.035, palm_px=48.0, clipped=False))
    assert cal.add_sample("pinch", _obs(idx=0.02, palm_px=48.0, clipped=True)) is False
    ok = cal.evaluate()
    assert ok.passed is True
    assert 0.04 < ok.recommended_pinch_on < ok.recommended_pinch_off < 0.16


def test_asymmetric_reach_calibration_single_dir_retry_and_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    cal = HandReachCalibrator(frame_width=640, frame_height=360, min_span_px=28.0, noise_sigma_mult=6.0)

    # Neutral holds at C=(0.52, 0.50) with tiny jitter
    for i in range(6):
        dx = 0.002 if i % 2 == 0 else -0.002
        cal.add_sample("neutral", _obs(0.52 + dx, 0.50 + dx))
    # Asymmetric reach: L=0.40, R=0.60, U=0.36, D initially too small (0.51)
    for _ in range(5):
        cal.add_sample("left", _obs(0.40, 0.50))
        cal.add_sample("right", _obs(0.60, 0.50))
        cal.add_sample("up", _obs(0.52, 0.36))
        cal.add_sample("down", _obs(0.52, 0.51))

    rep1 = cal.evaluate()
    assert rep1.passed is False
    assert rep1.failed_steps == ("down",)

    # Retry ONLY 'down'
    cal.retry_step("down")
    for _ in range(5):
        cal.add_sample("down", _obs(0.52, 0.64))
    rep2 = cal.evaluate()
    assert rep2.passed is True
    assert rep2.reach_left == pytest.approx(0.40, abs=0.005)
    assert rep2.reach_center_x == pytest.approx(0.52, abs=0.005)
    assert rep2.reach_right == pytest.approx(0.60, abs=0.005)

    cal.save()
    cfg = load_config("hand_control")
    assert cfg.hand.mapping_mode == "calibrated_reach"
    assert cfg.hand.reach_left == pytest.approx(rep2.reach_left, abs=1e-4)
    assert cfg.hand.reach_center_x == pytest.approx(rep2.reach_center_x, abs=1e-4)
    assert cfg.hand.reach_right == pytest.approx(rep2.reach_right, abs=1e-4)

    # Multi-monitor negative origin + worked example mapping verification
    neg_mon = MonitorInfo("DISPLAY2", "DISPLAY2", ScreenBounds(-1920, -120, 1920, 1080), is_primary=False)
    sel_bounds, sel_info, preserved = select_monitor_bounds("DISPLAY2", monitors=[neg_mon])
    assert preserved is True and sel_info is not None and sel_bounds.x == -1920 and sel_bounds.y == -120

    mapper = HandPointerMapper(cfg.hand, PointerConfig(), sel_bounds)
    cx, _ = mapper.map_to_bounds(_obs(0.52, 0.50))
    lx, _ = mapper.map_to_bounds(_obs(0.40, 0.50))
    rx, _ = mapper.map_to_bounds(_obs(0.60, 0.50))
    assert cx == pytest.approx(-1920 + 0.5 * 1919, abs=4.0)
    assert lx == pytest.approx(-1920.0, abs=4.0)
    assert rx == pytest.approx(-1.0, abs=4.0)


def test_feel_presets_apply_only_between_actions() -> None:
    mapper = HandPointerMapper(HandConfig(feel_preset="balanced"), PointerConfig(), ScreenBounds(0, 0, 1920, 1080))
    # Held during active pinch/drag
    assert mapper.request_feel_preset("faster", action_active=True) is False
    assert mapper.active_feel_preset == "balanced"
    # Applied cleanly once action completes
    assert mapper.apply_pending_feel_if_safe(action_active=False) == "faster"
    assert mapper.active_feel_preset == "faster"


def test_clipped_and_overlapping_pinches_withhold_clicks() -> None:
    cfg = HandConfig(gesture_scheme="pinch_click", click_hold_ms=25, cooldown_ms=60)
    eng = HandGestureEngine(cfg)

    # 1. Clipped fingertip never fires click
    assert eng.process(_obs(idx=0.02, clipped=True, ts=1.00)) == []
    assert eng.process(_obs(idx=0.02, clipped=True, ts=1.06)) == []
    assert eng.last_cue == "clipped_hand"

    # 2. Overlapping index + middle pinch withholds click & marks ambiguous fingers
    assert eng.process(_obs(idx=0.042, mid=0.045, ring=0.22, ts=2.00)) == []
    assert eng.process(_obs(idx=0.042, mid=0.045, ring=0.22, ts=2.06)) == []
    assert eng.last_ambiguous_fingers == ("index", "middle")
    assert eng.last_cue == "gesture_ambiguity"


def test_drag_loss_late_callback_held_pinch_stays_paused_until_neutral() -> None:
    import time as _t

    cfg = AppConfig(tracking_mode="hand")
    cfg.camera.face_loss_pause_sec = 0.50
    inj = FakeInputBackend()
    arb = MultimodalArbiter(cfg, inj, CursorRingBuffer())
    eng = HandGestureEngine(cfg.hand)
    arb.set_mode(OperatingMode.POINT, "Ready")

    t = _t.perf_counter()
    # Begin middle-pinch drag cleanly (use strictly increasing monotonic timestamps >= _frame_cutoff)
    for _ in range(2):
        with arb.tracking_frame(t, True, lambda: True) as ok:
            if ok:
                arb.handle_face_tracking(True, False, t, cursor_xy=(500, 400))
                for ev in eng.process(_obs(mid=0.02, idx=0.20, ts=t)):
                    arb.handle_gesture_event(ev)
        t += 0.12
    assert arb.mode == OperatingMode.DRAG

    # Track loss releases drag once and bumps generation
    gen_during_drag = arb.generation
    arb.handle_face_tracking(False, True, t)
    assert arb.mode == OperatingMode.PAUSED
    # Stale callback from before pause cannot re-trigger drag
    with arb.tracking_frame(t - 0.10, True, lambda: True) as stale_ok:
        assert stale_ok is False
    # Reconnect with STILL-HELD pinch keeps PAUSED and refuses toggle_pause resume!
    t += 0.15
    with arb.tracking_frame(t, True, lambda: False) as held_ok:
        assert held_ok is False
    assert arb.toggle_pause() == OperatingMode.PAUSED
    assert arb.generation >= gen_during_drag
    # Deliberate neutral hand + deliberate resume returns cleanly to POINT
    t += 0.05
    with arb.tracking_frame(t, True, lambda: True) as pause_wait_ok:
        assert pause_wait_ok is False  # waits deliberate resume command while paused
    assert arb.toggle_pause() == OperatingMode.POINT
    t += 0.05
    with arb.tracking_frame(t, True, lambda: True) as live_ok:
        assert live_ok is True


def test_four_corner_sandbox_exercise_verifies_all_corners() -> None:
    ex = FourCornerExercise(corner_margin=0.08)
    assert not ex.all_reached
    ex.update(0.01, 0.01)  # TL
    ex.update(0.99, 0.02)  # TR
    ex.update(0.98, 0.99)  # BR
    assert not ex.all_reached
    ex.update(0.02, 0.99)  # BL
    assert ex.all_reached is True
