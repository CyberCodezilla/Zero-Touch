"""Tests for wide direct hand tracking, index 1x/2x taps, middle right-click, hold-pinch drag, and sandbox."""

from __future__ import annotations

from pathlib import Path
import pytest

from handsfree.app import HandsFreeApp
from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.config import HandConfig, PointerConfig, load_config, save_ui_preferences
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.vision.cursor_buffer import CursorRingBuffer
from handsfree.vision.gestures import HandGestureEngine, HandPinchDetector
from handsfree.vision.hand_tracker import HandObservation, HandPointerMapper
from handsfree.vision.lighting import LightingStatus
from tests.conftest import FakeInputBackend


def test_hand_direct_mapping_reaches_all_corners_smoothly() -> None:
    hand_cfg = HandConfig(mapping_mode="direct", active_margin_x=0.16, active_margin_y=0.16, dead_zone_px=1.5)
    ptr_cfg = PointerConfig()
    bounds = ScreenBounds(0, 0, 1920, 1080)
    mapper = HandPointerMapper(hand_cfg, ptr_cfg, bounds)
    luma = LightingStatus(120.0, False, False)

    # Start centered -> stabilizes near screen center (960, 540)
    px, py, _ = mapper.update(HandObservation(1.0, 0.50, 0.50, 0.15, True, False, 5.0, luma))
    assert abs(px - 960) <= 5 and abs(py - 540) <= 5

    # Moving comfortably inside wide FOV margins spans all 4 screen corners cleanly
    t = 1.0
    for target_xy, expected_corner in (
        ((0.15, 0.15), (0, 0)),
        ((0.85, 0.85), (1919, 1079)),
    ):
        for _ in range(35):
            t += 0.033
            px, py, _ = mapper.update(
                HandObservation(t, target_xy[0], target_xy[1], 0.15, True, False, 5.0, luma)
            )
        assert (px, py) == expected_corner


def test_hand_gesture_engine_index_single_double_middle_right_and_hold_drag(
    fake_input: FakeInputBackend,
) -> None:
    cfg = load_config("hand_control")
    cfg.hand.gesture_scheme = "curl_tap"
    buf = CursorRingBuffer(buffer_ms=300, rewind_ms=150)
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=buf)
    engine = HandGestureEngine(cfg.hand)
    luma = LightingStatus(120.0, False, False)

    # 1. Index quick front-back once -> emits left_click cleanly after double-tap settle window
    for ts, idx_c in ((1.00, 0.05), (1.05, 0.65), (1.12, 0.10), (1.46, 0.08)):
        obs = HandObservation(ts, 0.50, 0.50, 0.15, True, False, 5.0, luma, index_curl_score=idx_c, middle_curl_score=0.05)
        for ev in engine.process(obs):
            arbiter.handle_gesture_event(ev)
    assert fake_input.clicks[-1] == ("left", 1, (960, 540))

    # 2. Index quick front-back TWICE within window -> fires single double_click (NOT two left_clicks!)
    prev_clicks = len(fake_input.clicks)
    for ts, idx_c in (
        (2.00, 0.05), (2.04, 0.68), (2.10, 0.10),  # tap 1
        (2.18, 0.70), (2.25, 0.08),               # tap 2
    ):
        obs = HandObservation(ts, 0.50, 0.50, 0.15, True, False, 5.0, luma, index_curl_score=idx_c, middle_curl_score=0.05)
        for ev in engine.process(obs):
            arbiter.handle_gesture_event(ev)
    assert len(fake_input.clicks) == prev_clicks + 1
    assert fake_input.clicks[-1] == ("left", 2, (960, 540))

    # 3. Middle finger curl -> triggers right_click cleanly; whole-hand fist blocked cleanly
    for ts, idx_c, mid_c in ((3.00, 0.05, 0.68), (3.10, 0.05, 0.68)):
        obs = HandObservation(ts, 0.50, 0.50, 0.15, True, False, 5.0, luma, index_curl_score=idx_c, middle_curl_score=mid_c)
        for ev in engine.process(obs):
            arbiter.handle_gesture_event(ev)
    assert fake_input.clicks[-1] == ("right", 1, (960, 540))

    # Reset middle, then make a fist (both curled equally) -> no click fired!
    prev_count = len(fake_input.clicks)
    for ts, c in ((3.50, 0.05), (3.60, 0.75), (3.70, 0.75), (3.80, 0.05)):
        obs = HandObservation(ts, 0.50, 0.50, 0.15, True, False, 5.0, luma, index_curl_score=c, middle_curl_score=c)
        for ev in engine.process(obs):
            arbiter.handle_gesture_event(ev)
    assert len(fake_input.clicks) == prev_count

    # 4. Thumb + Index pinch hold -> enters DRAG, cursor moves with hand while pinched, unpinch drops!
    arbiter.handle_face_tracking(True, False, 4.00, cursor_xy=(600, 400))
    for ts, pinch_d, px_cur, py_cur in (
        (4.02, 0.02, 600, 400),
        (4.14, 0.02, 620, 410),
    ):
        arbiter.handle_face_tracking(True, False, ts, cursor_xy=(px_cur, py_cur))
        obs = HandObservation(ts, 0.40, 0.40, pinch_d, True, False, 5.0, luma)
        for ev in engine.process(obs):
            arbiter.handle_gesture_event(ev)
    assert arbiter.mode == OperatingMode.DRAG
    assert "left" in fake_input.held_buttons

    # Move while dragging
    arbiter.handle_face_tracking(True, False, 4.25, cursor_xy=(1200, 720))
    assert fake_input.cursor == (1200, 720)
    assert "left" in fake_input.held_buttons

    # Open pinch -> drops cleanly back to POINT!
    obs_drop = HandObservation(4.30, 0.65, 0.65, 0.15, True, False, 5.0, luma)
    for ev in engine.process(obs_drop):
        arbiter.handle_gesture_event(ev)
    assert arbiter.mode == OperatingMode.POINT
    assert "left" not in fake_input.held_buttons


def test_tutorial_sandbox_isolates_os_input_and_updates_virtual_cursor(tmp_path: Path) -> None:
    fake = FakeInputBackend()
    app = HandsFreeApp(
        profile="hand_control",
        no_hud=False,
        no_voice=True,
        force_tutorial=True,
        input_backend=fake,
    )
    assert app.tutorial_enabled is True
    assert app.arbiter.mode == OperatingMode.PAUSED
    assert app.input_injector is fake
    assert app.arbiter.input is fake

    luma = LightingStatus(120.0, False, False)
    # Move palm up-right and perform Thumb + Index pinch click inside Tutorial Sandbox
    app._on_hand_result(HandObservation(1.00, 0.50, 0.50, 0.15, True, False, 5.0, luma))
    app._on_hand_result(HandObservation(1.04, 0.65, 0.35, 0.025, True, False, 5.0, luma))
    app._on_hand_result(HandObservation(1.11, 0.65, 0.35, 0.025, True, False, 5.0, luma))
    app._on_hand_result(HandObservation(1.18, 0.65, 0.35, 0.15, True, False, 5.0, luma))

    snap = app.get_sandbox_snapshot()
    assert snap.detected is True
    assert snap.tracking_mode == "hand"
    assert snap.norm_x > 0.5
    assert snap.norm_y < 0.5
    assert snap.click_seq == 1
    assert "LEFT CLICK" in snap.gesture_label
    assert snap.drag_active is False

    # Now hold Thumb + Middle pinch -> enters DRAG -> release -> DROPPED cleanly inside sandbox
    app._on_hand_result(HandObservation(2.00, 0.60, 0.60, 0.15, True, False, 5.0, luma, middle_pinch_distance=0.025))
    app._on_hand_result(HandObservation(2.12, 0.68, 0.55, 0.15, True, False, 5.0, luma, middle_pinch_distance=0.025))
    assert app.get_sandbox_snapshot().drag_active is True
    app._on_hand_result(HandObservation(2.25, 0.72, 0.50, 0.15, True, False, 5.0, luma, middle_pinch_distance=0.15))
    assert app.get_sandbox_snapshot().drag_active is False

    # Zero OS cursor moves or clicks happen while Tutorial Sandbox is open!
    assert fake.moves == []
    assert fake.clicks == []

    # Verify HandPinchDetector backwards compatibility too
    pinch_det = HandPinchDetector(load_config("hand_control").hand)
    assert pinch_det.update(0.02, 1.0).phase == "onset"

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("profile_name: default\n", encoding="utf-8")
    save_ui_preferences(show_tutorial_on_startup=False, config_path=cfg_file)
    assert "show_tutorial_on_startup: false" in cfg_file.read_text(encoding="utf-8")

    app._finish_tutorial_desktop(skip_next=False)
    assert app.arbiter.mode == OperatingMode.POINT


def test_pinch_click_scheme_index_click_double_middle_hold_drag_and_ring_right(
    fake_input: FakeInputBackend,
) -> None:
    cfg = load_config("hand_control")
    assert cfg.hand.gesture_scheme == "pinch_click"
    buf = CursorRingBuffer(buffer_ms=300, rewind_ms=100)
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=buf)
    engine = HandGestureEngine(cfg.hand)
    luma = LightingStatus(120.0, False, False)

    # Keep cursor steady before gestures
    for ts in (0.90, 0.95, 1.00):
        arbiter.handle_face_tracking(True, False, ts, cursor_xy=(960, 540))

    # 1. Thumb + Index quick pinch -> fires left_click IMMEDIATELY after click_hold_ms (no 320 ms wait)
    arbiter.handle_face_tracking(True, False, 1.02, cursor_xy=(960, 540))
    ev1_on = engine.process(HandObservation(1.02, 0.50, 0.50, 0.025, True, False, 5.0, luma))
    assert any(ev.phase == "onset" and ev.action == "left_click" for ev in ev1_on)
    for ev in ev1_on:
        arbiter.handle_gesture_event(ev)

    ev1_trig = engine.process(HandObservation(1.08, 0.50, 0.50, 0.025, True, False, 5.0, luma))
    for ev in ev1_trig:
        arbiter.handle_gesture_event(ev)
    assert len(fake_input.clicks) == 1
    assert fake_input.clicks[-1] == ("left", 1, (960, 540))

    # Open fingers -> unlatches
    for ev in engine.process(HandObservation(1.13, 0.50, 0.50, 0.15, True, False, 5.0, luma)):
        arbiter.handle_gesture_event(ev)
    assert buf.is_latched is False

    # 2. Second quick pinch within double_tap_window_ms (140ms later), even with slight jitter -> snaps to exact (960, 540)
    arbiter.handle_face_tracking(True, False, 1.22, cursor_xy=(975, 550))
    for ts in (1.22, 1.28):
        for ev in engine.process(HandObservation(ts, 0.51, 0.51, 0.025, True, False, 5.0, luma)):
            arbiter.handle_gesture_event(ev)
    assert len(fake_input.clicks) == 2
    assert fake_input.clicks[-1] == ("left", 1, (960, 540))
    for ev in engine.process(HandObservation(1.33, 0.50, 0.50, 0.15, True, False, 5.0, luma)):
        arbiter.handle_gesture_event(ev)

    # 3. Thumb + Ring pinch -> fires right_click cleanly
    for ts in (2.00, 2.08):
        for ev in engine.process(HandObservation(ts, 0.50, 0.50, 0.15, True, False, 5.0, luma, middle_pinch_distance=0.14, ring_pinch_distance=0.025)):
            arbiter.handle_gesture_event(ev)
    assert fake_input.clicks[-1] == ("right", 1, (975, 550))
    for ev in engine.process(HandObservation(2.15, 0.50, 0.50, 0.15, True, False, 5.0, luma)):
        arbiter.handle_gesture_event(ev)

    # 4. Thumb + Middle pinch hold -> DRAG -> move -> release -> DROP cleanly (and ignore accidental release click)
    arbiter.handle_face_tracking(True, False, 3.00, cursor_xy=(600, 400))
    for ts, px_cur, py_cur in ((3.02, 600, 400), (3.14, 608, 404)):
        arbiter.handle_face_tracking(True, False, ts, cursor_xy=(px_cur, py_cur))
        for ev in engine.process(HandObservation(ts, 0.40, 0.40, 0.15, True, False, 5.0, luma, middle_pinch_distance=0.025)):
            arbiter.handle_gesture_event(ev)
    assert arbiter.mode == OperatingMode.DRAG
    assert "left" in fake_input.held_buttons

    arbiter.handle_face_tracking(True, False, 3.25, cursor_xy=(1200, 720))
    assert fake_input.cursor == (1200, 720)

    # Release middle pinch -> drop + post-drag lock blocks spurious index touch right during release
    clicks_before_drop = len(fake_input.clicks)
    for ev in engine.process(HandObservation(3.32, 0.65, 0.65, 0.03, True, False, 5.0, luma, middle_pinch_distance=0.15)):
        arbiter.handle_gesture_event(ev)
    assert arbiter.mode == OperatingMode.POINT
    assert "left" not in fake_input.held_buttons
    assert len(fake_input.clicks) == clicks_before_drop


def test_pinch_onset_cursor_latch_rewinds_pre_pinch_drift(
    fake_input: FakeInputBackend,
) -> None:
    cfg = load_config("hand_control")
    buf = CursorRingBuffer(buffer_ms=300, rewind_ms=100)
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=buf)
    engine = HandGestureEngine(cfg.hand)
    luma = LightingStatus(120.0, False, False)

    # Steady aim at (500, 500) before pinching
    for ts in (1.00, 1.05, 1.10):
        arbiter.handle_face_tracking(True, False, ts, cursor_xy=(500, 500))

    # Tremor on onset frame pulls hand 22 px away while starting pinch at 1.20 -> rewind to 1.10 (500, 500)
    arbiter.handle_face_tracking(True, False, 1.20, cursor_xy=(522, 518))
    for ev in engine.process(HandObservation(1.20, 0.50, 0.50, 0.03, True, False, 5.0, luma)):
        arbiter.handle_gesture_event(ev)
    assert buf.is_latched is True

    # Hand still slightly off at trigger 1.26, yet click lands within 3 px of original target (500, 500)
    arbiter.handle_face_tracking(True, False, 1.26, cursor_xy=(525, 520))
    for ev in engine.process(HandObservation(1.26, 0.50, 0.50, 0.03, True, False, 5.0, luma)):
        arbiter.handle_gesture_event(ev)
    btn, cnt, pos = fake_input.clicks[-1]
    assert (btn, cnt) == ("left", 1)
    assert abs(pos[0] - 500) <= 3 and abs(pos[1] - 500) <= 3

    # Release unlatches smoothly
    for ev in engine.process(HandObservation(1.32, 0.50, 0.50, 0.15, True, False, 5.0, luma)):
        arbiter.handle_gesture_event(ev)
    assert buf.is_latched is False


def test_camera_loss_during_hand_drag_discards_delayed_frames(fake_input, monkeypatch):
    from dataclasses import replace
    import time

    clock = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    app = HandsFreeApp(profile="hand_control", no_hud=True, no_voice=True,
                       no_tutorial=True, input_backend=fake_input)
    arbiter = app.arbiter
    hand = HandObservation(100.0, 0.5, 0.5, 0.15, True, False, 5.0,
                           LightingStatus(120.0, False, False), capture_ts=100.0)

    def frame(ts, **changes):
        app._on_hand_result(replace(hand, timestamp=ts, capture_ts=ts, **changes))

    frame(99.8, middle_pinch_distance=0.02)
    frame(100.0, middle_pinch_distance=0.02)
    assert fake_input.held_buttons == {"left"}
    generation = arbiter.generation
    clock[0] = 100.1
    frame(100.1, hand_detected=False)
    app._on_camera_error("Camera disconnected")
    assert arbiter.mode == OperatingMode.PAUSED
    assert not fake_input.held_buttons
    assert len(fake_input.mouse_ups) == 1
    assert "Paused" in arbiter.hud_state().warning
    moves = list(fake_input.moves)
    frame(100.05)
    assert arbiter.toggle_pause() == OperatingMode.PAUSED
    clock[0] = 101.0
    frame(101.0, middle_pinch_distance=0.02)
    assert not arbiter.handle_voice_command("wake")
    clock[0] = 101.2
    frame(101.2)
    assert arbiter.mode == OperatingMode.PAUSED
    assert arbiter.toggle_pause() == OperatingMode.POINT
    frame(100.06, pinch_distance=0.01)
    frame(100.15, pinch_distance=0.01)
    assert not arbiter.inject_pointer(50, 60, generation, 100.01)
    assert fake_input.moves == moves
    assert not fake_input.clicks
    assert len(fake_input.mouse_ups) == 1
    clock[0] = 101.4
    frame(101.4, pointer_x=0.7)
    assert len(fake_input.moves) > len(moves)


def test_failed_camera_read_reopens_on_capture_worker(fake_input, monkeypatch):
    from unittest.mock import Mock
    import numpy as np
    from handsfree.vision.camera import WebcamCapture

    app = HandsFreeApp(profile="hand_control", no_hud=True, no_voice=True,
                       no_tutorial=True, input_backend=fake_input)
    assert app.arbiter.handle_voice_command("drag")
    camera = WebcamCapture(on_error=app._on_camera_error, mirror_horizontal=False)
    failed = Mock()
    failed.read.return_value = (False, None)
    replacement = Mock()
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    def read_after_reconnect():
        assert len(fake_input.mouse_ups) == 1
        assert app.arbiter.mode == OperatingMode.PAUSED
        camera._stop_event.set()
        return True, frame

    replacement.read.side_effect = read_after_reconnect
    camera._cap = failed
    monkeypatch.setattr(camera, "_open_capture", lambda: replacement)
    waits = []
    monkeypatch.setattr(camera._stop_event, "wait", waits.append)
    camera._capture_loop()
    failed.release.assert_called_once()
    replacement.release.assert_called_once()
    assert waits == [1.0]
    assert app.arbiter.toggle_pause() == OperatingMode.PAUSED


def test_tutorial_close_clears_start_paused_and_resets_hand_timer(
    fake_input: FakeInputBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    clock = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    app = HandsFreeApp(
        profile="hand_control",
        no_hud=True,
        no_voice=True,
        force_tutorial=True,
        start_paused=True,
        input_backend=fake_input,
    )
    resets = {"count": 0}

    class _RunnerSpy:
        def reset_loss_timer(self) -> None:
            resets["count"] += 1

    app._hand_runner = _RunnerSpy()  # type: ignore[assignment]
    assert app.arbiter.mode == OperatingMode.PAUSED

    app._finish_tutorial_desktop(skip_next=False)

    assert app.start_paused is False
    assert app.arbiter.mode == OperatingMode.POINT
    assert resets["count"] == 1

    luma = LightingStatus(120.0, False, False)
    clock[0] = 100.1
    app._on_hand_result(HandObservation(100.1, 0.50, 0.50, 0.16, True, False, 5.0, luma, capture_ts=100.1))
    clock[0] = 100.2
    app._on_hand_result(HandObservation(100.2, 0.65, 0.45, 0.16, True, False, 5.0, luma, capture_ts=100.2))
    assert len(fake_input.moves) >= 1


def test_idle_hand_loss_after_tutorial_resumes_on_open_hand_without_paused_lock(
    fake_input: FakeInputBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    import time

    clock = [200.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    app = HandsFreeApp(
        profile="hand_control",
        no_hud=True,
        no_voice=True,
        force_tutorial=True,
        input_backend=fake_input,
    )
    app._finish_tutorial_desktop(skip_next=False)
    base = HandObservation(200.0, 0.50, 0.50, 0.16, True, False, 5.0, LightingStatus(120.0, False, False), capture_ts=200.0)

    def send(ts: float, **changes: object) -> None:
        clock[0] = ts
        app._on_hand_result(replace(base, timestamp=ts, capture_ts=ts, **changes))

    send(200.05)
    send(200.12, pointer_x=0.58)
    assert len(fake_input.moves) >= 1

    # Lower hand out of camera > 0.5s in idle POINT -> does NOT lock PAUSED forever
    send(201.00, hand_detected=False, hand_lost_timeout=True)
    assert app.arbiter.mode == OperatingMode.POINT
    assert app._hand_needs_neutral_reentry is True
    moves_before_return = len(fake_input.moves)

    # Pinched hand re-entry waits cleanly without moving cursor or misfiring a click
    send(201.20, pointer_x=0.72, pinch_distance=0.02)
    assert app._hand_needs_neutral_reentry is True
    assert len(fake_input.moves) == moves_before_return
    assert fake_input.clicks == []

    # Open neutral hand resumes movement and clicks cleanly right away
    send(201.30, pointer_x=0.50, pinch_distance=0.16)
    assert app._hand_needs_neutral_reentry is False
    send(201.38, pointer_x=0.66, pinch_distance=0.16)
    assert len(fake_input.moves) > moves_before_return

    send(201.42, pointer_x=0.66, pinch_distance=0.025)
    send(201.49, pointer_x=0.66, pinch_distance=0.025)
    send(201.55, pointer_x=0.66, pinch_distance=0.16)
    assert any(btn == "left" for btn, _cnt, _pos in fake_input.clicks)


def test_drag_hand_loss_still_locks_paused_until_deliberate_resume(
    fake_input: FakeInputBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    import time

    clock = [300.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    app = HandsFreeApp(
        profile="hand_control",
        no_hud=True,
        no_voice=True,
        no_tutorial=True,
        input_backend=fake_input,
    )
    base = HandObservation(300.0, 0.50, 0.50, 0.16, True, False, 5.0, LightingStatus(120.0, False, False), capture_ts=300.0)

    def send(ts: float, **changes: object) -> None:
        clock[0] = ts
        app._on_hand_result(replace(base, timestamp=ts, capture_ts=ts, **changes))

    send(300.05, middle_pinch_distance=0.02)
    send(300.20, middle_pinch_distance=0.02)
    assert app.arbiter.mode == OperatingMode.DRAG
    assert fake_input.held_buttons == {"left"}

    # Dropping hand mid-drag still enters PAUSED safety state & releases held button
    send(300.80, hand_detected=False, hand_lost_timeout=True)
    assert app.arbiter.mode == OperatingMode.PAUSED
    assert not fake_input.held_buttons

    # Showing an open hand does NOT auto-unpause after a mid-drag loss
    send(301.00, hand_detected=True, middle_pinch_distance=0.16, pinch_distance=0.16)
    assert app.arbiter.mode == OperatingMode.PAUSED
    assert app.arbiter.toggle_pause() == OperatingMode.POINT


def test_hud_mode_selector_persists_after_tutorial_close_and_switches_hand_or_voice(
    fake_input: FakeInputBackend,
) -> None:
    import ctypes
    import sys
    from handsfree.ui.hud import HudOverlay
    from handsfree.ui.tutorial import SandboxSnapshot

    app = HandsFreeApp(
        profile="hand_control",
        no_hud=True,
        no_voice=True,
        force_tutorial=True,
        input_backend=fake_input,
    )
    mode_switches: list[str] = []
    toggled: list[bool] = []

    hud = HudOverlay(
        get_state=app.arbiter.hud_state,
        click_through=True,
        poll_ms=20,
        cursor_halo_enabled=False,
        open_tutorial_on_start=True,
        get_sandbox_snapshot=lambda: SandboxSnapshot(tracking_mode=app.cfg.tracking_mode, detected=True),
        on_tutorial_start_desktop=app._finish_tutorial_desktop,
        on_tutorial_start_paused=app._finish_tutorial_paused,
        on_tutorial_switch_mode=lambda p: None,
        on_tutorial_recenter=lambda: None,
        on_tutorial_quit=lambda: None,
        on_switch_mode=lambda p: mode_switches.append(p),
        on_toggle_pause=lambda: (app.arbiter.toggle_pause(), toggled.append(True))[1],
        on_open_tutorial=lambda: None,
    )
    assert hud._has_interactive_controls() is True
    assert hud._root is None

    errors: list[BaseException] = []

    def _drive() -> None:
        try:
            if hud._root is None:
                return
            assert hud._tutorial is not None
            assert set(hud._mode_buttons.keys()) >= {"hand", "voice", "face", "_tutorial"}
            # Simulate closing Tutorial via window [X] (WM_DELETE_WINDOW -> desktop control + HUD restored)
            hud._tutorial._handle_start_desktop()
            assert app.arbiter.mode == OperatingMode.POINT
            assert hud._hud_visible is True
            if sys.platform == "win32":
                user32 = ctypes.windll.user32
                hwnd = user32.GetAncestor(hud._root.winfo_id(), 2) or hud._root.winfo_id()
                ex_style = user32.GetWindowLongW(hwnd, -20)
                assert (ex_style & 0x00000020) == 0  # interactive buttons must not have WS_EX_TRANSPARENT
            hud._mode_buttons["voice"].invoke()
            hud._mode_buttons["hand"].invoke()
            assert hud._pause_btn is not None
            hud._pause_btn.invoke()
            assert app.arbiter.mode == OperatingMode.PAUSED
        except BaseException as exc:
            errors.append(exc)
        finally:
            hud.stop()

    orig_open_tut = hud._open_tutorial_window

    def _open_then_drive() -> None:
        orig_open_tut()
        assert hud._root is not None
        hud._root.after(40, _drive)
        hud._root.after(1500, hud.stop)

    hud._open_tutorial_window = _open_then_drive  # type: ignore[method-assign]
    hud.run_mainloop()

    assert not errors, f"HUD drive error: {errors!r}"
    assert mode_switches == ["voice_control", "hand_control"]
    assert toggled == [True]


def test_hud_drag_repositioning_and_collapse_to_icon(
    fake_input: FakeInputBackend,
) -> None:
    import ctypes
    import sys
    from handsfree.ui.hud import HudOverlay

    app = HandsFreeApp(
        profile="hand_control",
        no_hud=True,
        no_voice=True,
        no_tutorial=True,
        input_backend=fake_input,
    )
    hud = HudOverlay(
        get_state=app.arbiter.hud_state,
        click_through=True,
        poll_ms=20,
        cursor_halo_enabled=False,
        open_tutorial_on_start=False,
        on_switch_mode=lambda _p: None,
        on_toggle_pause=lambda: app.arbiter.toggle_pause(),
        on_open_tutorial=lambda: None,
    )

    errors: list[BaseException] = []

    def _drive() -> None:
        try:
            root = hud._root
            assert root is not None
            assert hud._expanded_frame is not None
            assert hud._collapsed_frame is not None
            assert hud._collapse_btn is not None
            assert hud._icon_canvas is not None
            root.update()

            # 1. Drag expanded HUD from initial top-right position toward left/middle
            init_x = int(hud._hud_x or 0)
            init_y = int(hud._hud_y or 0)
            drag_w = hud._metrics_lbl
            drag_w.event_generate("<ButtonPress-1>", rootx=500, rooty=500)
            drag_w.event_generate("<B1-Motion>", rootx=320, rooty=620)
            drag_w.event_generate("<ButtonRelease-1>", rootx=320, rooty=620)
            root.update()
            assert hud._hud_x is not None and hud._hud_y is not None
            assert (hud._hud_x, hud._hud_y) != (init_x, init_y)
            moved_hx, moved_hy = hud._hud_x, hud._hud_y

            # 2. Click Collapse button -> shrinks to compact floating icon & stays clickable
            hud._collapse_btn.invoke()
            root.update()
            assert hud._collapsed is True
            assert root.winfo_width() == hud._icon_size[0]
            assert root.winfo_height() == hud._icon_size[1]
            if sys.platform == "win32":
                user32 = ctypes.windll.user32
                hwnd = user32.GetAncestor(root.winfo_id(), 2) or root.winfo_id()
                assert (user32.GetWindowLongW(hwnd, -20) & 0x00000020) == 0

            # 3. Dragging the compact icon moves it without accidentally expanding
            icon_x0 = int(hud._icon_x or 0)
            icon_y0 = int(hud._icon_y or 0)
            hud._icon_canvas.event_generate("<ButtonPress-1>", rootx=400, rooty=400)
            hud._icon_canvas.event_generate("<B1-Motion>", rootx=490, rooty=460)
            hud._icon_canvas.event_generate("<ButtonRelease-1>", rootx=490, rooty=460)
            root.update()
            assert hud._collapsed is True
            assert (hud._icon_x, hud._icon_y) != (icon_x0, icon_y0)
            assert hud._hud_x != moved_hx or hud._hud_y != moved_hy

            # 4. Single click (press + release without drag) expands HUD back cleanly
            hud._icon_canvas.event_generate("<ButtonPress-1>", rootx=490, rooty=460)
            hud._icon_canvas.event_generate("<ButtonRelease-1>", rootx=490, rooty=460)
            root.update()
            assert hud._collapsed is False
            assert root.winfo_width() >= 500
        except BaseException as exc:
            errors.append(exc)
        finally:
            hud.stop()

    orig_sched = hud._schedule_refresh
    armed = {"done": False}

    def _sched_and_drive() -> None:
        orig_sched()
        if not armed["done"] and hud._root is not None:
            armed["done"] = True
            hud._root.after(40, _drive)
            hud._root.after(1500, hud.stop)

    hud._schedule_refresh = _sched_and_drive  # type: ignore[method-assign]
    hud.run_mainloop()
    assert not errors, f"HUD drag/collapse error: {errors!r}"
