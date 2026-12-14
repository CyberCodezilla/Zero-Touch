"""Tests for hysteresis, wall-clock duration, wink asymmetry, and 10-minute normal behavior stress test."""

from __future__ import annotations

from handsfree.config import load_config
from handsfree.vision.gestures import FaceGestureEngine
from tests.conftest import make_face_obs


def test_hysteresis_prevents_threshold_flicker() -> None:
    cfg = load_config("default")
    engine = FaceGestureEngine(cfg.gestures)
    on_t = cfg.gestures.items["brow_raise"].on_threshold
    off_t = cfg.gestures.items["brow_raise"].off_threshold
    mid = 0.5 * (on_t + off_t)

    # Signal oscillating between off_threshold and on_threshold never crosses ON
    events = []
    for i in range(10):
        score = mid + (0.04 if i % 2 == 0 else -0.04)
        events.extend(engine.process(make_face_obs(timestamp=i * 0.05, brow_inner_up=score, user_left_brow_up=score, user_right_brow_up=score)))
    assert events == []

    # Crossing above on_threshold enters onset -> stays active while hovering in hysteresis band -> triggers at hold_ms
    evs1 = engine.process(make_face_obs(timestamp=1.00, brow_inner_up=on_t + 0.1, user_left_brow_up=on_t + 0.1, user_right_brow_up=on_t + 0.1))
    assert any(e.gesture_name == "brow_raise" and e.phase == "onset" for e in evs1)

    # Drop slightly into hysteresis band (still > off_threshold) — stays pending, does NOT cancel!
    evs2 = engine.process(make_face_obs(timestamp=1.10, brow_inner_up=mid, user_left_brow_up=mid, user_right_brow_up=mid))
    assert not any(e.phase == "cancel" for e in evs2)

    # At t=1.15 (> 140 ms hold), triggers ONCE
    evs3 = engine.process(make_face_obs(timestamp=1.15, brow_inner_up=mid, user_left_brow_up=mid, user_right_brow_up=mid))
    assert any(e.gesture_name == "brow_raise" and e.phase == "trigger" and e.action == "left_click" for e in evs3)

    # Still held -> no duplicate triggers
    evs4 = engine.process(make_face_obs(timestamp=1.30, brow_inner_up=on_t + 0.2, user_left_brow_up=on_t + 0.2, user_right_brow_up=on_t + 0.2))
    assert not any(e.phase == "trigger" for e in evs4)


def test_wall_clock_duration_immune_to_dropped_frames() -> None:
    cfg = load_config("default")
    engine = FaceGestureEngine(cfg.gestures)

    # Only 2 frames spaced 200ms apart (simulating severe frame drops down to 5 FPS)
    e1 = engine.process(make_face_obs(timestamp=10.00, brow_inner_up=0.8, user_left_brow_up=0.8, user_right_brow_up=0.8))
    assert e1[0].phase == "onset"
    e2 = engine.process(make_face_obs(timestamp=10.20, brow_inner_up=0.8, user_left_brow_up=0.8, user_right_brow_up=0.8))
    assert any(e.phase == "trigger" for e in e2)


def test_natural_blinks_never_trigger_winks_or_pause() -> None:
    cfg = load_config("default")
    engine = FaceGestureEngine(cfg.gestures)

    triggered = []
    # 50 natural bilateral blinks (200 ms each)
    for b in range(50):
        base = b * 2.0
        for dt_ms, val in ((0, 0.05), (50, 0.85), (150, 0.85), (220, 0.05)):
            evs = engine.process(
                make_face_obs(
                    timestamp=base + dt_ms / 1000.0,
                    user_left_blink=val,
                    user_right_blink=val,
                )
            )
            triggered.extend([e for e in evs if e.phase == "trigger"])

    assert triggered == []


def test_deliberate_one_second_eye_closure_triggers_pause() -> None:
    cfg = load_config("default")
    engine = FaceGestureEngine(cfg.gestures)

    triggered = []
    for i in range(25):  # 0.0 .. 1.2s in 50ms steps
        evs = engine.process(
            make_face_obs(
                timestamp=i * 0.05,
                user_left_blink=0.90,
                user_right_blink=0.90,
            )
        )
        triggered.extend([e for e in evs if e.phase == "trigger"])

    assert len(triggered) == 1
    assert triggered[0].gesture_name == "both_eyes_closed"
    assert triggered[0].action == "pause_toggle"


def test_ten_minute_normal_behavior_stress_suite() -> None:
    """PRD Phase 2 Exit Test: 10 minutes (600s) of blinking, talking, yawning -> <= 1 false click."""
    cfg = load_config("default")
    engine = FaceGestureEngine(cfg.gestures)

    click_actions = {"left_click", "right_click", "double_click"}
    false_clicks = 0

    # Simulate 600s at 20 Hz (12,000 frames)
    for frame_idx in range(12000):
        t = frame_idx * 0.05
        # Natural blink every 3.5s lasting 150ms
        blink_phase = t % 3.5
        blink_val = 0.82 if blink_phase < 0.15 else 0.04
        # Slight asymmetric sensor noise (+/- 0.05)
        noise = 0.04 if (frame_idx % 7 == 0) else 0.0

        # Conversational mouth motion + occasional yawning every 90s
        mouth_val = 0.35 if (int(t) % 10 < 4) else 0.04
        if 88.0 <= (t % 90.0) <= 90.0:
            mouth_val = 0.85  # Yawn

        # Slight involuntary brow micro-movement during speech (< threshold)
        brow_val = 0.18 if (int(t) % 10 < 4) else 0.05

        obs = make_face_obs(
            timestamp=t,
            user_left_blink=blink_val + noise,
            user_right_blink=blink_val,
            brow_inner_up=brow_val,
            user_left_brow_up=brow_val,
            user_right_brow_up=brow_val,
            jaw_open=mouth_val,
        )
        for ev in engine.process(obs):
            if ev.phase == "trigger" and ev.action in click_actions:
                false_clicks += 1

    assert false_clicks <= 1
