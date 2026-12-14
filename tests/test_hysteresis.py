"""Phase 2 Section 5 unit tests for hysteresis FSM, flicker rejection, cooldowns, and cursor rewind."""

from __future__ import annotations

from pathlib import Path
import yaml
import pytest

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.config import load_config
from handsfree.vision.cursor_buffer import CursorRingBuffer
from handsfree.vision.gestures import DetectorState, FaceGestureEngine
from tests.conftest import FakeInputBackend, make_face_obs


def test_phase2_schema_aliases_and_4state_hysteresis_fsm(tmp_path: Path) -> None:
    cfg_path = tmp_path / "phase2.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "gestures": {
                    "eyebrow_raise": {
                        "action": "left_click",
                        "blendshapes": ["browOuterUpLeft", "browOuterUpRight"],
                        "combine": "mean",
                        "min_hold_ms": 120,
                        "cooldown_ms": 350,
                        "t_on": 0.45,
                        "t_off": 0.25,
                    },
                    "right_wink": {
                        "action": "right_click",
                        "blendshapes": ["user_right_eye_blink"],
                        "opposing_blendshape": "user_left_eye_blink",
                        "asymmetry_margin": 0.25,
                        "min_hold_ms": 250,
                        "cooldown_ms": 500,
                        "t_on": 0.60,
                        "t_off": 0.30,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(profile=cfg_path)
    engine = FaceGestureEngine(cfg.gestures)
    brow_det = engine.detectors["eyebrow_raise"]

    assert brow_det.state == DetectorState.IDLE

    # Cross t_on -> PENDING
    e1 = engine.process(make_face_obs(timestamp=1.00, user_left_brow_up=0.60, user_right_brow_up=0.60))
    assert brow_det.state == DetectorState.PENDING
    assert any(e.phase == "onset" for e in e1)

    # Drop below t_off before 120ms -> cancels cleanly back to IDLE without firing
    e2 = engine.process(make_face_obs(timestamp=1.08, user_left_brow_up=0.10, user_right_brow_up=0.10))
    assert brow_det.state == DetectorState.IDLE
    assert any(e.phase == "cancel" for e in e2)

    # Hold >= 120ms -> ACTIVE, then drop < t_off -> COOLDOWN, then wait 350ms -> IDLE
    engine.process(make_face_obs(timestamp=2.00, user_left_brow_up=0.60, user_right_brow_up=0.60))
    e_trig = engine.process(make_face_obs(timestamp=2.13, user_left_brow_up=0.50, user_right_brow_up=0.50))
    assert brow_det.state == DetectorState.ACTIVE
    assert any(e.phase == "trigger" and e.action == "left_click" for e in e_trig)

    e_rel = engine.process(make_face_obs(timestamp=2.20, user_left_brow_up=0.10, user_right_brow_up=0.10))
    assert brow_det.state == DetectorState.COOLDOWN
    assert any(e.phase == "release" for e in e_rel)

    # Inside cooldown (< 350ms after t=2.20): re-raise ignored
    e_cd = engine.process(make_face_obs(timestamp=2.40, user_left_brow_up=0.80, user_right_brow_up=0.80))
    assert e_cd == []
    assert brow_det.state == DetectorState.COOLDOWN

    # After 350ms cooldown and below t_off -> back to IDLE
    engine.process(make_face_obs(timestamp=2.60, user_left_brow_up=0.05, user_right_brow_up=0.05))
    assert brow_det.state == DetectorState.IDLE


def test_wink_rejects_opposing_eye_above_t_off() -> None:
    cfg = load_config("default")
    engine = FaceGestureEngine(cfg.gestures)
    # Right eye = 0.85 (> 0.55), left eye = 0.35 (>= t_off 0.30) -> NOT a clean wink
    evs = engine.process(make_face_obs(timestamp=1.0, user_right_blink=0.85, user_left_blink=0.35))
    assert not any(e.gesture_name == "right_wink" for e in evs)

    # Left eye = 0.10 (< t_off 0.30) -> clean wink onset -> triggers after >= 250ms
    evs2 = engine.process(make_face_obs(timestamp=2.0, user_right_blink=0.85, user_left_blink=0.10))
    assert any(e.gesture_name == "right_wink" and e.phase == "onset" for e in evs2)
    evs3 = engine.process(make_face_obs(timestamp=2.26, user_right_blink=0.85, user_left_blink=0.10))
    assert any(e.gesture_name == "right_wink" and e.phase == "trigger" and e.action == "right_click" for e in evs3)


def test_onset_timestamp_rewind_and_cursor_latch(fake_input: FakeInputBackend) -> None:
    cfg = load_config("default")
    buf = CursorRingBuffer(buffer_ms=300, rewind_ms=150)
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=buf)
    engine = FaceGestureEngine(cfg.gestures)

    # Steady aim at (420, 310) at t=0.85s..1.00s
    for ms in range(850, 1001, 30):
        arbiter.handle_face_tracking(True, False, ms / 1000.0, cursor_xy=(420, 310))

    # Facial twitch shifts aim up by 25px right before crossing t_on at t=1.06s
    arbiter.handle_face_tracking(True, False, 1.03, cursor_xy=(420, 295))
    arbiter.handle_face_tracking(True, False, 1.06, cursor_xy=(420, 285))

    for ev in engine.process(make_face_obs(timestamp=1.06, brow_inner_up=0.75, user_left_brow_up=0.70, user_right_brow_up=0.70)):
        arbiter.handle_gesture_event(ev)

    assert buf.is_latched
    assert fake_input.cursor == (420, 310)

    # Additional twitch while holding brow up is ignored by latch
    arbiter.handle_face_tracking(True, False, 1.12, cursor_xy=(430, 260))
    assert fake_input.cursor == (420, 310)

    # Trigger at t=1.20s clicks right on (420, 310) (`onset_timestamp 1.06 - 0.15 = 0.91s`)
    for ev in engine.process(make_face_obs(timestamp=1.20, brow_inner_up=0.75, user_left_brow_up=0.70, user_right_brow_up=0.70)):
        arbiter.handle_gesture_event(ev)

    assert fake_input.clicks[-1] == ("left", 1, (420, 310))

    # Release unlatches cursor cleanly
    for ev in engine.process(make_face_obs(timestamp=1.26, brow_inner_up=0.05, user_left_brow_up=0.05, user_right_brow_up=0.05)):
        arbiter.handle_gesture_event(ev)
    assert not buf.is_latched
