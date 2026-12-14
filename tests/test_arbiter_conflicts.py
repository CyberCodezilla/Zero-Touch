"""PRD Phase 4 Exit Test: Full Mode Gating Matrix and Scripted Conflict Suite."""

from __future__ import annotations

import pytest

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.config import load_config
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.vision.face_tracker import HeadPointerMapper
from handsfree.vision.filters import CursorRingBuffer
from handsfree.vision.gestures import FaceGestureEngine, GestureEvent
from tests.conftest import FakeInputBackend, make_face_obs


def _make_harness(fake_input: FakeInputBackend):
    cfg = load_config("default")
    bounds = ScreenBounds(0, 0, 1920, 1080)
    buf = CursorRingBuffer(buffer_ms=300.0, rewind_ms=150.0)
    mapper = HeadPointerMapper(cfg.pointer, bounds)
    gestures = FaceGestureEngine(cfg.gestures)
    arbiter = MultimodalArbiter(
        cfg=cfg,
        input_backend=fake_input,
        cursor_buffer=buf,
        on_recenter=mapper.recenter,
        on_enter_scroll=mapper.enter_scroll_mode,
        on_cursor_synced=mapper.sync_cursor,
    )
    return cfg, buf, mapper, gestures, arbiter


def test_conflict_1_speaking_suppresses_mouth_gestures_with_300ms_tail(fake_input: FakeInputBackend) -> None:
    _, _, _, _, arbiter = _make_harness(fake_input)
    arbiter.set_vad_state(True, now=1.00)

    # Mouth open while speaking -> suppressed!
    ev_during = GestureEvent("mouth_open", "drag_toggle", "mouth", "trigger", 1.05, 0.70, 0.85)
    assert not arbiter.handle_gesture_event(ev_during)
    assert arbiter.mode == OperatingMode.POINT
    assert arbiter.stats.mouth_suppressed_by_vad == 1

    # VAD goes false at 1.00, so tail lasts until 1.30; at 1.20 still suppressed!
    arbiter.set_vad_state(False, now=1.20)
    ev_tail = GestureEvent("mouth_open", "drag_toggle", "mouth", "trigger", 1.20, 0.85, 0.85)
    assert not arbiter.handle_gesture_event(ev_tail)

    # Eyebrow click STILL works during speech (orthogonal channel!)
    ev_brow = GestureEvent("brow_raise", "left_click", "eye_brow", "trigger", 1.22, 1.08, 0.80)
    assert arbiter.handle_gesture_event(ev_brow)
    assert fake_input.clicks[-1][0] == "left"

    # Past 300ms tail (> 1.30) -> mouth gesture allowed again
    ev_after = GestureEvent("mouth_open", "drag_toggle", "mouth", "trigger", 1.40, 1.08, 0.85)
    assert arbiter.handle_gesture_event(ev_after)
    assert arbiter.mode == OperatingMode.DRAG


def test_conflict_2_cursor_latch_rewinds_expression_jolt_by_150ms(fake_input: FakeInputBackend) -> None:
    _, buf, _, _, arbiter = _make_harness(fake_input)

    # Steady aim at (500, 300) up to t=1.00, then head jerks to (540, 260) during brow raise onset
    buf.push(0.80, 500, 300)
    buf.push(0.90, 500, 300)
    buf.push(1.00, 500, 300)
    buf.push(1.10, 520, 280)
    buf.push(1.15, 540, 260)

    # Onset detected at t=1.15 -> rewinds 150ms back to t=1.00 -> (500, 300) and latches!
    onset = GestureEvent("brow_raise", "left_click", "eye_brow", "onset", 1.15, 1.15, 0.55)
    assert arbiter.handle_gesture_event(onset)
    assert buf.is_latched
    assert fake_input.cursor == (500, 300)

    # Even if face tracking emits drifted coordinates while latched, cursor stays frozen!
    arbiter.handle_face_tracking(True, False, 1.20, cursor_xy=(560, 240))
    assert fake_input.cursor == (500, 300)

    # Trigger executes click right on (500, 300)
    trig = GestureEvent("brow_raise", "left_click", "eye_brow", "trigger", 1.29, 1.15, 0.78)
    assert arbiter.handle_gesture_event(trig)
    assert fake_input.clicks[-1] == ("left", 1, (500, 300))


def test_conflict_3_blinking_and_winking_during_drag_blocked(fake_input: FakeInputBackend) -> None:
    _, _, _, _, arbiter = _make_harness(fake_input)
    assert arbiter.handle_voice_command("drag", now=1.0)
    assert arbiter.mode == OperatingMode.DRAG
    assert "left" in fake_input.held_buttons

    # Attempting left/right/double click via winks or brows during DRAG must be blocked
    assert not arbiter.handle_gesture_event(
        GestureEvent("brow_raise", "left_click", "eye_brow", "trigger", 1.2, 1.05, 0.8)
    )
    assert not arbiter.handle_gesture_event(
        GestureEvent("right_wink", "right_click", "eye_brow", "trigger", 1.4, 1.18, 0.85)
    )
    assert len(fake_input.clicks) == 0

    # Voice "open browser" blocked during DRAG; "drop" releases drag cleanly
    assert not arbiter.handle_voice_command("open browser", now=1.5)
    assert len(fake_input.launched_apps) == 0
    assert arbiter.handle_voice_command("drop", now=1.6)
    assert arbiter.mode == OperatingMode.POINT
    assert "left" not in fake_input.held_buttons


def test_conflict_4_dictation_hard_separates_commands(fake_input: FakeInputBackend) -> None:
    _, _, _, _, arbiter = _make_harness(fake_input)
    assert arbiter.handle_voice_command("dictate", now=1.0)
    assert arbiter.mode == OperatingMode.DICTATION

    # Head movement frozen & eye/mouth gestures disabled during dictation
    arbiter.handle_face_tracking(True, False, 1.1, cursor_xy=(1200, 700))
    assert fake_input.moves == []
    assert not arbiter.handle_gesture_event(
        GestureEvent("brow_raise", "left_click", "eye_brow", "trigger", 1.2, 1.05, 0.85)
    )

    # Saying "open chrome" in dictation MUST type text, NOT launch Chrome!
    assert arbiter.handle_dictation_text("open chrome", now=1.5)
    assert fake_input.launched_apps == []
    assert fake_input.typed_texts == ["open chrome "]

    # Voice command router also blocks non-exit commands during dictation
    assert not arbiter.handle_voice_command("open chrome", now=1.6)
    assert fake_input.launched_apps == []

    # Exit phrase exits dictation back to POINT
    assert arbiter.handle_voice_command("stop dictation", now=2.0)
    assert arbiter.mode == OperatingMode.POINT


def test_conflict_5_face_loss_mid_drag_releases_button_and_pauses(fake_input: FakeInputBackend) -> None:
    _, _, _, _, arbiter = _make_harness(fake_input)
    assert arbiter.handle_voice_command("drag", now=1.0)
    assert "left" in fake_input.held_buttons

    # Face lost > 0.5s mid-drag -> releases mouse button & pauses safely!
    arbiter.handle_face_tracking(face_detected=False, face_lost_timeout=True, timestamp=1.6)
    assert arbiter.mode == OperatingMode.PAUSED
    assert "left" not in fake_input.held_buttons
    assert fake_input.release_all_calls >= 1
    assert "Tracking lost" in arbiter.hud_state(1.6).warning


def test_conflict_6_emergency_sleep_and_destructive_confirmation(fake_input: FakeInputBackend) -> None:
    _, _, _, _, arbiter = _make_harness(fake_input)

    # Destructive command requires explicit confirmation
    assert arbiter.handle_voice_command("close window", now=1.0)
    assert fake_input.hotkeys_pressed == []
    assert arbiter.hud_state(1.1).pending_confirm_phrase == "close window"

    # Confirm executes alt+f4
    assert arbiter.handle_voice_command("confirm", now=1.5)
    assert fake_input.hotkeys_pressed == [["alt", "f4"]]

    # Emergency "sleep" overrides active drag immediately
    assert arbiter.handle_voice_command("drag", now=2.0)
    assert arbiter.handle_voice_command("sleep", now=2.1)
    assert arbiter.mode == OperatingMode.PAUSED
    assert "left" not in fake_input.held_buttons

    # In PAUSED, normal commands & clicks are blocked; only "wake" (or eye-closure wake) works
    assert not arbiter.handle_voice_command("click", now=2.2)
    assert not arbiter.handle_gesture_event(
        GestureEvent("brow_raise", "left_click", "eye_brow", "trigger", 2.3, 2.15, 0.85)
    )
    assert arbiter.handle_voice_command("wake", now=2.4)
    assert arbiter.mode == OperatingMode.POINT
