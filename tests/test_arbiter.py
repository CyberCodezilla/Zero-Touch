"""Phase 4 Section 5 unit tests for ModeManager, priority rules, 200ms channel lock, and HUD state."""

from __future__ import annotations

from pathlib import Path
import pytest

from handsfree.arbiter.arbiter import ArbiterEvent, MultimodalArbiter
from handsfree.arbiter.mode_manager import ModeManager, OperatingMode
from handsfree.config import load_config
from handsfree.vision.cursor_buffer import CursorRingBuffer
from handsfree.vision.gestures import GestureEvent
from tests.conftest import FakeInputBackend


def test_mode_manager_releases_drag_on_any_exit_transition() -> None:
    released = {"count": 0}
    mm = ModeManager(OperatingMode.POINT)
    mm.transition_to(OperatingMode.DRAG)
    assert mm.mode == OperatingMode.DRAG

    mm.transition_to(
        OperatingMode.PAUSED,
        on_exit_drag=lambda: released.__setitem__("count", released["count"] + 1),
        paused_by_face_loss=True,
    )
    assert mm.mode == OperatingMode.PAUSED
    assert mm.paused_by_face_loss
    assert released["count"] == 1


def test_phase4_config_schema_loaded() -> None:
    cfg = load_config(strict_config_path=Path("config.yaml"))
    assert cfg.arbiter.vad_mouth_suppression_enabled is True
    assert cfg.arbiter.cross_modality_click_lock_ms == 200
    assert cfg.ui.show_hud is True
    assert cfg.ui.hud_opacity == pytest.approx(0.85)
    assert cfg.ui.click_through is True
    assert cfg.ui.audio_cues_enabled is False
    assert cfg.profiles.active_profile == "default"


def test_cross_modality_200ms_click_channel_lock(fake_input: FakeInputBackend) -> None:
    cfg = load_config("default")
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=CursorRingBuffer())

    # 1. Voice "click" locks facial clicks for 200ms
    assert arbiter.handle_voice_command("click", now=10.00)
    assert len(fake_input.clicks) == 1

    brow_early = GestureEvent("brow_raise", "left_click", "eye_brow", "trigger", 10.10, 9.98, 0.80)
    assert not arbiter.handle_gesture_event(brow_early)
    assert arbiter.stats.clicks_blocked_by_channel_lock == 1
    assert len(fake_input.clicks) == 1

    # Past 200ms -> facial click allowed again, and locks voice clicks for 200ms
    brow_after = GestureEvent("brow_raise", "left_click", "eye_brow", "trigger", 10.25, 10.12, 0.80)
    assert arbiter.handle_gesture_event(brow_after)
    assert len(fake_input.clicks) == 2

    assert not arbiter.handle_voice_command("click", now=10.35)
    assert arbiter.stats.clicks_blocked_by_channel_lock == 2
    assert arbiter.handle_voice_command("click", now=10.50)
    assert len(fake_input.clicks) == 3


def test_priority_hierarchy_emergency_overrides_same_tick_click_and_move(
    fake_input: FakeInputBackend,
) -> None:
    cfg = load_config("default")
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=CursorRingBuffer())
    assert arbiter.handle_voice_command("drag", now=1.0)
    assert "left" in fake_input.held_buttons

    # Even if pointer motion & click are listed BEFORE "sleep", priority 1 ("sleep") executes FIRST!
    events = [
        ArbiterEvent(
            kind="face_tracking",
            payload={"face_detected": True, "face_lost_timeout": False, "timestamp": 2.0, "cursor_xy": (1400, 900)},
            timestamp=2.0,
        ),
        ArbiterEvent(
            kind="gesture",
            payload=GestureEvent("brow_raise", "left_click", "eye_brow", "trigger", 2.0, 1.88, 0.85),
            timestamp=2.0,
        ),
        ArbiterEvent(kind="voice_command", payload="sleep", timestamp=2.0),
    ]
    arbiter.resolve_batch(events)

    assert arbiter.mode == OperatingMode.PAUSED
    assert "left" not in fake_input.held_buttons
    assert fake_input.clicks == []  # Blocked once PAUSED!
    assert fake_input.moves == []   # Cursor frozen once PAUSED!


def test_phase4_exit_test_1_dictation_sentence_and_hud_alerts(
    fake_input: FakeInputBackend,
) -> None:
    cfg = load_config("default")
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=CursorRingBuffer())

    # Dictation Command Isolation: "Please open notepad and close window right now."
    assert arbiter.handle_voice_command("start dictation", now=1.0)
    sentence = "Please open notepad and close window right now."
    assert arbiter.handle_dictation_text(sentence, now=1.5)
    assert fake_input.launched_apps == []
    assert fake_input.hotkeys_pressed == []
    assert fake_input.typed_texts == [sentence + " "]

    # Exit back to POINT
    assert arbiter.handle_voice_command("stop dictation", now=2.0)
    assert arbiter.mode == OperatingMode.POINT

    # Check HUD confirmation & face-loss alert formatting
    arbiter.handle_voice_command("close window", now=3.0)
    assert arbiter.hud_state(3.1).warning == 'CONFIRM: "close window"?'
    arbiter.handle_voice_command("cancel", now=3.2)
    arbiter.handle_face_tracking(False, True, timestamp=4.0)
    assert "Tracking lost" in arbiter.hud_state(4.1).warning


def test_pause_invalidates_queued_pointer_after_resume(fake_input: FakeInputBackend) -> None:
    arbiter = MultimodalArbiter(load_config("default"), fake_input, CursorRingBuffer())
    generation = arbiter.generation
    arbiter.emergency_stop()
    assert not arbiter.inject_pointer(20, 30, generation, None)
    arbiter.toggle_pause()
    assert not arbiter.inject_pointer(20, 30, generation, None)
    assert not fake_input.moves
    assert arbiter.inject_pointer(20, 30, arbiter.generation, None)
    assert fake_input.moves == [(20, 30)]
