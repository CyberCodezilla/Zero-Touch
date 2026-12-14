"""Tests for CPU & RAM performance optimizations: adaptive pump, zero-idle wakeup, HWND gate, and hand_lite."""

from __future__ import annotations

import threading
import time
import pytest

from handsfree.app import HandsFreeApp
from handsfree.config import ConfigError, load_config, validate_config
from handsfree.platform.windows_dpi import compute_adaptive_pump_hz
from handsfree.ui.tutorial import SandboxSnapshot, TutorialWindow
from tests.conftest import FakeInputBackend


def test_adaptive_pump_hz_formula_clamps_correctly() -> None:
    assert compute_adaptive_pump_hz(refresh_hz=60) == 120
    assert compute_adaptive_pump_hz(refresh_hz=75) == 144
    assert compute_adaptive_pump_hz(refresh_hz=144) == 144
    assert compute_adaptive_pump_hz(refresh_hz=30) == 90
    assert compute_adaptive_pump_hz(refresh_hz=120, cap_hz=120) == 120


def test_adaptive_pump_sleeps_when_settled_and_wakes_immediately(
    fake_input: FakeInputBackend,
) -> None:
    app = HandsFreeApp(
        profile="hand_control",
        no_hud=True,
        no_voice=True,
        no_tutorial=True,
        start_paused=False,
        input_backend=fake_input,
    )
    t = threading.Thread(target=app._cursor_loop, daemon=True)
    t.start()
    try:
        app._set_cursor_target(1200.0, 600.0)
        deadline = time.perf_counter() + 0.8
        while time.perf_counter() < deadline:
            if fake_input.cursor == (1200, 600):
                break
            time.sleep(0.01)
        assert abs(fake_input.cursor[0] - 1200) <= 2 and abs(fake_input.cursor[1] - 600) <= 2

        # Allow settle window (>0.15s) then verify zero extra move_to wakeups while target stays static.
        time.sleep(0.25)
        moves_when_settled = len(fake_input.moves)
        time.sleep(0.25)
        assert len(fake_input.moves) == moves_when_settled

        # Setting a new target wakes pump immediately via Event.
        app._set_cursor_target(400.0, 300.0)
        deadline2 = time.perf_counter() + 0.8
        while time.perf_counter() < deadline2:
            if abs(fake_input.cursor[0] - 400) <= 2 and abs(fake_input.cursor[1] - 300) <= 2:
                break
            time.sleep(0.01)
        assert abs(fake_input.cursor[0] - 400) <= 2 and abs(fake_input.cursor[1] - 300) <= 2
    finally:
        app._stop_event.set()
        app._cursor_wake_event.set()
        t.join(timeout=1.0)


def test_audio_context_refresh_skips_redundant_uia_walks_on_same_hwnd(
    monkeypatch: pytest.MonkeyPatch,
    fake_input: FakeInputBackend,
) -> None:
    app = HandsFreeApp(
        profile="hand_control",
        no_hud=True,
        no_voice=True,
        no_tutorial=True,
        input_backend=fake_input,
    )

    class _CountingReader:
        def __init__(self) -> None:
            self.reads = 0

        def get_foreground_title(self) -> str:
            return "Editor"

        def read_foreground_elements(self, force_refresh: bool = False):
            del force_refresh
            self.reads += 1
            return []

    class _FakeIndexer:
        def top_app_names(self, limit: int = 60):
            del limit
            return []

        def list_running_windows(self):
            return []

    reader = _CountingReader()
    app.screen_reader = reader  # type: ignore[assignment]
    app.app_indexer = _FakeIndexer()  # type: ignore[assignment]

    cur_hwnd = [101]
    monkeypatch.setattr("handsfree.app._get_foreground_hwnd_win32", lambda: cur_hwnd[0])

    app._refresh_live_audio_context(force=False)
    app._refresh_live_audio_context(force=False)
    app._refresh_live_audio_context(force=False)
    assert reader.reads == 1

    # Window switch (new HWND) triggers immediate UIA refresh
    cur_hwnd[0] = 202
    app._refresh_live_audio_context(force=False)
    assert reader.reads == 2


def test_hand_lite_and_hand_control_perf_profiles_and_validation() -> None:
    hc = load_config("hand_control")
    assert hc.camera.idle_fps == 10
    assert hc.hand.wide_capture_width == 640
    assert hc.hand.wide_capture_height == 360
    assert hc.pointer.adaptive_pump is True
    assert hc.pointer.pump_hz_cap == 144
    assert hc.audio.dictation_cpu_threads == 1
    assert hc.ui.halo_mode == "full"

    lite = load_config("hand_lite")
    assert lite.tracking_mode == "hand"
    assert lite.audio.enabled is False
    assert lite.voice_os.enabled is False

    bad_halo = load_config("hand_control")
    bad_halo.ui.halo_mode = "invalid"
    with pytest.raises(ConfigError, match="halo_mode"):
        validate_config(bad_halo)

    bad_cap = load_config("hand_control")
    bad_cap.pointer.pump_hz_cap = 999
    with pytest.raises(ConfigError, match="pump_hz_cap"):
        validate_config(bad_cap)


def test_tutorial_voice_card_skips_redundant_canvas_redraws() -> None:
    class _FakeCanvas:
        def __init__(self) -> None:
            self.deletes = 0
            self.creates = 0

        def delete(self, *_args: object) -> None:
            self.deletes += 1

        def create_rectangle(self, *_args: object, **_kwargs: object) -> int:
            self.creates += 1
            return self.creates

        def create_text(self, *_args: object, **_kwargs: object) -> int:
            self.creates += 1
            return self.creates

    tut = TutorialWindow(
        parent=None,  # type: ignore[arg-type]
        get_snapshot=lambda: SandboxSnapshot(tracking_mode="voice"),
        on_start_desktop=lambda _s: None,
        on_start_paused=lambda _s: None,
        on_switch_mode=lambda _p: None,
        on_recenter=lambda: None,
        on_quit=lambda: None,
    )
    canvas = _FakeCanvas()
    tut._cam_canvas = canvas  # type: ignore[assignment]

    snap = SandboxSnapshot(tracking_mode="voice", voice_transcript="open notepad", voice_event="Opened")
    tut._render_camera(snap)
    first_deletes = canvas.deletes
    first_creates = canvas.creates
    assert first_deletes == 1 and first_creates > 0

    # Identical transcript/event skips canvas rebuild completely!
    tut._render_camera(snap)
    assert canvas.deletes == first_deletes
    assert canvas.creates == first_creates

    # New spoken transcript triggers clean redraw once
    tut._render_camera(SandboxSnapshot(tracking_mode="voice", voice_transcript="new tab", voice_event="Ctrl+T"))
    assert canvas.deletes == first_deletes + 1
