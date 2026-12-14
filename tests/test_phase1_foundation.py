"""Tests specifically validating Phase 1 Detailed PRD (FR-1.1 through FR-1.8 & Exit Tests)."""

from __future__ import annotations

import csv
import time
from pathlib import Path
import numpy as np
import pytest
import yaml

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.config import ConfigError, PointerConfig, load_config
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.telemetry.metrics import PHASE1_CSV_HEADERS, TelemetryTracker, summarize_phase1_csv
from handsfree.vision.camera import LatestFrameBuffer
from handsfree.vision.face_tracker import HeadPointerMapper
from handsfree.vision.filters import CursorRingBuffer
from tests.conftest import FakeInputBackend, make_face_obs


def test_phase1_strict_config_yaml_loads_and_fails_fast(tmp_path: Path) -> None:
    cfg = load_config(strict_config_path=Path("config.yaml"))
    assert cfg.pointer.tracking_mode == "landmark"
    assert cfg.pointer.anchor_landmark_id == 168
    assert cfg.pointer.dead_zone_px == pytest.approx(3.0)
    assert cfg.one_euro_filter.min_cutoff == pytest.approx(1.0)
    assert cfg.hotkeys.kill_switch == "<ctrl>+<shift>+q"
    assert cfg.telemetry.log_file == "logs/phase1_metrics.csv"

    # Missing required key fails fast
    bad_cfg_path = tmp_path / "bad.yaml"
    data = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    del data["hotkeys"]["kill_switch"]
    bad_cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="hotkeys.kill_switch"):
        load_config(strict_config_path=bad_cfg_path)

    # Out-of-bounds parameter fails fast
    data2 = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    data2["mediapipe"]["min_face_detection_confidence"] = 1.5
    bad_cfg_path.write_text(yaml.safe_dump(data2), encoding="utf-8")
    with pytest.raises(ConfigError, match="min_face_detection_confidence"):
        load_config(strict_config_path=bad_cfg_path)


def test_latest_frame_buffer_single_slot_no_queue_buildup() -> None:
    buf = LatestFrameBuffer()
    for i in range(1, 11):
        frame = np.full((10, 10, 3), i, dtype=np.uint8)
        buf.put(frame=frame, timestamp_sec=float(i) * 0.033, capture_ms=1.0)
    latest = buf.get_latest()
    assert latest is not None
    assert latest.seq == 10
    assert int(latest.frame[0, 0, 0]) == 10


def test_phase1_offset_pointer_reaches_all_corners_and_respects_dead_zone_px() -> None:
    bounds = ScreenBounds(0, 0, 1920, 1080)
    ptr_cfg = PointerConfig(
        mode="offset",
        tracking_mode="landmark",
        anchor_landmark_id=168,
        sensitivity_x=2.2,
        sensitivity_y=2.2,
        dead_zone_px=3.0,
        acceleration_power=1.15,
        min_cutoff=1.0,
        beta=0.05,
        d_cutoff=1.0,
    )
    mapper = HeadPointerMapper(ptr_cfg, bounds)
    mapper.recenter(make_face_obs(timestamp=0.0, anchor_x=0.5, anchor_y=0.5))
    assert mapper.cursor_pos == (960, 540)

    # Micro-jitter producing <= 3 px target shift does not move settled cursor
    x_tiny, y_tiny, moved_tiny = mapper.update(
        make_face_obs(timestamp=0.033, anchor_x=0.5003, anchor_y=0.5003)
    )
    assert not moved_tiny
    assert (x_tiny, y_tiny) == (960, 540)

    # Comfortable turns (+/- 0.25 normalized) clamp cleanly to all 4 screen corners
    t = 1.0
    for dx, dy, expected in (
        (-0.25, -0.25, (0, 0)),
        (0.25, -0.25, (1919, 0)),
        (-0.25, 0.25, (0, 1079)),
        (0.25, 0.25, (1919, 1079)),
    ):
        for _ in range(35):
            t += 0.033
            px, py, _ = mapper.update(
                make_face_obs(timestamp=t, anchor_x=0.5 + dx, anchor_y=0.5 + dy)
            )
        assert (px, py) == expected


def test_phase1_pose_matrix_tracking_mode() -> None:
    bounds = ScreenBounds(0, 0, 1920, 1080)
    ptr_cfg = PointerConfig(mode="offset", tracking_mode="pose_matrix", sensitivity_x=2.2, sensitivity_y=2.2)
    mapper = HeadPointerMapper(ptr_cfg, bounds)
    mapper.recenter(make_face_obs(timestamp=0.0, head_yaw=0.0, head_pitch=0.0))

    for i in range(1, 10):
        px, py, _ = mapper.update(make_face_obs(timestamp=i * 0.033, head_yaw=0.25, head_pitch=-0.20))
    assert px > 1200 and py < 400


def test_phase1_csv_telemetry_1hz_and_p95_summary(tmp_path: Path) -> None:
    csv_path = tmp_path / "phase1_metrics.csv"
    tracker = TelemetryTracker(log_path=csv_path, log_interval_sec=1.0)

    # 30 frames at 30 Hz (0.0s .. 1.96s) -> should flush ~1-2 CSV rows, NOT 30 rows!
    for i in range(60):
        ts = 1.0 + i * (1.0 / 30.0)
        tracker.record_frame(
            capture_ms=1.2,
            inference_ms=5.5,
            filter_ms=0.08,
            injection_ms=0.15,
            end_to_end_ms=7.0 + (i % 5),
            now=ts,
        )

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == PHASE1_CSV_HEADERS
    assert 1 <= len(rows) - 1 <= 3

    summary = summarize_phase1_csv(csv_path)
    assert summary["end_to_end_latency_ms"]["p95"] >= summary["end_to_end_latency_ms"]["avg"]
    assert summary["fps_effective"]["avg"] > 20.0


def test_face_loss_requires_reacquisition_and_deliberate_resume(fake_input: FakeInputBackend) -> None:
    cfg = load_config(strict_config_path=Path("config.yaml"))
    bounds = ScreenBounds(0, 0, 1920, 1080)
    buf = CursorRingBuffer()
    mapper = HeadPointerMapper(cfg.pointer, bounds)
    resumed_calls = {"count": 0}

    def _on_resume() -> None:
        resumed_calls["count"] += 1
        mapper.on_resume_from_face_loss()

    arbiter = MultimodalArbiter(
        cfg=cfg,
        input_backend=fake_input,
        cursor_buffer=buf,
        on_recenter=mapper.recenter,
        on_resume_from_face_loss=_on_resume,
    )

    # Cover webcam > 0.5s -> FACE_LOST -> PAUSED
    arbiter.handle_face_tracking(face_detected=False, face_lost_timeout=True, timestamp=1.0)
    assert arbiter.mode == OperatingMode.PAUSED

    assert arbiter.toggle_pause(now=1.4) == OperatingMode.PAUSED
    arbiter.handle_face_tracking(face_detected=True, face_lost_timeout=False, timestamp=1.8)
    assert arbiter.mode == OperatingMode.PAUSED
    assert arbiter.toggle_pause(now=1.85) == OperatingMode.PAUSED
    with arbiter.tracking_frame(time.perf_counter(), True, lambda: True) as accepted:
        assert not accepted
    assert arbiter.toggle_pause(now=1.9) == OperatingMode.POINT
    assert resumed_calls["count"] == 1

    # By contrast, manual pause via hotkey stays PAUSED even while face is visible
    arbiter.toggle_pause(now=2.0)
    assert arbiter.mode == OperatingMode.PAUSED
    arbiter.handle_face_tracking(face_detected=True, face_lost_timeout=False, timestamp=2.1, cursor_xy=(100, 100))
    assert arbiter.mode == OperatingMode.PAUSED
