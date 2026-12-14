"""Tests for sub-60s calibration math, outlier resilience, and YAML output."""

from __future__ import annotations

from pathlib import Path
import pytest

from handsfree.config import load_config
from handsfree.vision.calibration import CalibrationEngine, compute_hysteresis_thresholds
from tests.conftest import make_face_obs


def test_compute_hysteresis_thresholds_resists_outliers() -> None:
    neutral = [0.04, 0.05, 0.06, 0.05, 0.04, 0.05, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.65]
    active = [0.72, 0.78, 0.80, 0.76, 0.74, 0.77, 0.79, 0.75, 0.76, 0.99]
    res, warn = compute_hysteresis_thresholds(neutral, active, gesture_name="brow_raise")
    assert warn is None
    assert res["baseline"] < 0.20
    assert res["off_threshold"] < res["on_threshold"]
    assert res["on_threshold"] < res["peak"]

    # Low dynamic range triggers clean warning (Phase 2 Exit Test 1)
    weak_res, weak_warn = compute_hysteresis_thresholds([0.05] * 10, [0.10] * 10, min_dynamic_range=0.15, gesture_name="left_wink")
    assert weak_warn is not None
    assert "left_wink" in weak_warn
    assert weak_res["off_threshold"] < weak_res["on_threshold"]


def test_calibration_engine_completes_under_60s_and_saves_yaml(tmp_path: Path) -> None:
    engine = CalibrationEngine()
    assert engine.total_capture_seconds < 60.0

    for i in range(15):
        engine.add_sample("neutral", make_face_obs(timestamp=i * 0.1))
        engine.add_sample(
            "brow_raise",
            make_face_obs(timestamp=i * 0.1, brow_inner_up=0.82, user_left_brow_up=0.75, user_right_brow_up=0.75),
        )
        engine.add_sample("right_wink", make_face_obs(timestamp=i * 0.1, user_right_blink=0.90))
        engine.add_sample("left_wink", make_face_obs(timestamp=i * 0.1, user_left_blink=0.88))
        engine.add_sample("mouth_open", make_face_obs(timestamp=i * 0.1, jaw_open=0.84))
        engine.add_sample("smile", make_face_obs(timestamp=i * 0.1, user_left_smile=0.79, user_right_smile=0.81))
        engine.add_sample(
            "both_eyes_closed",
            make_face_obs(timestamp=i * 0.1, user_left_blink=0.92, user_right_blink=0.94),
        )

    out_yaml = tmp_path / "calibration.yaml"
    saved_path, results = engine.save(output_path=out_yaml)
    assert saved_path.exists()
    assert set(results.keys()) == {
        "brow_raise",
        "right_wink",
        "left_wink",
        "mouth_open",
        "smile",
        "both_eyes_closed",
    }

    reloaded = load_config("default", calibration_path=out_yaml)
    assert reloaded.gestures.items["brow_raise"].on_threshold == pytest.approx(
        results["brow_raise"]["on_threshold"]
    )
