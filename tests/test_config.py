"""Tests for YAML config loading, profile overrides, validation, and calibration persistence."""

from __future__ import annotations

from pathlib import Path
import pytest

from handsfree.config import (
    list_profiles,
    load_config,
    save_calibration_yaml,
    validate_config,
)


def test_load_default_and_profiles() -> None:
    cfg = load_config("default")
    assert cfg.tracking_mode == "face"
    assert cfg.camera.width == 640
    assert cfg.camera.height == 480
    assert "brow_raise" in cfg.gestures.items
    assert cfg.gestures.items["brow_raise"].action == "left_click"

    browsing = load_config("browsing")
    assert "new tab" in browsing.audio.commands
    assert "click" in browsing.audio.commands  # Inherited from default
    assert "close tab" in browsing.audio.destructive_commands

    coding = load_config("coding")
    assert "save file" in coding.audio.commands

    hand = load_config("hand_control")
    assert hand.tracking_mode == "hand"
    assert hand.camera.width == 320
    assert hand.camera.height == 240

    assert set(list_profiles()) >= {"default", "browsing", "coding", "gaming", "hand_control"}


def test_validation_rejects_bad_hysteresis_and_modes(default_cfg) -> None:
    default_cfg.gestures.items["brow_raise"].off_threshold = 0.80
    default_cfg.gestures.items["brow_raise"].on_threshold = 0.40
    with pytest.raises(ValueError, match="hysteresis"):
        validate_config(default_cfg)

    cfg2 = load_config("default")
    cfg2.tracking_mode = "both"  # Must remain mutually exclusive!
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_config(cfg2)

    cfg3 = load_config("hand_control")
    cfg3.hand.gesture_scheme = "invalid_scheme"
    with pytest.raises(ValueError, match="gesture_scheme"):
        validate_config(cfg3)

    cfg4 = load_config("hand_control")
    cfg4.hand.pinch_on_threshold = 0.09
    cfg4.hand.pinch_off_threshold = 0.05
    with pytest.raises(ValueError, match="pinch hysteresis"):
        validate_config(cfg4)


def test_calibration_yaml_roundtrip(tmp_path: Path) -> None:
    cal_file = tmp_path / "calibration.yaml"
    save_calibration_yaml(
        {
            "brow_raise": {
                "baseline": 0.04,
                "peak": 0.78,
                "on_threshold": 0.425,
                "off_threshold": 0.225,
            }
        },
        output_path=cal_file,
    )
    loaded = load_config("default", calibration_path=cal_file)
    assert loaded.gestures.items["brow_raise"].on_threshold == pytest.approx(0.425)
    assert loaded.gestures.items["brow_raise"].off_threshold == pytest.approx(0.225)
