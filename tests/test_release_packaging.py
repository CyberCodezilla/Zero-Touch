"""Phase 6 packaging, frozen path resolution, CLI dictation download, and eval table tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from handsfree.config import load_config
from handsfree.paths import get_app_root, resolve_app_path
from scripts.eval_session import format_markdown_table


def test_frozen_app_root_resolves_beside_executable(monkeypatch, tmp_path: Path) -> None:
    fake_exe = tmp_path / "HandsFreeControl-v1.0-win64" / "HandsFreeControl.exe"
    fake_exe.parent.mkdir(parents=True, exist_ok=True)
    fake_exe.write_bytes(b"")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    root = get_app_root()
    assert root == fake_exe.parent
    assert resolve_app_path("config.yaml") == fake_exe.parent / "config.yaml"
    assert resolve_app_path("models/face_landmarker.task") == (
        fake_exe.parent / "models" / "face_landmarker.task"
    )


def test_third_party_licenses_and_mit_license_present() -> None:
    license_text = Path("LICENSE").read_text(encoding="utf-8")
    notices_text = Path("THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    for required in ("MediaPipe", "ONNX Runtime", "Silero VAD", "Vosk", "pynput", "LGPL-3.0"):
        assert required in notices_text


def test_eval_session_markdown_summarizer(tmp_path: Path) -> None:
    sample = {
        "tester_id": "tester1",
        "hardware": "i5-7200U",
        "calibration_sec": 34.5,
        "target_miss_rate_pct": 5.0,
        "avg_time_to_target_ms": 950.0,
        "false_clicks_per_10min_est": 0,
        "voice_accuracy_pct": 100.0,
        "active_fps": 28.4,
        "e2e_latency_ms": 18.2,
        "avg_cpu_pct": 9.1,
        "peak_ram_mb": 265.0,
        "notes": "Smooth cursor.",
    }
    (tmp_path / "eval_tester1.json").write_text(json.dumps(sample), encoding="utf-8")
    md = format_markdown_table(eval_dir=tmp_path)
    assert "tester1" in md
    assert "28.4 FPS" in md
    assert "100.0%" in md


def test_config_loads_cleanly_from_cwd() -> None:
    cfg = load_config("default")
    assert cfg.profile_name == "default"
