"""CLI entrypoint for Hands-Free Desktop Control."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

if sys.platform == "win32":
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

from handsfree.config import ConfigError, USER_CALIBRATION_PATH, list_profiles


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="handsfree",
        description="100% Offline Hands-Free Desktop Control (Head + Facial Gestures + Local Voice)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument(
        "--download-dictation-model",
        action="store_true",
        help="One-time download of optional faster-whisper tiny.en dictation weights",
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Start hands-free desktop control")
    p_run.add_argument(
        "--profile",
        default="hand_control",
        help="YAML profile name or path (hand_control, default [head/face], or voice_control)",
    )
    p_run.add_argument("--config", default=None, help="Explicit Phase 1 config.yaml path (strict validation)")
    p_run.add_argument("--phase1", action="store_true", help="Run lean Phase 1 head-pointer baseline (no voice/gestures)")
    p_run.add_argument("--no-hud", action="store_true", help="Disable transparent HUD overlay")
    p_run.add_argument("--no-voice", action="store_true", help="Disable microphone/voice pipeline")
    p_run.add_argument("--preview", action="store_true", help="Show webcam preview window")
    p_run.add_argument(
        "--start-paused",
        action="store_true",
        help="Launch safely in PAUSED mode until Ctrl+Shift+P or 'wake'",
    )
    p_run.add_argument(
        "--no-tutorial",
        action="store_true",
        help="Skip interactive startup practice tutorial popup",
    )
    p_run.add_argument(
        "--tutorial",
        action="store_true",
        help="Always open interactive practice tutorial popup at startup",
    )
    p_run.add_argument(
        "--no-halo",
        action="store_true",
        help="Disable click-through cursor halo ring overlay on desktop",
    )
    p_run.add_argument(
        "--voice-engine",
        choices=("v2", "legacy"),
        default=None,
        help="Select Voice OS engine version (v2 replacement default or legacy closed-grammar rollback)",
    )

    p_cal = sub.add_parser("calibrate", help="Run sub-60s facial gesture calibration wizard")
    p_cal.add_argument("--profile", default="default", help="Profile to base calibration on")
    p_cal.add_argument(
        "--output",
        default=str(USER_CALIBRATION_PATH),
        help="YAML file path to write calibrated thresholds",
    )

    p_tgt = sub.add_parser("target-test", help="Run 20-target click + optional 5 drag-and-drop test")
    p_tgt.add_argument("--output-dir", type=Path, default=Path("logs"), help="Directory for unique trial reports")
    p_tgt.add_argument("--targets", type=int, default=20, help="Number of click targets")
    p_tgt.add_argument("--radius", type=int, default=16, help="Target radius in px (16 = 32x32 px target)")
    p_tgt.add_argument("--drag-trials", type=int, default=0, help="Optional drag-and-drop trials (e.g. 5 for Phase 2)")

    p_sum = sub.add_parser("summarize-metrics", help="Compute avg & p95 summary from logs/phase1_metrics.csv")
    p_sum.add_argument("--csv", default="logs/phase1_metrics.csv", help="Path to CSV telemetry file")

    p_dl = sub.add_parser("download-models", help="Download required offline ONNX/MediaPipe/Vosk models")
    p_dl.add_argument("--with-hand", action="store_true", help="Include HandLandmarker model")
    p_dl.add_argument("--with-en-in", action="store_true", help="Include Indian English Vosk model")
    p_dl.add_argument("--with-dictation", action="store_true", help="Also cache faster-whisper tiny.en")
    p_dl.add_argument("--all", action="store_true", help="Download all supported models")

    sub.add_parser("profiles", help="List available YAML profiles")

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    if getattr(args, "download_dictation_model", False):
        from handsfree.models import download_dictation_model

        download_dictation_model()
        return 0

    cmd = args.command or "run"

    if cmd == "profiles":
        for name in list_profiles():
            print(name)
        return 0

    if cmd == "download-models":
        from handsfree.models import download_dictation_model, download_models

        download_models(
            include_hand=args.with_hand or args.all,
            include_en_in=args.with_en_in or args.all,
        )
        if args.with_dictation or args.all:
            download_dictation_model()
        return 0

    if cmd == "summarize-metrics":
        from handsfree.telemetry.metrics import summarize_phase1_csv

        summary = summarize_phase1_csv(Path(args.csv))
        print(json.dumps(summary, indent=2))
        return 0

    if cmd == "calibrate":
        from handsfree.app import run_interactive_calibration

        run_interactive_calibration(profile=args.profile, output_path=Path(args.output))
        return 0

    if cmd == "target-test":
        from handsfree.ui.target_test import run_20_target_test

        args.output_dir.mkdir(parents=True, exist_ok=True)
        summary = run_20_target_test(
            output_path=args.output_dir,
            total_targets=args.targets,
            target_radius=args.radius,
            drag_trials=args.drag_trials,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if cmd == "run":
        from handsfree.app import HandsFreeApp

        cfg_arg = getattr(args, "config", None)
        cfg_path = Path(cfg_arg) if cfg_arg else None
        from handsfree.platform.session import desktop_session, SessionBusyError

        session_dir = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "HandsFreeControl"
        try:
            with desktop_session(session_dir) as recovering:
                app = HandsFreeApp(
                    profile=getattr(args, "profile", "hand_control"),
                    no_hud=getattr(args, "no_hud", False),
                    no_voice=getattr(args, "no_voice", False),
                    phase1_only=getattr(args, "phase1", False),
                    config_path=cfg_path,
                    start_paused=recovering or getattr(args, "start_paused", False),
                    no_tutorial=getattr(args, "no_tutorial", False),
                    force_tutorial=getattr(args, "tutorial", False),
                    no_halo=getattr(args, "no_halo", False),
                )
                if getattr(args, "preview", False):
                    app.cfg.ui.show_preview = True
                if getattr(args, "voice_engine", None):
                    app.cfg.voice_os.engine_version = str(args.voice_engine)
                app.run()
        except (ConfigError, SessionBusyError, OSError) as exc:
            print(f"Cannot run Hands-Free Control: {exc}", file=sys.stderr)
            return 2
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
