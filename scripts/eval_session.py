"""Phase 6 Multi-User 15-Minute Evaluation Session Logger & Summary Generator (FR-6.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


VOICE_BATTERY_COMMANDS = [
    "click",
    "right click",
    "double click",
    "scroll down",
    "scroll up",
    "copy",
    "paste",
    "open notepad",
    "sleep",
    "wake",
]


def run_eval_session(tester_id: str, hardware_desc: str, out_dir: Path = Path("logs/evaluations")) -> Path:
    """Guide an evaluator through the standardized 15-minute Phase 6 protocol."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Phase 6 Evaluation Session: {tester_id} ({hardware_desc}) ===\n")

    print("[Step 1/5] Calibration Timing")
    input("Press Enter when tester starts `handsfree calibrate`...")
    t0 = time.perf_counter()
    input("Press Enter as soon as calibration completes...")
    cal_sec = round(time.perf_counter() - t0, 1)
    print(f"  Recorded calibration time: {cal_sec}s (Target: < 60s)")

    print("\n[Step 2/5] 20-Target Click & 5-Drag Task")
    print("Run: handsfree target-test --radius 16 --drag-trials 5")
    miss_rate_pct = float(input("Enter reported miss_rate_pct (e.g. 5.0): ").strip() or "0")
    avg_hit_ms = float(input("Enter avg_time_to_target_ms: ").strip() or "0")

    print("\n[Step 3/5] 5-Minute Free-Use / Normal Behavior False-Trigger Count")
    false_clicks_5m = int(input("False clicks counted during 5 minutes of browsing + speaking: ").strip() or "0")

    print("\n[Step 4/5] 10-Command Voice Battery")
    correct = 0
    for cmd in VOICE_BATTERY_COMMANDS:
        ans = input(f"  Did '{cmd}' execute cleanly? [Y/n]: ").strip().lower()
        if ans in {"", "y", "yes"}:
            correct += 1
    voice_acc_pct = round((correct / len(VOICE_BATTERY_COMMANDS)) * 100.0, 1)

    print("\n[Step 5/5] Hardware Metrics & Qualitative Notes")
    active_fps = float(input("Observed Active FPS: ").strip() or "0")
    e2e_ms = float(input("Observed End-to-End Latency ms: ").strip() or "0")
    avg_cpu_pct = float(input("Observed Average CPU %: ").strip() or "0")
    peak_ram_mb = float(input("Observed Peak RAM MB (with voice): ").strip() or "0")
    notes = input("Tester feedback (2-3 sentences on comfort, HUD, clarity): ").strip()

    record = {
        "tester_id": tester_id,
        "hardware": hardware_desc,
        "calibration_sec": cal_sec,
        "target_miss_rate_pct": miss_rate_pct,
        "avg_time_to_target_ms": avg_hit_ms,
        "false_clicks_per_10min_est": false_clicks_5m * 2,
        "voice_accuracy_pct": voice_acc_pct,
        "active_fps": active_fps,
        "e2e_latency_ms": e2e_ms,
        "avg_cpu_pct": avg_cpu_pct,
        "peak_ram_mb": peak_ram_mb,
        "notes": notes,
    }
    out_file = out_dir / f"eval_{tester_id}.json"
    out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to {out_file}")
    return out_file


def format_markdown_table(eval_dir: Path = Path("logs/evaluations")) -> str:
    files = sorted(eval_dir.glob("eval_*.json"))
    records = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if not records:
        return "No completed evaluation files found in logs/evaluations/."

    headers = ["Metric", "Target"] + [r["tester_id"] for r in records] + ["Average"]
    sep = ["-----"] * len(headers)
    rows_spec = [
        ("Calibration Time", "< 60 s", "calibration_sec", "s"),
        ("Active FPS", ">= 15 FPS", "active_fps", "FPS"),
        ("End-to-End Latency", "< 100 ms", "e2e_latency_ms", "ms"),
        ("Average CPU %", "< 35%", "avg_cpu_pct", "%"),
        ("Peak RAM (with Voice)", "< 800 MB", "peak_ram_mb", "MB"),
        ("False Clicks / 10 min", "<= 1", "false_clicks_per_10min_est", ""),
        ("Voice Command Accuracy", ">= 95%", "voice_accuracy_pct", "%"),
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for label, target, key, unit in rows_spec:
        vals = [float(r[key]) for r in records]
        avg = sum(vals) / len(vals)
        suffix = "%" if unit == "%" else (f" {unit}" if unit else "")
        cells = [f"**{label}**", target] + [f"{v:.1f}{suffix}" for v in vals] + [f"{avg:.1f}{suffix}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summarize_target_trials(directory: Path) -> str:
    lines = [
        "| Route | Run | Status | Targets | Targets with misses | Failed drops | Seconds |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for route in ("hand", "face"):
        reports = sorted((directory / route).glob("target_test_*.json"))
        if not reports:
            lines.append(f"| {route} | Pending human run | Pending | ? | ? | ? | ? |")
        for report in reports:
            data = json.loads(report.read_text(encoding="utf-8"))
            missed = [str(t["index"]) for t in data["trials"] if t["miss_clicks"]]
            unfinished = data.get("unfinished_trial")
            if unfinished and unfinished["phase"] == "click" and unfinished["misses"]:
                missed.append(str(unfinished["index"]))
            lines.append(
                f"| {route} | {report.stem} | {data['status']} | "
                f"{data['completed_targets']}/{data['requested_targets']} | "
                f"{', '.join(missed) or 'None recorded'} | {data['failed_drops']} | "
                f"{data['elapsed_ms'] / 1000:.1f} |"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6 Multi-User Evaluation Tool")
    parser.add_argument("--tester", default="tester1", help="Tester ID (e.g. tester1, tester2)")
    parser.add_argument("--hardware", default="Dev PC", help="CPU/RAM/Webcam summary")
    parser.add_argument("--summarize", action="store_true", help="Print Markdown evaluation table from logs/evaluations/")
    parser.add_argument("--target-trials", type=Path, help="Summarize reports under hand/ and face/")
    args = parser.parse_args()

    if args.target_trials is not None:
        print(summarize_target_trials(args.target_trials))
        return 0

    if args.summarize:
        print(format_markdown_table())
        return 0

    run_eval_session(args.tester, args.hardware)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
