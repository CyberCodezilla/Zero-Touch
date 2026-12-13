"""Phase 5 Throttled-CPU Stress & Memory Soak Test Runner (FR-5.3, FR-5.4, Exit Tests 2 & 4)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import core, vision
import numpy as np
import psutil

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from handsfree.arbiter.arbiter import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.audio.commands import VoskClosedGrammarRecognizer, build_grammar_phrases
from handsfree.audio.dictation import LazyDictationEngine
from handsfree.audio.vad import SileroVadONNX, VadGate
from handsfree.config import load_config
from handsfree.platform.input_injector import InputBackend
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.vision.camera import AdaptiveFpsController
from handsfree.vision.cursor_buffer import CursorRingBuffer
from handsfree.vision.face_tracker import HeadPointerMapper
from handsfree.vision.gestures import FaceGestureEngine
from handsfree.vision.lighting import LightingEnhancer
from handsfree.vision.orientation import normalize_face_observation


class _NullInput(InputBackend):
    def get_cursor_pos(self) -> tuple[int, int]:
        return (960, 540)

    def move_to(self, x: int, y: int) -> None:
        del x, y

    def click(self, button: str = "left", count: int = 1) -> None:
        del button, count

    def mouse_down(self, button: str = "left") -> None:
        del button

    def mouse_up(self, button: str = "left") -> None:
        del button

    def scroll(self, dx: int = 0, dy: int = 0) -> None:
        del dx, dy

    def press_key(self, key_name: str) -> None:
        del key_name

    def hotkey(self, keys: list[str]) -> None:
        del keys

    def type_text(self, text: str) -> None:
        del text

    def launch_app(self, target_cmd: list[str]) -> bool:
        del target_cmd
        return True

    def release_all(self) -> None:
        pass


def run_stress_test(
    duration_sec: float = 15.0,
    two_cores: bool = True,
    dim_lighting: bool = False,
    dictation_cycles: int = 5,
    csv_path: Path = Path("logs/phase5_soak.csv"),
    real_whisper: bool = False,
) -> dict[str, object]:
    proc = psutil.Process(os.getpid())
    orig_affinity = proc.cpu_affinity()
    if two_cores and len(orig_affinity) >= 2:
        proc.cpu_affinity(orig_affinity[:2])

    cfg = load_config("default")
    face_model = Path(cfg.mediapipe.model_path or cfg.models.face_landmarker)
    vad_model = Path(cfg.models.silero_vad)
    vosk_dir = Path(cfg.models.vosk_en_us)

    opts = vision.FaceLandmarkerOptions(
        base_options=core.base_options.BaseOptions(model_asset_path=str(face_model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)
    enhancer = LightingEnhancer(
        dim_luma_threshold=cfg.camera.dim_luma_threshold,
        severe_dark_threshold=cfg.camera.critical_dark_threshold,
        clahe_clip_limit=cfg.camera.clahe_clip_limit,
        clahe_grid_size=cfg.camera.clahe_grid_size,
        check_interval_frames=cfg.camera.luminance_check_interval_frames,
        auto_clahe_enabled=cfg.camera.auto_clahe_enabled,
    )
    fps_ctrl = AdaptiveFpsController(
        target_fps=cfg.camera.target_fps,
        idle_fps=cfg.camera.idle_fps,
        paused_fps=cfg.camera.paused_fps,
        idle_timeout_sec=cfg.camera.idle_timeout_sec,
        idle_motion_threshold_px=cfg.camera.idle_motion_threshold_px,
    )
    mapper = HeadPointerMapper(cfg.pointer, ScreenBounds(0, 0, 1920, 1080))
    gestures = FaceGestureEngine(cfg.gestures)
    buf = CursorRingBuffer()
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=_NullInput(), cursor_buffer=buf)

    vad_gate = VadGate(SileroVadONNX(vad_model, sample_rate=16000)) if vad_model.exists() else None
    vosk_rec = (
        VoskClosedGrammarRecognizer(vosk_dir, phrases=build_grammar_phrases(cfg.audio))
        if vosk_dir.exists()
        else None
    )

    # Test dictation load/unload cycles cleanly without downloading extra HF weights unless --real-whisper
    def _synthetic_dictation_factory() -> object:
        class _AllocatedDictationStub:
            def __init__(self) -> None:
                # Commit 32 MB of actual resident physical pages so RSS spike is measured accurately
                self._buf = np.ones(32 * 1024 * 1024, dtype=np.uint8)

            def transcribe(self, audio, language="en", beam_size=1, vad_filter=False):
                del audio, language, beam_size, vad_filter
                _ = int(self._buf[0]) + int(self._buf[-1])
                return "soak test"
        return _AllocatedDictationStub()

    dictation = LazyDictationEngine(
        idle_unload_sec=0.1,
        model_factory=None if real_whisper else _synthetic_dictation_factory,
    )

    base_val = 28 if dim_lighting else 135
    rng = np.random.default_rng(123)
    frame = np.clip(rng.normal(base_val, 14, size=(480, 640, 3)), 0, 255).astype(np.uint8)
    audio_chunk = np.zeros(512, dtype=np.float32)

    # Warmup
    landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    gc.collect()
    baseline_ram_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    proc.cpu_percent(interval=None)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_fh = csv_path.open("w", encoding="utf-8", newline="")
    writer = csv.writer(csv_fh)
    writer.writerow(["elapsed_sec", "phase", "fps", "e2e_ms", "cpu_percent", "ram_mb", "dictation_loaded"])

    latencies_ms: list[float] = []
    ram_samples_mb: list[float] = []
    cpu_samples: list[float] = []
    fps_samples: list[float] = []
    dictation_resident_ram_mb: list[float] = []
    dictation_deltas_mb: list[float] = []

    t_start = time.perf_counter()
    t_end = t_start + max(2.0, float(duration_sec))
    last_log = t_start
    frames_in_sec = 0
    num_cpus = max(1, psutil.cpu_count(logical=True) or 1)
    cycle_interval = max(1.0, float(duration_sec) / max(1, dictation_cycles))
    next_cycle_at = t_start + cycle_interval * 0.4
    cycles_done = 0
    frame_idx = 0

    try:
        fps_ctrl.mark_active(t_start)
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            enhanced, _ = enhancer.process(frame)
            rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
            landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            obs = normalize_face_observation(
                timestamp=t0,
                blendshapes={"browInnerUp": 0.05},
                raw_anchor_x=0.5 + 0.01 * math_sin(frame_idx),
                raw_anchor_y=0.5,
                image_is_mirrored=True,
            )
            px, py, _ = mapper.update(obs)
            arbiter.handle_face_tracking(True, False, t0, cursor_xy=(px, py))
            gestures.process(obs)
            if vad_gate is not None:
                vad_gate.process_chunk(audio_chunk, timestamp=t0)
            e2e = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(e2e)
            frames_in_sec += 1
            frame_idx += 1

            # Trigger dictation load/unload cycle on schedule and measure resident RAM before unload
            now = time.perf_counter()
            if cycles_done < dictation_cycles and now >= next_cycle_at:
                dictation.ensure_loaded(now=now)
                dictation.transcribe(np.ones(16000, dtype=np.float32), now=now)
                resident_ram = proc.memory_info().rss / (1024.0 * 1024.0)
                dictation_resident_ram_mb.append(round(resident_ram, 1))
                ram_samples_mb.append(resident_ram)
                dictation.maybe_unload(now=now + 1.0, force=True)
                after_ram = proc.memory_info().rss / (1024.0 * 1024.0)
                dictation_deltas_mb.append(round(after_ram - baseline_ram_mb, 2))
                cycles_done += 1
                next_cycle_at = now + cycle_interval

            if now - last_log >= 1.0:
                dt_log = now - last_log
                fps = frames_in_sec / dt_log
                cpu = proc.cpu_percent(interval=None) / num_cpus
                ram = proc.memory_info().rss / (1024.0 * 1024.0)
                fps_samples.append(fps)
                cpu_samples.append(cpu)
                ram_samples_mb.append(ram)
                writer.writerow(
                    [
                        round(now - t_start, 2),
                        "throttled_2core" if two_cores else "normal",
                        round(fps, 1),
                        round(e2e, 2),
                        round(cpu, 1),
                        round(ram, 1),
                        int(dictation.is_loaded),
                    ]
                )
                frames_in_sec = 0
                last_log = now

            interval = fps_ctrl.target_interval_sec(
                now,
                is_paused=(arbiter.mode == OperatingMode.PAUSED),
            )
            rem = interval - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(min(rem, 0.05))
    finally:
        csv_fh.close()
        landmarker.close()
        proc.cpu_affinity(orig_affinity)
        del vosk_rec
        dictation.maybe_unload(force=True)

    final_ram_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    summary = {
        "duration_sec": round(time.perf_counter() - t_start, 2),
        "restricted_2_cores": two_cores,
        "dim_lighting": dim_lighting,
        "baseline_ram_mb": round(baseline_ram_mb, 1),
        "final_ram_mb": round(final_ram_mb, 1),
        "max_ram_mb": round(max(ram_samples_mb) if ram_samples_mb else final_ram_mb, 1),
        "ram_drift_mb": round(final_ram_mb - baseline_ram_mb, 2),
        "dictation_cycles_completed": cycles_done,
        "dictation_resident_ram_mb": dictation_resident_ram_mb,
        "dictation_unload_deltas_mb": dictation_deltas_mb,
        "avg_fps": round(float(np.mean(fps_samples)), 1) if fps_samples else 0.0,
        "avg_e2e_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "p95_e2e_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "avg_cpu_percent": round(float(np.mean(cpu_samples)), 1) if cpu_samples else 0.0,
        "csv_path": str(csv_path),
    }
    return summary


def math_sin(idx: int) -> float:
    return float(np.sin(idx * 0.2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 Throttled-CPU Stress & Soak Test Runner")
    parser.add_argument("--duration-sec", type=float, default=12.0, help="Duration in seconds (600=10m, 1800=30m)")
    parser.add_argument("--two-cores", action="store_true", default=True, help="Restrict affinity to 2 logical cores")
    parser.add_argument("--all-cores", action="store_true", help="Run on all logical cores")
    parser.add_argument("--dim-lighting", action="store_true", help="Simulate dim lighting to exercise CLAHE")
    parser.add_argument("--dictation-cycles", type=int, default=5, help="Dictation load/unload cycles")
    parser.add_argument("--real-whisper", action="store_true", help="Use real faster-whisper tiny.en model")
    parser.add_argument("--csv", default="logs/phase5_soak.csv", help="Output CSV path")
    args = parser.parse_args()

    summary = run_stress_test(
        duration_sec=args.duration_sec,
        two_cores=not args.all_cores,
        dim_lighting=args.dim_lighting,
        dictation_cycles=args.dictation_cycles,
        csv_path=Path(args.csv),
        real_whisper=args.real_whisper,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
