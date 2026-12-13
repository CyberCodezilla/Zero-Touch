"""Phase 1 & Phase 5 Hardware Benchmark Suite for low-end Windows CPUs."""

from __future__ import annotations

import argparse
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

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.audio.commands import build_grammar_phrases, VoskClosedGrammarRecognizer
from handsfree.audio.vad import SileroVadONNX, VadGate
from handsfree.config import load_config
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.vision.face_tracker import HeadPointerMapper
from handsfree.vision.filters import CursorRingBuffer
from handsfree.vision.gestures import FaceGestureEngine
from handsfree.vision.lighting import LightingEnhancer
from handsfree.vision.orientation import normalize_face_observation


def _bench_stage(
    num_frames: int,
    dim_mode: bool,
    restrict_two_cores: bool,
    with_voice_loaded: bool,
    pace_fps: float | None = None,
) -> dict[str, object]:
    proc = psutil.Process(os.getpid())
    orig_affinity = proc.cpu_affinity()
    if restrict_two_cores and len(orig_affinity) >= 2:
        proc.cpu_affinity(orig_affinity[:2])

    cfg = load_config("default")
    face_model = Path(cfg.models.face_landmarker)
    vad_model = Path(cfg.models.silero_vad)
    vosk_dir = Path(cfg.models.vosk_en_us)

    opts = vision.FaceLandmarkerOptions(
        base_options=core.base_options.BaseOptions(model_asset_path=str(face_model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=2,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)
    enhancer = LightingEnhancer(
        dim_luma_threshold=cfg.camera.dim_luma_threshold,
        clahe_clip_limit=cfg.camera.clahe_clip_limit,
    )
    mapper = HeadPointerMapper(cfg.pointer, ScreenBounds(0, 0, 1920, 1080))
    gestures = FaceGestureEngine(cfg.gestures)
    buf = CursorRingBuffer()

    vad_gate = None
    if vad_model.exists():
        vad_gate = VadGate(SileroVadONNX(vad_model, sample_rate=16000))
    vosk_rec = None
    if with_voice_loaded and vosk_dir.exists():
        vosk_rec = VoskClosedGrammarRecognizer(vosk_dir, phrases=build_grammar_phrases(cfg.audio))

    # Synthetic 640x480 textured frame (dim or bright)
    base_val = 30 if dim_mode else 140
    rng = np.random.default_rng(7)
    frame = np.clip(
        rng.normal(base_val, 15, size=(480, 640, 3)),
        0,
        255,
    ).astype(np.uint8)
    audio_chunk = np.zeros(512, dtype=np.float32)

    # Warmup
    landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    proc.cpu_percent(interval=None)

    stage_lighting_ms: list[float] = []
    stage_mp_ms: list[float] = []
    stage_filter_ms: list[float] = []
    stage_vad_ms: list[float] = []

    t_start = time.perf_counter()
    try:
        for i in range(num_frames):
            ts = time.monotonic()
            t0 = time.perf_counter()
            enhanced, _ = enhancer.process(frame)
            rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
            t1 = time.perf_counter()
            landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            t2 = time.perf_counter()

            obs = normalize_face_observation(
                timestamp=ts,
                blendshapes={"browInnerUp": 0.05},
                raw_anchor_x=0.5 + 0.001 * (i % 5),
                raw_anchor_y=0.5,
                image_is_mirrored=True,
            )
            px, py, _ = mapper.update(obs)
            buf.push(ts, px, py)
            gestures.process(obs)
            t3 = time.perf_counter()

            if vad_gate is not None:
                vad_gate.process_chunk(audio_chunk, timestamp=ts)
            t4 = time.perf_counter()

            stage_lighting_ms.append((t1 - t0) * 1000.0)
            stage_mp_ms.append((t2 - t1) * 1000.0)
            stage_filter_ms.append((t3 - t2) * 1000.0)
            stage_vad_ms.append((t4 - t3) * 1000.0)

            if pace_fps is not None and pace_fps > 0:
                target_dt = 1.0 / pace_fps
                rem = target_dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

        total_sec = time.perf_counter() - t_start
        num_cpus = max(1, psutil.cpu_count(logical=True) or 1)
        cpu_pct = proc.cpu_percent(interval=None) / num_cpus
        ram_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    finally:
        landmarker.close()
        proc.cpu_affinity(orig_affinity)
        del vosk_rec

    fps = num_frames / total_sec
    avg_total_ms = (total_sec / num_frames) * 1000.0
    return {
        "dim_lighting_clahe": dim_mode,
        "restricted_2_logical_cores": restrict_two_cores,
        "vosk_loaded": with_voice_loaded,
        "frames": num_frames,
        "fps": round(fps, 1),
        "avg_lighting_and_cvt_ms": round(float(np.mean(stage_lighting_ms)), 2),
        "avg_mediapipe_ms": round(float(np.mean(stage_mp_ms)), 2),
        "avg_filter_gesture_ms": round(float(np.mean(stage_filter_ms)), 3),
        "avg_silero_vad_ms": round(float(np.mean(stage_vad_ms)), 3),
        "avg_frame_total_ms": round(avg_total_ms, 2),
        "cpu_percent_system": round(cpu_pct, 1),
        "ram_rss_mb": round(ram_mb, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Hands-Free Desktop hardware benchmarks.")
    parser.add_argument("--frames", type=int, default=60, help="Frames per scenario")
    parser.add_argument("--output", type=Path, default=Path("logs/benchmark_results.json"))
    args = parser.parse_args()

    results = {
        "cpu_model": f"{psutil.cpu_count(logical=False)} physical / {psutil.cpu_count(logical=True)} logical cores",
        "phase1_paced_30fps_no_voice": _bench_stage(30, dim_mode=False, restrict_two_cores=False, with_voice_loaded=False, pace_fps=30.0),
        "unpaced_bright_all_cores": _bench_stage(args.frames, dim_mode=False, restrict_two_cores=False, with_voice_loaded=True),
        "paced_30fps_active_all_cores": _bench_stage(30, dim_mode=False, restrict_two_cores=False, with_voice_loaded=True, pace_fps=30.0),
        "paced_10fps_idle_2_cores_dim": _bench_stage(15, dim_mode=True, restrict_two_cores=True, with_voice_loaded=True, pace_fps=10.0),
        "unpaced_throttled_2_cores_dim_clahe": _bench_stage(args.frames, dim_mode=True, restrict_two_cores=True, with_voice_loaded=True),
    }

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
