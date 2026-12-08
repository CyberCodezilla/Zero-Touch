"""Per-stage timing, FPS, CPU %, RAM MB telemetry and Phase 1 CSV metrics logger."""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import psutil


_WALL_MONO_OFFSET_MS = (time.time() - time.perf_counter()) * 1000.0


def aligned_clock_ms(now_mono: float | None = None) -> tuple[float, float]:
    """Return clock-aligned (monotonic_ms, wall_utc_ms) without jitter between calls."""
    mono_sec = time.perf_counter() if now_mono is None else float(now_mono)
    mono_ms = mono_sec * 1000.0
    return (round(mono_ms, 3), round(mono_ms + _WALL_MONO_OFFSET_MS, 3))


@dataclass(frozen=True, slots=True)
class PipelineEventRecord:
    """Bounded structured pipeline event with no raw transcripts, audio, or frames."""

    stage: str
    ts_mono_ms: float
    ts_wall_ms: float
    generation: int = 0
    utterance_id: str | None = None
    latency_ms: float | None = None
    outcome: str = ""
    device_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "ts_mono_ms": self.ts_mono_ms,
            "ts_wall_ms": self.ts_wall_ms,
            "generation": self.generation,
            "utterance_id": self.utterance_id,
            "latency_ms": self.latency_ms,
            "outcome": self.outcome,
            "device_id": self.device_id,
        }


PHASE1_CSV_HEADERS = [
    "timestamp_ms",
    "fps_effective",
    "capture_ms",
    "inference_ms",
    "filter_and_map_ms",
    "inject_ms",
    "end_to_end_latency_ms",
    "cpu_percent",
    "ram_mb",
]


@dataclass(slots=True)
class TelemetrySnapshot:
    timestamp: float
    fps: float
    capture_ms: float
    inference_ms: float
    filter_ms: float
    injection_ms: float
    end_to_end_ms: float
    cpu_percent: float
    ram_mb: float
    idle_throttled: bool


class TelemetryTracker:
    """Rolling-window stage timer writing lightweight 1 Hz CSV rows without per-frame disk I/O."""

    def __init__(
        self,
        window_size: int = 60,
        log_path: Path | None = None,
        log_interval_sec: float = 1.0,
        event_log_path: Path | None = None,
        event_buffer_size: int = 400,
    ) -> None:
        self._lock = threading.Lock()
        self._capture_ms: deque[float] = deque(maxlen=window_size)
        self._inference_ms: deque[float] = deque(maxlen=window_size)
        self._filter_ms: deque[float] = deque(maxlen=window_size)
        self._injection_ms: deque[float] = deque(maxlen=window_size)
        self._e2e_ms: deque[float] = deque(maxlen=window_size)
        self._frame_times: deque[float] = deque(maxlen=window_size)
        self._events: deque[PipelineEventRecord] = deque(maxlen=max(32, int(event_buffer_size)))
        self._event_log_path = event_log_path
        self._process = psutil.Process(os.getpid())
        self._process.cpu_percent(interval=None)
        self._last_cpu_check = time.perf_counter()
        self._cached_cpu = 0.0
        self._cached_ram = self._process.memory_info().rss / (1024.0 * 1024.0)
        self._idle_throttled = False

        self._log_path = log_path
        self._log_interval_sec = max(0.1, float(log_interval_sec))
        self._last_csv_write: float | None = None
        self._csv_initialized = False
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_csv()

    def _init_csv(self) -> None:
        if self._log_path is None:
            return
        write_header = not self._log_path.exists() or self._log_path.stat().st_size == 0
        if write_header:
            with self._log_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(PHASE1_CSV_HEADERS)
        self._csv_initialized = True

    def record_frame(
        self,
        capture_ms: float = 0.0,
        inference_ms: float = 0.0,
        filter_ms: float = 0.0,
        injection_ms: float = 0.0,
        end_to_end_ms: float = 0.0,
        idle_throttled: bool = False,
        now: float | None = None,
    ) -> None:
        ts = time.perf_counter() if now is None else float(now)
        should_flush = False
        with self._lock:
            self._capture_ms.append(capture_ms)
            self._inference_ms.append(inference_ms)
            self._filter_ms.append(filter_ms)
            self._injection_ms.append(injection_ms)
            self._e2e_ms.append(end_to_end_ms)
            self._frame_times.append(ts)
            self._idle_throttled = idle_throttled
            if self._log_path is not None:
                if self._last_csv_write is None:
                    self._last_csv_write = ts
                elif (ts - self._last_csv_write) >= self._log_interval_sec:
                    self._last_csv_write = ts
                    should_flush = True

        if should_flush:
            snap = self._compute_snapshot(ts)
            self._append_csv_row(snap)

    def _compute_snapshot(self, now: float) -> TelemetrySnapshot:
        with self._lock:
            if now - self._last_cpu_check >= 0.4:
                num_cpus = max(1, psutil.cpu_count(logical=True) or 1)
                raw_cpu = self._process.cpu_percent(interval=None)
                self._cached_cpu = raw_cpu / num_cpus
                self._cached_ram = self._process.memory_info().rss / (1024.0 * 1024.0)
                self._last_cpu_check = now

            fps = 0.0
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                if span > 0:
                    fps = (len(self._frame_times) - 1) / span

            def _avg(buf: deque[float]) -> float:
                return sum(buf) / len(buf) if buf else 0.0

            return TelemetrySnapshot(
                timestamp=now,
                fps=round(fps, 2),
                capture_ms=round(_avg(self._capture_ms), 2),
                inference_ms=round(_avg(self._inference_ms), 2),
                filter_ms=round(_avg(self._filter_ms), 3),
                injection_ms=round(_avg(self._injection_ms), 3),
                end_to_end_ms=round(_avg(self._e2e_ms), 2),
                cpu_percent=round(self._cached_cpu, 1),
                ram_mb=round(self._cached_ram, 1),
                idle_throttled=self._idle_throttled,
            )

    def _append_csv_row(self, snap: TelemetrySnapshot) -> None:
        if self._log_path is None:
            return
        try:
            if not self._csv_initialized:
                self._init_csv()
            with self._log_path.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    [
                        int(round(snap.timestamp * 1000.0)),
                        snap.fps,
                        snap.capture_ms,
                        snap.inference_ms,
                        snap.filter_ms,
                        snap.injection_ms,
                        snap.end_to_end_ms,
                        snap.cpu_percent,
                        snap.ram_mb,
                    ]
                )
        except Exception:
            pass

    def snapshot(self) -> TelemetrySnapshot:
        return self._compute_snapshot(time.perf_counter())

    def record_event(
        self,
        stage: str,
        *,
        generation: int = 0,
        utterance_id: str | None = None,
        latency_ms: float | None = None,
        outcome: str = "",
        device_id: str | None = None,
        now: float | None = None,
    ) -> PipelineEventRecord:
        mono_ms, wall_ms = aligned_clock_ms(now)
        rec = PipelineEventRecord(
            stage=str(stage),
            ts_mono_ms=mono_ms,
            ts_wall_ms=wall_ms,
            generation=int(generation),
            utterance_id=str(utterance_id) if utterance_id else None,
            latency_ms=round(float(latency_ms), 2) if latency_ms is not None else None,
            outcome=str(outcome),
            device_id=str(device_id) if device_id else None,
        )
        with self._lock:
            self._events.append(rec)
            log_path = self._event_log_path
        if log_path is not None:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec.to_dict(), ensure_ascii=True) + "\n")
            except Exception:
                pass
        return rec

    def recent_events(self, limit: int = 100) -> list[PipelineEventRecord]:
        with self._lock:
            if limit <= 0:
                return []
            return list(self._events)[-limit:]

    def event_summary(self) -> dict[str, dict[str, float]]:
        with self._lock:
            events = list(self._events)
        grouped: dict[str, list[float]] = {}
        counts: dict[str, int] = {}
        for ev in events:
            counts[ev.stage] = counts.get(ev.stage, 0) + 1
            if ev.latency_ms is not None:
                grouped.setdefault(ev.stage, []).append(ev.latency_ms)
        summary: dict[str, dict[str, float]] = {}
        for stage, count in counts.items():
            lats = grouped.get(stage, [])
            if lats:
                arr = np.asarray(lats, dtype=np.float64)
                summary[stage] = {
                    "count": float(count),
                    "avg_latency_ms": round(float(np.mean(arr)), 2),
                    "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
                }
            else:
                summary[stage] = {"count": float(count), "avg_latency_ms": 0.0, "p95_latency_ms": 0.0}
        return summary


def summarize_phase1_csv(csv_path: Path) -> dict[str, dict[str, float]]:
    """Compute average and 95th-percentile metrics from `logs/phase1_metrics.csv` (Exit Test 1)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {csv_path}")

    cols: dict[str, list[float]] = {k: [] for k in PHASE1_CSV_HEADERS if k != "timestamp_ms"}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            for k in cols:
                if k in row and row[k] != "":
                    cols[k].append(float(row[k]))

    summary: dict[str, dict[str, float]] = {}
    for k, vals in cols.items():
        if not vals:
            summary[k] = {"avg": 0.0, "p95": 0.0, "samples": 0}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            summary[k] = {
                "avg": round(float(np.mean(arr)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
                "samples": int(len(arr)),
            }
    return summary
