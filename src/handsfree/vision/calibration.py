"""Sub-60-second per-user facial gesture calibration engine and YAML persistence (FR-2.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from handsfree.config import (
    CalibrationConfig,
    USER_CALIBRATION_PATH,
    save_calibration_yaml,
    save_hand_calibration,
)
from handsfree.vision.hand_tracker import HandObservation
from handsfree.vision.orientation import CanonicalFaceObservation

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CalibrationPrompt:
    step_id: str
    title: str
    instruction: str
    duration_sec: float


def build_calibration_steps(cal_cfg: CalibrationConfig | None = None) -> tuple[CalibrationPrompt, ...]:
    cfg = cal_cfg or CalibrationConfig()
    g_sec = float(cfg.gesture_duration_sec)
    return (
        CalibrationPrompt(
            step_id="neutral",
            title="Neutral Baseline",
            instruction="Relax your face completely and look naturally at the screen.",
            duration_sec=float(cfg.neutral_duration_sec),
        ),
        CalibrationPrompt(
            step_id="brow_raise",
            title="Eyebrow Raise (Left Click)",
            instruction="Raise both eyebrows clearly 2-3 times.",
            duration_sec=g_sec,
        ),
        CalibrationPrompt(
            step_id="right_wink",
            title="Right Wink (Right Click)",
            instruction="Wink your physical RIGHT eye clearly 2-3 times.",
            duration_sec=g_sec,
        ),
        CalibrationPrompt(
            step_id="left_wink",
            title="Left Wink (Double Click)",
            instruction="Wink your physical LEFT eye clearly 2-3 times.",
            duration_sec=g_sec,
        ),
        CalibrationPrompt(
            step_id="mouth_open",
            title="Mouth Open (Drag Toggle)",
            instruction="Open your mouth wide comfortably 2-3 times.",
            duration_sec=g_sec,
        ),
        CalibrationPrompt(
            step_id="smile",
            title="Smile (Scroll Mode)",
            instruction="Give a broad smile 2-3 times.",
            duration_sec=g_sec,
        ),
        CalibrationPrompt(
            step_id="both_eyes_closed",
            title="Deliberate Eye Closure (Pause Toggle)",
            instruction="Close both eyes steadily for ~1.5 seconds.",
            duration_sec=max(g_sec, 2.5),
        ),
    )


DEFAULT_CALIBRATION_STEPS: tuple[CalibrationPrompt, ...] = build_calibration_steps()


@dataclass(slots=True)
class CalibrationReport:
    thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _extract_gesture_score(step_id: str, obs: CanonicalFaceObservation) -> float:
    if step_id in {"brow_raise", "eyebrow_raise"}:
        return obs.brow_raise_score
    if step_id == "right_wink":
        if obs.user_left_blink > 0.45:
            return 0.0
        return obs.user_right_blink
    if step_id == "left_wink":
        if obs.user_right_blink > 0.45:
            return 0.0
        return obs.user_left_blink
    if step_id == "mouth_open":
        return obs.jaw_open
    if step_id == "smile":
        return obs.smile_score
    if step_id in {"both_eyes_closed", "eyes_closed_long"}:
        return obs.both_eyes_closed_score
    return 0.0


def compute_hysteresis_thresholds(
    neutral_scores: Sequence[float],
    active_scores: Sequence[float],
    alpha_on: float = 0.65,
    alpha_off: float = 0.35,
    min_dynamic_range: float = 0.15,
    gesture_name: str = "gesture",
) -> tuple[dict[str, float], str | None]:
    """Compute per-user T_on / T_off via 95th-percentile rest and 90th-percentile peak (FR-2.2)."""
    if neutral_scores:
        b_rest = float(np.percentile(np.asarray(neutral_scores, dtype=np.float64), 95))
    else:
        b_rest = 0.05
    b_rest = max(0.01, min(0.40, b_rest))

    if active_scores:
        b_max_raw = float(np.percentile(np.asarray(active_scores, dtype=np.float64), 90))
    else:
        b_max_raw = b_rest

    raw_span = b_max_raw - b_rest
    warning: str | None = None
    if raw_span < min_dynamic_range:
        warning = (
            f"Low dynamic range for '{gesture_name}' ({raw_span:.3f} < {min_dynamic_range:.2f}): "
            "gesture may be too subtle or lighting too poor; applying safe fallback span."
        )
        logger.warning(warning)

    b_max = max(b_rest + min_dynamic_range, min(0.98, b_max_raw))
    span = b_max - b_rest

    t_on = b_rest + float(alpha_on) * span
    t_off = b_rest + float(alpha_off) * span

    t_on = max(b_rest + 0.08, min(0.90, t_on))
    t_off = max(b_rest + 0.03, min(t_on - 0.05, t_off))

    return (
        {
            "baseline": round(b_rest, 4),
            "peak": round(b_max, 4),
            "on_threshold": round(t_on, 4),
            "off_threshold": round(t_off, 4),
        },
        warning,
    )


class CalibrationEngine:
    """Collects face samples per step and exports calibrated thresholds in under 60 seconds."""

    def __init__(
        self,
        steps: tuple[CalibrationPrompt, ...] | None = None,
        config: CalibrationConfig | None = None,
    ) -> None:
        self.config = config or CalibrationConfig()
        self.steps = steps or build_calibration_steps(self.config)
        self._samples: dict[str, list[CanonicalFaceObservation]] = {s.step_id: [] for s in self.steps}
        self.last_warnings: list[str] = []

    @property
    def total_capture_seconds(self) -> float:
        return sum(s.duration_sec for s in self.steps)

    def add_sample(self, step_id: str, obs: CanonicalFaceObservation) -> None:
        if step_id not in self._samples:
            raise KeyError(f"Unknown calibration step: {step_id!r}")
        self._samples[step_id].append(obs)

    def compute_report(self) -> CalibrationReport:
        neutral_obs = self._samples.get("neutral", [])
        report = CalibrationReport()
        for step in self.steps:
            if step.step_id == "neutral":
                continue
            neutral_scores = [_extract_gesture_score(step.step_id, o) for o in neutral_obs]
            active_scores = [
                _extract_gesture_score(step.step_id, o) for o in self._samples.get(step.step_id, [])
            ]
            vals, warn = compute_hysteresis_thresholds(
                neutral_scores=neutral_scores,
                active_scores=active_scores,
                alpha_on=self.config.alpha_on,
                alpha_off=self.config.alpha_off,
                min_dynamic_range=self.config.min_dynamic_range,
                gesture_name=step.step_id,
            )
            report.thresholds[step.step_id] = vals
            if warn:
                report.warnings.append(warn)
        self.last_warnings = list(report.warnings)
        return report

    def compute_results(self) -> dict[str, dict[str, float]]:
        return self.compute_report().thresholds

    def save(self, output_path: Path = USER_CALIBRATION_PATH) -> tuple[Path, dict[str, dict[str, float]]]:
        report = self.compute_report()
        saved_path = save_calibration_yaml(report.thresholds, output_path=output_path)
        return saved_path, report.thresholds


def _median_and_mad(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return med, mad


@dataclass(frozen=True, slots=True)
class HandDistanceTrialResult:
    """Measured hand distance & open/pinch separation check at preferred seated reach."""

    passed: bool
    open_median_pinch: float
    closed_median_pinch: float
    separation_ratio: float
    median_palm_width_px: float
    clipped_ratio: float
    missing_ratio: float
    recommended_pinch_on: float
    recommended_pinch_off: float
    recommended_action: str  # "ok" | "retry_higher_detail" | "move_closer" | "keep_inside_frame"
    cue: str


class HandDistanceCalibrator:
    """Evaluates open + 3x pinch-reopen separation and palm scale at user's preferred distance."""

    def __init__(
        self,
        *,
        min_palm_width_px: float = 28.0,
        min_separation_ratio: float = 2.1,
        max_clipped_ratio: float = 0.25,
    ) -> None:
        self.min_palm_width_px = float(min_palm_width_px)
        self.min_separation_ratio = float(min_separation_ratio)
        self.max_clipped_ratio = float(max_clipped_ratio)
        self._open_pinches: list[float] = []
        self._closed_pinches: list[float] = []
        self._palm_widths: list[float] = []
        self._total_frames: int = 0
        self._clipped_frames: int = 0
        self._missing_frames: int = 0
        self.retried_higher_detail: bool = False

    def reset(self) -> None:
        self._open_pinches.clear()
        self._closed_pinches.clear()
        self._palm_widths.clear()
        self._total_frames = 0
        self._clipped_frames = 0
        self._missing_frames = 0

    def add_sample(self, phase: str, obs: HandObservation) -> bool:
        """Record one frame tagged `'open'` or `'pinch'`; ignores missing/clipped fingertips."""
        self._total_frames += 1
        if not obs.hand_detected:
            self._missing_frames += 1
            return False
        if obs.hand_clipped:
            self._clipped_frames += 1
            return False
        if obs.palm_width_px > 0.0:
            self._palm_widths.append(float(obs.palm_width_px))
        score = float(obs.pinch_distance)
        if phase == "open":
            self._open_pinches.append(score)
        elif phase == "pinch":
            self._closed_pinches.append(score)
        else:
            raise ValueError(f"Expected phase 'open' or 'pinch', got {phase!r}")
        return True

    def evaluate(self) -> HandDistanceTrialResult:
        total = max(1, self._total_frames)
        clipped_ratio = self._clipped_frames / total
        missing_ratio = self._missing_frames / total
        palm_px = float(np.median(np.asarray(self._palm_widths, dtype=np.float64))) if self._palm_widths else 0.0

        if clipped_ratio > self.max_clipped_ratio:
            return HandDistanceTrialResult(
                passed=False,
                open_median_pinch=0.0,
                closed_median_pinch=0.0,
                separation_ratio=0.0,
                median_palm_width_px=round(palm_px, 1),
                clipped_ratio=round(clipped_ratio, 3),
                missing_ratio=round(missing_ratio, 3),
                recommended_pinch_on=0.048,
                recommended_pinch_off=0.075,
                recommended_action="keep_inside_frame",
                cue="Keep your whole hand inside the preview frame.",
            )

        if len(self._open_pinches) < 3 or len(self._closed_pinches) < 3:
            action = "retry_higher_detail" if not self.retried_higher_detail else "move_closer"
            cue = (
                "Trying clearer camera detail once..."
                if action == "retry_higher_detail"
                else "Move your hand a little closer"
            )
            return HandDistanceTrialResult(
                passed=False,
                open_median_pinch=0.0,
                closed_median_pinch=0.0,
                separation_ratio=0.0,
                median_palm_width_px=round(palm_px, 1),
                clipped_ratio=round(clipped_ratio, 3),
                missing_ratio=round(missing_ratio, 3),
                recommended_pinch_on=0.048,
                recommended_pinch_off=0.075,
                recommended_action=action,
                cue=cue,
            )

        open_med = float(np.median(np.asarray(self._open_pinches, dtype=np.float64)))
        closed_med = float(np.median(np.asarray(self._closed_pinches, dtype=np.float64)))
        sep = open_med / max(1e-4, closed_med)
        too_small = (palm_px > 0.0 and palm_px < self.min_palm_width_px) or sep < self.min_separation_ratio

        if too_small or missing_ratio > 0.35:
            action = "retry_higher_detail" if not self.retried_higher_detail else "move_closer"
            cue = (
                "Trying clearer camera detail once..."
                if action == "retry_higher_detail"
                else "Move your hand a little closer"
            )
            return HandDistanceTrialResult(
                passed=False,
                open_median_pinch=round(open_med, 4),
                closed_median_pinch=round(closed_med, 4),
                separation_ratio=round(sep, 2),
                median_palm_width_px=round(palm_px, 1),
                clipped_ratio=round(clipped_ratio, 3),
                missing_ratio=round(missing_ratio, 3),
                recommended_pinch_on=0.048,
                recommended_pinch_off=0.075,
                recommended_action=action,
                cue=cue,
            )

        gap = max(0.02, open_med - closed_med)
        pinch_on = max(0.025, min(0.09, closed_med + 0.32 * gap))
        pinch_off = max(pinch_on + 0.015, min(0.14, closed_med + 0.62 * gap))
        return HandDistanceTrialResult(
            passed=True,
            open_median_pinch=round(open_med, 4),
            closed_median_pinch=round(closed_med, 4),
            separation_ratio=round(sep, 2),
            median_palm_width_px=round(palm_px, 1),
            clipped_ratio=round(clipped_ratio, 3),
            missing_ratio=round(missing_ratio, 3),
            recommended_pinch_on=round(pinch_on, 4),
            recommended_pinch_off=round(pinch_off, 4),
            recommended_action="ok",
            cue="Comfortable hand distance verified.",
        )


@dataclass(frozen=True, slots=True)
class HandReachStepResult:
    step_id: str
    passed: bool
    median_x: float
    median_y: float
    span_norm: float
    min_required_norm: float
    valid_samples: int
    rejected_clipped: int
    reason: str = ""


@dataclass(frozen=True, slots=True)
class HandReachReport:
    passed: bool
    failed_steps: tuple[str, ...]
    step_results: dict[str, HandReachStepResult]
    reach_left: float
    reach_center_x: float
    reach_right: float
    reach_up: float
    reach_center_y: float
    reach_down: float
    noise_x: float
    noise_y: float
    palm_width_px: float
    frame_width: int
    frame_height: int

    def to_hand_config_patch(self) -> dict[str, float | int | str | None]:
        return {
            "mapping_mode": "calibrated_reach",
            "reach_left": round(self.reach_left, 5),
            "reach_center_x": round(self.reach_center_x, 5),
            "reach_right": round(self.reach_right, 5),
            "reach_up": round(self.reach_up, 5),
            "reach_center_y": round(self.reach_center_y, 5),
            "reach_down": round(self.reach_down, 5),
            "reach_noise_x": round(self.noise_x, 6),
            "reach_noise_y": round(self.noise_y, 6),
            "reach_palm_width_px": round(self.palm_width_px, 1),
            "reach_frame_width": int(self.frame_width),
            "reach_frame_height": int(self.frame_height),
            "reach_aspect_ratio": round(self.frame_width / max(1, self.frame_height), 4),
        }


class HandReachCalibrator:
    """Calibrates comfortable neutral + L/R/U/D palm holds using median + 6*MAD noise floor."""

    STEPS: tuple[str, ...] = ("neutral", "left", "right", "up", "down")

    def __init__(
        self,
        *,
        frame_width: int = 640,
        frame_height: int = 360,
        min_span_px: float = 28.0,
        noise_sigma_mult: float = 6.0,
        min_samples_per_step: int = 5,
    ) -> None:
        self.frame_width = max(1, int(frame_width))
        self.frame_height = max(1, int(frame_height))
        self.min_span_px = float(min_span_px)
        self.noise_sigma_mult = float(noise_sigma_mult)
        self.min_samples_per_step = max(2, int(min_samples_per_step))
        self._samples: dict[str, list[tuple[float, float]]] = {s: [] for s in self.STEPS}
        self._rejected_clipped: dict[str, int] = {s: 0 for s in self.STEPS}
        self._palm_widths: list[float] = []

    def add_sample(self, step_id: str, obs: HandObservation) -> bool:
        if step_id not in self._samples:
            raise KeyError(f"Unknown hand reach step: {step_id!r}")
        if not obs.hand_detected:
            return False
        if obs.hand_clipped:
            self._rejected_clipped[step_id] += 1
            return False
        if obs.frame_width > 0 and obs.frame_height > 0:
            self.frame_width = int(obs.frame_width)
            self.frame_height = int(obs.frame_height)
        if obs.palm_width_px > 0.0:
            self._palm_widths.append(float(obs.palm_width_px))
        self._samples[step_id].append((float(obs.pointer_x), float(obs.pointer_y)))
        return True

    def retry_step(self, step_id: str) -> None:
        """Reset only `step_id` so the user repeats a single failed direction."""
        if step_id not in self._samples:
            raise KeyError(f"Unknown hand reach step: {step_id!r}")
        self._samples[step_id].clear()
        self._rejected_clipped[step_id] = 0

    def evaluate(self) -> HandReachReport:
        neutral_pts = self._samples["neutral"]
        results: dict[str, HandReachStepResult] = {}
        failed: list[str] = []

        if len(neutral_pts) < self.min_samples_per_step:
            cx, cy, mad_x, mad_y = 0.5, 0.5, 0.005, 0.005
            results["neutral"] = HandReachStepResult(
                step_id="neutral",
                passed=False,
                median_x=cx,
                median_y=cy,
                span_norm=0.0,
                min_required_norm=0.0,
                valid_samples=len(neutral_pts),
                rejected_clipped=self._rejected_clipped["neutral"],
                reason="insufficient_neutral_samples",
            )
            failed.append("neutral")
        else:
            cx, mad_x = _median_and_mad([p[0] for p in neutral_pts])
            cy, mad_y = _median_and_mad([p[1] for p in neutral_pts])
            results["neutral"] = HandReachStepResult(
                step_id="neutral",
                passed=True,
                median_x=cx,
                median_y=cy,
                span_norm=0.0,
                min_required_norm=0.0,
                valid_samples=len(neutral_pts),
                rejected_clipped=self._rejected_clipped["neutral"],
            )

        min_req_x = (self.min_span_px / float(self.frame_width)) + (self.noise_sigma_mult * mad_x)
        min_req_y = (self.min_span_px / float(self.frame_height)) + (self.noise_sigma_mult * mad_y)

        edges: dict[str, float] = {"left": cx - 0.16, "right": cx + 0.16, "up": cy - 0.16, "down": cy + 0.16}
        for step_id in ("left", "right", "up", "down"):
            pts = self._samples[step_id]
            is_x = step_id in {"left", "right"}
            min_req = min_req_x if is_x else min_req_y
            if len(pts) < self.min_samples_per_step:
                failed.append(step_id)
                results[step_id] = HandReachStepResult(
                    step_id=step_id,
                    passed=False,
                    median_x=cx,
                    median_y=cy,
                    span_norm=0.0,
                    min_required_norm=round(min_req, 5),
                    valid_samples=len(pts),
                    rejected_clipped=self._rejected_clipped[step_id],
                    reason="insufficient_valid_samples",
                )
                continue

            mx, _ = _median_and_mad([p[0] for p in pts])
            my, _ = _median_and_mad([p[1] for p in pts])
            if step_id == "left":
                span = cx - mx
                edge_val = mx
            elif step_id == "right":
                span = mx - cx
                edge_val = mx
            elif step_id == "up":
                span = cy - my
                edge_val = my
            else:
                span = my - cy
                edge_val = my

            ok = span > min_req and (0.0 <= edge_val <= 1.0)
            if ok:
                edges[step_id] = edge_val
            else:
                failed.append(step_id)
            results[step_id] = HandReachStepResult(
                step_id=step_id,
                passed=ok,
                median_x=round(mx, 5),
                median_y=round(my, 5),
                span_norm=round(span, 5),
                min_required_norm=round(min_req, 5),
                valid_samples=len(pts),
                rejected_clipped=self._rejected_clipped[step_id],
                reason="" if ok else ("wrong_direction" if span <= 0.0 else "span_below_noise_minimum"),
            )

        palm_w = float(np.median(np.asarray(self._palm_widths, dtype=np.float64))) if self._palm_widths else 0.0
        return HandReachReport(
            passed=(len(failed) == 0),
            failed_steps=tuple(failed),
            step_results=results,
            reach_left=edges["left"],
            reach_center_x=cx,
            reach_right=edges["right"],
            reach_up=edges["up"],
            reach_center_y=cy,
            reach_down=edges["down"],
            noise_x=mad_x,
            noise_y=mad_y,
            palm_width_px=palm_w,
            frame_width=self.frame_width,
            frame_height=self.frame_height,
        )

    def save(self, output_path: Path = USER_CALIBRATION_PATH) -> tuple[Path, HandReachReport]:
        report = self.evaluate()
        if not report.passed:
            raise ValueError(f"Cannot save incomplete hand reach calibration; failed steps: {report.failed_steps}")
        saved_path = save_hand_calibration(report.to_hand_config_patch(), output_path=output_path)
        return saved_path, report
