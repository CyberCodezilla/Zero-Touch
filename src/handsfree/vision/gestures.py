"""Timestamped facial and hand gesture detectors with dual-threshold hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from handsfree.config import GestureItemConfig, GesturesConfig, HandConfig
from handsfree.vision.hand_tracker import HandObservation
from handsfree.vision.orientation import CanonicalFaceObservation


GestureChannel = Literal["eye_brow", "mouth", "hand"]


class DetectorState(str, Enum):
    IDLE = "idle"
    PENDING = "pending"
    PENDING_HOLD = "pending"  # Alias kept for backward compatibility
    ACTIVE = "active"
    COOLDOWN = "cooldown"


@dataclass(frozen=True, slots=True)
class GestureEvent:
    gesture_name: str
    action: str
    channel: GestureChannel
    phase: Literal["onset", "trigger", "release", "cancel"]
    timestamp: float
    onset_timestamp: float
    score: float


_GESTURE_CHANNEL_MAP: dict[str, GestureChannel] = {
    "brow_raise": "eye_brow",
    "eyebrow_raise": "eye_brow",
    "left_wink": "eye_brow",
    "right_wink": "eye_brow",
    "both_eyes_closed": "eye_brow",
    "eyes_closed_long": "eye_brow",
    "mouth_open": "mouth",
    "smile": "mouth",
    "mouth_pucker": "mouth",
}


class HysteresisGestureDetector:
    """Single-gesture 4-state hysteresis FSM driven strictly by wall-clock timestamps."""

    def __init__(
        self,
        name: str,
        cfg: GestureItemConfig,
        channel: GestureChannel,
    ) -> None:
        self.name = name
        self.cfg = cfg
        self.channel = channel
        self.state = DetectorState.IDLE
        self._onset_ts: float = 0.0
        self._cooldown_until: float = 0.0

    def reset(self) -> None:
        self.state = DetectorState.IDLE
        self._onset_ts = 0.0
        self._cooldown_until = 0.0

    def update(
        self,
        score: float,
        timestamp: float,
        guard_passed: bool = True,
    ) -> GestureEvent | None:
        if not self.cfg.enabled:
            return None

        ts = float(timestamp)
        val = float(score)

        if self.state == DetectorState.COOLDOWN:
            if ts >= self._cooldown_until and val < self.cfg.off_threshold:
                self.state = DetectorState.IDLE
            else:
                return None

        if self.state == DetectorState.IDLE:
            if guard_passed and val >= self.cfg.on_threshold:
                self._onset_ts = ts
                if self.cfg.hold_ms == 0:
                    self.state = DetectorState.ACTIVE
                    return GestureEvent(
                        gesture_name=self.name,
                        action=self.cfg.action,
                        channel=self.channel,
                        phase="trigger",
                        timestamp=ts,
                        onset_timestamp=self._onset_ts,
                        score=val,
                    )
                self.state = DetectorState.PENDING
                return GestureEvent(
                    gesture_name=self.name,
                    action=self.cfg.action,
                    channel=self.channel,
                    phase="onset",
                    timestamp=ts,
                    onset_timestamp=self._onset_ts,
                    score=val,
                )
            return None

        if self.state == DetectorState.PENDING:
            if (not guard_passed) or (val < self.cfg.off_threshold):
                onset = self._onset_ts
                self.state = DetectorState.IDLE
                return GestureEvent(
                    gesture_name=self.name,
                    action=self.cfg.action,
                    channel=self.channel,
                    phase="cancel",
                    timestamp=ts,
                    onset_timestamp=onset,
                    score=val,
                )
            elapsed_ms = (ts - self._onset_ts) * 1000.0
            if elapsed_ms >= self.cfg.hold_ms:
                self.state = DetectorState.ACTIVE
                return GestureEvent(
                    gesture_name=self.name,
                    action=self.cfg.action,
                    channel=self.channel,
                    phase="trigger",
                    timestamp=ts,
                    onset_timestamp=self._onset_ts,
                    score=val,
                )
            return None

        if self.state == DetectorState.ACTIVE:
            if val < self.cfg.off_threshold:
                onset = self._onset_ts
                self.state = DetectorState.COOLDOWN
                self._cooldown_until = ts + (self.cfg.cooldown_ms / 1000.0)
                return GestureEvent(
                    gesture_name=self.name,
                    action=self.cfg.action,
                    channel=self.channel,
                    phase="release",
                    timestamp=ts,
                    onset_timestamp=onset,
                    score=val,
                )
            return None

        return None


def _combine_scores(values: list[float], mode: str) -> float:
    if not values:
        return 0.0
    if mode == "min":
        return min(values)
    if mode == "max":
        return max(values)
    return sum(values) / len(values)


class FaceGestureEngine:
    """Data-driven evaluator for all configured facial gestures from CanonicalFaceObservation."""

    def __init__(self, cfg: GesturesConfig) -> None:
        self.cfg = cfg
        self.detectors: dict[str, HysteresisGestureDetector] = {}
        for name, item in cfg.items.items():
            channel = self._infer_channel(name, item)
            self.detectors[name] = HysteresisGestureDetector(name=name, cfg=item, channel=channel)

    @staticmethod
    def _infer_channel(name: str, item: GestureItemConfig) -> GestureChannel:
        if name in _GESTURE_CHANNEL_MAP:
            return _GESTURE_CHANNEL_MAP[name]
        if item.vad_gated or any(
            k in b.lower() for b in item.blendshapes for k in ("jaw", "mouth", "smile", "pucker")
        ):
            return "mouth"
        return "eye_brow"

    def reset(self) -> None:
        for det in self.detectors.values():
            det.reset()

    def _extract_signal_and_guard(
        self,
        name: str,
        item: GestureItemConfig,
        obs: CanonicalFaceObservation,
        bmap: dict[str, float],
    ) -> tuple[float, bool]:
        if item.blendshapes:
            vals = [bmap.get(b, 0.0) for b in item.blendshapes]
            score = _combine_scores(vals, item.combine)
            guard = True
            if item.opposing_blendshape:
                opp = bmap.get(item.opposing_blendshape, 0.0)
                asym = item.asymmetry_margin if item.asymmetry_margin > 0 else self.cfg.wink_asymmetry_min
                # FR-2.4: opposite eye remains below T_off and exceeds asymmetry margin
                guard = (opp < item.off_threshold) and ((score - opp) >= asym)
            return score, guard

        if name in {"brow_raise", "eyebrow_raise"}:
            return obs.brow_raise_score, True

        if name == "left_wink":
            asym = obs.user_left_blink - obs.user_right_blink
            guard = (
                obs.user_right_blink < item.off_threshold
                and asym >= self.cfg.wink_asymmetry_min
            )
            return obs.user_left_blink, guard

        if name == "right_wink":
            asym = obs.user_right_blink - obs.user_left_blink
            guard = (
                obs.user_left_blink < item.off_threshold
                and asym >= self.cfg.wink_asymmetry_min
            )
            return obs.user_right_blink, guard

        if name in {"both_eyes_closed", "eyes_closed_long"}:
            return obs.both_eyes_closed_score, True

        if name == "mouth_open":
            return obs.jaw_open, True

        if name == "smile":
            return obs.smile_score, True

        if name == "mouth_pucker":
            return obs.mouth_pucker, True

        return 0.0, False

    def is_neutral(self, obs: CanonicalFaceObservation) -> bool:
        signals = obs.blendshape_map()
        return all(
            self._extract_signal_and_guard(name, item, obs, signals)[0] < item.off_threshold
            for name, item in self.cfg.items.items() if item.enabled
        )

    def process(self, obs: CanonicalFaceObservation) -> list[GestureEvent]:
        bmap = obs.blendshape_map()
        events: list[GestureEvent] = []
        for name, det in self.detectors.items():
            score, guard = self._extract_signal_and_guard(name, det.cfg, obs, bmap)
            ev = det.update(score=score, timestamp=obs.timestamp, guard_passed=guard)
            if ev is not None:
                events.append(ev)
        return events


class HandPinchDetector:
    """Hysteresis pinch detectors for Hand Profile: thumb+index click and thumb+middle drag."""

    def __init__(self, cfg: HandConfig) -> None:
        click_item = GestureItemConfig(
            enabled=True,
            action="left_click",
            on_threshold=1.0 - cfg.pinch_on_threshold,
            off_threshold=1.0 - cfg.pinch_off_threshold,
            hold_ms=cfg.hold_ms,
            cooldown_ms=cfg.cooldown_ms,
            trigger_mode="click",
        )
        drag_item = GestureItemConfig(
            enabled=True,
            action="drag_toggle",
            on_threshold=1.0 - cfg.drag_pinch_on_threshold,
            off_threshold=1.0 - cfg.drag_pinch_off_threshold,
            hold_ms=max(140, cfg.hold_ms + 40),
            cooldown_ms=max(400, cfg.cooldown_ms),
            trigger_mode="toggle",
        )
        self._detector = HysteresisGestureDetector(
            name="hand_pinch",
            cfg=click_item,
            channel="hand",
        )
        self._drag_detector = HysteresisGestureDetector(
            name="hand_middle_pinch",
            cfg=drag_item,
            channel="hand",
        )

    def reset(self) -> None:
        self._detector.reset()
        self._drag_detector.reset()

    def update(self, pinch_distance: float, timestamp: float) -> GestureEvent | None:
        inverted_score = max(0.0, 1.0 - float(pinch_distance))
        return self._detector.update(score=inverted_score, timestamp=timestamp, guard_passed=True)

    def update_all(
        self,
        pinch_distance: float,
        middle_pinch_distance: float,
        timestamp: float,
    ) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        ev_click = self.update(pinch_distance=pinch_distance, timestamp=timestamp)
        if ev_click is not None:
            events.append(ev_click)
        drag_score = max(0.0, 1.0 - float(middle_pinch_distance))
        ev_drag = self._drag_detector.update(score=drag_score, timestamp=timestamp, guard_passed=True)
        if ev_drag is not None:
            events.append(ev_drag)
        return events


class HandGestureEngine:
    """Biomechanical hand gesture FSM.

    Default ``pinch_click`` scheme:
    - Thumb + Index pinch -> left_click (immediate 1st click, quick 2nd click -> OS double click)
    - Thumb + Middle pinch (hold) -> drag_toggle (hold=drag, release=drop)
    - Thumb + Ring pinch -> right_click

    Legacy ``curl_tap`` scheme preserved via ``hand.gesture_scheme: curl_tap``.
    """

    def __init__(self, cfg: HandConfig) -> None:
        self.cfg = cfg
        drag_item = GestureItemConfig(
            enabled=True,
            action="drag_toggle",
            on_threshold=1.0 - cfg.drag_pinch_on_threshold,
            off_threshold=1.0 - cfg.drag_pinch_off_threshold,
            hold_ms=max(80, int(cfg.hold_ms)),
            cooldown_ms=220,
            trigger_mode="hold",
        )
        index_pinch_item = GestureItemConfig(
            enabled=True,
            action="left_click",
            on_threshold=1.0 - cfg.pinch_on_threshold,
            off_threshold=1.0 - cfg.pinch_off_threshold,
            hold_ms=max(20, int(cfg.click_hold_ms)),
            cooldown_ms=min(70, int(cfg.cooldown_ms)),
            trigger_mode="click",
        )
        ring_pinch_item = GestureItemConfig(
            enabled=True,
            action="right_click",
            on_threshold=1.0 - cfg.pinch_on_threshold,
            off_threshold=1.0 - cfg.pinch_off_threshold,
            hold_ms=max(40, int(cfg.click_hold_ms) + 15),
            cooldown_ms=max(320, int(cfg.cooldown_ms)),
            trigger_mode="click",
        )
        right_item = GestureItemConfig(
            enabled=True,
            action="right_click",
            on_threshold=float(cfg.tap_on_threshold),
            off_threshold=float(cfg.tap_off_threshold),
            hold_ms=70,
            cooldown_ms=max(320, int(cfg.cooldown_ms)),
            trigger_mode="click",
        )
        self._pinch_drag = HysteresisGestureDetector(
            name="hand_pinch_drag",
            cfg=drag_item,
            channel="hand",
        )
        self._index_click_pinch = HysteresisGestureDetector(
            name="hand_index_pinch",
            cfg=index_pinch_item,
            channel="hand",
        )
        self._ring_click_pinch = HysteresisGestureDetector(
            name="hand_ring_pinch",
            cfg=ring_pinch_item,
            channel="hand",
        )
        self._middle_click = HysteresisGestureDetector(
            name="hand_middle_tap",
            cfg=right_item,
            channel="hand",
        )
        self._idx_state: str = "UP"  # "UP", "DOWN", "WAIT_RESET"
        self._idx_down_ts: float = 0.0
        self._pending_single_deadline: float | None = None
        self._idx_cooldown_until: float = 0.0
        self._post_drag_lock_until: float = 0.0
        self._last_index_release_ts: float = -1e9
        self._synthetic_double_deadline: float | None = None
        self._synthetic_double_onset: float = 0.0
        self._synthetic_double_score: float = 0.0
        self.last_ambiguous_fingers: tuple[str, ...] = ()
        self.last_cue: str | None = None

    def reset(self) -> None:
        self._pinch_drag.reset()
        self._index_click_pinch.reset()
        self._ring_click_pinch.reset()
        self._middle_click.reset()
        self._idx_state = "UP"
        self._idx_down_ts = 0.0
        self._pending_single_deadline = None
        self._idx_cooldown_until = 0.0
        self._post_drag_lock_until = 0.0
        self._last_index_release_ts = -1e9
        self._synthetic_double_deadline = None
        self.last_ambiguous_fingers = ()
        self.last_cue = None

    @property
    def is_pinching(self) -> bool:
        return self._pinch_drag.state in {DetectorState.PENDING, DetectorState.ACTIVE}

    @staticmethod
    def _cancel_detector(
        det: HysteresisGestureDetector,
        ts: float,
        events: list[GestureEvent],
    ) -> None:
        if det.state != DetectorState.IDLE:
            ev = det.update(score=0.0, timestamp=ts, guard_passed=False)
            if ev is not None:
                events.append(ev)

    def _process_pinch_click(self, obs: HandObservation) -> list[GestureEvent]:
        ts = float(obs.timestamp)
        events: list[GestureEvent] = []
        idx_d = float(obs.pinch_distance)
        mid_d = float(obs.middle_pinch_distance)
        ring_d = float(obs.ring_pinch_distance)

        if not obs.hand_detected or obs.hand_clipped:
            self.last_ambiguous_fingers = ()
            self.last_cue = "clipped_hand" if obs.hand_clipped else None
            # Never extrapolate a clipped/missing fingertip into a new click
            self._cancel_detector(self._index_click_pinch, ts, events)
            self._cancel_detector(self._ring_click_pinch, ts, events)
            self._synthetic_double_deadline = None
            if not self.is_pinching:
                self._cancel_detector(self._pinch_drag, ts, events)
            return events

        # Detect uncertain overlapping pinches before starting clicks or a fresh drag
        near_limit = max(float(self.cfg.pinch_off_threshold), float(self.cfg.drag_pinch_off_threshold)) * 1.1
        finger_dists = sorted(
            (("index", idx_d), ("middle", mid_d), ("ring", ring_d)),
            key=lambda pair: pair[1],
        )
        if (
            not self.is_pinching
            and finger_dists[0][1] <= near_limit
            and finger_dists[1][1] <= near_limit
            and (finger_dists[1][1] - finger_dists[0][1]) < 0.008
        ):
            self.last_ambiguous_fingers = tuple(sorted((finger_dists[0][0], finger_dists[1][0])))
            self.last_cue = "gesture_ambiguity"
            self._cancel_detector(self._pinch_drag, ts, events)
            self._cancel_detector(self._index_click_pinch, ts, events)
            self._cancel_detector(self._ring_click_pinch, ts, events)
            self._synthetic_double_deadline = None
            return events

        self.last_ambiguous_fingers = ()
        self.last_cue = None

        # 1. Thumb + Middle Pinch (Hold) -> Drag -> Release drops cleanly.
        drag_score = max(0.0, 1.0 - mid_d)
        mid_is_active = self.is_pinching
        mid_guard = mid_is_active or ((mid_d < idx_d - 0.003) and (mid_d <= ring_d))
        ev_drag = self._pinch_drag.update(score=drag_score, timestamp=ts, guard_passed=mid_guard)
        if ev_drag is not None:
            events.append(ev_drag)
            if ev_drag.phase in {"release", "cancel"}:
                self._post_drag_lock_until = ts + 0.18

        drag_blocking = (
            self.is_pinching
            or (mid_guard and mid_d < (self.cfg.drag_pinch_off_threshold * 1.15))
            or ts < self._post_drag_lock_until
        )
        if drag_blocking:
            self._cancel_detector(self._index_click_pinch, ts, events)
            self._cancel_detector(self._ring_click_pinch, ts, events)
            self._synthetic_double_deadline = None
            return events

        # 2. Thumb + Index Pinch -> Left Click (quick 2nd pinch -> Double Click).
        min_repinch_sec = min(60, int(self.cfg.cooldown_ms)) / 1000.0
        if (
            self._index_click_pinch.state == DetectorState.COOLDOWN
            and (ts - self._last_index_release_ts) >= min_repinch_sec
        ):
            self._index_click_pinch.reset()
        idx_guard = (idx_d <= mid_d) and (idx_d <= ring_d)
        ev_idx = self._index_click_pinch.update(
            score=max(0.0, 1.0 - idx_d),
            timestamp=ts,
            guard_passed=idx_guard,
        )
        if ev_idx is not None:
            if ev_idx.phase == "release":
                self._last_index_release_ts = ts
            if self.cfg.double_tap_mode == "synthetic_double" and ev_idx.phase == "trigger":
                win_sec = max(0.15, float(self.cfg.double_tap_window_ms) / 1000.0)
                if self._synthetic_double_deadline is not None and ts <= self._synthetic_double_deadline:
                    self._synthetic_double_deadline = None
                    events.append(
                        GestureEvent(
                            gesture_name="hand_index_double_pinch",
                            action="double_click",
                            channel="hand",
                            phase="trigger",
                            timestamp=ts,
                            onset_timestamp=self._synthetic_double_onset,
                            score=ev_idx.score,
                        )
                    )
                else:
                    self._synthetic_double_deadline = ts + win_sec
                    self._synthetic_double_onset = ev_idx.onset_timestamp
                    self._synthetic_double_score = ev_idx.score
            else:
                events.append(ev_idx)

        if (
            self.cfg.double_tap_mode == "synthetic_double"
            and self._synthetic_double_deadline is not None
            and ts >= self._synthetic_double_deadline
        ):
            self._synthetic_double_deadline = None
            events.append(
                GestureEvent(
                    gesture_name="hand_index_pinch",
                    action="left_click",
                    channel="hand",
                    phase="trigger",
                    timestamp=ts,
                    onset_timestamp=self._synthetic_double_onset,
                    score=self._synthetic_double_score,
                )
            )

        # 3. Thumb + Ring Pinch -> Right Click (suppressed while index click is active).
        ring_guard = (
            self._index_click_pinch.state == DetectorState.IDLE
            and ring_d < idx_d - 0.004
            and ring_d < mid_d - 0.004
        )
        ev_ring = self._ring_click_pinch.update(
            score=max(0.0, 1.0 - ring_d),
            timestamp=ts,
            guard_passed=ring_guard,
        )
        if ev_ring is not None:
            events.append(ev_ring)

        return events

    def process(self, obs: HandObservation) -> list[GestureEvent]:
        if self.cfg.gesture_scheme == "pinch_click":
            return self._process_pinch_click(obs)

        ts = float(obs.timestamp)
        events: list[GestureEvent] = []

        # Legacy curl_tap scheme: Thumb + Index pinch hold -> drag_toggle
        pinch_score = max(0.0, 1.0 - float(obs.pinch_distance))
        ev_drag = self._pinch_drag.update(score=pinch_score, timestamp=ts, guard_passed=True)
        if ev_drag is not None:
            events.append(ev_drag)

        pinch_blocking = self.is_pinching or (obs.pinch_distance < (self.cfg.pinch_off_threshold * 1.15))
        if pinch_blocking:
            self._idx_state = "WAIT_RESET"
            self._pending_single_deadline = None
            return events

        idx_curl = float(obs.index_curl_score)
        mid_curl = float(obs.middle_curl_score)

        # 2. Middle-Finger Right-Click (only when middle bends distinctly more than index)
        mid_guard = (mid_curl >= idx_curl + 0.10) and (idx_curl < 0.55)
        ev_right = self._middle_click.update(score=mid_curl, timestamp=ts, guard_passed=mid_guard)
        if ev_right is not None:
            if ev_right.phase == "trigger":
                self._pending_single_deadline = None
            events.append(ev_right)

        # 3. Index Front-Back Single & Double Tap FSM
        on_t = float(self.cfg.tap_on_threshold)
        off_t = float(self.cfg.tap_off_threshold)
        win_sec = max(0.15, float(self.cfg.double_tap_window_ms) / 1000.0)
        idx_guard = (idx_curl >= mid_curl + 0.08) and (mid_curl < 0.55)

        if ts >= self._idx_cooldown_until:
            if self._idx_state == "WAIT_RESET":
                if idx_curl < off_t:
                    self._idx_state = "UP"
            elif self._idx_state == "UP":
                if idx_guard and idx_curl >= on_t:
                    self._idx_state = "DOWN"
                    self._idx_down_ts = ts
            elif self._idx_state == "DOWN":
                if (ts - self._idx_down_ts) > 0.60 or (not idx_guard and idx_curl >= on_t):
                    self._idx_state = "WAIT_RESET"
                    self._pending_single_deadline = None
                elif idx_curl < off_t:
                    self._idx_state = "UP"
                    if self._pending_single_deadline is not None and ts <= self._pending_single_deadline:
                        self._pending_single_deadline = None
                        self._idx_cooldown_until = ts + (self.cfg.cooldown_ms / 1000.0)
                        events.append(
                            GestureEvent(
                                gesture_name="hand_index_double_tap",
                                action="double_click",
                                channel="hand",
                                phase="trigger",
                                timestamp=ts,
                                onset_timestamp=self._idx_down_ts,
                                score=idx_curl,
                            )
                        )
                    else:
                        self._pending_single_deadline = ts + win_sec

        if self._pending_single_deadline is not None and self._idx_state == "UP" and ts >= self._pending_single_deadline:
            self._pending_single_deadline = None
            self._idx_cooldown_until = ts + 0.18
            events.append(
                GestureEvent(
                    gesture_name="hand_index_tap",
                    action="left_click",
                    channel="hand",
                    phase="trigger",
                    timestamp=ts,
                    onset_timestamp=ts - win_sec,
                    score=idx_curl,
                )
            )

        return events
