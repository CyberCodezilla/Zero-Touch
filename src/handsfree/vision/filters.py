"""One Euro Filter for jitter-free cursor smoothing and timestamped Cursor Latch/Rewind buffer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


def _smoothing_factor(t_e: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * t_e
    return r / (r + 1.0)


def _exponential_smoothing(alpha: float, x: float, prev_x: float) -> float:
    return alpha * x + (1.0 - alpha) * prev_x


class OneEuroFilter:
    """Casiez et al. (2012) 1 Euro low-pass adaptive filter using wall-clock timestamps."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.035,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, timestamp: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = float(value)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return float(value)

        t_e = float(timestamp) - self._t_prev
        if t_e <= 1e-6:
            return self._x_prev

        dx = (float(value) - self._x_prev) / t_e
        alpha_d = _smoothing_factor(t_e, self.d_cutoff)
        dx_hat = _exponential_smoothing(alpha_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = _smoothing_factor(t_e, cutoff)
        x_hat = _exponential_smoothing(alpha, float(value), self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(timestamp)
        return x_hat


class OneEuroFilter2D:
    """Paired 2D One Euro Filter for (x, y) coordinates."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.035,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def configure(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        for f in (self._fx, self._fy):
            f.min_cutoff = float(min_cutoff)
            f.beta = float(beta)
            f.d_cutoff = float(d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        return (self._fx.filter(x, timestamp), self._fy.filter(y, timestamp))


@dataclass(frozen=True, slots=True)
class CursorSample:
    timestamp: float
    x: float
    y: float


class CursorRingBuffer:
    """Rolling timestamped cursor buffer supporting ~150 ms rewind and gesture-onset latching.

    Eliminates facial-muscle jolt when raising eyebrows or winking to click.
    """

    def __init__(self, buffer_ms: float = 300.0, rewind_ms: float = 150.0) -> None:
        self.buffer_sec = max(0.05, float(buffer_ms) / 1000.0)
        self.rewind_sec = max(0.0, float(rewind_ms) / 1000.0)
        self._samples: deque[CursorSample] = deque()
        self._latched_pos: tuple[float, float] | None = None

    @property
    def is_latched(self) -> bool:
        return self._latched_pos is not None

    @property
    def latched_position(self) -> tuple[float, float] | None:
        return self._latched_pos

    def clear(self) -> None:
        self._samples.clear()
        self._latched_pos = None

    def push(self, timestamp: float, x: float, y: float) -> None:
        ts = float(timestamp)
        self._samples.append(CursorSample(ts, float(x), float(y)))
        cutoff = ts - self.buffer_sec
        while len(self._samples) > 1 and self._samples[0].timestamp < cutoff:
            self._samples.popleft()

    def latest(self) -> tuple[float, float] | None:
        if not self._samples:
            return None
        s = self._samples[-1]
        return (s.x, s.y)

    def get_rewound_position(
        self,
        timestamp: float,
        rewind_ms: float | None = None,
    ) -> tuple[float, float] | None:
        """Return interpolated cursor position from `timestamp - rewind_ms`."""
        if not self._samples:
            return None

        rewind = self.rewind_sec if rewind_ms is None else max(0.0, float(rewind_ms) / 1000.0)
        target_ts = float(timestamp) - rewind

        if target_ts <= self._samples[0].timestamp:
            first = self._samples[0]
            return (first.x, first.y)

        if target_ts >= self._samples[-1].timestamp:
            last = self._samples[-1]
            return (last.x, last.y)

        prev_s = self._samples[0]
        for cur_s in self._samples:
            if cur_s.timestamp >= target_ts:
                dt = cur_s.timestamp - prev_s.timestamp
                if dt <= 1e-9:
                    return (cur_s.x, cur_s.y)
                ratio = (target_ts - prev_s.timestamp) / dt
                ix = prev_s.x + ratio * (cur_s.x - prev_s.x)
                iy = prev_s.y + ratio * (cur_s.y - prev_s.y)
                return (ix, iy)
            prev_s = cur_s

        last = self._samples[-1]
        return (last.x, last.y)

    def latch(
        self,
        timestamp: float,
        rewind_ms: float | None = None,
        override_pos: tuple[float, float] | None = None,
    ) -> tuple[float, float] | None:
        """Freeze cursor at its pre-twitch position (or explicit override_pos) so gesture execution stays on-target."""
        if self._latched_pos is not None:
            return self._latched_pos
        if override_pos is not None:
            self._latched_pos = (float(override_pos[0]), float(override_pos[1]))
            return self._latched_pos
        pos = self.get_rewound_position(timestamp, rewind_ms=rewind_ms)
        if pos is not None:
            self._latched_pos = pos
        return pos

    def unlatch(self) -> None:
        self._latched_pos = None
