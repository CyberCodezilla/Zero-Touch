"""Dim-lighting periodic luminance check and fast Y-channel CLAHE enhancement (FR-5.2)."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class LightingStatus:
    mean_luma: float
    clahe_applied: bool
    severely_dark: bool  # True when L_mean < critical_dark_threshold (35)


class LightingEnhancer:
    """Checks brightness periodically (every N frames) and applies Y-CLAHE only when dim."""

    def __init__(
        self,
        dim_luma_threshold: float = 65.0,
        severe_dark_threshold: float = 35.0,
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: int = 8,
        check_interval_frames: int = 15,
        auto_clahe_enabled: bool = True,
    ) -> None:
        self.dim_luma_threshold = float(dim_luma_threshold)
        self.severe_dark_threshold = float(severe_dark_threshold)
        self.check_interval_frames = max(1, int(check_interval_frames))
        self.auto_clahe_enabled = bool(auto_clahe_enabled)
        grid = max(2, int(clahe_grid_size))
        self._clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip_limit),
            tileGridSize=(grid, grid),
        )
        self._frame_counter: int = 0
        self._cached_luma: float = 128.0
        self._cached_dim: bool = False
        self._cached_severe: bool = False

    def process(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, LightingStatus]:
        """Measure luminance every `check_interval_frames` and apply Y-CLAHE if dim."""
        if bgr_frame.size == 0:
            return bgr_frame, LightingStatus(0.0, False, True)

        if (self._frame_counter % self.check_interval_frames) == 0:
            sub = bgr_frame[::4, ::4]
            mean_luma = float(
                np.mean(0.114 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.299 * sub[:, :, 2])
            )
            self._cached_luma = mean_luma
            self._cached_dim = mean_luma < self.dim_luma_threshold
            self._cached_severe = mean_luma < self.severe_dark_threshold

        self._frame_counter += 1

        if (not self.auto_clahe_enabled) or (not self._cached_dim):
            return bgr_frame, LightingStatus(self._cached_luma, False, self._cached_severe)

        ycrcb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YCrCb)
        y_chan, cr_chan, cb_chan = cv2.split(ycrcb)
        y_eq = self._clahe.apply(y_chan)
        merged = cv2.merge((y_eq, cr_chan, cb_chan))
        enhanced = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
        return enhanced, LightingStatus(self._cached_luma, True, self._cached_severe)
