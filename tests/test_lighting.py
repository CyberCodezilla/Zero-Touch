"""Tests for dim-lighting detection and fast Y-channel CLAHE enhancement."""

from __future__ import annotations

import numpy as np

from handsfree.vision.lighting import LightingEnhancer


def test_bright_frame_skips_clahe() -> None:
    enhancer = LightingEnhancer(dim_luma_threshold=65.0)
    bright = np.full((240, 320, 3), 150, dtype=np.uint8)
    out, status = enhancer.process(bright)
    assert not status.clahe_applied
    assert not status.severely_dark
    assert status.mean_luma > 140.0
    assert out is bright  # Zero-copy fast path


def test_dim_frame_triggers_clahe_and_boosts_contrast() -> None:
    enhancer = LightingEnhancer(dim_luma_threshold=65.0)
    # Create dim structured frame (values 10..35)
    grad = np.linspace(10, 35, 320, dtype=np.uint8)
    dim = np.broadcast_to(grad[None, :, None], (240, 320, 3)).copy()
    out, status = enhancer.process(dim)
    assert status.clahe_applied
    assert out.shape == dim.shape
    assert out.dtype == np.uint8
    assert float(out.std()) > float(dim.std())
