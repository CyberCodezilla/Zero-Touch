"""Tests for OneEuroFilter, CursorRingBuffer 150ms rewind/latch, and HeadPointerMapper."""

from __future__ import annotations

import math
import pytest

from handsfree.config import PointerConfig
from handsfree.platform.windows_dpi import ScreenBounds
from handsfree.vision.face_tracker import HeadPointerMapper
from handsfree.vision.filters import CursorRingBuffer, OneEuroFilter
from tests.conftest import make_face_obs


def test_one_euro_filter_reduces_idle_jitter_and_tracks_step() -> None:
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.04, d_cutoff=1.0)
    t = 0.0
    outputs = []
    # High-frequency micro-jitter around 0.5
    for i in range(40):
        t += 0.033
        noisy = 0.5 + (0.01 if i % 2 == 0 else -0.01)
        outputs.append(flt.filter(noisy, t))

    jitter_span = max(outputs[-15:]) - min(outputs[-15:])
    assert jitter_span < 0.006  # Strong attenuation vs raw 0.02 peak-to-peak

    # Fast step movement to 0.9 should converge quickly thanks to beta
    for _ in range(12):
        t += 0.033
        val = flt.filter(0.9, t)
    assert val > 0.85


def test_cursor_ring_buffer_rewind_and_latch() -> None:
    buf = CursorRingBuffer(buffer_ms=300.0, rewind_ms=150.0)
    # Linear motion: x = 500 + 1000 * t (so 100 px per 100 ms)
    for ms in range(0, 350, 50):
        t = ms / 1000.0
        buf.push(t, 500.0 + 1000.0 * t, 400.0)

    # At t=0.300s (x=800), rewinding 150ms should return t=0.150s -> x=650
    rx, ry = buf.get_rewound_position(0.300, rewind_ms=150.0)
    assert rx == pytest.approx(650.0, abs=1e-6)
    assert ry == pytest.approx(400.0, abs=1e-6)

    # Latch freezes position even as new twitched coordinates arrive
    latched = buf.latch(0.300, rewind_ms=150.0)
    assert latched == pytest.approx((650.0, 400.0))
    assert buf.is_latched
    assert buf.latched_position == pytest.approx((650.0, 400.0))

    buf.unlatch()
    assert not buf.is_latched


def test_head_pointer_deadzone_gain_recenter_and_scroll() -> None:
    cfg = PointerConfig(
        mode="relative",
        min_cutoff=1.5,
        beta=0.05,
        deadzone=0.002,
        sensitivity_x=2000.0,
        sensitivity_y=1500.0,
        scroll_deadzone=0.01,
        scroll_sensitivity=100.0,
        anchor_source="nose_bridge",
    )
    bounds = ScreenBounds(0, 0, 1920, 1080)
    mapper = HeadPointerMapper(cfg, bounds)

    # Initial frame seeds filter
    x0, y0, moved0 = mapper.update(make_face_obs(timestamp=1.0, anchor_x=0.5, anchor_y=0.5))
    assert (x0, y0) == (960, 540)
    assert not moved0

    # Micro-tremor inside deadzone does not move cursor
    x1, y1, moved1 = mapper.update(make_face_obs(timestamp=1.033, anchor_x=0.5005, anchor_y=0.5005))
    assert not moved1
    assert (x1, y1) == (960, 540)

    # Intentional rightward head shift moves cursor right
    x2, y2, moved2 = mapper.update(make_face_obs(timestamp=1.066, anchor_x=0.55, anchor_y=0.5))
    assert moved2
    assert x2 > 960

    # Recenter returns to screen center
    cx, cy = mapper.recenter()
    assert (cx, cy) == (960, 540)

    # Scroll mode maps downward head pitch into negative wheel delta
    mapper.enter_scroll_mode(make_face_obs(timestamp=2.0, anchor_y=0.5))
    ticks = mapper.compute_scroll_ticks(make_face_obs(timestamp=2.05, anchor_y=0.56))
    assert ticks < 0
