"""Warnings for texture windows that span fewer than 2 grid points (1.2):
the 2-D-H/3-D widening ConvStratFinder does, and 1-D/2-D-V windows of 3
points or none. Results are unchanged."""

import warnings

import numpy as np
import pytest

from eccopy import eccopy1d, eccopy2d_h, eccopy2d_v, eccopy3d
from eccopy.params import WindowSpec


def _dbz(shape):
    return 20 + np.random.default_rng(0).normal(0, 3, shape)


def _caught(fn, *a, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **kw)
    return out, [x for x in w if "texture" in str(x.message)]


def test_2dv_three_point_window_warns_and_points_here():
    d = _dbz((20, 300))
    _, w = _caught(eccopy2d_v.run, d, np.arange(20) * 0.125, np.arange(300) * 4.877,
                   window=WindowSpec((7, "km")))
    assert len(w) == 1 and "1 point(s) each side" in str(w[0].message)
    assert "window_for_grid(4.88)" in str(w[0].message)
    assert w[0].filename == __file__


def test_2dv_window_under_half_a_step_warns_no_texture():
    d = _dbz((20, 300))
    r, w = _caught(eccopy2d_v.run, d, np.arange(20) * 0.125, np.arange(300) * 4.877,
                   window=WindowSpec((2, "km")))
    assert len(w) == 1 and "no texture" in str(w[0].message)
    assert np.all(np.isnan(r.texture))


@pytest.mark.parametrize("window", [WindowSpec((15, "km")), 1, WindowSpec(1)])
def test_wide_or_pixel_windows_dont_warn(window):
    d = _dbz((20, 300))
    _, w = _caught(eccopy2d_v.run, d, np.arange(20) * 0.125, np.arange(300) * 4.877,
                   window=window)
    assert not w


def test_1d_time_window_warns_without_the_grid_hint():
    _, w = _caught(eccopy1d.run, _dbz(400), np.arange(400) * 60.0,
                   window=WindowSpec((1, "min")))
    assert len(w) == 1 and "60 s" in str(w[0].message)
    assert "window_for_grid" not in str(w[0].message)


def test_2dv_varying_kernel_warns_at_the_coarsest_spacing():
    d = _dbz((10, 200))
    x = np.cumsum(np.r_[0, np.where(np.arange(199) < 100, 1.0, 5.0)])
    _, w = _caught(eccopy2d_v.run, d, np.arange(10) * 0.1, x, window=WindowSpec((7, "km")),
                   kernel_mode="varying")
    assert len(w) == 1 and "coarsest" in str(w[0].message)


def test_2dh_and_3d_widening_warns_with_the_radius_used():
    d = _dbz((40, 60))
    plain, w = _caught(eccopy2d_h.run, d, coords_y=np.arange(40) * 4.9,
                       coords_x=np.arange(60) * 4.9, window=7.0)
    assert len(w) == 1 and "widens it to 7.7 km" in str(w[0].message)
    assert w[0].filename == __file__
    _, w = _caught(eccopy2d_h.run, d, coords_y=np.arange(40) * 1.0,
                   coords_x=np.arange(60) * 1.0, window=7.0)
    assert not w
    vol = np.stack([d] * 4)
    _, w = _caught(eccopy3d.run, vol, np.arange(4) * 1.0, np.arange(40) * 4.9,
                   np.arange(60) * 4.9, window=7.0)
    assert len(w) == 1
    _, w = _caught(eccopy3d.prepare_grid, np.arange(40) * 4.9, np.arange(60) * 4.9,
                   window=WindowSpec((7, "km")))
    assert len(w) == 1 and w[0].filename == __file__


def test_the_warning_changes_no_result():
    d = _dbz((40, 60))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = eccopy2d_h.run(d, coords_y=np.arange(40) * 4.9, coords_x=np.arange(60) * 4.9,
                           window=7.0)
    b = eccopy2d_h.run(d, coords_y=np.arange(40) * 4.9, coords_x=np.arange(60) * 4.9,
                       window=7.7)
    assert np.array_equal(a.echo_type, b.echo_type, equal_nan=True)
