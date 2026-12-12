"""Gap filling before the 1-D texture (1.2): f_reflTexture.m's linear fill
(default), the ECCO-V paper's nearest fill, and none (valid points only,
as the 3-D paper)."""

import numpy as np
import pytest

from eccopy import eccopy1d, eccopy2d_v
from eccopy.core.texture import (_fillnearest_rows_inplace, refl_texture_1d,
                                 refl_texture_1d_with_fit, vel_texture_1d)
from eccopy.params import TextureParams, WindowSpec, run_kwargs_from_config

from ._reference_impls.texture_fill_reference import (nearest_fill_reference,
                                                      texture_valid_reference)


def _gappy(seed, n=300, nrows=4):
    rng = np.random.default_rng(seed)
    d = 30 + 8 * np.sin(np.arange(n) / 7.0)[None, :] + rng.normal(0, 3, (nrows, n))
    for _ in range(12):
        a = int(rng.integers(0, n - 5))
        d[int(rng.integers(0, nrows)), a:a + int(rng.integers(1, 15))] = np.nan
    return d


@pytest.mark.parametrize("seed", range(10))
def test_nearest_fill_matches_the_reference(seed):
    d = _gappy(seed)
    d[0, :5] = np.nan                       # missing at the very start
    got = d.copy()
    _fillnearest_rows_inplace(got)
    for i in range(d.shape[0]):
        assert np.array_equal(got[i], nearest_fill_reference(d[i]), equal_nan=True)


def test_nearest_fill_takes_the_earlier_value_on_a_tie():
    row = np.array([[1.0, np.nan, 3.0, np.nan, np.nan, 7.0]])
    _fillnearest_rows_inplace(row)
    assert row.tolist() == [[1.0, 1.0, 3.0, 3.0, 7.0, 7.0]]


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("r", [1, 2, 4, 7])
@pytest.mark.parametrize("fracs", [(0.25, 0.67), (0.5, 0.9), (0.0, 0.0)])
def test_valid_points_texture_matches_the_reference(seed, r, fracs):
    d = _gappy(seed)
    got = refl_texture_1d(d, r, dbz_base=-5.0, fill="none", min_frac_texture=fracs[0],
                          min_frac_fit=fracs[1])
    for i in range(d.shape[0]):
        want = texture_valid_reference(d[i], r, -5.0, *fracs)
        assert np.array_equal(np.isnan(got[i]), np.isnan(want))
        ok = ~np.isnan(want)
        # Texture is the fourth root of a variance: compare the variances,
        # since where a fit through two points leaves none, the rounding of
        # the closed-form fit (~1e-9) shows as texture up to ~0.006.
        assert np.allclose(got[i][ok] ** 4, want[ok] ** 4, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("r", [1, 3, 6])
def test_none_equals_linear_where_nothing_is_missing(r):
    d = 30 + np.random.default_rng(r).normal(0, 6, (5, 200))
    lin = refl_texture_1d(d, r)
    none = refl_texture_1d(d, r, fill="none")
    assert np.array_equal(lin[:, r:-r], none[:, r:-r])     # bit for bit inside
    assert not np.array_equal(lin[:, :r], none[:, :r])      # the ends differ


def test_a_ramp_beside_a_gap_has_no_texture_with_none():
    ramp = np.linspace(10, 50, 60)[None, :].copy()
    ramp[0, 25:31] = np.nan
    tex = refl_texture_1d(ramp, 4, fill="none")
    # Wherever at least 6 of the 9 points are valid (min_frac_fit 0.67),
    # the line is fitted over them and a ramp leaves no texture (within
    # rounding); with fewer, nothing is removed, as in ConvStratFinder.
    valid = np.convolve(np.isfinite(ramp[0]).astype(int), np.ones(9, int), "same")
    fitted = np.isfinite(tex[0]) & (valid >= 6)
    assert fitted.sum() > 40 and np.max(tex[0][fitted]) < 0.02
    assert np.nanmax(tex[0][np.isfinite(tex[0]) & (valid < 6)]) > 1.0
    # Nearest fill puts a step in the gap, which the ramp's texture shows.
    assert np.nanmax(refl_texture_1d(ramp, 4, fill="nearest")[0][20:36]) > 1.0


def test_with_fit_matches_texture_for_every_fill():
    d = _gappy(3)
    for fill in ("linear", "nearest", "none"):
        t, fitted, detr = refl_texture_1d_with_fit(d, 3, fill=fill)
        assert np.array_equal(t, refl_texture_1d(d, 3, fill=fill), equal_nan=True)
        assert np.isfinite(fitted).any() and np.isfinite(detr).any()


def test_fill_is_a_texture_parameter_used_by_run():
    d = _gappy(5, n=400, nrows=30)
    z, x = np.arange(30) * 0.25, np.arange(400) * 0.5
    out = {}
    for fill in ("linear", "nearest", "none"):
        r = eccopy2d_v.run(d, z, x, window=WindowSpec((3, "km")),
                           texture_params=TextureParams(fill=fill))
        out[fill] = r
        assert r.config["texture_params"]["fill"] == fill
    assert np.array_equal(out["linear"].texture,
                          eccopy2d_v.run(d, z, x, window=WindowSpec((3, "km"))).texture,
                          equal_nan=True)
    assert not np.array_equal(out["linear"].texture, out["nearest"].texture, equal_nan=True)
    assert not np.array_equal(out["linear"].texture, out["none"].texture, equal_nan=True)
    again = eccopy2d_v.run(d, z, x, **run_kwargs_from_config(out["none"].config))
    assert np.array_equal(again.echo_type, out["none"].echo_type, equal_nan=True)
    inter = eccopy2d_v.run(d, z, x, window=WindowSpec((3, "km")), return_intermediates=True,
                           texture_params=TextureParams(fill="none"))
    assert np.array_equal(inter.texture, out["none"].texture, equal_nan=True)


def test_eccopy1d_and_velocity_texture_take_the_fill():
    d = _gappy(6, n=500, nrows=1)[0]
    t = np.arange(500) * 10.0
    a = eccopy1d.run(d, t, window=WindowSpec((60, "s")))
    b = eccopy1d.run(d, t, window=WindowSpec((60, "s")), texture_params=TextureParams(fill="none"))
    assert not np.array_equal(a.texture, b.texture, equal_nan=True)
    vel = _gappy(7, n=300, nrows=20) - 30
    lin = vel_texture_1d(vel, 4, vel_base=-20.0)
    none = vel_texture_1d(vel, 4, vel_base=-20.0, fill="none")
    assert not np.array_equal(lin, none, equal_nan=True)


def test_texture_params_reject_an_unknown_fill():
    with pytest.raises(ValueError, match="fill"):
        TextureParams(fill="cubic")
