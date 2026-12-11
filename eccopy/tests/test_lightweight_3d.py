"""
Tests for EccoPy 1.2's lighter eccopy3d.

Default behaviour must be unchanged, bit for bit, against frozen copies of
the 1.1.0 code (tests/_reference_impls/clumping_3d_v1_1_0.py):
  - cell spacing from 1-D axis spacing instead of a full (Z, Y, X) array;
  - sub-clumps labelled within their own columns; region growing in Numba;
  - clump indices as int32; set_echo_type_3d's second pass per level;
  - float32 reflectivity and (Z,) height/temperature profiles used as is.

Opt-in dtype=np.float32 changes only the rounding of stored values, and
return_texture=False only drops texture.
"""

import numpy as np
import pytest

from eccopy import eccopy3d
from eccopy.core.classification import set_echo_type_3d
from eccopy.core.convectivity import texture_to_convectivity_linear
from eccopy.core.texture import refl_texture_2d
from eccopy.eccopy3d.clumping import _grow_regions, find_clumps_3d
from eccopy.params import ClassificationParams, VerticalParams, WindowSpec

from ._reference_impls.clumping_3d_v1_1_0 import (
    _grow_regions as _grow_regions_v1_1_0,
    find_clumps_3d_v1_1_0,
    set_echo_type_3d_v1_1_0,
)


def _same(a, b):
    return np.array_equal(np.asarray(a, dtype=np.float64),
                          np.asarray(b, dtype=np.float64), equal_nan=True)


def _volume(seed, nz=12, ny=70, nx=90, n_cells=7):
    """Random volume of rain with convective cells, float32 like MRMS."""
    rng = np.random.default_rng(seed)
    z = np.r_[np.arange(0.5, 3.01, 0.5), np.arange(4.0, 4.0 + nz - 6, 1.0)][:nz]
    yy, xx = np.mgrid[0:ny, 0:nx]
    base = 22 + 6 * np.sin(yy / 9.0) * np.cos(xx / 13.0)
    cells = np.zeros((ny, nx))
    for _ in range(n_cells):
        cy, cx = rng.uniform(0, ny), rng.uniform(0, nx)
        r = rng.uniform(2, 6)
        cells = np.maximum(cells, rng.uniform(15, 28) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
    top = 5 + cells / 3
    dbz = np.empty((nz, ny, nx), np.float32)
    for k, h in enumerate(z):
        v = base + cells - 2.5 * np.maximum(h - 4.5, 0) + rng.normal(0, 1.5, (ny, nx))
        v[h > top] = np.nan
        v[(base + cells) < 18] = np.nan
        dbz[k] = v
    return dbz, z


def _sp3d(z, ny, nx, dy=1.0, dx=1.0):
    """The full spacing array eccopy3d 1.1.0 built (centred dz)."""
    nz = z.size
    dz = np.empty(nz)
    dz[0] = z[1] - z[0]
    dz[-1] = z[-1] - z[-2]
    dz[1:-1] = (z[2:] - z[:-2]) / 2.0
    dz = np.abs(dz)
    spz = np.broadcast_to(dz[:, None, None], (nz, ny, nx)).copy()
    spy = np.full((nz, ny, nx), dy)
    spx = np.full((nz, ny, nx), dx)
    return np.cbrt(spz * spy * spx), dz


def _clumps_equal(a, b):
    assert len(a) == len(b)
    for ca, cb in zip(a, b):
        for k in ("volume_km3", "vert_extent_km", "n_pts_total",
                  "n_pts_shallow", "n_pts_mid", "n_pts_deep"):
            assert ca[k] == cb[k], k
        for ia, ib in zip(ca["index"], cb["index"]):
            assert np.array_equal(ia, ib)


@pytest.mark.parametrize("seed", range(40))
def test_grow_regions_matches_v1_1_0(seed):
    """The Numba queue reproduces 1.1's np.roll sweeps exactly, including
    which neighbour wins a tie (integer-valued composites force ties)."""
    rng = np.random.default_rng(seed)
    ny, nx = rng.integers(5, 40, 2)
    footprint = rng.random((ny, nx)) < rng.uniform(0.5, 1.0)
    values = rng.integers(0, 4, (ny, nx)).astype(float) if seed % 2 else rng.random((ny, nx))
    seeds = np.zeros((ny, nx), dtype=int)
    for i in range(1, rng.integers(2, 6)):
        iy, ix = rng.integers(0, ny), rng.integers(0, nx)
        if footprint[iy, ix]:
            seeds[iy, ix] = i
    composite = np.where(footprint, values, np.nan)
    got = _grow_regions(seeds, composite, footprint)
    want = _grow_regions_v1_1_0(seeds, composite, footprint)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("mode", ["height", "temp", "none", "single"])
def test_find_clumps_3d_matches_v1_1_0(seed, mode):
    dbz, z = _volume(seed)
    nz, ny, nx = dbz.shape
    tex, _ = refl_texture_2d(dbz, 7.0, np.ones((ny, nx)), np.ones((ny, nx)))
    conv = texture_to_convectivity_linear(tex, 30.0)
    sp3, dz = _sp3d(z, ny, nx)
    height = np.broadcast_to(z[:, None, None], dbz.shape)
    temp = np.broadcast_to(20.0 - 6.5 * z[:, None, None], dbz.shape)
    kw = dict(min_conv=0.5, min_vol_km3=4.0, dx_km=1.0, dy_km=1.0, dz0_km=float(dz[0]),
              use_dual_thresholds=(mode != "single"))
    if mode in ("height", "single"):
        kw["height_km"] = height
    elif mode == "temp":
        kw["temp"] = temp
    want = find_clumps_3d_v1_1_0(conv, sp3, **kw)
    got = find_clumps_3d(conv, None, spacing_1d=(dz, np.ones(ny), np.ones(nx)), **kw)
    assert len(want) > 0
    _clumps_equal(got, want)
    # the full-array path is unchanged too
    _clumps_equal(find_clumps_3d(conv, sp3, **kw), want)
    assert got[0]["index"][0].dtype == np.int32


@pytest.mark.parametrize("seed", range(4))
def test_set_echo_type_3d_matches_v1_1_0(seed):
    dbz, z = _volume(seed)
    nz, ny, nx = dbz.shape
    tex, _ = refl_texture_2d(dbz, 7.0, np.ones((ny, nx)), np.ones((ny, nx)))
    conv = texture_to_convectivity_linear(tex, 30.0)
    sp3, dz = _sp3d(z, ny, nx)
    height = np.broadcast_to(z[:, None, None], dbz.shape)
    temp = np.broadcast_to(20.0 - 6.5 * z[:, None, None], dbz.shape)
    terrain = np.random.default_rng(seed).uniform(0, 1.5, (ny, nx))
    clumps = find_clumps_3d_v1_1_0(conv, sp3, 0.5, 4.0, height_km=height,
                                   dx_km=1.0, dy_km=1.0, dz0_km=float(dz[0]))
    for kw in (dict(height_km=height, terrain_ht_km=terrain), dict(temp=temp), {}):
        assert np.array_equal(set_echo_type_3d(conv, clumps, **kw),
                              set_echo_type_3d_v1_1_0(conv, clumps, **kw))


@pytest.mark.parametrize("seed", range(3))
def test_run_matches_v1_1_0_pipeline(seed):
    """run() against the 1.1.0 stages assembled by hand: same texture stage
    (unchanged), 1.1.0 clumping on its full spacing array, 1.1.0 echo types
    and the 1.1.0 echo-top formula."""
    dbz, z = _volume(seed)
    nz, ny, nx = dbz.shape
    height = np.broadcast_to(z[:, None, None], dbz.shape)
    r = eccopy3d.run(dbz, z, np.arange(ny) * 1.0, np.arange(nx) * 1.0, height=height,
                     window=WindowSpec((7, "km")), class_params=ClassificationParams(
                         min_valid_volume_for_convective=4.0))
    tex, fa = refl_texture_2d(dbz, 7.0, np.ones((ny, nx)), np.ones((ny, nx)))
    conv = texture_to_convectivity_linear(tex, 30.0)
    sp3, dz = _sp3d(z, ny, nx)
    clumps = find_clumps_3d_v1_1_0(conv, sp3, 0.5, 4.0, height_km=height,
                                   dx_km=1.0, dy_km=1.0, dz0_km=float(dz[0]))
    echo = set_echo_type_3d_v1_1_0(conv, clumps, height_km=height, min_vol_km3=4.0)
    d64 = dbz.astype(np.float64)
    reaches = np.isfinite(d64) & (d64 >= 18.0)
    top = np.where(reaches, height, -np.inf).max(axis=0)
    top = np.where(reaches.any(axis=0), top, np.nan)
    assert r.n_clumps == len(clumps)
    assert np.array_equal(r.echo_type, echo)
    assert _same(r.texture, tex) and _same(r.convectivity, conv)
    assert _same(r.fraction_active, fa) and _same(r.echo_top_km, top)


def test_float32_input_and_height_profile_give_identical_output():
    dbz, z = _volume(1)
    nz, ny, nx = dbz.shape
    y, x = np.arange(ny) * 1.0, np.arange(nx) * 1.0
    full = np.broadcast_to(z[:, None, None], dbz.shape).copy()
    a = eccopy3d.run(dbz.astype(np.float64), z, y, x, height=full)
    b = eccopy3d.run(dbz, z, y, x, height=z)            # float32, (Z,) profile
    for f in ("echo_type", "convectivity", "texture", "fraction_active", "echo_top_km"):
        assert _same(getattr(a, f), getattr(b, f)), f
    assert a.n_clumps == b.n_clumps


def test_temperature_profile_gives_identical_output():
    dbz, z = _volume(2)
    nz, ny, nx = dbz.shape
    y, x = np.arange(ny) * 1.0, np.arange(nx) * 1.0
    tprof = 20.0 - 6.5 * z
    vp = VerticalParams(vert_levels_type="by_temp")
    a = eccopy3d.run(dbz, z, y, x, temp=np.broadcast_to(tprof[:, None, None], dbz.shape).copy(),
                     vert_params=vp)
    b = eccopy3d.run(dbz, z, y, x, temp=tprof, vert_params=vp)
    assert np.array_equal(a.echo_type, b.echo_type) and a.n_clumps == b.n_clumps


def test_nd_coords_raise_clearly():
    dbz, z = _volume(0, ny=20, nx=25)
    Z, Y, X = np.meshgrid(z, np.arange(20.0), np.arange(25.0), indexing="ij")
    with pytest.raises(ValueError, match="1-D array"):
        eccopy3d.run(dbz, Z, Y, X)


@pytest.mark.parametrize("seed", range(3))
def test_float32_mode(seed):
    dbz, z = _volume(seed)
    nz, ny, nx = dbz.shape
    y, x = np.arange(ny) * 1.0, np.arange(nx) * 1.0
    a = eccopy3d.run(dbz, z, y, x, height=z)
    b = eccopy3d.run(dbz, z, y, x, height=z, dtype=np.float32)
    for f in ("convectivity", "texture", "fraction_active"):
        assert getattr(b, f).dtype == np.float32, f
    assert b.echo_type.dtype == np.int16
    np.testing.assert_allclose(b.texture, a.texture, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(b.convectivity, a.convectivity, rtol=0, atol=1e-6)
    assert np.array_equal(np.isnan(a.texture), np.isnan(b.texture))
    assert np.array_equal(a.echo_type, b.echo_type)
    assert a.n_clumps == b.n_clumps


def test_return_texture_false():
    dbz, z = _volume(3)
    nz, ny, nx = dbz.shape
    y, x = np.arange(ny) * 1.0, np.arange(nx) * 1.0
    for dtype in (np.float64, np.float32):
        a = eccopy3d.run(dbz, z, y, x, height=z, dtype=dtype)
        b = eccopy3d.run(dbz, z, y, x, height=z, dtype=dtype, return_texture=False)
        assert b.texture is None
        assert _same(a.convectivity, b.convectivity)
        assert np.array_equal(a.echo_type, b.echo_type)


def test_convectivity_in_place_with_lower_limit():
    rng = np.random.default_rng(0)
    tex = rng.uniform(0, 40, (5, 6, 7))
    tex[0, 0, 0] = np.nan
    want = texture_to_convectivity_linear(tex, 30.0, lower_lim=5.0)
    got = texture_to_convectivity_linear(tex.copy(), 30.0, lower_lim=5.0, out=None)
    t2 = tex.copy()
    inplace = texture_to_convectivity_linear(t2, 30.0, lower_lim=5.0, out=t2)
    assert inplace is t2
    assert _same(want, got) and _same(want, inplace)
    with pytest.raises(ValueError, match="dtype"):
        texture_to_convectivity_linear(tex, 30.0, out=np.empty(tex.shape, np.float32))


def test_dtype_rejects_non_float():
    dbz, z = _volume(0, ny=20, nx=25)
    with pytest.raises(ValueError, match="float32 or float64"):
        eccopy3d.run(dbz, z, np.arange(20.0), np.arange(25.0), dtype=np.int16)
