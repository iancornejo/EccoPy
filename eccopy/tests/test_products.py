"""Column composites (LROSE Ecco's 2-D fields) and convective reflectivity."""

import numpy as np
import pytest

from eccopy import eccopy2d_v, eccopy3d, products
from eccopy.core.temperature import melt_layer_from_temp


def _volume(seed=0, nz=10, ny=50, nx=60):
    rng = np.random.default_rng(seed)
    z = np.arange(nz) * 1.0 + 0.5
    yy, xx = np.mgrid[0:ny, 0:nx]
    cells = np.zeros((ny, nx))
    for _ in range(5):
        cy, cx, r = rng.uniform(0, ny), rng.uniform(0, nx), rng.uniform(2, 5)
        cells = np.maximum(cells, rng.uniform(15, 28) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
    dbz = np.empty((nz, ny, nx), np.float32)
    for k, h in enumerate(z):
        v = 24 + cells - 2.5 * np.maximum(h - 4.5, 0) + rng.normal(0, 1.5, (ny, nx))
        v[h > 5 + cells / 3] = np.nan
        dbz[k] = v
    return dbz, z


def _brute(result, dbz, z, frac_min=0.25):
    echo = result.echo_type.astype(int)
    nz, ny, nx = echo.shape
    comp = echo.max(axis=0)
    ctop = np.full((ny, nx), np.nan)
    stop = np.full((ny, nx), np.nan)
    for iy in range(ny):
        for ix in range(nx):
            col = echo[:, iy, ix]
            c = np.where((col >= 34) & (col <= 38))[0]
            s = np.where((col >= 14) & (col <= 18))[0]
            if c.size:
                ctop[iy, ix] = z[c.max()]
            if s.size:
                stop[iy, ix] = z[s.max()]
    inactive = ~(result.fraction_active >= frac_min)
    comp[inactive] = 0
    ctop[inactive] = np.nan
    stop[inactive] = np.nan
    return comp, ctop, stop


def _nanmax0(a):
    out = np.full(a.shape[1:], np.nan)
    finite = np.isfinite(a).any(axis=0)
    out[finite] = np.nanmax(np.where(np.isfinite(a), a, -np.inf), axis=0)[finite]
    return out


@pytest.mark.parametrize("seed", range(3))
def test_composite_3d_matches_brute_force(seed):
    dbz, z = _volume(seed)
    r = eccopy3d.run(dbz, z, np.arange(dbz.shape[1]) * 1.0, np.arange(dbz.shape[2]) * 1.0,
                     height=z, window=7.0)
    c = products.composite(r, dbz=dbz, heights=z)
    comp, ctop, stop = _brute(r, dbz, z)
    assert c.echo_type.dtype == np.int16 and np.array_equal(c.echo_type, comp)
    assert np.array_equal(c.conv_top_km, ctop, equal_nan=True)
    assert np.array_equal(c.strat_top_km, stop, equal_nan=True)
    inactive = ~(r.fraction_active >= 0.25)
    want_conv = _nanmax0(r.convectivity.astype(float))
    want_conv[inactive] = np.nan
    assert np.array_equal(c.convectivity, want_conv, equal_nan=True)
    want_tex = _nanmax0(r.texture.astype(float))
    want_tex[inactive] = np.nan
    assert np.array_equal(c.texture, want_tex, equal_nan=True)
    assert np.array_equal(c.dbz, _nanmax0(dbz.astype(float)).astype(np.float32), equal_nan=True)
    assert c.echo_top_km is r.echo_top_km
    assert (c.echo_type > 0).any() and np.isfinite(c.conv_top_km).any()


def test_composite_priority_order():
    class R:
        echo_type = np.array([[14, 0, 25, 14], [32, 14, 18, 36], [25, 16, 0, 38]], np.int16)[:, :, None]
        convectivity = np.zeros((3, 4, 1))
        texture = None
        fraction_active = np.ones((4, 1))
        config = None
    c = products.composite(R(), heights=np.array([1.0, 2.0, 3.0]))
    assert c.echo_type[:, 0].tolist() == [32, 16, 25, 38]
    # elevated (32) doesn't count toward the convective top (as in LROSE)
    assert np.isnan(c.conv_top_km[0, 0]) and c.conv_top_km[3, 0] == 3.0
    assert c.strat_top_km[:, 0].tolist()[:3] == [1.0, 3.0, 2.0]


def test_composite_uses_runs_min_frac_texture_and_handles_no_texture():
    dbz, z = _volume(1)
    from eccopy.params import TextureParams
    r = eccopy3d.run(dbz, z, np.arange(dbz.shape[1]) * 1.0, np.arange(dbz.shape[2]) * 1.0,
                     height=z, return_texture=False, texture_params=TextureParams(min_frac_texture=0.6))
    c = products.composite(r)
    assert c.texture is None and c.conv_top_km is None
    assert np.all(c.echo_type[r.fraction_active < 0.6] == 0)


def test_composite_2dv_and_convective_dbz():
    rng = np.random.default_rng(4)
    z = np.arange(40) * 0.25
    x = np.arange(300) * 1.0
    d = np.where(z[:, None] < 6, 30.0, np.nan) + rng.normal(0, 1.5, (40, 300))
    d[:, 100:104] = np.where(z < 10, 50 - 2 * z, np.nan)[:, None]
    temp = 25 - 6.5 * z
    r = eccopy2d_v.run(d, z, x, height=np.broadcast_to(z[:, None], d.shape).copy(),
                       melt=melt_layer_from_temp(temp), temp=temp)
    c = products.composite(r, dbz=d, heights=z)
    assert c.echo_type.shape == (300,) and c.echo_type.dtype == r.echo_type.dtype
    assert c.fraction_active is None
    col = np.nanmax(np.where(np.isfinite(r.echo_type), r.echo_type, -1), axis=0)
    assert np.array_equal(c.echo_type, np.where(col < 0, np.nan, col), equal_nan=True)
    cd = products.convective_dbz(r, d)
    conv = (r.echo_type >= 30) & (r.echo_type <= 38)
    assert np.array_equal(cd, np.where(conv, d, np.nan), equal_nan=True)
    assert conv.any()


def test_lrose_names_cover_fields():
    from dataclasses import fields
    assert {f.name for f in fields(products.Composite)} <= set(products.LROSE_NAMES)
