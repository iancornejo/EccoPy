"""TextureParams.edges = "missing" (1.2): the domain's edge treated like
any edge of echo, so points there get texture when enough of their window
holds data. Points whose windows lie inside the domain are unchanged."""

import warnings

import numpy as np
import pytest

from eccopy import eccopy2d_h, eccopy2d_v, eccopy3d
from eccopy.core.texture import _PaddedSource, refl_texture_1d
from eccopy.params import TextureParams, WindowSpec

MISSING = TextureParams(edges="missing")


def _field(seed, ny=40, nx=60):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx]
    d = 20 + 10 * np.sin(xx / 5.0) * np.cos(yy / 4.0) + rng.normal(0, 3, (ny, nx))
    d[rng.random((ny, nx)) < 0.05] = np.nan
    return d


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("kernel_mode", ["uniform", "varying"])
def test_2dh_border_gets_texture_and_the_inside_is_unchanged(kernel_mode):
    d = _field(1)
    y = np.arange(40) * 1.0
    x = np.cumsum(np.r_[0, np.full(59, 1.0) + 0.02 * np.arange(59) * (kernel_mode == "varying")])
    kw = dict(coords_y=y, coords_x=x, window=3.0, kernel_mode=kernel_mode)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = eccopy2d_h.run(d, **kw)
        edge = eccopy2d_h.run(d, texture_params=MISSING, **kw)
    h = 3
    assert _same(base.texture[h:-h, h:-h], edge.texture[h:-h, h:-h])
    assert np.all(np.isnan(base.texture[:h])) and np.isfinite(edge.texture[:h]).mean() > 0.8
    assert edge.config["texture_params"]["edges"] == "missing"


def test_a_swath_narrower_than_the_window_gets_texture():
    d = _field(2, ny=200, nx=7)
    base = eccopy2d_h.run(d, coords_y=np.arange(200) * 1.0, coords_x=np.arange(7) * 1.0,
                          window=4.0)
    edge = eccopy2d_h.run(d, coords_y=np.arange(200) * 1.0, coords_x=np.arange(7) * 1.0,
                          window=4.0, texture_params=MISSING)
    assert np.all(np.isnan(base.texture))
    assert np.isfinite(edge.texture).mean() > 0.8
    assert np.isfinite(edge.echo_type).any()


def _volume(seed=3, nz=6, ny=50, nx=70):
    rng = np.random.default_rng(seed)
    base = _field(seed, ny, nx)
    z = np.arange(nz) * 1.0 + 0.5
    vol = np.stack([base - 2.5 * k + rng.normal(0, 1, (ny, nx)) for k in range(nz)])
    return vol.astype(np.float32), z


def test_3d_inside_unchanged_tiled_equals_untiled_and_grid_equals_plain():
    vol, z = _volume()
    y, x = np.arange(50) * 1.0, np.arange(70) * 1.0
    kw = dict(height=z, window=WindowSpec((3, "km")))
    base = eccopy3d.run(vol, z, y, x, **kw)
    edge = eccopy3d.run(vol, z, y, x, texture_params=MISSING, **kw)
    h = 3
    assert _same(base.texture[:, h:-h, h:-h], edge.texture[:, h:-h, h:-h])
    assert np.isfinite(edge.texture[:, :h]).any()
    for tile in (7, 16, 64):
        tiled = eccopy3d.run(vol, z, y, x, texture_params=MISSING, tile=tile, **kw)
        assert _same(tiled.texture, edge.texture)
        assert _same(tiled.convectivity, edge.convectivity)
        assert _same(tiled.fraction_active, edge.fraction_active)
        assert np.array_equal(tiled.echo_type, edge.echo_type)
    grid = eccopy3d.prepare_grid(y, x, window=WindowSpec((3, "km")))
    gridded = eccopy3d.run(vol, z, grid=grid, height=z, texture_params=MISSING)
    assert _same(gridded.texture, edge.texture)
    col = eccopy3d.run(vol, z, y, x, texture_params=TextureParams(edges="missing",
                                                                  use_dbz_col_max=True), **kw)
    assert np.isfinite(col.texture[:, :h]).any()


def test_1d_and_2dv_ends():
    d = _field(4, ny=10, nx=300)
    lin = refl_texture_1d(d, 5)
    miss = refl_texture_1d(d, 5, edges="missing")
    assert _same(lin[:, 5:-5], miss[:, 5:-5])
    assert not _same(lin[:, :5], miss[:, :5])
    # fill="none" already treats the ends as missing.
    assert _same(refl_texture_1d(d, 5, fill="none"),
                 refl_texture_1d(d, 5, fill="none", edges="missing"))
    r = eccopy2d_v.run(d, np.arange(10) * 0.25, np.arange(300) * 0.5,
                       window=WindowSpec((2.5, "km")), texture_params=MISSING)
    assert _same(r.texture, refl_texture_1d(d, 5, edges="missing"))


def test_padded_source_reads_like_a_padded_array():
    a = np.arange(2 * 5 * 6, dtype=float).reshape(2, 5, 6)
    full = np.pad(a, ((0, 0), (2, 2), (3, 3)), constant_values=np.nan)
    src = _PaddedSource(a, 2, 3)
    assert src.shape == full.shape
    for ys, xs in ((slice(0, 4), slice(0, 5)), (slice(3, 9), slice(4, 12)),
                   (slice(0, 9), slice(0, 12)), (slice(0, 2), slice(0, 3))):
        assert _same(src[:, ys, xs], full[:, ys, xs])


def test_texture_params_reject_unknown_edges():
    with pytest.raises(ValueError, match="edges"):
        TextureParams(edges="reflect")
