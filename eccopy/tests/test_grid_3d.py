"""eccopy3d.prepare_grid() and skipping levels with no echo: identical
results either way."""

import numpy as np
import pytest

import eccopy.core.texture as T
from eccopy import eccopy3d
from eccopy.params import TextureParams, WindowSpec


def _volume(seed=0, nz=10, ny=60, nx=80):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx]
    base = np.full((ny, nx), np.nan)
    for _ in range(10):
        cy, cx, r = rng.uniform(0, ny), rng.uniform(0, nx), rng.uniform(6, 20)
        d = np.hypot(yy - cy, xx - cx)
        base = np.where(d < r, np.fmax(base, 47 - 30 * d / r + rng.normal(0, 3, d.shape)), base)
    dbz = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    for k in range(nz - 4):                    # the top four levels have no echo
        dbz[k] = base - 2.0 * k
    dbz[nz - 3] = -5.0                         # values, but all below min_valid_dbz (0)
    z = np.arange(nz) * 1.0 + 0.5
    return dbz, z, np.arange(ny) * 1.0, np.cumsum(np.full(nx, 1.0) + 0.02 * np.sin(np.arange(nx)))


def _same(a, b):
    for k in ("echo_type", "convectivity", "texture", "fraction_active", "echo_top_km"):
        x, y = getattr(a, k), getattr(b, k)
        assert (x is None) == (y is None), k
        if x is not None:
            assert np.array_equal(x, y, equal_nan=True), k
    assert a.n_clumps == b.n_clumps and a.texture_radius == b.texture_radius
    assert a.config == b.config


@pytest.mark.parametrize("kw", [
    dict(),
    dict(kernel_mode="varying"),
    dict(window=WindowSpec(5)),
    dict(window=4.0, coord_mode="position"),
])
@pytest.mark.parametrize("run_kw", [
    dict(),
    dict(dtype=np.float32, return_texture=False),
    dict(texture_params=TextureParams(use_dbz_col_max=True)),
    dict(tile=25),
])
def test_grid_equals_coordinates(kw, run_kw):
    dbz, z, y, x = _volume()
    grid = eccopy3d.prepare_grid(y, x, **kw)
    _same(eccopy3d.run(dbz, z, y, x, height=z, **kw, **run_kw),
          eccopy3d.run(dbz, z, grid=grid, height=z, **run_kw))


def test_grid_argument_checks():
    dbz, z, y, x = _volume()
    grid = eccopy3d.prepare_grid(y, x)
    assert grid.shape == (60, 80) and grid.n_windows == 1 and grid.texture_radius == 7.0
    with pytest.raises(ValueError, match="not both"):
        eccopy3d.run(dbz, z, y, x, grid=grid)
    with pytest.raises(ValueError, match="window"):
        eccopy3d.run(dbz, z, grid=grid, window=5.0)
    with pytest.raises(ValueError, match="does not match"):
        eccopy3d.run(dbz[:, :50], z, grid=grid)
    with pytest.raises(TypeError, match="prepare_grid"):
        eccopy3d.run(dbz, z, grid=object())
    with pytest.raises(ValueError, match="coords_y and coords_x"):
        eccopy3d.run(dbz, z)
    with pytest.raises(ValueError, match="kernel_mode"):
        eccopy3d.prepare_grid(y, x, kernel_mode="other")


def test_level_has_echo():
    lvl = np.full((4, 5), np.nan, dtype=np.float32)
    assert not T._level_has_echo(lvl, 0.0)
    lvl[2, 3] = -1.0
    assert not T._level_has_echo(lvl, 0.0) and T._level_has_echo(lvl, -np.inf)
    lvl[3, 4] = 0.0
    assert T._level_has_echo(lvl, 0.0)


def test_skipping_empty_levels_changes_nothing(monkeypatch):
    dbz, z, y, x = _volume(1)
    skipped = eccopy3d.run(dbz, z, y, x, height=z)
    monkeypatch.setattr(T, "_level_has_echo", lambda level, mv: True)
    every = eccopy3d.run(dbz, z, y, x, height=z)
    _same(skipped, every)
    assert np.isnan(skipped.texture[-4:]).all()
