"""eccopy3d.run(tile=...): identical to an untiled run, reading the source
one tile and halo at a time."""

import numpy as np
import pytest

from eccopy import eccopy3d
from eccopy.params import ClassificationParams, TextureParams, VerticalParams


def _volume(seed=0, nz=8, ny=70, nx=90):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx]
    base = np.full((ny, nx), np.nan)
    for _ in range(12):
        cy, cx, r = rng.uniform(0, ny), rng.uniform(0, nx), rng.uniform(6, 22)
        d = np.hypot(yy - cy, xx - cx)
        base = np.where(d < r, np.fmax(base, 48 - 30 * d / r + rng.normal(0, 3, d.shape)), base)
    dbz = np.stack([base - 2.0 * k for k in range(nz)]).astype(np.float32)
    z = np.arange(nz) * 1.0 + 0.5
    return dbz, z, np.arange(ny) * 1.0, np.arange(nx) * 1.0


class Reader:
    """A sliceable source that records the size of every read."""
    def __init__(self, a):
        self.a, self.shape, self.ndim, self.reads = a, a.shape, a.ndim, []

    def __getitem__(self, key):
        out = np.array(self.a[key])
        self.reads.append(out.size)
        return out


def _same(a, b):
    for k in ("echo_type", "convectivity", "texture", "fraction_active", "echo_top_km"):
        x, y = getattr(a, k), getattr(b, k)
        assert (x is None) == (y is None), k
        if x is not None:
            assert x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True), k
    assert a.n_clumps == b.n_clumps


SETTINGS = [
    dict(),
    dict(dtype=np.float32, return_texture=False),
    dict(kernel_mode="varying", window=4.0),
    dict(texture_params=TextureParams(use_dbz_col_max=True)),
    dict(vert_params=VerticalParams(min_valid_height=1.0, max_valid_height=6.0)),
    dict(class_params=ClassificationParams(use_dual_thresholds=False), n_threads=2),
]


@pytest.mark.parametrize("kw", SETTINGS)
@pytest.mark.parametrize("tile", [5, 23, (16, 64), 500])
def test_tiled_equals_untiled(kw, tile):
    dbz, z, y, x = _volume()
    ref = eccopy3d.run(dbz, z, y, x, height=z, **kw)
    _same(ref, eccopy3d.run(dbz, z, y, x, height=z, tile=tile, **kw))


def test_reads_one_tile_and_halo_at_a_time():
    dbz, z, y, x = _volume(1)
    src = Reader(dbz)
    got = eccopy3d.run(src, z, y, x, height=z, tile=20)
    _same(eccopy3d.run(dbz, z, y, x, height=z), got)
    halo = 7                                   # 7-km window on a 1-km grid
    assert max(src.reads) <= dbz.shape[0] * (20 + 2 * halo) ** 2
    assert sum(src.reads) < 3 * dbz.size


def test_tile_argument_checks():
    dbz, z, y, x = _volume()
    with pytest.raises(ValueError, match="positive"):
        eccopy3d.run(dbz, z, y, x, tile=0)
    with pytest.raises(ValueError, match="3-D"):
        eccopy3d.run(dbz[0], z, y, x, tile=10)


def test_tiled_from_a_lazy_file(tmp_path):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    from eccopy import io
    from eccopy import xr as exr
    from eccopy.cli import main

    dbz, z, y, x = _volume(2)
    f = tmp_path / "v.nc"
    xr.Dataset({"DBZ": (("z", "y", "x"), dbz)},
               coords={"z": ("z", z, {"units": "km"}), "y": ("y", y, {"units": "km"}),
                       "x": ("x", x, {"units": "km"})}).to_netcdf(f)
    want = eccopy3d.run(dbz, z, y, x, height=z)
    with xr.open_dataset(f) as ds:
        out = exr.run(ds["DBZ"], tile=30)
        assert np.array_equal(out["echo_type"].values, want.echo_type)
    o = tmp_path / "o.nc"
    assert main(["run", str(f), str(o), "--var", "DBZ", "--tile", "30"]) == 0
    assert np.array_equal(io.read_netcdf(o).result.echo_type, want.echo_type)
