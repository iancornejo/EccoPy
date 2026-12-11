"""eccopy.xr: runs on DataArrays equal the array API; Datasets round-trip."""

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("netCDF4")

from eccopy import eccopy1d, eccopy2d_h, eccopy2d_v, eccopy3d, io  # noqa: E402
from eccopy import xr as exr  # noqa: E402
from eccopy.core.coords import latlon_grid_spacing  # noqa: E402
from eccopy.core.temperature import melt_layer_from_temp  # noqa: E402
from eccopy.params import WindowSpec  # noqa: E402


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def _volume(seed=0, nz=8, ny=40, nx=50):
    rng = np.random.default_rng(seed)
    z = np.arange(nz) * 1.0 + 0.5
    yy, xx = np.mgrid[0:ny, 0:nx]
    cells = 22 * np.exp(-((yy - 20) ** 2 + (xx - 25) ** 2) / 30.0)
    dbz = np.empty((nz, ny, nx), np.float32)
    for k, h in enumerate(z):
        v = 25 + cells - 2.5 * max(h - 4.5, 0) + rng.normal(0, 1.5, (ny, nx))
        v[h > 5 + cells / 3] = np.nan
        dbz[k] = v
    return dbz, z


def test_3d_km_coords_in_metres(tmp_path):
    dbz, z = _volume()
    ny, nx = dbz.shape[1:]
    da = xr.DataArray(dbz, dims=("z", "y", "x"), coords={
        "z": ("z", z * 1000, {"units": "m"}), "y": ("y", np.arange(ny) * 1.0, {"units": "km"}),
        "x": ("x", np.arange(nx) * 1000.0, {"units": "m"})})
    ds = exr.run(da, window=WindowSpec((7, "km")), keep_dbz=True)
    want = eccopy3d.run(dbz, z, np.arange(ny) * 1.0, np.arange(nx) * 1.0, height=z,
                        window=WindowSpec((7, "km")))
    assert _same(ds.echo_type.values, want.echo_type)
    assert _same(ds.convectivity.values, want.convectivity)
    assert ds.attrs["eccopy_module"] == "eccopy3d" and "echo_type_comp" in ds
    assert ds.z.attrs["units"] == "m"           # the input's own coordinates
    f = tmp_path / "x.nc"
    ds.to_netcdf(f)
    back = io.read_netcdf(f)
    assert _same(back.result.echo_type, want.echo_type)
    assert _same(back.result.convectivity, want.convectivity)
    back2 = exr.from_dataset(xr.open_dataset(f))
    assert _same(back2.result.echo_type, want.echo_type)
    assert _same(exr.from_dataset(ds).composite.echo_type, back.composite.echo_type)


def test_3d_latlon():
    dbz, z = _volume(1)
    ny, nx = dbz.shape[1:]
    lat = np.linspace(35.0, 35.0 + 0.01 * (ny - 1), ny)
    lon = np.linspace(-98.0, -98.0 + 0.01 * (nx - 1), nx)
    da = xr.DataArray(dbz, dims=("z", "lat", "lon"), coords={
        "z": ("z", z, {"units": "km"}), "lat": ("lat", lat, {"units": "degrees_north"}),
        "lon": ("lon", lon, {"units": "degrees_east"})})
    ds = exr.run(da)
    sy, sx = latlon_grid_spacing(lat, lon)
    want = eccopy3d.run(dbz, z, sy[:, 0].copy(), sx[ny // 2, :].copy(), height=z, coord_mode="spacing")
    assert _same(ds.echo_type.values, want.echo_type)
    assert list(ds.echo_type.dims) == ["z", "lat", "lon"] and "lat" in ds.coords


def test_2dh_latlon_matches_array_api():
    rng = np.random.default_rng(2)
    lat = np.linspace(30, 30.59, 60)
    lon = np.linspace(-100, -99.21, 80)
    d = rng.normal(28, 8, (60, 80)).astype(np.float32)
    da = xr.DataArray(d, dims=("latitude", "longitude"),
                      coords={"latitude": lat, "longitude": lon})
    ds = exr.run(da, kernel_mode="varying", dtype=np.float32)
    sy, sx = latlon_grid_spacing(lat, lon)
    want = eccopy2d_h.run(d, coords_y=sy, coords_x=sx, coord_mode="spacing",
                          kernel_mode="varying", dtype=np.float32)
    assert _same(ds.echo_type.values, want.echo_type)
    assert ds.attrs["eccopy_n_clumps"] == want.n_clumps


def test_2dv_time_axis_and_fields():
    rng = np.random.default_rng(3)
    zkm = np.arange(30) * 0.25
    t = np.datetime64("2026-12-11T00:00:00") + np.arange(240) * np.timedelta64(10, "s")
    d = np.where(zkm[:, None] < 6, 30.0, np.nan) + rng.normal(0, 1.5, (30, 240))
    d[:, 100:104] = np.where(zkm < 7, 48 - 2 * zkm, np.nan)[:, None]
    temp = 25 - 6.5 * zkm
    da = xr.DataArray(d, dims=("height", "time"), coords={
        "height": ("height", zkm * 1000, {"units": "m"}), "time": t})
    ds = exr.run(da, height="height", temp=temp, melt=melt_layer_from_temp(temp),
                 window=WindowSpec((5, "min")))
    sec = np.arange(240) * 10.0
    want = eccopy2d_v.run(d, zkm, sec, height=np.broadcast_to(zkm[:, None], d.shape).copy(),
                          temp=temp, melt=melt_layer_from_temp(temp), window=WindowSpec((5, "min")))
    assert _same(ds.echo_type.values, want.echo_type)
    assert ds.time.dtype.kind == "M"
    assert np.nanmax(ds.echo_type.values) > 30


def test_1d_and_module_inference():
    rng = np.random.default_rng(4)
    t = np.datetime64("2026-12-11") + np.arange(500) * np.timedelta64(1, "m")
    v = rng.normal(30, 6, 500)
    ds = exr.run(xr.DataArray(v, dims=("time",), coords={"time": t}), window=WindowSpec((15, "min")))
    want = eccopy1d.run(v, np.arange(500) * 60.0, window=WindowSpec((15, "min")))
    assert _same(ds.echo_type.values, want.echo_type)
    assert exr._infer_module(xr.DataArray(np.zeros((3, 4)), dims=("range", "time"))) == "eccopy2d_v"
    assert exr._infer_module(xr.DataArray(np.zeros((3, 4)), dims=("y", "x"))) == "eccopy2d_h"
