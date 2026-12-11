"""eccopy.io: NetCDF round trips for every module, both naming schemes."""

import json

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from eccopy import eccopy1d, eccopy2d_h, eccopy2d_v, eccopy3d, io, products  # noqa: E402
from eccopy.core.temperature import melt_layer_from_temp  # noqa: E402
from eccopy.params import WindowSpec, run_kwargs_from_config  # noqa: E402


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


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
    return dbz, z, np.arange(ny) * 1.0, np.arange(nx) * 1.0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("names", ["eccopy", "lrose"])
def test_3d_round_trip(tmp_path, dtype, names):
    dbz, z, y, x = _volume()
    r = eccopy3d.run(dbz, z, y, x, height=z, window=7.0, dtype=dtype)
    f = io.write_netcdf(r, tmp_path / "a.nc", coords={"z": z, "y": y, "x": x}, dbz=dbz,
                        convective_dbz=True, names=names)
    back = io.read_netcdf(f)
    for k in ("echo_type", "convectivity", "texture", "fraction_active", "echo_top_km"):
        assert _same(getattr(back.result, k), getattr(r, k)), k
    assert back.result.n_clumps == r.n_clumps and back.result.texture_radius == r.texture_radius
    assert back.config == json.loads(json.dumps(r.config))
    comp = products.composite(r, dbz=dbz, heights=z)
    for k in ("echo_type", "convectivity", "texture", "dbz", "conv_top_km", "strat_top_km"):
        assert _same(getattr(back.composite, k), getattr(comp, k)), k
    assert _same(back.dbz, dbz)
    assert _same(back.convective_dbz, products.convective_dbz(r, dbz))
    assert np.array_equal(back.coords["z"], z)
    with netCDF4.Dataset(f) as ds:
        want = {"eccopy": "echo_type", "lrose": "EchoType3D"}[names]
        v = ds.variables[want]
        assert v.dtype == np.int8 and v.getncattr("_FillValue") == 0
        assert list(v.flag_values) == [14, 16, 18, 25, 30, 32, 34, 36, 38]
        assert ds.Conventions == "CF-1.10" and v.filters()["zlib"]
        if names == "lrose":
            assert {"Convectivity3D", "EchoTypeComp", "ConvTops", "DbzConv", "Dbz3D"} <= set(ds.variables)
    again = eccopy3d.run(dbz, z, y, x, height=z, **run_kwargs_from_config(back.config))
    assert np.array_equal(again.echo_type, r.echo_type)


def test_3d_without_texture_and_with_latlon(tmp_path):
    dbz, z, y, x = _volume(1)
    r = eccopy3d.run(dbz, z, y, x, height=z, return_texture=False)
    lat = np.linspace(30, 31, y.size)[:, None] + 0 * x
    lon = np.linspace(-100, -99, x.size)[None, :] + 0 * y[:, None]
    f = io.write_netcdf(r, tmp_path / "b.nc", coords={"z": z}, lat=lat, lon=lon)
    back = io.read_netcdf(f)
    assert back.result.texture is None and back.composite.texture is None
    assert np.allclose(back.lat, lat) and np.allclose(back.lon, lon)
    with netCDF4.Dataset(f) as ds:
        assert ds.variables["echo_type"].coordinates == "lat lon"
        assert ds.variables["lat"].units == "degrees_north"


def test_2dv_round_trip_with_intermediates(tmp_path):
    rng = np.random.default_rng(2)
    z = np.arange(30) * 0.25
    x = np.arange(200) * 1.0
    d = np.where(z[:, None] < 6, 30.0, np.nan) + rng.normal(0, 1.5, (30, 200))
    d[:, 80:84] = np.where(z < 7, 48 - 2 * z, np.nan)[:, None]
    temp = 25 - 6.5 * z
    r = eccopy2d_v.run(d, z, x, height=np.broadcast_to(z[:, None], d.shape).copy(),
                       melt=melt_layer_from_temp(temp), temp=temp, return_intermediates=True)
    for names in ("eccopy", "lrose"):
        f = io.write_netcdf(r, tmp_path / f"v_{names}.nc", coords={"z": z, "x": x}, dbz=d, names=names)
        back = io.read_netcdf(f)
        for k in ("echo_type", "convectivity", "texture", "fitted_dbz", "detrended_dbz", "echo_basic"):
            assert _same(getattr(back.result, k), getattr(r, k)), k
        comp = products.composite(r, dbz=d, heights=z)
        assert _same(back.composite.echo_type, comp.echo_type)
        with netCDF4.Dataset(f) as ds:
            if names == "lrose":
                assert {"ECHO_TYPE_2D", "CONVECTIVITY", "ECHO_TYPE_1D", "DBZ"} <= set(ds.variables)
                assert list(ds.variables["ECHO_TYPE_BASIC"].flag_values) == [1, 2, 3]


def test_2dh_and_1d_round_trip(tmp_path):
    rng = np.random.default_rng(3)
    d = rng.normal(28, 8, (60, 80))
    r = eccopy2d_h.run(d, coords_y=np.arange(60) * 1.0, coords_x=np.arange(80) * 1.0,
                       dtype=np.float32, min_convective_area=4.0)
    f = io.write_netcdf(r, tmp_path / "h.nc", names="lrose")
    back = io.read_netcdf(f)
    for k in ("echo_type", "convectivity", "texture", "fraction_active"):
        assert _same(getattr(back.result, k), getattr(r, k)), k
    with netCDF4.Dataset(f) as ds:
        assert list(ds.variables["EchoTypeComp"].flag_values) == [1, 2, 3]
    t = np.arange(400) * 60.0
    r1 = eccopy1d.run(rng.normal(30, 6, 400), t, window=WindowSpec((15, "min")))
    f1 = io.write_netcdf(r1, tmp_path / "o.nc", dims=("time",), coords={"time": t},
                         coord_units={"time": "s"})
    back1 = io.read_netcdf(f1)
    assert _same(back1.result.echo_type, r1.echo_type)
    assert back1.config["window"] == {"value": 15.0, "unit": "min"}


def test_write_errors(tmp_path):
    dbz, z, y, x = _volume()
    r = eccopy3d.run(dbz, z, y, x)
    with pytest.raises(ValueError, match="needs dbz"):
        io.write_netcdf(r, tmp_path / "e.nc", convective_dbz=True)
    with pytest.raises(ValueError, match="dims"):
        io.write_netcdf(r, tmp_path / "e.nc", dims=("y", "x"))
    with pytest.raises(ValueError, match="names"):
        io.write_netcdf(r, tmp_path / "e.nc", names="cfradial")
