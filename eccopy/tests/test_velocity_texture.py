"""Velocity texture and combined convectivity (ECCO-V Sec. 3a;
f_velTexture.m and run_ecco_v_cloudnet.m)."""

import numpy as np
import pytest

from eccopy import eccopy2d_v
from eccopy.core.convectivity import combined_convectivity, texture_to_convectivity_linear
from eccopy.core.texture import _fill_eroded_nearest, vel_texture_1d
from eccopy.params import TextureParams, run_kwargs_from_config

from ._reference_impls.vel_texture_reference import vel_texture_reference


def _curtain(seed, nz=40, nx=260):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:nz, 0:nx]
    vel = np.full((nz, nx), np.nan)
    for _ in range(5):
        cy, cx = rng.uniform(0, nz), rng.uniform(0, nx)
        ry, rx = rng.uniform(4, 14), rng.uniform(8, 50)
        blob = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
        vel[blob] = rng.normal(-2, 3, blob.sum()) + 2 * np.sin(xx[blob] / 7.0)
    vel[rng.random((nz, nx)) < 0.02] = np.nan            # speckle gaps
    return vel


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("pix_rad", [3, 9])
def test_matches_line_by_line_reference(seed, pix_rad):
    vel = _curtain(seed)
    got = vel_texture_1d(vel, pix_rad, vel_base=-20.0)
    want = vel_texture_reference(vel, pix_rad, -20.0)
    assert np.array_equal(got, want, equal_nan=True)
    edge_filled = np.isfinite(got) & ~np.isfinite(vel_texture_1d(vel, pix_rad, erode_radius=0))
    assert not edge_filled.any()          # never fills outside the echo


def test_refill_tie_goes_to_lowest_column_major_index():
    tex = np.full((5, 5), np.nan)
    mask = np.ones((5, 5), dtype=bool)
    edge = np.zeros((5, 5), dtype=bool)
    edge[2, 2] = True
    tex[1, 2], tex[2, 1], tex[2, 3], tex[3, 2] = 4.0, 3.0, 2.0, 1.0   # all at distance 1
    _fill_eroded_nearest(tex, mask, edge)
    assert tex[2, 2] == 3.0               # (2, 1): column 1 comes first


def test_refill_stays_in_own_region():
    tex = np.full((3, 7), np.nan)
    mask = np.zeros((3, 7), dtype=bool)
    mask[:, :3] = mask[:, 4:] = True      # two regions split by column 3
    edge = np.zeros_like(mask)
    edge[1, 4] = True
    tex[1, 2] = 9.0                       # closer, other region
    tex[1, 6] = 5.0
    _fill_eroded_nearest(tex, mask, edge)
    assert tex[1, 4] == 5.0


def test_combined_convectivity_formula():
    tdbz = np.array([6.0, 12.0, 24.0, 6.0, np.nan, 3.0])
    tvel = np.array([5.0, 2.5, 7.5, np.nan, 5.0, 20.0])
    got = combined_convectivity(tdbz, tvel, 12.0, 5.0)
    # 0.5*1, 1*0.5, 2*1.5 -> cap 1, fallback 0.5, missing, 0.25*4 -> 1
    assert np.allclose(got, [0.5, 0.5, 1.0, 0.5, np.nan, 1.0], equal_nan=True)
    # The factors multiply unclipped: 24 dBZ alone would cap at 1 first.
    assert combined_convectivity(np.array([24.0]), np.array([1.25]), 12.0, 5.0)[0] == 0.5
    low = combined_convectivity(np.array([2.0, 8.0]), np.array([5.0, 5.0]), 12.0, 5.0, lower_dbz=4.0)
    assert np.isnan(low[0]) and low[1] == 0.5
    f32 = combined_convectivity(tdbz.astype(np.float32), tvel, 12.0, 5.0)
    assert f32.dtype == np.float32


def test_run_with_velocity():
    rng = np.random.default_rng(3)
    nz, nx = 30, 300
    dbz = 10 + 8 * np.sin(np.arange(nx) / 9.0)[None, :] + rng.normal(0, 2, (nz, nx))
    dbz[:, 140:150] = np.nan
    vel = _curtain(4, nz, nx)
    z, x = np.arange(nz) * 0.1, np.arange(nx) * 0.05
    tp = TextureParams(texture_limit_high=12.0, dbz_base=-10.0)
    r = eccopy2d_v.run(dbz, z, x, window=19, texture_params=tp, vel=vel)
    plain = eccopy2d_v.run(dbz, z, x, window=19, texture_params=tp)
    assert r.vel_texture is not None and plain.vel_texture is None
    assert np.array_equal(r.vel_texture, vel_texture_1d(vel, 19), equal_nan=True)
    want = combined_convectivity(plain.texture, r.vel_texture, 12.0, 5.0)
    assert np.array_equal(r.convectivity, want, equal_nan=True)
    # Without velocity texture anywhere, the run is the reflectivity-only one.
    none = eccopy2d_v.run(dbz, z, x, window=19, texture_params=tp, vel=np.full_like(vel, np.nan))
    assert np.array_equal(none.echo_type, plain.echo_type, equal_nan=True)
    assert np.array_equal(none.convectivity, plain.convectivity, equal_nan=True)
    assert r.config["velocity"] is True and plain.config["velocity"] is False
    assert "velocity" not in run_kwargs_from_config(r.config)
    r32 = eccopy2d_v.run(dbz, z, x, window=19, texture_params=tp, vel=vel, dtype=np.float32)
    assert r32.vel_texture.dtype == np.float32
    assert np.nanmax(np.abs(r32.convectivity - r.convectivity)) < 1e-6
    with pytest.raises(ValueError, match="vel shape"):
        eccopy2d_v.run(dbz, z, x, window=19, vel=vel[:, :10])


def test_reflectivity_only_unchanged():
    tex = np.array([0.0, 15.0, 45.0, np.nan])
    assert np.array_equal(texture_to_convectivity_linear(tex, 30.0), [0.0, 0.5, 1.0, np.nan],
                          equal_nan=True)


def test_velocity_texture_in_files_and_command(tmp_path):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    from eccopy import io
    from eccopy.cli import main

    rng = np.random.default_rng(5)
    nz, nx = 20, 200
    dbz = 10 + 8 * np.sin(np.arange(nx) / 9.0)[None, :] + rng.normal(0, 2, (nz, nx))
    vel = _curtain(6, nz, nx)
    z, x = np.arange(nz) * 0.1, np.arange(nx) * 0.05
    r = eccopy2d_v.run(dbz, z, x, window=9, vel=vel)
    f = tmp_path / "v.nc"
    io.write_netcdf(r, f, coords={"z": z, "x": x}, names="lrose")
    with xr.open_dataset(f) as ds:
        assert "VEL_TEXTURE" in ds and ds["VEL_TEXTURE"].attrs["units"] == "m s-1"
    back = io.read_netcdf(f).result
    assert np.allclose(back.vel_texture, r.vel_texture, equal_nan=True)

    src = tmp_path / "in.nc"
    xr.Dataset({"DBZ": (("z", "x"), dbz), "VEL": (("z", "x"), vel)},
               coords={"z": ("z", z, {"units": "km"}), "x": ("x", x, {"units": "km"})}).to_netcdf(src)
    out = tmp_path / "out.nc"
    assert main(["run", str(src), str(out), "--var", "DBZ", "--vel", "VEL", "--window", "9"]) == 0
    got = io.read_netcdf(out)
    assert got.config["velocity"] is True
    assert np.array_equal(got.result.echo_type, r.echo_type, equal_nan=True)
    with pytest.raises(SystemExit, match="--vel"):
        main(["run", str(src), str(tmp_path / "again.nc"), "--var", "DBZ", "--config", str(out)])
    assert main(["run", str(src), str(tmp_path / "again.nc"), "--var", "DBZ", "--vel", "VEL",
                 "--config", str(out)]) == 0
