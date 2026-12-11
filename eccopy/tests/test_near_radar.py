"""f_classSub.m's near-radar check (code 30) through eccopy2d_v.run()."""

import numpy as np
import pytest

from eccopy import eccopy2d_v
from eccopy.core.classification import class_sub_2d

from ._reference_impls.class_sub_reference import class_sub_reference


def _inputs(seed, nz=40, nx=120):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:nz, 0:nx]
    cls = np.where(rng.random((nz, nx)) < 0.7, 1.0, np.nan)
    for _ in range(6):
        cy, cx = rng.uniform(0, nz), rng.uniform(0, nx)
        ry, rx = rng.uniform(3, 20), rng.uniform(3, 15)
        cls[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1] = rng.choice([2.0, 3.0, 3.0])
    asl = np.broadcast_to(np.arange(nz)[:, None] * 300.0 + 100, (nz, nx)).copy()
    topo = np.broadcast_to(rng.uniform(0, 300, nx), (nz, nx))
    melt = np.where(asl < 4500, 20.0, 10.0)
    melt[rng.random((nz, nx)) < 0.01] = np.nan
    temp = 25 - asl / 1000 * 6.5
    elev = rng.choice([90.0, -90.0, 80.0, -85.0], nx)
    return cls, asl, topo, melt, temp, elev


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("first_row", [0, 39])
def test_class_sub_2d_matches_line_by_line_reference(seed, first_row):
    cls, asl, topo, melt, temp, elev = _inputs(seed)
    for el in (elev, np.full_like(elev, 90.0), np.full_like(elev, -90.0), None):
        want = class_sub_reference(cls, asl, topo, melt, temp, el, first_row, 200.0)
        got = class_sub_2d(cls, asl, topo, melt, temp, elev=el,
                           first_row=None if el is None else first_row, surf_alt_lim=200.0)
        assert np.array_equal(got, want, equal_nan=True)


def _airborne():
    """A nadir-looking curtain: a convective cell that fills the column
    from the ground up to the gate next to the aircraft (the top row)."""
    nz, nx = 50, 400
    z = np.arange(nz) * 0.2 + 0.1                 # km
    x = np.arange(nx) * 0.1
    dbz = np.full((nz, nx), 12.0)
    rng = np.random.default_rng(0)
    dbz += rng.normal(0, 0.3, dbz.shape)
    dbz[:, 180:220] = 30 + 15 * np.cos(np.arange(40) / 2.0)[None, :]
    height = np.broadcast_to(z[:, None], (nz, nx)).copy()
    melt = np.where(height < 4.5, 20.0, 10.0)
    temp = 25 - height * 6.5
    return dbz, z, x, height, melt, temp


def test_run_gives_code_30_with_elevation_and_first_gate():
    dbz, z, x, height, melt, temp = _airborne()
    kw = dict(height=height, melt=melt, temp=temp, window=10)
    plain = eccopy2d_v.run(dbz, z, x, **kw)
    assert 30 not in plain.echo_type and 38 in plain.echo_type
    up = eccopy2d_v.run(dbz, z, x, elevation=90.0, first_gate=-1, **kw)
    down = eccopy2d_v.run(dbz, z, x, elevation=np.full(x.size, -90.0), first_gate=49, **kw)
    cell = plain.echo_type == 38
    assert np.all(up.echo_type[cell] == 30)            # deep, rays up: cut off
    assert np.all(down.echo_type[cell] == 38)          # deep, rays down: reaches the ground
    assert np.array_equal(up.echo_type[~cell], plain.echo_type[~cell], equal_nan=True)
    assert up.config["first_gate"] == -1 and plain.config["first_gate"] is None
    # A ground-based zenith radar: the first gate is near the ground, so
    # it is not counted.
    ground = eccopy2d_v.run(dbz, z, x, elevation=90.0, first_gate=0, **kw)
    assert np.array_equal(ground.echo_type, plain.echo_type, equal_nan=True)


def test_run_argument_checks():
    dbz, z, x, height, melt, temp = _airborne()
    with pytest.raises(ValueError, match="both or neither"):
        eccopy2d_v.run(dbz, z, x, height=height, melt=melt, temp=temp, elevation=90.0)
    with pytest.raises(ValueError, match="sub-classification"):
        eccopy2d_v.run(dbz, z, x, elevation=90.0, first_gate=0)
    with pytest.raises(ValueError, match="shape"):
        eccopy2d_v.run(dbz, z, x, height=height, melt=melt, temp=temp,
                       elevation=np.zeros(3), first_gate=0)
    with pytest.raises(ValueError, match="outside"):
        eccopy2d_v.run(dbz, z, x, height=height, melt=melt, temp=temp,
                       elevation=90.0, first_gate=50)


def test_command_line(tmp_path):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    from eccopy import io
    from eccopy.cli import main

    dbz, z, x, height, melt, temp = _airborne()
    src = tmp_path / "in.nc"
    xr.Dataset({"DBZ": (("z", "x"), dbz), "MELT": (("z", "x"), melt), "TEMP": (("z", "x"), temp),
                "ELEV": (("x",), np.full(x.size, 90.0))},
               coords={"z": ("z", z, {"units": "km"}), "x": ("x", x, {"units": "km"})}).to_netcdf(src)
    want = eccopy2d_v.run(dbz, z, x, height=height, melt=melt, temp=temp, window=10,
                          elevation=90.0, first_gate=-1)
    for el in ("ELEV", "90"):
        out = tmp_path / f"out_{el}.nc"
        assert main(["run", str(src), str(out), "--var", "DBZ", "--height", "z", "--melt", "MELT",
                     "--temp", "TEMP", "--window", "10", "--elevation", el, "--first-gate", "-1"]) == 0
        assert np.array_equal(io.read_netcdf(out).result.echo_type, want.echo_type, equal_nan=True)
    with pytest.raises(SystemExit, match="--elevation"):
        main(["run", str(src), str(tmp_path / "x.nc"), "--var", "DBZ", "--config", str(out)])
