"""A near-surface limit per column (1.2): class_sub_2d and
eccopy2d_v.run(surf_alt_lim=...) take one value per column, for a radar
whose lowest usable height changes along the curtain."""

import json

import numpy as np
import pytest

from eccopy import eccopy2d_v
from eccopy.cli import main as cli_main
from eccopy.core.classification import class_sub_2d
from eccopy.params import ClassificationParams, WindowSpec, run_kwargs_from_config

from ._reference_impls.class_sub_reference import class_sub_reference
from .test_near_radar import _inputs


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("seed", range(6))
def test_constant_columns_equal_the_number(seed):
    cls, asl, topo, melt, temp, _ = _inputs(seed)
    one = class_sub_2d(cls, asl, topo, melt, temp, surf_alt_lim=700.0)
    cols = class_sub_2d(cls, asl, topo, melt, temp, surf_alt_lim=np.full(cls.shape[1], 700.0))
    full = class_sub_2d(cls, asl, topo, melt, temp, surf_alt_lim=np.full(cls.shape, 700.0))
    assert _same(one, cols) and _same(one, full)


@pytest.mark.parametrize("seed", range(6))
def test_per_column_limit_matches_the_reference(seed):
    cls, asl, topo, melt, temp, elev = _inputs(seed)
    lim = np.random.default_rng(seed).uniform(0, 3000, cls.shape[1])
    for el in (elev, None):
        want = class_sub_reference(cls, asl, topo, melt, temp, el, 0, lim)
        got = class_sub_2d(cls, asl, topo, melt, temp, elev=el,
                           first_row=None if el is None else 0, surf_alt_lim=lim)
        assert _same(got, want)


def test_class_sub_2d_rejects_a_wrong_shape():
    cls, asl, topo, melt, temp, _ = _inputs(0)
    with pytest.raises(ValueError, match="surf_alt_lim"):
        class_sub_2d(cls, asl, topo, melt, temp, surf_alt_lim=np.zeros(cls.shape[1] + 1))


def _curtain():
    """Two convective cells over a bottom that is 300 m up on the left
    half and 1.5 km up on the right (row 0 lowest)."""
    nz, nx = 64, 400
    z = np.arange(nz) * 0.125 + 0.0625
    x = np.arange(nx) * 1.0
    rng = np.random.default_rng(3)
    dbz = 20 + rng.normal(0, 0.8, (nz, nx))
    for c0 in (80, 280):
        dbz[:56, c0:c0 + 24] = 32 + 14 * np.cos(np.arange(24) / 2.5)[None, :]
    bottom = np.where(np.arange(nx) < 200, 0.3, 1.5)
    dbz[z[:, None] < bottom[None, :]] = np.nan
    temp = 27 - 6.5 * z
    melt = np.where(temp <= 0, 20.0, 10.0)
    height = np.broadcast_to(z[:, None], (nz, nx)).copy()
    return dbz, z, x, height, melt, temp, bottom


def test_run_per_column_limit_follows_the_bottom():
    dbz, z, x, height, melt, temp, bottom = _curtain()
    kw = dict(height=height, melt=melt, temp=temp, window=WindowSpec((6, "km")))
    stock = eccopy2d_v.run(dbz, z, x, **kw).echo_type
    # The stock 500 m test calls the right cell elevated, the left one not.
    assert np.any(stock[:, 280:304] == 32) and not np.any(stock[:, 80:104] == 32)
    # One value per column, the bottom plus a bin above the 500 m.
    lim = bottom * 1000 + 125 - 500
    cols = eccopy2d_v.run(dbz, z, x, surf_alt_lim=lim, **kw)
    assert not np.any(cols.echo_type == 32)
    assert cols.config.get("surf_alt_lim_per_column") is True
    # A number does what class_params.surf_alt_lim does, and is recorded there.
    num = eccopy2d_v.run(dbz, z, x, surf_alt_lim=1200.0, **kw)
    via_cp = eccopy2d_v.run(dbz, z, x, class_params=ClassificationParams(surf_alt_lim=1200.0),
                            **kw)
    assert _same(num.echo_type, via_cp.echo_type)
    assert num.config["class_params"]["surf_alt_lim"] == 1200.0
    assert "surf_alt_lim_per_column" not in num.config
    # NaN columns fall back to class_params.surf_alt_lim.
    with_nan = np.where(np.arange(400) < 200, np.nan, lim)
    a = eccopy2d_v.run(dbz, z, x, surf_alt_lim=with_nan, **kw).echo_type
    b = eccopy2d_v.run(dbz, z, x, surf_alt_lim=np.where(np.arange(400) < 200, 0.0, lim),
                       **kw).echo_type
    assert _same(a, b)
    assert "surf_alt_lim_per_column" not in run_kwargs_from_config(cols.config)


def test_remove_surface_echo_masks_per_column():
    dbz, z, x, height, melt, temp, bottom = _curtain()
    dbz = np.where(np.isnan(dbz), 15.0, dbz)          # echo all the way down
    lim = np.where(np.arange(400) < 200, 1000.0, 2000.0)
    r = eccopy2d_v.run(dbz, z, x, surf_alt_lim=lim, remove_surface_echo=True,
                       window=WindowSpec((6, "km")))
    low = z[:, None] < (lim / 1000.0)[None, :]
    assert np.all(np.isnan(r.echo_type[low])) and np.all(np.isfinite(r.echo_type[~low]))


def test_run_rejects_a_wrong_shape():
    dbz, z, x, *_ = _curtain()
    with pytest.raises(ValueError, match="surf_alt_lim"):
        eccopy2d_v.run(dbz, z, x, surf_alt_lim=np.zeros(5))


def test_cli_takes_a_variable_and_asks_for_it_again(tmp_path):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    dbz, z, x, height, melt, temp, bottom = _curtain()
    ds = xr.Dataset({"DBZ": (("z", "x"), dbz),
                     "TEMP": (("z", "x"), np.broadcast_to(temp[:, None], dbz.shape).copy()),
                     "MELT": (("z", "x"), np.broadcast_to(melt[:, None], dbz.shape).copy()),
                     "LIM": (("x",), bottom * 1000 + 125 - 500)},
                    coords={"z": ("z", z, {"units": "km"}), "x": ("x", x, {"units": "km"})})
    src, out = tmp_path / "in.nc", tmp_path / "out.nc"
    ds.to_netcdf(src)
    assert cli_main(["run", str(src), str(out), "--var", "DBZ", "--height", "z",
                     "--temp", "TEMP", "--melt", "MELT", "--window", "6 km",
                     "--surf-alt-lim", "LIM"]) == 0
    with xr.open_dataset(out) as back:
        cfg = json.loads(back.attrs["eccopy_config"])
        assert cfg["surf_alt_lim_per_column"] is True
    with pytest.raises(SystemExit, match="surf-alt-lim"):
        cli_main(["run", str(src), str(tmp_path / "again.nc"), "--var", "DBZ", "--height", "z",
                  "--temp", "TEMP", "--melt", "MELT", "--config", str(out)])
    assert cli_main(["run", str(src), str(tmp_path / "num.nc"), "--var", "DBZ",
                     "--height", "z", "--temp", "TEMP", "--melt", "MELT", "--window", "6 km",
                     "--surf-alt-lim", "800"]) == 0
