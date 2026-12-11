"""Instrument presets, dbz_base by band and the grid-spacing window."""

from pathlib import Path

import numpy as np
import pytest

from eccopy import eccopy2d_v, eccopy3d, presets
from eccopy.params import WindowSpec

# (pixRad, upperLimDBZ, dbzBase, enlargeMixed, enlargeConv, surfAltLim,
#  masks reflectivity below surfAltLim) as set in each lrose-ecco driver.
DRIVERS = {
    "spol_rhi": (132, 35, 0, 5, 5, 1000, True),
    "seapol_rhi": (105, 30, 0, 3, 3, 1500, False),
    "spol_rhi_gridded": (19, 29, 0, 5, 3, 200, True),
    "apr3": (5, 30, 0, 4, 3, 1000, True),
    "cloudsat": (3, 20, -20, 5, 3, 0, False),
    "cloudnet": (19, 12, -10, 1, 1, 0, False),
}


@pytest.mark.parametrize("name", sorted(DRIVERS))
def test_driver_values(name):
    pix, upper, base, emix, econv, surf, masks = DRIVERS[name]
    p = presets.get(name)
    kw = p.kwargs()
    assert p.module == "eccopy2d_v" and kw["window"] == pix
    tp, cp = kw["texture_params"], kw["class_params"]
    assert (tp.texture_limit_high, tp.dbz_base) == (upper, base)
    assert (cp.enlarge_mixed, cp.enlarge_conv, cp.surf_alt_lim) == (emix, econv, surf)
    assert (cp.max_convectivity_for_stratiform, cp.min_convectivity_for_convective) == (0.4, 0.5)
    assert kw.get("remove_surface_echo", False) is masks
    assert p.source.endswith(".m") and p.notes


def test_velocity_presets_and_fresh_objects():
    for name in ("cloudnet", "hcr"):
        tp = presets.get(name).texture_params()
        assert (tp.texture_limit_high, tp.dbz_base, tp.vel_base, tp.vel_texture_limit_high) == \
            (12, -10, -20, 5)
    assert presets.get("hcr").window.base_kind == "time_s"
    a, b = presets.get("apr3").kwargs(), presets.get("APR3").kwargs()
    assert a["texture_params"] is not b["texture_params"]
    with pytest.raises(KeyError, match="available"):
        presets.get("nexrad")


@pytest.mark.parametrize("name", presets.available())
def test_every_preset_runs(name):
    p = presets.get(name)
    rng = np.random.default_rng(1)
    if p.module == "eccopy3d":
        dbz = 20 + rng.normal(0, 5, (6, 30, 30))
        z = np.arange(6) * 1.0 + 0.5
        r = eccopy3d.run(dbz, z, np.arange(30) * 2.5, np.arange(30) * 2.5, height=z, **p.kwargs())
    else:
        nz, nx = 30, 400
        dbz = 15 + 10 * np.sin(np.arange(nx) / 11.0)[None, :] + rng.normal(0, 2, (nz, nx))
        z = np.arange(nz) * 0.25
        x = np.arange(nx) * (0.1 if name == "hcr" else 0.25)   # seconds for HCR
        vel = rng.normal(0, 2, (nz, nx)) if p.texture_params().vel_texture_limit_high and \
            name in ("cloudnet", "hcr") else None
        r = eccopy2d_v.run(dbz, z, x, vel=vel, **p.kwargs())
    assert np.isfinite(r.convectivity).any()


def test_gridded_window_note_holds():
    f = Path(__file__).resolve().parents[2] / "notebooks" / "data" / "spol_rhi_20220526.nc"
    if not f.exists():
        pytest.skip("sample data not present")
    nc = pytest.importorskip("netCDF4")
    with nc.Dataset(f) as ds:
        dbz = np.ma.filled(ds["DBZ_F"][:].astype(float), np.nan)
        z = ds["Z"][:].astype(float) / 1000
        x = ds["R"][:].astype(float) / 1000
    kw = presets.get("spol_rhi_gridded").kwargs()
    a = eccopy2d_v.run(dbz, z, x, **kw)
    kw["window"] = WindowSpec((4.75, "km"))
    b = eccopy2d_v.run(dbz, z, x, **kw)
    assert np.array_equal(a.echo_type, b.echo_type, equal_nan=True)
    assert np.array_equal(a.convectivity, b.convectivity, equal_nan=True)


def test_dbz_base_for_band():
    assert [presets.dbz_base_for_band(b) for b in ("S", "c", "X", "Ku", "Ka", "w")] == \
        [0, 0, 0, 0, -10, -10]
    with pytest.raises(ValueError, match="band"):
        presets.dbz_base_for_band("L")


def test_window_for_grid():
    km = lambda d: presets.window_for_grid(d).base_value / 1000
    assert km(1) == 7 and km(5) == 12.5 and km(0.5) == 7
    assert km(3) == pytest.approx(9.75) and km(2.5) == pytest.approx(9.0625, abs=1e-3)
    with pytest.warns(UserWarning, match="coarser"):
        assert km(9) == pytest.approx(18.0)
    with pytest.raises(ValueError):
        presets.window_for_grid(0)


def test_command_line_preset(tmp_path):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    from eccopy import io
    from eccopy.cli import main

    rng = np.random.default_rng(2)
    nz, nx = 20, 300
    dbz = 15 + 10 * np.sin(np.arange(nx) / 11.0)[None, :] + rng.normal(0, 2, (nz, nx))
    z, x = np.arange(nz) * 0.25, np.arange(nx) * 1.1
    src = tmp_path / "in.nc"
    xr.Dataset({"DBZ": (("z", "x"), dbz)},
               coords={"z": ("z", z, {"units": "km"}), "x": ("x", x, {"units": "km"})}).to_netcdf(src)
    out = tmp_path / "o.nc"
    assert main(["run", str(src), str(out), "--var", "DBZ", "--preset", "cloudsat",
                 "--texture-params", '{"texture_limit_high": 22}']) == 0
    cfg = io.read_netcdf(out).config
    assert cfg["window"] is None or cfg["window"] == {"pixels": 3}
    assert cfg["texture_params"]["texture_limit_high"] == 22 and cfg["texture_params"]["dbz_base"] == -20
    with pytest.raises(SystemExit):
        main(["run", str(src), str(out), "--var", "DBZ", "--preset", "cloudsat", "--config", str(out)])
    with pytest.raises(SystemExit, match="eccopy3d"):
        main(["run", str(src), str(out), "--var", "DBZ", "--preset", "gpm_dpr_3d", "--module", "2dv"])
