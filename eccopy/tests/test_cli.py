"""The `eccopy` command: run on a NetCDF file, repeat from --config, info."""

import json
import subprocess
import sys

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("netCDF4")

from eccopy import eccopy3d, io  # noqa: E402
from eccopy.cli import main  # noqa: E402
from eccopy.params import TextureParams, WindowSpec  # noqa: E402


def _input(tmp_path):
    rng = np.random.default_rng(0)
    nz, ny, nx = 8, 40, 50
    z = np.arange(nz) * 1.0 + 0.5
    yy, xx = np.mgrid[0:ny, 0:nx]
    cells = 22 * np.exp(-((yy - 20) ** 2 + (xx - 25) ** 2) / 30.0)
    dbz = np.empty((nz, ny, nx), np.float32)
    for k, h in enumerate(z):
        v = 25 + cells - 2.5 * max(h - 4.5, 0) + rng.normal(0, 1.5, (ny, nx))
        v[h > 5 + cells / 3] = np.nan
        dbz[k] = v
    ds = xr.Dataset({"DBZ": (("z", "y", "x"), dbz, {"units": "dBZ"})},
                    coords={"z": ("z", z, {"units": "km"}),
                            "y": ("y", np.arange(ny) * 1.0, {"units": "km"}),
                            "x": ("x", np.arange(nx) * 1.0, {"units": "km"})})
    f = tmp_path / "in.nc"
    ds.to_netcdf(f)
    return f, dbz, z


def test_run_matches_api_and_repeats_from_config(tmp_path, capsys):
    f, dbz, z = _input(tmp_path)
    out = tmp_path / "out.nc"
    rc = main(["run", str(f), str(out), "--var", "DBZ", "--window", "5 km", "--dtype", "float32",
               "--texture-params", '{"texture_limit_high": 25}', "--names", "lrose", "--keep-dbz"])
    assert rc == 0
    want = eccopy3d.run(dbz, z, np.arange(40) * 1.0, np.arange(50) * 1.0, height=z,
                        window=WindowSpec((5, "km")), dtype=np.float32,
                        texture_params=TextureParams(texture_limit_high=25.0))
    back = io.read_netcdf(out)
    assert np.array_equal(back.result.echo_type, want.echo_type)
    assert np.array_equal(back.result.convectivity, want.convectivity, equal_nan=True)
    assert back.config["texture_params"]["texture_limit_high"] == 25
    out2 = tmp_path / "again.nc"
    assert main(["run", str(f), str(out2), "--var", "DBZ", "--config", str(out)]) == 0
    assert np.array_equal(io.read_netcdf(out2).result.echo_type, want.echo_type)
    assert main(["info", str(out)]) == 0
    text = capsys.readouterr().out
    assert "eccopy3d" in text and "convective clumps" in text


def test_config_json_file_and_overrides(tmp_path):
    f, dbz, z = _input(tmp_path)
    r = eccopy3d.run(dbz, z, np.arange(40) * 1.0, np.arange(50) * 1.0, height=z, window=7.0)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(r.config))
    out = tmp_path / "c.nc"
    assert main(["run", str(f), str(out), "--var", "DBZ", "--config", str(cfg),
                 "--class-params", '{"min_valid_volume_for_convective": 10}', "--no-texture"]) == 0
    back = io.read_netcdf(out)
    assert back.config["class_params"]["min_valid_volume_for_convective"] == 10
    assert back.config["window"] == {"value": 7.0, "unit": "km"} and back.result.texture is None


def test_python_dash_m_version():
    p = subprocess.run([sys.executable, "-m", "eccopy", "--version"], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.startswith("eccopy ")
