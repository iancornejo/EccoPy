"""The validation harnesses' own plumbing (validation/), checked with
EccoPy standing in for the reference so the expected answer is exact.
The real comparisons need MATLAB, LROSE or Octave; see validation/README.md."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

VALIDATION = Path(__file__).resolve().parents[2] / "validation"
pytestmark = pytest.mark.skipif(not VALIDATION.is_dir(), reason="validation/ not present")


@pytest.fixture(autouse=True)
def _path(monkeypatch):
    monkeypatch.syspath_prepend(str(VALIDATION))
    monkeypatch.syspath_prepend(str(VALIDATION / "lrose_2d_h"))


def test_compare_1d_round_trip(tmp_path):
    pytest.importorskip("netCDF4")
    from scipy.io import loadmat, savemat
    import compare_1d
    from eccopy import eccopy1d
    inp, out = tmp_path / "in.mat", tmp_path / "matlab.mat"
    compare_1d.export(inp)
    s = loadmat(inp)
    assert s["dbz"].shape[0] == 1 and float(s["pixRad"].item()) == 7
    r = eccopy1d.run(s["dbz"][0], np.arange(s["dbz"].shape[1], dtype=float), window=7)
    tex = r.texture.copy()
    tex[-1] = np.nan                              # MATLAB's loop skips the last point
    savemat(out, dict(dbzText=tex[None], convectivity=r.convectivity[None],
                      classBasic=r.echo_type[None]))
    res = compare_1d.compare(inp, out)
    assert res["echo_type_agreement"] == 1.0 and res["texture_max_abs_diff"] == 0.0


def test_lrose_2d_h_round_trip(tmp_path):
    nc = pytest.importorskip("netCDF4")
    import compare_2d_h
    import export_for_ecco
    from eccopy import eccopy2d_h
    from eccopy.core.coords import latlon_grid_spacing
    f = tmp_path / "one_level.nc"
    export_for_ecco.export(f)
    with nc.Dataset(f) as d:
        assert d["DBZ"].shape[:2] == (1, 1) and d["lat"][1] > d["lat"][0]
    lat, lon, dbz = export_for_ecco.load()
    sy, sx = latlon_grid_spacing(lat, lon)
    r = eccopy2d_h.run(dbz, coords_y=sy, coords_x=sx, coord_mode="spacing", window=7.0,
                       min_convective_area=0.0)
    fake = tmp_path / "ecco_out.nc"
    sub = np.where(r.echo_type == 1, 14, np.where(r.echo_type == 2, 25,
                                                  np.where(r.echo_type == 3, 36, np.nan)))
    with nc.Dataset(fake, "w") as d:
        for n, k in (("time", 1), ("z", 1), ("y", dbz.shape[0]), ("x", dbz.shape[1])):
            d.createDimension(n, k)
        d.createVariable("EchoType3D", "f4", ("time", "z", "y", "x"))[0, 0] = sub
        d.createVariable("Convectivity3D", "f4", ("time", "z", "y", "x"))[0, 0] = r.convectivity
    res = compare_2d_h.compare(fake)
    assert res["echo_type_agreement"] == 1.0
    assert res["convectivity_max_abs_diff"] < 1e-6        # float32 in the fake file


@pytest.mark.skipif(shutil.which("octave-cli") is None or not os.environ.get("ECCO_V_FUNCTIONS"),
                    reason="needs octave-cli and ECCO_V_FUNCTIONS=<lrose-ecco ecco-v_functions>")
def test_octave_texture_check():
    pytest.importorskip("netCDF4")
    import octave_texture_check
    for r in octave_texture_check.check(Path(os.environ["ECCO_V_FUNCTIONS"])).values():
        assert r["missing_differs"] == 0 and r["max_abs_diff_db"] < 1e-9
