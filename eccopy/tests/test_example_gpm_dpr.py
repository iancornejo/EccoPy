"""The GPM DPR 3-D example: its 2A reader on fake granules of both
layouts, and the resample-and-run steps."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "example_gpm_dpr_3d.py"
pytestmark = pytest.mark.skipif(not EXAMPLE.exists(), reason="examples/ not present")


def _module():
    spec = importlib.util.spec_from_file_location("example_gpm_dpr_3d", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("layout", ["v7_dpr", "v6_ku"])
def test_reader_and_run(tmp_path, layout):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("xarray")
    ex = _module()
    g = ex.synthetic_granule(nscan=30, nray=49, nbin=176)
    z = np.where(np.isfinite(g["dbz"]), g["dbz"], -9999.9).astype(np.float32)
    group, zname = ("FS", "zFactorFinal") if layout == "v7_dpr" else ("NS", "zFactorCorrected")
    if layout == "v7_dpr":
        z = np.stack([z, z - 3], axis=-1)            # Ku, Ka
    f = tmp_path / "2A.fake.HDF5"
    with h5py.File(f, "w") as h:
        grp = h.create_group(group)
        grp["Latitude"], grp["Longitude"] = g["lat"], g["lon"]
        grp.create_group("SLV")[zname] = z
        grp.create_group("PRE")["height"] = (g["height_km"] * 1000).astype(np.float32)
        grp.create_group("CSF")["typePrecip"] = np.where(
            g["ptype"] > 0, g["ptype"] * 10000000 + 1234, -1111).astype(np.int32)
    r = ex.read_granule(f)
    assert np.array_equal(r["ptype"], g["ptype"])
    assert np.array_equal(r["dbz"], g["dbz"].astype(np.float32), equal_nan=True)
    assert np.allclose(r["height_km"], g["height_km"])
    da, gpm = ex.to_grid(r)
    assert da.dims == ("height", "lat", "lon") and gpm.shape == da.shape[1:]
    assert np.isfinite(da.values).any()
    ex.main(f)
