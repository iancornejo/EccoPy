#!/usr/bin/env python3
"""
Run ECCO-V's f_reflTexture.m in GNU Octave and compare it with EccoPy's
1-D texture (eccopy1d, and eccopy2d_v row by row).

    python validation/octave_texture_check.py /path/to/lrose-ecco/ecco-v/ecco-v_functions

Needs octave-cli (with the image package, for padarray) and netCDF4. Two
adjustments let the MATLAB file run in Octave 8, neither of which changes
a value: Octave lacks fillmissing, so octave_shim/fillmissing.m supplies
the one call ECCO-V makes, from MATLAB's documented behaviour; and Octave's
sum has no 'omitnan', so a copy of f_reflTexture.m without it is used
(after the fill the window holds no NaN, except in all-missing rows, whose
texture is missing either way). MATLAB's loop never fills the last point,
so that point is left out.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "notebooks" / "data"


def cases():
    import netCDF4 as nc
    sys.path.insert(0, str(HERE))
    from compare_1d import disdrometer_dbz
    with nc.Dataset(DATA / "spol_rhi_20220526.nc") as d:
        spol = np.ma.filled(d["DBZ_F"][:].astype(float), np.nan)
    return {"S-Pol RHI rows (41 x 601), pixRad 19": (spol, 19, 0.0),
            "disdrometer series (1 x 1440), pixRad 7": (disdrometer_dbz()[None, :], 7, 0.0)}


def check(ecco_v_functions: Path) -> dict:
    from scipy.io import loadmat, savemat
    from eccopy.core.texture import refl_texture_1d
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(HERE / "octave_shim" / "fillmissing.m", tmp)
        src = (Path(ecco_v_functions) / "f_reflTexture.m").read_text()
        (tmp / "f_reflTexture.m").write_text(src.replace(",'omitnan'", ""))
        (tmp / "run_tex.m").write_text(
            "pkg load image\ns = load('in.mat');\n"
            "tex = f_reflTexture(s.dbz, s.pixRad, s.dbzBase);\nsave('-v7', 'out.mat', 'tex');\n")
        for name, (dbz, pix, base) in cases().items():
            savemat(tmp / "in.mat", {"dbz": dbz, "pixRad": float(pix), "dbzBase": base})
            subprocess.run(["octave-cli", "--no-gui", "-q", "run_tex.m"], cwd=tmp, check=True,
                           capture_output=True, timeout=1800)
            ref = loadmat(tmp / "out.mat")["tex"][:, :-1]
            got = refl_texture_1d(dbz, pix, dbz_base=base)[:, :-1]
            both = np.isfinite(ref) & np.isfinite(got)
            out[name] = dict(points=int(both.sum()),
                             missing_differs=int(np.sum(np.isfinite(ref) != np.isfinite(got))),
                             max_abs_diff_db=float(np.max(np.abs(ref - got)[both])))
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    for name, r in check(Path(argv[0])).items():
        print(f"{name}: {r['points']} points, missing differs at {r['missing_differs']}, "
              f"max |difference| {r['max_abs_diff_db']:.1e} dB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
