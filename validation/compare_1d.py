#!/usr/bin/env python3
"""
Check eccopy1d against ECCO-V's MATLAB functions on the same series.

    python validation/compare_1d.py export input_1d.mat [--pixrad 7]
    (MATLAB) run_ecco_v_1d('input_1d.mat', 'matlab_1d.mat')
    python validation/compare_1d.py compare input_1d.mat matlab_1d.mat

`export` writes the bundled disdrometer series (reflectivity from the drop
size distribution, as the eccopy1d notebook derives it) and the settings;
`compare` runs eccopy1d with the same settings and reports agreement.
eccopy1d's own short-run filter (min_convective_length) has no MATLAB
counterpart and is left off. MATLAB's texture loop never fills the last
point, so it is left out of the texture comparison.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "notebooks" / "data" / "disdrometer_dsd_20080627.nc"


def disdrometer_dbz(path=DATA) -> np.ndarray:
    """Reflectivity (dBZ) from the bundled 1-min drop size distributions:
    Z = sum N(D) D^6 dD."""
    import netCDF4 as nc
    with nc.Dataset(path) as d:
        nd = np.ma.filled(d["Nd"][:].astype(float), np.nan)
        D = np.ma.filled(d["particle_size"][:].astype(float), np.nan)
        dD = np.ma.filled(d["particle_size_bin_width"][:].astype(float), np.nan)
    if nd.shape[-1] != D.size:
        nd = nd.T
    z = np.nansum(nd * D ** 6 * dD, axis=-1)
    return np.where(z > 0, 10 * np.log10(np.where(z > 0, z, 1.0)), np.nan)


def export(out, pixrad=7, dbz=None):
    from scipy.io import savemat
    from eccopy.params import ClassificationParams, TextureParams
    tp, cp = TextureParams(), ClassificationParams()
    dbz = disdrometer_dbz() if dbz is None else np.asarray(dbz, float)
    savemat(out, dict(dbz=dbz.reshape(1, -1), pixRad=float(pixrad), dbzBase=tp.dbz_base,
                      upperLimDBZ=tp.texture_limit_high,
                      stratMixed=cp.max_convectivity_for_stratiform,
                      mixedConv=cp.min_convectivity_for_convective,
                      enlargeMixed=float(cp.enlarge_mixed), enlargeConv=float(cp.enlarge_conv)))


def compare(inp, matlab) -> dict:
    from scipy.io import loadmat
    from eccopy import eccopy1d
    from eccopy.params import ClassificationParams, TextureParams
    s, m = loadmat(inp), loadmat(matlab)
    dbz = s["dbz"][0]
    tp = TextureParams(dbz_base=float(s["dbzBase"].item()), texture_limit_high=float(s["upperLimDBZ"].item()))
    cp = ClassificationParams(max_convectivity_for_stratiform=float(s["stratMixed"].item()),
                              min_convectivity_for_convective=float(s["mixedConv"].item()),
                              enlarge_mixed=int(s["enlargeMixed"].item()), enlarge_conv=int(s["enlargeConv"].item()))
    r = eccopy1d.run(dbz, np.arange(dbz.size, dtype=float), window=int(s["pixRad"].item()),
                     texture_params=tp, class_params=cp)
    tex_m, tex_e = m["dbzText"][0][:-1], r.texture[:-1]
    both = np.isfinite(tex_m) & np.isfinite(tex_e)
    em, ee = m["classBasic"][0], r.echo_type
    valid = np.isfinite(em) | np.isfinite(ee)
    same = (em == ee) | (np.isnan(em) & np.isnan(ee))
    out = dict(points=int(dbz.size),
               texture_max_abs_diff=float(np.max(np.abs(tex_m - tex_e)[both])) if both.any() else 0.0,
               texture_missing_differs=int(np.sum(np.isfinite(tex_m) != np.isfinite(tex_e))),
               echo_type_agreement=float(np.mean(same[valid])) if valid.any() else 1.0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("out"); e.add_argument("--pixrad", type=int, default=7)
    c = sub.add_parser("compare"); c.add_argument("input"); c.add_argument("matlab")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        export(a.out, a.pixrad)
        print(f"wrote {a.out}")
    else:
        for k, v in compare(a.input, a.matlab).items():
            print(f"{k}: {v:.6g}" if isinstance(v, float) else f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
