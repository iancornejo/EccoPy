#!/usr/bin/env python3
"""
Compare LROSE Ecco's output for the one-level MRMS grid with eccopy2d_h.

    python validation/lrose_2d_h/compare_2d_h.py ECCO_OUTPUT.nc

Reads Ecco's convectivity and echo type (the 3-D field's single level, or
the composite), runs eccopy2d_h on the same composite with matching
settings (7-km texture radius, no volume or area threshold, the defaults
otherwise) and reports agreement: convectivity, and echo type reduced to
stratiform / mixed / convective, since eccopy2d_h does not sub-classify.
Ecco builds its window from the grid's mean latitude and eccopy2d_h's
"uniform" mode from the median spacing, so windows can differ by a cell
on a large lat/lon domain.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_for_ecco import load  # noqa: E402

BASIC = {14: 1, 16: 1, 18: 1, 25: 2, 30: 3, 32: 3, 34: 3, 36: 3, 38: 3}


def _field(ds, names):
    for n in names:
        if n in ds.variables:
            a = np.ma.filled(ds[n][:].astype(float), np.nan)
            return a.reshape(a.shape[-2:])
    raise KeyError(f"none of {names} in the Ecco output")


def compare(ecco_file) -> dict:
    import netCDF4 as nc
    from eccopy import eccopy2d_h
    from eccopy.core.coords import latlon_grid_spacing
    from eccopy.params import ClassificationParams
    with nc.Dataset(ecco_file) as d:
        conv_l = _field(d, ("Convectivity3D", "ConvectivityComp", "Convectivity"))
        echo_l = _field(d, ("EchoType3D", "EchoTypeComp", "EchoType2D"))
    lat, lon, dbz = load()
    sy, sx = latlon_grid_spacing(lat, lon)
    r = eccopy2d_h.run(dbz, coords_y=sy, coords_x=sx, coord_mode="spacing", window=7.0,
                       min_convective_area=0.0, class_params=ClassificationParams())
    basic_l = np.vectorize(lambda c: BASIC.get(int(c), np.nan) if np.isfinite(c) else np.nan,
                           otypes=[float])(echo_l)
    both = np.isfinite(conv_l) & np.isfinite(r.convectivity)
    valid = np.isfinite(basic_l) | np.isfinite(r.echo_type)
    same = (basic_l == r.echo_type) | (np.isnan(basic_l) & np.isnan(r.echo_type))
    return dict(points_with_convectivity=int(both.sum()),
                convectivity_max_abs_diff=float(np.max(np.abs(conv_l - r.convectivity)[both]))
                if both.any() else 0.0,
                echo_type_agreement=float(np.mean(same[valid])) if valid.any() else 1.0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    for k, v in compare(sys.argv[1]).items():
        print(f"{k}: {v:.6g}" if isinstance(v, float) else f"{k}: {v}")
