#!/usr/bin/env python3
"""
Write the bundled MRMS composite as a one-level CF NetCDF grid for LROSE
Ecco, to check eccopy2d_h against ConvStratFinder on the same field.

    python validation/lrose_2d_h/export_for_ecco.py mrms_one_level.nc

See validation/README.md for the Ecco parameters and the comparison.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "notebooks" / "data" / "mrms_composite_20211215.nc"
TIME = 1639607880                      # 2021-12-15 22:38 UTC, the MRMS composite's time


def load():
    import netCDF4 as nc
    with nc.Dataset(DATA) as d:
        lat = np.asarray(d["latitude"][:], dtype=float)
        lon = np.asarray(d["longitude"][:], dtype=float)
        dbz = np.ma.filled(d["MergedReflectivityQCComposite"][:].astype(np.float32), np.nan)
    if lat[0] > lat[-1]:                # LROSE grids run south to north
        lat, dbz = lat[::-1], dbz[::-1]
    lon = np.where(lon > 180, lon - 360, lon)
    return lat, lon, dbz


def export(out):
    import netCDF4 as nc
    lat, lon, dbz = load()
    with nc.Dataset(out, "w") as d:
        d.Conventions = "CF-1.6"
        d.title = "MRMS MergedReflectivityQCComposite, 2021-12-15 22:38 UTC, one level"
        for name, n in (("time", 1), ("z", 1), ("lat", lat.size), ("lon", lon.size)):
            d.createDimension(name, n)
        t = d.createVariable("time", "f8", ("time",))
        t.units, t.standard_name = "seconds since 1970-01-01T00:00:00Z", "time"
        t[:] = TIME
        z = d.createVariable("z", "f4", ("z",))
        z.units, z.positive, z.standard_name = "km", "up", "altitude"
        z[:] = 1.0
        for name, vals, units, std in (("lat", lat, "degrees_north", "latitude"),
                                       ("lon", lon, "degrees_east", "longitude")):
            v = d.createVariable(name, "f8", (name,))
            v.units, v.standard_name = units, std
            v[:] = vals
        crs = d.createVariable("grid_mapping_0", "i4")
        crs.grid_mapping_name = "latitude_longitude"
        v = d.createVariable("DBZ", "f4", ("time", "z", "lat", "lon"), fill_value=-9999.0, zlib=True)
        v.units, v.long_name, v.grid_mapping = "dBZ", "reflectivity", "grid_mapping_0"
        v[0, 0] = np.where(np.isfinite(dbz), dbz, -9999.0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    export(sys.argv[1])
    print(f"wrote {sys.argv[1]}")
