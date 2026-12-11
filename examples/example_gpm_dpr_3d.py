#!/usr/bin/env python3
"""
EccoPy-3D on a GPM DPR swath, as the 3-D ECCO paper did.

Dixon and Romatschke (2022) ran ECCO on GPM DPR Ku-band volumes resampled
to a 0.025-degree (~2.5 km) latitude-longitude grid, with
texture_limit_high lowered to 25 dBZ so that GPM convectivity compares with
MRMS's, and found 84% (88%) of GPM stratiform (convective) echo classified
by ECCO as stratiform (convective) or mixed. This script does the same
steps on one granule: read the 2A product, resample it to that grid,
run eccopy3d with the paper's settings (presets.get("gpm_dpr_3d")) and
compare ECCO's column composite with GPM's own typePrecip.

    python examples/example_gpm_dpr_3d.py 2A.GPM.DPR.V9-....HDF5   # or 2A.GPM.Ku
    python examples/example_gpm_dpr_3d.py                          # synthetic swath
    python examples/example_gpm_dpr_3d.py FILE --outdir figs       # also a figure

Reading a granule needs h5py and the grid step needs xarray:

    pip install h5py "eccopy[xarray]"

Without a file it builds a small synthetic swath with the same layout, so
the steps can be followed end to end; its numbers mean nothing. The
reader handles version 7 (FS group, zFactorFinal) and version 6 (NS group,
zFactorCorrected) files; the resampling (nearest footprint across, linear
between range bins up the column) is this example's choice, not the
paper's, which does not describe its own.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from eccopy import presets
from eccopy import xr as exr

GRID_DEG = 0.025                               # the paper's grid
HEIGHTS_KM = np.arange(0.5, 15.01, 0.25)       # levels to resample onto
FOOTPRINT_KM = 3.0                             # nearest footprint within this


def read_granule(path) -> dict:
    """Latitude, longitude, Ku reflectivity (dBZ), bin height (km) and
    GPM's major precipitation type (1 stratiform, 2 convective, 3 other)."""
    import h5py

    with h5py.File(path, "r") as f:
        group = "FS" if "FS" in f else "NS"
        g = f[group]
        zname = "zFactorFinal" if "zFactorFinal" in g["SLV"] else "zFactorCorrected"
        z = np.asarray(g["SLV"][zname][...], dtype=np.float32)
        if z.ndim == 4:                         # 2A-DPR: (scan, ray, bin, Ku/Ka)
            z = z[..., 0]
        height = np.asarray(g["PRE"]["height"][...], dtype=np.float32) / 1000.0
        ptype = np.asarray(g["CSF"]["typePrecip"][...])
        lat = np.asarray(g["Latitude"][...], dtype=float)
        lon = np.asarray(g["Longitude"][...], dtype=float)
    z[z < -100] = np.nan                        # -9999.9 missing, -28888 clutter
    major = np.where(ptype > 0, ptype // 10000000, 0)
    return dict(lat=lat, lon=lon, dbz=z, height_km=height, ptype=major)


def synthetic_granule(nscan: int = 80, nray: int = 49, nbin: int = 176) -> dict:
    """A swath with the 2A layout: bins from the top (~22 km) down."""
    rng = np.random.default_rng(1)
    s, r = np.meshgrid(np.arange(nscan), np.arange(nray), indexing="ij")
    lat = 25.0 + 0.045 * s
    lon = 120.0 + 0.05 * (r - nray // 2) + 0.01 * s
    height = np.broadcast_to(np.linspace(22.0, 0.0, nbin, dtype=np.float32), (nscan, nray, nbin))
    dbz = np.full((nscan, nray, nbin), np.nan, dtype=np.float32)
    base = np.full((nscan, nray), np.nan)
    for _ in range(6):
        cs, cr, w = rng.uniform(0, nscan), rng.uniform(0, nray), rng.uniform(3, 9)
        d = np.hypot(s - cs, r - cr) / w
        base = np.where(d < 1, np.fmax(base, 46 - 22 * d + rng.normal(0, 1.5, d.shape)), base)
    shield = np.exp(-((s - nscan / 2) / (0.4 * nscan)) ** 2 - ((r - nray / 2) / (0.6 * nray)) ** 2)
    strat = np.isnan(base) & (shield > 0.35)
    base = np.where(strat, 22 + 6 * shield + rng.normal(0, 0.8, base.shape), base)
    top = np.where(base > 38, 10.0, 6.0)
    for k in range(nbin):
        h = height[0, 0, k]
        dbz[:, :, k] = np.where(h < top, base - 1.5 * np.clip(h - 4.5, 0, None), np.nan)
    ptype = np.where(np.isnan(base), 0, np.where(base > 38, 2, 1))
    return dict(lat=lat, lon=lon, dbz=dbz, height_km=height, ptype=ptype)


def to_grid(g: dict):
    """Resample the swath to GRID_DEG x GRID_DEG and HEIGHTS_KM. Returns a
    (height, lat, lon) DataArray of dBZ and the (lat, lon) GPM type."""
    import xarray as xr
    from scipy.spatial import cKDTree

    nscan, nray, nbin = g["dbz"].shape
    # Each ray's profile onto the fixed heights (bins run top-down).
    prof = np.full((nscan * nray, HEIGHTS_KM.size), np.nan, dtype=np.float32)
    zz = g["dbz"].reshape(-1, nbin)
    hh = g["height_km"].reshape(-1, nbin)
    for i in range(zz.shape[0]):
        ok = np.isfinite(zz[i]) & np.isfinite(hh[i])
        if ok.sum() >= 2:
            h, v = hh[i][ok][::-1], zz[i][ok][::-1]
            prof[i] = np.interp(HEIGHTS_KM, h, v, left=np.nan, right=np.nan)

    lat0 = float(np.nanmean(g["lat"]))
    kx = 111.2 * np.cos(np.deg2rad(lat0))
    tree = cKDTree(np.column_stack((g["lon"].ravel() * kx, g["lat"].ravel() * 111.2)))
    lats = np.arange(np.nanmin(g["lat"]), np.nanmax(g["lat"]) + GRID_DEG, GRID_DEG)
    lons = np.arange(np.nanmin(g["lon"]), np.nanmax(g["lon"]) + GRID_DEG, GRID_DEG)
    LO, LA = np.meshgrid(lons, lats)
    dist, idx = tree.query(np.column_stack((LO.ravel() * kx, LA.ravel() * 111.2)))
    near = dist <= FOOTPRINT_KM
    vol = np.full((HEIGHTS_KM.size, lats.size * lons.size), np.nan, dtype=np.float32)
    vol[:, near] = prof[idx[near]].T
    ptype = np.zeros(lats.size * lons.size, dtype=int)
    ptype[near] = g["ptype"].ravel()[idx[near]]
    coords = {"height": ("height", HEIGHTS_KM, {"units": "km"}),
              "lat": ("lat", lats, {"units": "degrees_north"}),
              "lon": ("lon", lons, {"units": "degrees_east"})}
    da = xr.DataArray(vol.reshape(HEIGHTS_KM.size, lats.size, lons.size),
                      dims=("height", "lat", "lon"), coords=coords, name="DBZ")
    return da, ptype.reshape(lats.size, lons.size)


def compare(comp_echo: np.ndarray, gpm_type: np.ndarray) -> None:
    """The paper's comparison: ECCO's composite type for GPM's strat/conv."""
    strat = np.isin(comp_echo, [14, 16, 18])
    mixed = comp_echo == 25
    conv = np.isin(comp_echo, [30, 32, 34, 36, 38])
    for code, name in ((1, "stratiform"), (2, "convective")):
        sel = (gpm_type == code) & (strat | mixed | conv)
        if not sel.any():
            print(f"  GPM {name}: no columns")
            continue
        f = [100 * np.mean(m[sel]) for m in (strat, mixed, conv)]
        print(f"  GPM {name:10s} ({sel.sum():5d} columns): ECCO stratiform {f[0]:5.1f}%, "
              f"mixed {f[1]:5.1f}%, convective {f[2]:5.1f}%")
    print("  (paper: 84% of GPM stratiform is ECCO stratiform or mixed, "
          "88% of GPM convective is ECCO convective or mixed)")


def main(path: Optional[Path] = None, outdir: Optional[Path] = None) -> None:
    g = read_granule(path) if path else synthetic_granule()
    print(f"{'granule ' + str(path) if path else 'synthetic swath'}: "
          f"{g['dbz'].shape[0]} scans x {g['dbz'].shape[1]} rays x {g['dbz'].shape[2]} bins")
    da, gpm_type = to_grid(g)
    print(f"grid: {da.sizes['height']} levels x {da.sizes['lat']} x {da.sizes['lon']} "
          f"at {GRID_DEG} deg, {np.isfinite(da.values).mean():.1%} of points with echo")

    preset = presets.get("gpm_dpr_3d")
    print(f"settings: {preset.source}; texture_limit_high "
          f"{preset.texture['texture_limit_high']} dBZ, window {preset.window}")
    ds = exr.run(da, module="eccopy3d", **preset.kwargs())
    comp = ds["echo_type_comp"].values
    print(f"clumps: {ds.attrs['eccopy_n_clumps']}")
    compare(comp, gpm_type)

    if outdir is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from eccopy.core.colormaps import echo_type_cmap, echo_type_norm, remap_echo_type

        outdir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        from matplotlib.colors import BoundaryNorm, ListedColormap
        shown = np.where(np.isin(comp, [14, 16, 18, 25, 30, 32, 34, 36, 38]), comp, np.nan)
        ax[0].pcolormesh(da["lon"], da["lat"], remap_echo_type(shown), cmap=echo_type_cmap(),
                         norm=echo_type_norm(), shading="nearest")
        ax[0].set_title("ECCO composite echo type")
        ax[1].pcolormesh(da["lon"], da["lat"], np.where(gpm_type > 0, gpm_type, np.nan),
                         cmap=ListedColormap(["#4a7fc1", "#d1453b", "#9a9a9a"]),
                         norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3), shading="nearest")
        ax[1].set_title("GPM typePrecip (1 strat, 2 conv, 3 other)")
        for a in ax:
            a.set_xlabel("longitude")
        ax[0].set_ylabel("latitude")
        fig.tight_layout()
        out = outdir / "example_gpm_dpr_3d.png"
        fig.savefig(out, dpi=110)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("granule", nargs="?", type=Path, default=None,
                    help="a GPM 2A-DPR or 2A-Ku HDF5 file (default: a synthetic swath)")
    ap.add_argument("--outdir", type=Path, default=None,
                    help="write a figure here (needs matplotlib)")
    a = ap.parse_args()
    main(a.granule, a.outdir)
