#!/usr/bin/env python3
"""
Time and peak memory of each EccoPy module on standard synthetic cases.

    python benchmarks/run_benchmarks.py              # every case
    python benchmarks/run_benchmarks.py 3d 2dv       # cases whose name starts so
    python benchmarks/run_benchmarks.py --list

Each case runs in its own process: the data are built, Numba is warmed up
on a small copy, and then one run() is timed while a thread samples the
process's resident memory. "Peak" is the most memory the run added above
what was resident just before it (the input data included in that
baseline, not in the peak), per point and in MB. The cases are synthetic
and fixed (seeded), so the numbers in a CHANGELOG can be reproduced on
the same machine; they are not meant to compare machines.

Linux reads memory from /proc; elsewhere psutil is used if installed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np


def _rss() -> int:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        import psutil
        return psutil.Process().memory_info().rss


def _cells(shape, n, seed, r=(6, 40), peak=48.0):
    """Reflectivity cells on NaN, the same for every run (seeded)."""
    rng = np.random.default_rng(seed)
    ny, nx = shape
    out = np.full(shape, np.nan, dtype=np.float32)
    for _ in range(n):
        cy, cx, rad = rng.uniform(0, ny), rng.uniform(0, nx), rng.uniform(*r)
        y0, y1 = max(0, int(cy - rad)), min(ny, int(cy + rad) + 1)
        x0, x1 = max(0, int(cx - rad)), min(nx, int(cx + rad) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(yy - cy, xx - cx) / rad
        v = np.where(d < 1, peak - 28 * d + rng.normal(0, 2.5, d.shape), np.nan)
        out[y0:y1, x0:x1] = np.fmax(out[y0:y1, x0:x1], v)
    return out


def _volume(nz, ny, nx, seed=0):
    base = _cells((ny, nx), max(1, ny * nx // 8000), seed)
    vol = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    for k in range(min(nz, 15)):
        vol[k] = base - 1.3 * k
    return vol


def case_1d(dtype):
    from eccopy import eccopy1d
    n = 200_000
    t = np.arange(n) * 60.0
    dbz = _cells((1, n), n // 400, 1, r=(20, 300))[0]

    def run(d, tt):
        return eccopy1d.run(d, tt, window=15, dtype=dtype)
    return run, (dbz, t), (dbz[:2000], t[:2000]), n


def case_2dv(dtype):
    from eccopy import eccopy2d_v
    nz, nx = 176, 7900                          # a DPR-like curtain
    base = _cells((1, nx), 120, 2, r=(5, 60))[0]
    h = np.arange(nz) * 0.125
    dbz = np.where(h[:, None] < 10, base[None, :] - 1.5 * np.clip(h[:, None] - 4, 0, None),
                   np.nan).astype(np.float32)
    x = np.arange(nx) * 4.9

    def run(d, xx):
        return eccopy2d_v.run(d, h, xx, window=3, dtype=dtype)
    return run, (dbz, x), (dbz[:, :400], x[:400]), dbz.size


def case_2dh(dtype):
    from eccopy import eccopy2d_h
    ny, nx = 1750, 3500                         # a quarter of the MRMS CONUS grid
    dbz = _cells((ny, nx), 600, 3)
    y, x = np.arange(ny) * 1.0, np.arange(nx) * 1.0

    def run(d, yy, xx):
        return eccopy2d_h.run(d, coords_y=yy, coords_x=xx, window=7.0, dtype=dtype)
    return run, (dbz, y, x), (dbz[:200, :200], y[:200], x[:200]), dbz.size


def case_3d(dtype, return_texture=True, tile=None):
    from eccopy import eccopy3d
    nz, ny, nx = 33, 700, 1000                  # MRMS-like: echo in the lowest levels
    dbz = _volume(nz, ny, nx, 4)
    z = np.arange(nz) * 0.5 + 0.5
    y, x = np.arange(ny) * 1.0, np.arange(nx) * 1.0

    def run(d, yy, xx):
        return eccopy3d.run(d, z, yy, xx, height=z, dtype=dtype,
                            return_texture=return_texture, tile=tile)
    return run, (dbz, y, x), (dbz[:, :120, :120], y[:120], x[:120]), dbz.size


CASES = {
    "1d_f64": lambda: case_1d(np.float64),
    "1d_f32": lambda: case_1d(np.float32),
    "2dv_f64": lambda: case_2dv(np.float64),
    "2dv_f32": lambda: case_2dv(np.float32),
    "2dh_f64": lambda: case_2dh(np.float64),
    "2dh_f32": lambda: case_2dh(np.float32),
    "3d_f64": lambda: case_3d(np.float64),
    "3d_f32_notex": lambda: case_3d(np.float32, return_texture=False),
    "3d_f32_notex_tile256": lambda: case_3d(np.float32, return_texture=False, tile=256),
}


def _measure(name: str) -> dict:
    run, args, small, npts = CASES[name]()
    run(*small)                                 # compile / load Numba's cache
    base = _rss()
    peak = [base]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], _rss())
            time.sleep(0.002)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.perf_counter()
    run(*args)
    seconds = time.perf_counter() - t0
    stop.set()
    th.join()
    extra = max(peak[0] - base, 0)
    return dict(case=name, points=npts, seconds=seconds, peak_mb=extra / 1e6,
                bytes_per_point=extra / npts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("cases", nargs="*", help="case-name prefixes (default: all)")
    ap.add_argument("--list", action="store_true", help="list the cases and exit")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.one:
        print(json.dumps(_measure(a.one)))
        return 0
    names = [n for n in CASES if not a.cases or any(n.startswith(p) for p in a.cases)]
    if a.list:
        print("\n".join(CASES))
        return 0
    import eccopy
    print(f"EccoPy {eccopy.__version__}, Python {sys.version.split()[0]}, "
          f"NumPy {np.__version__}\n")
    print("| case | points | time (s) | peak (MB) | peak (B/point) |")
    print("|---|---:|---:|---:|---:|")
    for n in names:
        out = subprocess.run([sys.executable, __file__, "--one", n],
                             capture_output=True, text=True)
        if out.returncode != 0:
            print(f"| {n} | failed: {out.stderr.strip().splitlines()[-1]} | | | |")
            continue
        r = json.loads(out.stdout.strip().splitlines()[-1])
        print(f"| {r['case']} | {r['points']:,} | {r['seconds']:.2f} | "
              f"{r['peak_mb']:.0f} | {r['bytes_per_point']:.1f} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
