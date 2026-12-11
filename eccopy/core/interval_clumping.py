"""
TITAN interval clumping with a minimum overlap, as LROSE ConvStratFinder
uses it for its primary convective clumps.

Port of libs/euclid/src/clump in lrose-core: EG_find_intervals_3d (runs
of set points along x in each (z, y) row), EG_overlap_volume /
EG_overlap_rows / EG_find_overlap / EG_overlap (which intervals in the
rows north, south, above and below each interval touches) and
EG_rclump_3d / EG_seed_3d (seed fill over those links, seeds taken in
(z, y, x) order). The C code is followed step by step, including its
scan with a moving start index, so results are TITAN's for any overlap.

min_overlap, as EG_rclump_3d documents it:
  +n  intervals in neighbouring rows must overlap by n grid positions;
   0  they are linked if their corners touch diagonally;
  -n  they are linked across a gap of up to n positions.

At min_overlap = 1 the result is plain face connectivity (6-connected in
3-D, 4-connected in 2-D), which is what scipy.ndimage.label gives, with
the same numbering. One TITAN detail: for two intervals that begin at
the same column, EG_overlap compares the overlap with the other
interval's length only, so the link can hold one way and not the other
when min_overlap > 1; the seed order then decides, as in TITAN.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit


@njit(cache=True)
def _eg_overlap(b1, e1, b2, e2, min_overlap):
    """EG_overlap: -1 if interval 1 is before 2, 1 if after, 0 if linked."""
    delta = 1 - min_overlap
    if b1 < b2:
        if e1 < b2 - delta:
            return -1
        return 0
    if e2 < b1 - delta:
        return 1
    return 0


@njit(cache=True)
def _overlap_rows(s1, n1, s2, n2, beg, end, min_overlap, ob_out, oe_out):
    """EG_overlap_rows + EG_find_overlap for one direction: for each
    interval of row 1 (s1 .. s1+n1-1), the range of row-2 indices it links
    to, local to row 2 (begin > end when none)."""
    start = 0
    for i in range(n1):
        b1 = beg[s1 + i]
        e1 = end[s1 + i]
        ob = n2 + 1
        oe = n2
        j = start
        while j < n2:
            r = _eg_overlap(b1, e1, beg[s2 + j], end[s2 + j], min_overlap)
            if r == -1:
                oe = j
                break
            if r == 0:
                ob = j
                j += 1
                while j < n2 and _eg_overlap(b1, e1, beg[s2 + j], end[s2 + j],
                                             min_overlap) == 0:
                    j += 1
                oe = j - 1
                break
            j += 1
        ob_out[s1 + i] = ob
        oe_out[s1 + i] = oe
        start = oe


@njit(cache=True)
def _interval_labels(mask, min_overlap):
    nz, ny, nx = mask.shape
    nrows = nz * ny
    # Intervals: runs of set points along x in each (z, y) row.
    row_start = np.zeros(nrows + 1, dtype=np.int64)
    count = 0
    for r in range(nrows):
        z = r // ny
        y = r % ny
        prev = False
        for x in range(nx):
            v = mask[z, y, x]
            if v and not prev:
                count += 1
            prev = v
        row_start[r + 1] = count
    beg = np.empty(count, dtype=np.int64)
    end = np.empty(count, dtype=np.int64)
    k = 0
    for r in range(nrows):
        z = r // ny
        y = r % ny
        x = 0
        while x < nx:
            if mask[z, y, x]:
                beg[k] = x
                while x + 1 < nx and mask[z, y, x + 1]:
                    x += 1
                end[k] = x
                k += 1
            x += 1

    # Links in the four directions (EG_overlap_volume).
    south_b = np.empty(count, dtype=np.int64)
    south_e = np.empty(count, dtype=np.int64)
    north_b = np.empty(count, dtype=np.int64)
    north_e = np.empty(count, dtype=np.int64)
    up_b = np.empty(count, dtype=np.int64)
    up_e = np.empty(count, dtype=np.int64)
    down_b = np.empty(count, dtype=np.int64)
    down_e = np.empty(count, dtype=np.int64)
    for z in range(nz):
        for y in range(ny):
            r = z * ny + y
            s1 = row_start[r]
            n1 = row_start[r + 1] - s1
            if y + 1 < ny:
                r2 = r + 1
                s2 = row_start[r2]
                n2 = row_start[r2 + 1] - s2
                _overlap_rows(s1, n1, s2, n2, beg, end, min_overlap, south_b, south_e)
                _overlap_rows(s2, n2, s1, n1, beg, end, min_overlap, north_b, north_e)
            if z + 1 < nz:
                r2 = r + ny
                s2 = row_start[r2]
                n2 = row_start[r2 + 1] - s2
                _overlap_rows(s1, n1, s2, n2, beg, end, min_overlap, up_b, up_e)
                _overlap_rows(s2, n2, s1, n1, beg, end, min_overlap, down_b, down_e)

    # Seed fill (EG_rclump_3d / EG_seed_3d), seeds in (z, y, x) order.
    ids = np.zeros(count, dtype=np.int32)
    stack = np.empty(count, dtype=np.int64)
    value = 0
    for seed in range(count):
        if ids[seed] != 0:
            continue
        value += 1
        ids[seed] = value
        top = 0
        stack[top] = seed
        top += 1
        while top > 0:
            top -= 1
            i = stack[top]
            r = 0
            # row of interval i: largest r with row_start[r] <= i
            lo = 0
            hi = nrows
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if row_start[mid] <= i:
                    lo = mid
                else:
                    hi = mid - 1
            r = lo
            z = r // ny
            y = r % ny
            for d in range(4):
                if d == 0:
                    if y + 1 >= ny:
                        continue
                    r2 = r + 1
                    ob = south_b[i]
                    oe = south_e[i]
                elif d == 1:
                    if y - 1 < 0:
                        continue
                    r2 = r - 1
                    ob = north_b[i]
                    oe = north_e[i]
                elif d == 2:
                    if z + 1 >= nz:
                        continue
                    r2 = r + ny
                    ob = up_b[i]
                    oe = up_e[i]
                else:
                    if z - 1 < 0:
                        continue
                    r2 = r - ny
                    ob = down_b[i]
                    oe = down_e[i]
                s2 = row_start[r2]
                for kk in range(ob, oe + 1):
                    j = s2 + kk
                    if ids[j] == 0:
                        ids[j] = value
                        stack[top] = j
                        top += 1

    labels = np.zeros((nz, ny, nx), dtype=np.int32)
    for r in range(nrows):
        z = r // ny
        y = r % ny
        for i in range(row_start[r], row_start[r + 1]):
            for x in range(beg[i], end[i] + 1):
                labels[z, y, x] = ids[i]
    return labels, value


def interval_labels(mask: np.ndarray, min_overlap: int = 1) -> Tuple[np.ndarray, int]:
    """
    Label a (Z, Y, X) or (Y, X) boolean mask by TITAN interval clumping
    (see the module docstring). Returns (labels, n): int32 labels with 0
    outside the mask and clumps numbered 1..n in TITAN's seed order, the
    order of each clump's first point in (z, y, x) scan.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 2:
        labels, n = _interval_labels(np.ascontiguousarray(mask[np.newaxis]), int(min_overlap))
        return labels[0], int(n)
    if mask.ndim != 3:
        raise ValueError(f"interval_labels expects a 2-D or 3-D mask; got {mask.ndim}-D")
    labels, n = _interval_labels(np.ascontiguousarray(mask), int(min_overlap))
    return labels, int(n)
