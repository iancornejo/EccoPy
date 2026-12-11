"""TITAN interval clumping written plainly: every pair of intervals in
neighbouring rows is tested with EG_overlap (no moving start index), and
clumps are grown breadth-first from seeds in (z, y, x) order."""

from collections import deque

import numpy as np


def _eg_overlap(b1, e1, b2, e2, m):
    delta = 1 - m
    if b1 < b2:
        return -1 if e1 < b2 - delta else 0
    return 1 if e2 < b1 - delta else 0


def interval_labels_reference(mask, min_overlap):
    mask = np.asarray(mask, dtype=bool)
    squeeze = mask.ndim == 2
    if squeeze:
        mask = mask[None]
    nz, ny, nx = mask.shape
    rows = {}
    order = []
    for z in range(nz):
        for y in range(ny):
            runs, x = [], 0
            while x < nx:
                if mask[z, y, x]:
                    b = x
                    while x + 1 < nx and mask[z, y, x + 1]:
                        x += 1
                    runs.append((b, x))
                x += 1
            rows[(z, y)] = runs
            order += [(z, y, k) for k in range(len(runs))]
    ids = {}
    n = 0
    for seed in order:
        if seed in ids:
            continue
        n += 1
        ids[seed] = n
        queue = deque([seed])
        while queue:
            z, y, k = queue.popleft()
            b1, e1 = rows[(z, y)][k]
            for zz, yy in ((z, y + 1), (z, y - 1), (z + 1, y), (z - 1, y)):
                if not (0 <= zz < nz and 0 <= yy < ny):
                    continue
                for kk, (b2, e2) in enumerate(rows[(zz, yy)]):
                    if _eg_overlap(b1, e1, b2, e2, min_overlap) == 0 and (zz, yy, kk) not in ids:
                        ids[(zz, yy, kk)] = n
                        queue.append((zz, yy, kk))
    labels = np.zeros(mask.shape, dtype=np.int32)
    for (z, y, k), v in ids.items():
        b, e = rows[(z, y)][k]
        labels[z, y, b:e + 1] = v
    return (labels[0] if squeeze else labels), n
