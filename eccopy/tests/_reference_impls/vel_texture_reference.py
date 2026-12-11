"""Plain-loop reading of MATLAB f_velTexture.m, for cross-checking
eccopy.core.texture.vel_texture_1d. Erosion, region labelling and the
nearest-pixel refill are written out independently (no scipy); the
sliding texture in between is refl_texture_1d, validated on its own."""

import numpy as np

from eccopy.core.disk import disk_neighborhood
from eccopy.core.texture import refl_texture_1d


def vel_texture_reference(vel, pix_rad, vel_base, erode_radius=5):
    vel = np.asarray(vel, dtype=float)
    nz, nx = vel.shape
    mask = np.isfinite(vel)

    # imerode(VELmask, strel('disk', 5)): MATLAB pads erosion with +Inf,
    # so neighbours outside the image never erode a pixel.
    disk = disk_neighborhood(erode_radius, n=4)
    h = disk.shape[0] // 2
    small = mask.copy()
    for dy, dx in np.argwhere(disk) - h:
        shifted = np.ones_like(mask)
        ys = slice(max(0, -dy), min(nz, nz - dy))
        xs = slice(max(0, -dx), min(nx, nx - dx))
        shifted[ys, xs] = mask[ys.start + dy:ys.stop + dy, xs.start + dx:xs.stop + dx]
        small &= shifted

    v = vel.copy()
    v[mask & ~small] = np.nan
    tex = refl_texture_1d(v, pix_rad, dbz_base=vel_base)
    tex[~small] = np.nan

    # bwconncomp(VELmask): 8-connected regions, pixels in column-major order.
    label = np.zeros((nz, nx), dtype=int)
    n = 0
    for c in range(nx):
        for r in range(nz):
            if mask[r, c] and label[r, c] == 0:
                n += 1
                stack = [(r, c)]
                label[r, c] = n
                while stack:
                    y, x = stack.pop()
                    for yy in range(y - 1, y + 2):
                        for xx in range(x - 1, x + 2):
                            if 0 <= yy < nz and 0 <= xx < nx and mask[yy, xx] and label[yy, xx] == 0:
                                label[yy, xx] = n
                                stack.append((yy, xx))
    out = tex.copy()
    for lab in range(1, n + 1):
        cols, rows = np.nonzero(label.T == lab)          # column-major order
        good = np.isfinite(tex[rows, cols])
        if not good.any():
            continue
        cr, cc = rows[good], cols[good]
        for r, c in zip(rows, cols):
            if mask[r, c] and not small[r, c]:
                d2 = (cr - r) ** 2 + (cc - c) ** 2
                j = int(np.argmin(d2))                    # first = lowest index
                out[r, c] = tex[cr[j], cc[j]]
    return out
