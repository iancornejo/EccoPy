"""Plain-loop reading of MATLAB f_classSub.m, near-radar (code 30) check
included, for cross-checking eccopy.core.classification.class_sub_2d.
Regions are labelled here without scipy. `first_row` is 0-based."""

import numpy as np


def _regions_8(mask):
    nz, nx = mask.shape
    label = np.zeros(mask.shape, dtype=int)
    out = []
    for c in range(nx):
        for r in range(nz):
            if mask[r, c] and label[r, c] == 0:
                label[r, c] = len(out) + 1
                stack, pix = [(r, c)], []
                while stack:
                    y, x = stack.pop()
                    pix.append((y, x))
                    for yy in range(y - 1, y + 2):
                        for xx in range(x - 1, x + 2):
                            if 0 <= yy < nz and 0 <= xx < nx and mask[yy, xx] and label[yy, xx] == 0:
                                label[yy, xx] = len(out) + 1
                                stack.append((yy, xx))
                out.append(np.array(pix))
    return out


def class_sub_reference(class_in, asl, topo, melt_orig, temp, elev, first_row, surf_alt_lim,
                        ht_mid=2000, ht_deep=4000, near_surf=500, div=-25,
                        near_pix=10, near_ground=500):
    """The keyword values are f_classSub.m's literals; the tests vary them
    to check class_sub_2d's matching parameters. `surf_alt_lim` may also
    hold one value per column (EccoPy 1.2)."""
    class_sub = np.full(class_in.shape, np.nan)
    dist = asl - topo
    melt = melt_orig.copy()
    melt[dist < ht_mid] = 9
    melt[np.isnan(melt_orig)] = np.nan
    temp = temp.copy()
    temp[(dist < ht_deep) & (temp < div)] = div
    for pix in _regions_8(class_in == 3):
        rows, cols = pix[:, 0], pix[:, 1]
        if elev is not None:
            first = rows == first_row
            plane = int(first.sum())
            alt_low = int(np.sum((dist[rows[first], cols[first]] < near_ground)
                                 & (elev[cols[first]] > 0)))
            plane -= alt_low
        else:
            plane = 0
        up = elev is not None and np.median(elev[cols]) > 0
        lim = surf_alt_lim if np.ndim(surf_alt_lim) == 0 else np.asarray(surf_alt_lim)[cols]
        if np.sum(dist[rows, cols] < near_surf + lim) == 0:
            code = 30 if (plane > near_pix and up) else 32
        else:
            m = melt[rows, cols]
            if np.nanmax(m) < 15:
                code = 30 if plane > near_pix else 34
            elif np.nanmin(temp[rows, cols]) >= div:
                code = 30 if plane > near_pix else 36
            else:
                code = 30 if (plane > near_pix and up) else 38
        class_sub[rows, cols] = code
    class_sub[(class_in == 1) & (melt < 15)] = 14
    class_sub[(class_in == 1) & (melt > 15) & (temp >= div)] = 16
    class_sub[(class_in == 1) & (melt > 15) & (temp < div)] = 18
    class_sub[class_in == 2] = 25
    return class_sub
