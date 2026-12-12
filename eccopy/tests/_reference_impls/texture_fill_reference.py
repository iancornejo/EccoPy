"""Plain-Python readings of the 1.2 fill modes, for cross-checking
eccopy.core.texture: the ECCO-V paper's nearest fill and the valid-points
texture (fill="none")."""

import numpy as np


def nearest_fill_reference(row):
    """Each missing value takes the closest valid one, the earlier on a tie."""
    row = np.asarray(row, dtype=float)
    out = row.copy()
    good = np.flatnonzero(~np.isnan(row))
    if good.size in (0, row.size):
        return out
    for i in np.flatnonzero(np.isnan(row)):
        d = np.abs(good - i)
        out[i] = row[good[np.argmin(d)]]          # argmin takes the first (earlier) tie
    return out


def texture_valid_reference(row, r, dbz_base=0.0, min_frac_texture=0.25, min_frac_fit=0.67):
    """f_reflTexture.m's texture over each window's valid points only."""
    row = np.asarray(row, dtype=float)
    n = row.size
    W = 2 * r + 1
    padded = np.r_[np.full(r, np.nan), row - dbz_base, np.full(r, np.nan)]
    min_pts = max(2, int(min_frac_texture * W + 0.5))
    min_fit = max(2, int(min_frac_fit * W + 0.5))
    out = np.full(n, np.nan)
    x = np.arange(1, W + 1, dtype=float)
    for i in range(n):
        if np.isnan(row[i]):
            continue
        block = padded[i:i + W]
        ok = ~np.isnan(block)
        if ok.sum() < min_pts:
            continue
        xs, ys = x[ok], block[ok]
        mean = ys.mean()
        if ok.sum() >= min_fit:
            b, a = np.polyfit(xs, ys, 1)
        else:
            a, b = mean, 0.0
        corr = ys - (a + b * xs) + mean
        corr[corr < 1] = 1
        out[i] = np.sqrt(np.std(corr ** 2, ddof=1))
    return out
