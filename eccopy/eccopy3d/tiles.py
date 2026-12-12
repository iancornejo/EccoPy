"""
Tiled texture stage for eccopy3d.run(tile=...).

Texture, convectivity and echo tops are computed one horizontal tile at a
time. Each tile is read with a halo as wide as the largest texture window
(_max_half_width, the bound the untiled border uses), and the windows are
those prepared once for the whole grid, restricted to the tile: rows
outside the tile are skipped and columns kept to the tile and the grid's
own border. Every point therefore sees exactly the values, window and
coverage it sees in an untiled run, so the result is identical.

Only one tile and its halo of the source is read at a time, so the source
can be anything sliceable (netCDF4/h5py variables, zarr, lazily loaded
xarray, numpy memmaps).
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any, Optional, Tuple, Union, cast

import numpy as np

from ..core.convectivity import texture_to_convectivity_linear
from ..core.texture import (ROW_SKIP, _PaddedSource, _as_float_array, _edge_widths,
                            _max_half_width, _padded_kernels, _prepare_texture_2d,
                            _refl_texture_2d_prepared)


def _tile_size(tile: Union[int, tuple]) -> Tuple[int, int]:
    ty, tx = (tile, tile) if np.ndim(tile) == 0 else tuple(cast(tuple, tile))
    ty, tx = int(ty), int(tx)
    if ty < 1 or tx < 1:
        raise ValueError(f"tile sizes must be positive; got {tile!r}")
    return ty, tx


def _tile_kernels(k, ya, yb, xa, xb, y0, y1, x0, x1):
    """The grid's prepared windows, for the sub-array [ya:yb, xa:xb],
    computing only the tile [y0:y1, x0:x1] within it."""
    rows = k.row_kernel[ya:yb].copy()
    rows[:y0 - ya] = ROW_SKIP
    rows[y1 - ya:] = ROW_SKIP
    return replace(k, shape=(yb - ya, xb - xa), row_kernel=rows,
                   ix0=max(k.ix0, x0) - xa, ix1=max(min(k.ix1, x1) - xa, 0),
                   scale_y=k.scale_y[ya:yb, xa:xb], scale_x=k.scale_x[ya:yb, xa:xb])


def tiled_texture(src, tile, radius_km: float, sp_y_2d: np.ndarray, sp_x_2d: np.ndarray,
                  kernel_mode: str, tp, band, echo_top_height: Optional[Any],
                  out_dtype, return_texture: bool, n_threads: int, kernels=None):
    """
    (texture or None, convectivity, fraction_active, echo_top_km) for
    eccopy3d.run(tile=...). `band` is (height or None, low, high): points
    outside [low, high] are dropped before anything else, as in run().
    """
    ty, tx = _tile_size(tile)
    if kernels is None:
        kernels = _prepare_texture_2d(radius_km, sp_y_2d, sp_x_2d, kernel_mode)
    band_height, band_lo, band_hi = band
    if tp.edges == "missing":
        # The domain's edge treated like any edge of echo: the source (and
        # the heights read with it) padded with missing values as wide as
        # the windows reach, read a tile at a time like the source itself,
        # and the results cropped back at the end.
        ey, ex = _edge_widths(kernels)
        kernels = _padded_kernels(kernels, ey, ex)
        src = _PaddedSource(src, ey, ex)
        if band_height is not None:
            band_height = _PaddedSource(band_height, ey, ex)
        if echo_top_height is not None:
            echo_top_height = _PaddedSource(echo_top_height, ey, ex)
        sp_y_2d = np.pad(np.asarray(sp_y_2d), ((ey, ey), (ex, ex)), mode="edge")
        sp_x_2d = np.pad(np.asarray(sp_x_2d), ((ey, ey), (ex, ex)), mode="edge")
        out = tiled_texture(src, tile, radius_km, sp_y_2d, sp_x_2d, kernel_mode,
                            replace(tp, edges=None), (band_height, band_lo, band_hi),
                            echo_top_height, out_dtype, return_texture, n_threads, kernels)
        crop2 = (slice(ey, out[2].shape[0] - ey), slice(ex, out[2].shape[1] - ex))
        crop3 = (slice(None),) + crop2
        return (None if out[0] is None else np.ascontiguousarray(out[0][crop3]),
                np.ascontiguousarray(out[1][crop3]), np.ascontiguousarray(out[2][crop2]),
                None if out[3] is None else np.ascontiguousarray(out[3][crop2]))
    nz, ny, nx = (int(n) for n in src.shape)
    hx, hy = _max_half_width(radius_km, sp_x_2d, sp_y_2d)
    min_valid = tp.resolve_min_valid_dbz(0.0)
    thr = np.float64(tp.dbz_for_echo_tops)

    conv = np.full((nz, ny, nx), np.nan, dtype=out_dtype)
    texture = np.full((nz, ny, nx), np.nan, dtype=out_dtype) if return_texture else None
    fraction_active = np.zeros((ny, nx), dtype=out_dtype)
    echo_top = np.full((ny, nx), np.nan) if echo_top_height is not None else None

    for y0 in range(0, ny, ty):
        y1 = min(ny, y0 + ty)
        ya, yb = max(0, y0 - hy), min(ny, y1 + hy)
        for x0 in range(0, nx, tx):
            x1 = min(nx, x0 + tx)
            xa, xb = max(0, x0 - hx), min(nx, x1 + hx)
            sub = _as_float_array(np.asarray(src[:, ya:yb, xa:xb]))
            if band_height is not None:
                h = band_height[:, ya:yb, xa:xb]
                outside = (h < band_lo) | (h > band_hi)
                if outside.any():
                    sub = np.where(outside, np.nan, sub)
            inner = (slice(y0 - ya, y1 - ya), slice(x0 - xa, x1 - xa))

            if echo_top is not None:
                # Highest level reaching dbz_for_echo_tops, as run() finds it.
                assert echo_top_height is not None
                hgt = echo_top_height[:, y0:y1, x0:x1]
                top = np.full((y1 - y0, x1 - x0), -np.inf)
                any_reach = np.zeros_like(top, dtype=bool)
                for iz in range(nz):
                    lvl = sub[(iz,) + inner]
                    reaches = np.isfinite(lvl) & (lvl >= thr)
                    np.maximum(top, np.where(reaches, hgt[iz], -np.inf), out=top)
                    any_reach |= reaches
                echo_top[y0:y1, x0:x1] = np.where(any_reach, top, np.nan)

            kt = _tile_kernels(kernels, ya, yb, xa, xb, y0, y1, x0, x1)
            common = dict(base_dbz=tp.dbz_base, min_valid_dbz=min_valid,
                          min_frac_texture=tp.min_frac_texture,
                          min_frac_fit=tp.min_frac_fit, n_threads=n_threads,
                          dtype=out_dtype)
            if tp.use_dbz_col_max:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                    col_max = np.where(np.isfinite(sub).any(axis=0),
                                       np.nanmax(sub, axis=0), np.nan)
                tex2d, fa = _refl_texture_2d_prepared(col_max[np.newaxis], kt, **common)
                tex = np.where(np.isfinite(sub[(slice(None),) + inner]),
                               tex2d[0][inner][np.newaxis], np.nan).astype(out_dtype, copy=False)
            else:
                tex_full, fa = _refl_texture_2d_prepared(sub, kt, **common)
                tex = tex_full[(slice(None),) + inner]
            fraction_active[y0:y1, x0:x1] = fa[inner]
            if texture is not None:
                texture[:, y0:y1, x0:x1] = tex
            conv[:, y0:y1, x0:x1] = texture_to_convectivity_linear(
                tex, upper_lim=tp.texture_limit_high, lower_lim=tp.texture_limit_low)
    return texture, conv, fraction_active, echo_top
