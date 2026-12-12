"""
Reflectivity texture calculations.

Two families of functions:

1-D sliding-window (EccoPy-1D / EccoPy-2D)
    refl_texture_1d() - port of f_reflTexture.m, generalised to accept a
    per-point pixel-radius array so the window size can vary along the
    array (e.g. when resolved from a physical-unit WindowSpec against a
    non-uniform spacing array).

2-D radial with planar detrend (EccoPy-3D / EccoPy-2D-H)
    refl_texture_2d() - port of ConvStratFinder::ComputeTexture::run(),
    generalised to accept per-point dy/dx spacing arrays instead of
    assuming a uniform grid. Since EccoPy 1.1 it resolves each distinct
    window once and reuses it ("Prepared 2-D windows" below); the 1.0
    cores it replaced are kept as the reference it is tested against.

Both carry the math of the LROSE-derived implementations unchanged; the
window/spacing resolution accepts per-point rather than globally uniform
spacing.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Optional, Tuple, Union, cast

import numpy as np
from numba import njit

from ..params.window import WindowSpec


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fillmissing_linear(arr: np.ndarray, axis: int) -> np.ndarray:
    """
    Fill NaN values by linear interpolation + nearest-edge extrapolation
    along the given axis. Mirrors MATLAB fillmissing(x,'linear','EndValues','nearest').
    """
    result = np.moveaxis(arr.copy(), axis, -1)
    shape = result.shape
    result = result.reshape(-1, shape[-1])
    x = np.arange(shape[-1], dtype=float)
    for i in range(result.shape[0]):
        row = result[i]
        nans = np.isnan(row)
        if nans.all() or not nans.any():
            continue
        good = ~nans
        result[i] = np.interp(x, x[good], row[good])
    result = result.reshape(shape)
    return np.moveaxis(result, -1, axis)


def _radius_field_along_axis(window: Union[WindowSpec, int],
                             spacing: Optional[np.ndarray],
                             n: int) -> np.ndarray:
    """
    Resolve a window into a 1-D array of per-point integer pixel radii,
    of length n, given a 1-D spacing array along the texture axis.
    """
    if isinstance(window, int):
        return np.full(n, window, dtype=int)
    if isinstance(window, WindowSpec) and window.is_pixel:
        # Bare-pixel WindowSpec never needs a spacing array, same as a
        # raw int radius - resolve it directly without requiring spacing.
        return window.pixel_radius_field(np.ones(n))
    if spacing is None:
        raise ValueError(
            "A physical-unit WindowSpec requires a spacing array; "
            "got spacing=None. Pass an integer pixel radius instead, "
            "or provide a spacing array."
        )
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape[-1] != n:
        raise ValueError(
            f"spacing array length ({spacing.shape[-1]}) along the texture "
            f"axis must match the data length ({n})."
        )
    return window.pixel_radius_field(spacing)


def _fillmissing_rows_inplace(padded: np.ndarray) -> None:
    """
    _fillmissing_linear(padded, axis=1) for a 2-D float64 array, written
    into `padded` itself instead of a moved copy: the same np.interp per
    row, so the same values, without a second full-size array.
    """
    x = np.arange(padded.shape[1], dtype=float)
    for i in range(padded.shape[0]):
        row = padded[i]
        nans = np.isnan(row)
        if nans.all() or not nans.any():
            continue
        good = ~nans
        row[:] = np.interp(x, x[good], row[good])


def _fillnearest_rows_inplace(padded: np.ndarray) -> None:
    """
    Fill each row's missing values from the closest non-missing value
    along the row, in place: the ECCO-V paper's fill ("reflectivity values
    from their closest nonmissing neighbor in the time dimension", Sec.
    3a). A value equally far from two neighbours takes the earlier one; the
    padding at each end takes the end value, as the linear fill's
    'EndValues','nearest' does. A row with nothing valid stays missing.
    """
    n = padded.shape[1]
    idx = np.arange(n)
    for i in range(padded.shape[0]):
        row = padded[i]
        good = ~np.isnan(row)
        if good.all() or not good.any():
            continue
        prev = np.maximum.accumulate(np.where(good, idx, -1))
        nxt = np.minimum.accumulate(np.where(good, idx, n)[::-1])[::-1]
        d_prev = np.where(prev >= 0, idx - prev, n + 1)
        d_next = np.where(nxt < n, nxt - idx, n + 1)
        row[:] = row[np.where(d_prev <= d_next, prev, nxt)]


FILL_MODES = ("linear", "nearest", "none")


def fill_options(tp) -> dict:
    """refl_texture_1d()'s fill and edge arguments from a TextureParams."""
    return dict(fill=tp.fill, min_frac_texture=tp.min_frac_texture,
                min_frac_fit=tp.min_frac_fit, edges=tp.edges)


def _fill_padded(padded: np.ndarray, pad: int, fill: str, edges) -> bool:
    """Fill `padded` (rows with `pad` columns of padding each side) in
    place for the texture, and say whether the valid-points core must be
    used: with fill="none", and with edges="missing", which leaves the
    padding missing whatever the fill, so the windows at the two ends use
    the points inside the array only."""
    _fill_rows(padded, fill)
    if edges == "missing" and fill != "none" and pad:
        padded[:, :pad] = np.nan
        padded[:, -pad:] = np.nan
    return fill == "none" or edges == "missing"


def _fill_rows(padded: np.ndarray, fill: str) -> None:
    """Fill the padded rows in place before texture, by `fill`: "linear"
    (f_reflTexture.m's fillmissing), "nearest" (the ECCO-V paper's text)
    or "none" (left missing; the texture uses the valid points)."""
    if fill == "linear":
        _fillmissing_rows_inplace(padded)
    elif fill == "nearest":
        _fillnearest_rows_inplace(padded)
    elif fill != "none":
        raise ValueError(f"fill must be one of {FILL_MODES}; got {fill!r}")


def _pad_rows_float64(flat: np.ndarray, pad: int) -> np.ndarray:
    """
    `flat` (nRows, n) padded with `pad` NaN columns on each side, always
    as a new float64 array. Equivalent to np.pad(..., constant_values=NaN)
    for float64 input; float32 input is promoted exactly, so the linear
    fill that follows runs in float64 whatever the input dtype, as it did
    when 1.1 converted the whole input to float64 first.
    """
    n_rows, n = flat.shape
    padded = np.full((n_rows, n + 2 * pad), np.nan)
    padded[:, pad:pad + n] = flat
    return padded


def _resolve_radius_rows_1d(window: WindowSpec,
                            spacing: Optional[np.ndarray],
                            nRows: int, n: int,
                            kernel_mode: str) -> np.ndarray:
    """
    Per-point window radii for refl_texture_1d(), as an int array of shape
    (1, n) when every row shares them, else (nRows, n).

    "uniform": one radius from the median of the (validated/broadcast)
    spacing, matching refl_texture_2d's "one kernel for the whole domain"
    convention. "varying": WindowSpec.pixel_radius_field() elementwise, so
    each point gets the radius of its own spacing; a spacing shared by
    every row (1-D, a single row, or a broadcast view) is resolved once.
    The radii are the same integers 1.1 resolved over the full array.
    """
    if window.is_pixel:
        return np.full((1, n), int(cast(int, window.size)), dtype=int)
    if spacing is None:
        raise ValueError(
            "A physical-unit WindowSpec requires a spacing array; "
            "got spacing=None. Pass an integer pixel radius instead, "
            "or provide a spacing array."
        )
    spacing = np.asarray(spacing, dtype=float)
    if spacing.ndim == 1:
        if spacing.shape[0] != n:
            raise ValueError(
                f"spacing array length ({spacing.shape[0]}) along the "
                f"texture axis must match the data length ({n})."
            )
        spacing_rows = np.broadcast_to(spacing, (nRows, n))
    else:
        if spacing.shape[-1] != n:
            raise ValueError(
                f"spacing array's last-axis length ({spacing.shape[-1]}) "
                f"must match the data length ({n})."
            )
        spacing_rows = spacing.reshape(-1, n)
        if spacing_rows.shape[0] == 1:
            spacing_rows = np.broadcast_to(spacing_rows, (nRows, n))
        elif spacing_rows.shape[0] != nRows:
            raise ValueError(
                f"spacing has {spacing_rows.shape[0]} row(s) after "
                f"flattening its leading dimensions, but dbz has "
                f"{nRows} row(s) after the same flattening; spacing "
                f"must have either 1 row (shared across every row) or "
                f"exactly {nRows} rows (one genuine spacing profile "
                f"per row) -- anything else is ambiguous, so this "
                f"raises rather than guessing which row(s) to use."
            )

    if kernel_mode == "uniform":
        # ONE representative radius for the whole array -- the global
        # median across every row and column of the spacing. A broadcast
        # (stride-0) axis repeats values without changing their median.
        median_spacing = np.array(_nanmedian_all(spacing_rows))
        r = int(window.pixel_radius_field(median_spacing))
        _warn_narrow_window_1d(window, r, float(median_spacing))
        return np.full((1, n), r, dtype=int)

    if nRows == 1 or spacing_rows.strides[0] == 0:
        radius_rows = window.pixel_radius_field(spacing_rows[:1])
    else:
        radius_rows = window.pixel_radius_field(spacing_rows)
        if np.all(radius_rows == radius_rows[0]):
            radius_rows = radius_rows[:1]
    if radius_rows.size:
        _warn_narrow_window_1d(window, int(radius_rows.min()),
                               float(np.nanmax(spacing_rows)), varying=True)
    return radius_rows


def _caller_level() -> int:
    """warnings.warn's stacklevel, from the function about to warn, that
    points at the first caller outside the eccopy package (its tests count
    as outside), however deep the call came in."""
    import sys
    from types import FrameType
    frame: Optional[FrameType] = sys._getframe(2)
    level = 2
    while frame is not None:
        name = str(frame.f_globals.get("__name__", ""))
        if not (name == "eccopy" or name.startswith("eccopy.")) or name.startswith("eccopy.tests"):
            return level
        frame = frame.f_back
        level += 1
    return 2


def _warn_narrow_window_1d(window: WindowSpec, radius: int, spacing_base: float,
                           varying: bool = False) -> None:
    """A UserWarning when a physical window resolves to fewer than 2
    points each side (spacing in the window's base unit, m or s)."""
    if radius >= 2 or window.is_pixel or not np.isfinite(spacing_base):
        return
    length = window.base_kind == "length_m"
    step = f"{spacing_base / 1000:.3g} km" if length else f"{spacing_base:.3g} s"
    where = "at the coarsest spacing" if varying else "at this spacing"
    what = ("so no texture can be computed and it comes out missing" if radius == 0
            else "so texture comes from 3 points and is noisy")
    hint = (f"; presets.window_for_grid({spacing_base / 1000:.3g}) gives the radius the 3-D "
            "paper used for a grid this coarse" if length else "")
    value, unit = cast(tuple, window.size)
    warnings.warn(f"The {float(value):g} {unit} texture window spans {radius} point(s) "
                  f"each side {where} ({step}), {what}{hint}. Give a wider window to avoid "
                  "this.", UserWarning, stacklevel=_caller_level())


@njit(cache=True)
def _sliding_texture_core(data_padded: np.ndarray,
                           radius_field: np.ndarray,
                           pad: int,
                           nRows: int,
                           nCols: int) -> np.ndarray:
    """
    _sliding_texture_core_into() with a new float64 output array: the
    validated 1-D core, kept under its original signature for the
    cross-validation tests and any direct callers.
    """
    texture = np.full((nRows, nCols), np.nan)
    _sliding_texture_core_into(data_padded, radius_field, pad, nRows, nCols, texture)
    return texture


@njit(cache=True)
def _sliding_texture_core_into(data_padded: np.ndarray,
                                radius_field: np.ndarray,
                                pad: int,
                                nRows: int,
                                nCols: int,
                                texture: np.ndarray) -> None:
    """
    Core 1-D detrend + texture loop with a PER-POINT window radius,
    writing into `texture` (nRows, nCols), which must be NaN-filled.
    Every sum is float64; a float32 `texture` only rounds each stored
    result, exactly as casting a float64 result would.

    Replicates MATLAB f_reflTexture.m exactly at each point:
      - 1-D linear detrend per window
      - texture = sqrt(sample_std(detrended^2)), using N-1 normalisation
        to match MATLAB's std() default
      - missing values are dropped (nanstd), not substituted

    Parameters
    ----------
    data_padded : (nRows, nCols + 2*pad) array, pre-filled (no NaN gaps)
    radius_field : (nCols,) int array - per-point window half-width
    pad : int - maximum radius used when padding (>= max(radius_field))

    Implementation note
    --------------------
    This loops explicitly over (column, row, window-position) rather
    than using NumPy's row-vectorized axis=1 reductions (np.nansum,
    np.nanmean, np.nanstd, np.tile), because none of those are supported
    in Numba's nopython mode. The math is identical - every sum below is
    just the scalar equivalent of the array reduction it replaces - but
    expressed as accumulation loops so this function can be JIT-compiled.
    NaN values are skipped while accumulating sums (mirroring nansum's
    drop-rather-than-substitute behaviour), with a running valid-count
    used as the divisor in place of the window width.
    """
    for ii in range(nCols):
        r = int(radius_field[ii])
        if r < 1:
            continue
        lo = pad + ii - r
        hi = pad + ii + r + 1
        W = hi - lo
        if W < 2:
            continue

        for row in range(nRows):
            # --- accumulate sums for the linear fit, skipping NaNs ---
            # (x-coordinate is 1..W along the window, same as the
            # original np.arange(1, W+1) used for X)
            sumX = 0.0
            sumX2 = 0.0
            sumY = 0.0
            sumXY = 0.0
            n_valid = 0
            for jj in range(W):
                x = jj + 1.0   # 1-indexed, matching np.arange(1, W+1)
                sumX += x
                sumX2 += x * x
                y = data_padded[row, lo + jj]
                if not np.isnan(y):
                    sumY += y
                    sumXY += x * y
                    n_valid += 1

            denom = W * sumX2 - sumX * sumX
            if denom != 0.0:
                a = (sumY * sumX2 - sumX * sumXY) / denom
                b = (W * sumXY - sumX * sumY) / denom
            else:
                a = 0.0
                b = 0.0

            mean_block = sumY / n_valid if n_valid > 0 else np.nan

            # --- detrend, clip, and accumulate texture statistics ---
            # (sample variance of corrected^2, N-1 normalization, NaNs
            # dropped -- same as np.nanstd(corrected**2, ddof=1) on the
            # original block; see fix note below)
            sum_sq = 0.0
            sum_sq2 = 0.0
            n_corrected = 0
            for jj in range(W):
                y = data_padded[row, lo + jj]
                if np.isnan(y):
                    continue
                x = jj + 1.0
                new_y = a + b * x
                corrected = y - new_y + mean_block
                if corrected < 1.0:
                    corrected = 1.0
                csq = corrected * corrected
                sum_sq += csq
                sum_sq2 += csq * csq
                n_corrected += 1

            if n_corrected > 0:
                mean_sq = sum_sq / n_corrected
                # Sample variance (N-1 denominator), matching MATLAB's
                # std(dbzCorr.^2, [], 2, 'omitnan') -- the `[]` selects
                # MATLAB's DEFAULT normalization, which is N-1 (sample),
                # NOT N (population). The previous version of this block
                # computed population variance (N denominator), which is
                # NOT what MATLAB's std() actually does by default despite
                # the comment above claiming otherwise. Verified against
                # real MATLAB CONVECTIVITY output (SPOL case): N-1 gives
                # ~1e-17 mean absolute error (machine precision), N gave
                # ~1.5e-3 -- small in raw convectivity terms, but enough
                # to shift several threshold crossings and move downstream
                # classification agreement from 98.2% to 99.4%.
                if n_corrected > 1:
                    sum_sq_dev = sum_sq2 - n_corrected * mean_sq * mean_sq
                    var = sum_sq_dev / (n_corrected - 1)
                    if var < 0.0:
                        var = 0.0
                else:
                    var = 0.0   # matches MATLAB's std() of a single sample == 0
                # texture = sqrt(sample_std(corrected**2)), and
                # std = sqrt(var) -- so this is sqrt(sqrt(var)), a
                # FOURTH root, not sqrt(var). (Caught by exhaustive
                # cross-validation against the pre-Numba reference -
                # an earlier draft of this line wrote np.sqrt(var) and
                # silently produced the SQUARE of the correct answer
                # for most inputs; entry-point tests didn't catch it
                # because they only check that plausible-looking output
                # comes out, not exact values.)
                texture[row, ii] = np.sqrt(np.sqrt(var))
            # else: leave as NaN (matches np.nanstd on an all-NaN slice)


@njit(cache=True)
def _sliding_texture_core_valid_into(data_padded: np.ndarray,
                                      radius_field: np.ndarray,
                                      pad: int,
                                      nRows: int,
                                      nCols: int,
                                      min_frac_texture: float,
                                      min_frac_fit: float,
                                      texture: np.ndarray,
                                      fitted: np.ndarray,
                                      detrended: np.ndarray,
                                      want_fit: bool) -> None:
    """
    The 1-D texture with nothing filled (fill="none"): each window uses
    only its valid points, as the 3-D paper's ConvStratFinder does.

    At a point with a value, of a window of W = 2r + 1 points:
      - texture needs at least max(2, int(min_frac_texture * W + 0.5))
        valid points, else it is missing;
      - the line is fitted over the valid points only, when there are at
        least max(2, int(min_frac_fit * W + 0.5)); with fewer, nothing is
        removed (the fit is replaced by the window mean);
      - texture = sqrt(sample std of the detrended, clipped, squared
        values), as f_reflTexture.m, over the valid points.
    With every point valid this is the same arithmetic, in the same order,
    as _sliding_texture_core_into(). `fitted` and `detrended` are written
    only when `want_fit` (return_intermediates).
    """
    for ii in range(nCols):
        r = int(radius_field[ii])
        if r < 1:
            continue
        lo = pad + ii - r
        W = 2 * r + 1
        min_pts = max(2, int(min_frac_texture * W + 0.5))
        min_fit = max(2, int(min_frac_fit * W + 0.5))
        for row in range(nRows):
            if np.isnan(data_padded[row, pad + ii]):
                continue
            sumX = 0.0
            sumX2 = 0.0
            sumY = 0.0
            sumXY = 0.0
            n_valid = 0
            for jj in range(W):
                y = data_padded[row, lo + jj]
                if not np.isnan(y):
                    x = jj + 1.0
                    sumX += x
                    sumX2 += x * x
                    sumY += y
                    sumXY += x * y
                    n_valid += 1
            if n_valid < min_pts:
                continue
            mean_block = sumY / n_valid
            a = mean_block
            b = 0.0
            if n_valid >= min_fit:
                denom = n_valid * sumX2 - sumX * sumX
                if denom != 0.0:
                    a = (sumY * sumX2 - sumX * sumXY) / denom
                    b = (n_valid * sumXY - sumX * sumY) / denom
            if want_fit:
                fc = a + b * (r + 1.0)
                fitted[row, ii] = fc
                dtr = data_padded[row, pad + ii] - fc + mean_block
                if dtr < 1.0:
                    dtr = 1.0
                detrended[row, ii] = dtr
            sum_sq = 0.0
            sum_sq2 = 0.0
            n_corrected = 0
            for jj in range(W):
                y = data_padded[row, lo + jj]
                if np.isnan(y):
                    continue
                x = jj + 1.0
                corrected = y - (a + b * x) + mean_block
                if corrected < 1.0:
                    corrected = 1.0
                csq = corrected * corrected
                sum_sq += csq
                sum_sq2 += csq * csq
                n_corrected += 1
            mean_sq = sum_sq / n_corrected
            var = (sum_sq2 - n_corrected * mean_sq * mean_sq) / (n_corrected - 1)
            if var < 0.0:
                var = 0.0
            texture[row, ii] = np.sqrt(np.sqrt(var))


# ---------------------------------------------------------------------------
# Public 1-D sliding-window texture (used by EccoPy-1D and EccoPy-2D)
# ---------------------------------------------------------------------------

def refl_texture_1d(dbz: np.ndarray,
                    window: Union[WindowSpec, int],
                    spacing: Optional[np.ndarray] = None,
                    dbz_base: float = 0.0,
                    min_valid_dbz: float = -np.inf,
                    kernel_mode: str = "uniform",
                    dtype=np.float64,
                    fill: str = "linear",
                    min_frac_texture: float = 0.25,
                    min_frac_fit: float = 0.67,
                    edges=None) -> np.ndarray:
    """
    Sliding 1-D reflectivity texture along the last axis.

    Port of MATLAB f_reflTexture.m, generalised to a per-point window
    radius so spacing may vary along the texture axis.

    When `kernel_mode="varying"`, each row resolves its own radius from
    its own spacing, so a genuinely row-varying (ndim > 1) `spacing`
    array is honoured per row - relevant to eccopy2d_v with a 2-D
    coords_x whose range-gate spacing changes with elevation angle.

    kernel_mode mirrors refl_texture_2d's parameter of the same name.
    f_reflTexture.m takes a single scalar `pixRad`, so "uniform" is the
    default here; "varying" has no upstream counterpart.

    Parameters
    ----------
    dbz : np.ndarray, shape (..., N)
        Reflectivity. Texture is computed along the LAST axis.
    window : WindowSpec or int
        Window radius. If a physical WindowSpec (e.g. WindowSpec((5,'km'))),
        `spacing` must be provided.
    spacing : np.ndarray, shape (N,) or (..., N), optional
        Point-to-point spacing along the last axis, in the base unit
        matching `window` (km for length, seconds for time - EccoPy's
        run() entry points handle this conversion; see eccopy1d.run()
        and `eccopy2d_v.run()` / `eccopy2d_h.run()`). Required if `window`
        is a physical WindowSpec. A `(N,)` array (or an `(..., N)` array
        whose leading dimensions are all size 1) is broadcast identically
        to every row. An `(..., N)` array whose leading dimensions match
        `dbz`'s (after flattening) supplies a genuinely DIFFERENT spacing
        -- and therefore, in kernel_mode="varying", a different resolved
        window radius -- to each row; anything in between raises a clear
        error rather than silently guessing. Ignored entirely (not even
        validated) if `window` is a bare pixel radius.
    dbz_base : float
        Subtracted from values before texture is computed.
    min_valid_dbz : float
        Values below this are treated as missing before texture is
        computed. Defaults to -inf (no gating), matching f_reflTexture.m,
        which has no such prefilter. See TextureParams.min_valid_dbz.
    kernel_mode : {"uniform", "varying"}
        "uniform" (default) - resolve ONE radius from the median of the
            (validated/broadcast) spacing array, applied everywhere.
            Matches per-point resolution exactly on uniform-spacing data.
        "varying" - resolve a distinct radius at every point (and, for
            multi-row input, every row) from its own local spacing. Not
            validated against any ground truth in configurations where
            it differs from "uniform" - see docstring above.
    dtype : {np.float64, np.float32}
        Floating type of the returned texture. float32 halves its memory
        and changes only the rounding of each stored value: the fill and
        every sum stay float64. float32 `dbz` is promoted exactly rather
        than copied up front, so it gives the same result as passing the
        same values as float64.
    fill : {"linear", "nearest", "none"}
        How missing values are filled before texture. "linear" (default)
        is f_reflTexture.m's fillmissing: straight lines across gaps, the
        end values carried outward. "nearest" is the ECCO-V paper's text
        (Sec. 3a): each missing value takes the closest valid one along
        the texture axis, the earlier on a tie. "none" fills nothing:
        each window uses its valid points only, as the 3-D paper does,
        with `min_frac_texture` and `min_frac_fit` (see
        _sliding_texture_core_valid_into).
    min_frac_texture, min_frac_fit : float
        With fill="none" or edges="missing" only: the share of the window
        that must be valid for texture, and for the line fit
        (TextureParams' 0.25 and 0.67).
    edges : None or "missing"
        None carries the end values outward past the array's two ends, as
        f_reflTexture.m does. "missing" treats the ends like any edge of
        echo: the windows there use the points inside the array only, by
        the same rule as fill="none" (which always does this).

    Returns
    -------
    texture : np.ndarray, same shape as dbz
    """
    if kernel_mode not in ("uniform", "varying"):
        raise ValueError(
            f"kernel_mode must be 'uniform' or 'varying', got {kernel_mode!r}"
        )
    out_dtype = _resolve_dtype(dtype)

    dbz = _as_float_array(dbz)
    # Null out dbz below min_valid_dbz BEFORE any downstream computation,
    # mirroring refl_texture_2d(). Sub-threshold values left in place would
    # otherwise participate as valid neighbours in the window statistic and
    # inflate texture near the edges of valid-data regions.
    #
    # The default is -inf (no gating), NOT 0.0 as in the 2-D/3-D path:
    # min_valid_dbz ports ConvStratFinder::computeEchoType()'s prefilter,
    # which has no analog in f_reflTexture.m. EccoPy-2D-V agrees with real
    # MATLAB ECCO-V output at 99.4-100% without it; gating at 0 dBZ moves
    # that output by ~13%. Callers that want the C++ behaviour set it
    # explicitly. See TextureParams.min_valid_dbz.
    if min_valid_dbz > -np.inf:
        # Compared in float64 (a float64 scalar promotes float32 input
        # exactly), as when the input was converted to float64 first.
        dbz = np.where(dbz < np.float64(min_valid_dbz), np.nan, dbz)

    orig_shape = dbz.shape
    n = orig_shape[-1]

    if isinstance(window, int):
        window = WindowSpec(window)

    flat = dbz.reshape(-1, n)
    nRows = flat.shape[0]

    radius_rows = _resolve_radius_rows_1d(window, spacing, nRows, n, kernel_mode)
    pad = int(radius_rows.max()) if radius_rows.size else 0

    # The fill and every sum run in float64 whatever the input dtype: the
    # padded copy is float64, filled and shifted by dbz_base in place.
    _check_edges(edges)
    padded = _pad_rows_float64(flat, pad)
    valid_core = _fill_padded(padded, pad, fill, edges)
    padded -= dbz_base

    # _sliding_texture_core_into (the validated, Numba-JIT'd core loop)
    # takes ONE radius field shared by every row in a single call. That
    # is the common case (kernel_mode="uniform", a pixel window, or a
    # spacing shared by every row); only genuinely row-varying radii pay
    # for a per-row Python loop. fill="none" has its own core, which uses
    # the valid points only.
    texture = np.full((nRows, n), np.nan, dtype=out_dtype)
    nofit = np.empty((0, 0))

    def core(rows_padded, radius, n_rows, out):
        if valid_core:
            _sliding_texture_core_valid_into(rows_padded, radius, pad, n_rows, n,
                                             float(min_frac_texture), float(min_frac_fit),
                                             out, nofit, nofit, False)
        else:
            _sliding_texture_core_into(rows_padded, radius, pad, n_rows, n, out)

    if radius_rows.shape[0] == 1:
        core(padded, radius_rows[0], nRows, texture)
    else:
        for row in range(nRows):
            core(padded[row:row + 1], radius_rows[row], 1, texture[row:row + 1])

    texture[np.isnan(flat)] = np.nan

    return texture.reshape(orig_shape)


def vel_texture_1d(vel: np.ndarray,
                   window: Union[WindowSpec, int],
                   spacing: Optional[np.ndarray] = None,
                   vel_base: float = -20.0,
                   kernel_mode: str = "uniform",
                   dtype=np.float64,
                   erode_radius: int = 5,
                   fill: str = "linear",
                   min_frac_texture: float = 0.25,
                   min_frac_fit: float = 0.67,
                   edges=None) -> np.ndarray:
    """
    Sliding radial-velocity texture along the last axis of a (Z, X) curtain.

    Port of MATLAB f_velTexture.m (ECCO-V; Romatschke and Dixon 2022,
    Sec. 3a):

    1. The echo mask is eroded with MATLAB's strel('disk', 5) (the
       periodic-line octagon; the image border does not erode, as
       imerode pads with +Inf) and velocity on the eroded edge, where
       outliers sit, is dropped.
    2. Texture is f_reflTexture.m's on what is left - refl_texture_1d with
       `vel_base` in place of dbz_base, the same window and spacing.
    3. The eroded edge is refilled from the nearest pixel with texture in
       the same 8-connected echo region (bwconncomp, knnsearch); a region
       with no texture stays missing. Equal distances go to the lowest
       column-major index, as knnsearch breaks ties.

    Missing outside the echo. Parameters as refl_texture_1d (`fill` too:
    f_velTexture.m fills linearly, like f_reflTexture.m); `dtype` sets the
    returned floating type (sums stay float64).
    """
    from scipy import ndimage

    from .disk import disk_neighborhood

    vel = _as_float_array(vel)
    if vel.ndim != 2:
        raise ValueError(f"vel_texture_1d expects a 2-D (Z, X) array; got shape {vel.shape}")
    mask = np.isfinite(vel)
    if erode_radius > 0:
        small = ndimage.binary_erosion(mask, structure=disk_neighborhood(erode_radius, n=4),
                                       border_value=1)
    else:
        small = mask
    edge = mask & ~small
    texture = refl_texture_1d(np.where(edge, np.nan, vel), window, spacing=spacing,
                              dbz_base=vel_base, kernel_mode=kernel_mode, dtype=dtype,
                              fill=fill, min_frac_texture=min_frac_texture,
                              min_frac_fit=min_frac_fit, edges=edges)
    if edge.any():
        _fill_eroded_nearest(texture, mask, edge)
    return texture


def _fill_eroded_nearest(texture: np.ndarray, mask: np.ndarray, edge: np.ndarray) -> None:
    """f_velTexture.m's last loop, in place: each `edge` pixel takes the
    texture of the nearest pixel with texture in its own 8-connected
    region of `mask` (Euclidean distance in pixels; ties to the lowest
    column-major index, knnsearch's rule over bwconncomp's PixelIdxList)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    nrows = texture.shape[0]
    # Only pixels with texture on the rim of their set can be nearest (or
    # tie for nearest) to a pixel outside it: an inner one always has a
    # neighbour strictly closer. Searching the rim alone gives the same
    # answer, ties included, at a fraction of the cost.
    finite = np.isfinite(texture)
    rim = finite & ~ndimage.binary_erosion(finite, structure=np.ones((3, 3), dtype=bool),
                                           border_value=1)
    for lab, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        in_region = labels[sl] == lab
        targets = edge[sl] & in_region
        if not targets.any():
            continue
        sub = texture[sl]
        cand = in_region & rim[sl]
        if not cand.any():
            continue
        cr, cc = np.nonzero(cand)
        order = np.argsort((cc + sl[1].start) * nrows + (cr + sl[0].start), kind="stable")
        cr, cc = cr[order], cc[order]
        tr, tc = np.nonzero(targets)
        tree = cKDTree(np.column_stack((cr, cc)))
        pts = np.column_stack((tr, tc))
        k = min(16, cr.size)
        while True:
            dist, idx = tree.query(pts, k=k)
            if k == 1:
                dist, idx = dist[:, None], idx[:, None]
            # Every returned neighbour ties with the nearest: there may be
            # more tied ones beyond k.
            if k == cr.size or not np.any(dist[:, -1] == dist[:, 0]):
                break
            k = min(2 * k, cr.size)
        best = np.where(dist == dist[:, :1], idx, cr.size).min(axis=1)
        sub[tr, tc] = sub[cr[best], cc[best]]


@njit(cache=True)
def _sliding_texture_core_with_fit(data_padded: np.ndarray,
                                    radius_field: np.ndarray,
                                    pad: int,
                                    nRows: int,
                                    nCols: int):
    """
    DEBUG-ONLY variant of _sliding_texture_core that additionally records,
    at every point, the value the point's own local linear fit predicts
    AT THAT POINT (`fitted`), and the detrended/clipped value that value
    turns into before being squared into the texture statistic
    (`detrended`) -- i.e. the two intermediate fields requested for
    debugging "the fitted dbz prior to texture".

    This is a byte-for-byte duplicate of _sliding_texture_core's math
    (never edit one without the other) with two extra writes; kept as a
    separate function rather than adding an output-array flag to the
    validated core so the hot, non-debug path is never touched by this
    change. See test_debug.py's cross-validation test, which checks this
    function's `texture` output against _sliding_texture_core's output
    on the same input.
    """
    texture = np.full((nRows, nCols), np.nan)
    fitted = np.full((nRows, nCols), np.nan)
    detrended = np.full((nRows, nCols), np.nan)

    for ii in range(nCols):
        r = int(radius_field[ii])
        if r < 1:
            continue
        lo = pad + ii - r
        hi = pad + ii + r + 1
        W = hi - lo
        if W < 2:
            continue
        jj_center = r  # position of point `ii` within its own window

        for row in range(nRows):
            sumX = 0.0
            sumX2 = 0.0
            sumY = 0.0
            sumXY = 0.0
            n_valid = 0
            for jj in range(W):
                x = jj + 1.0
                sumX += x
                sumX2 += x * x
                y = data_padded[row, lo + jj]
                if not np.isnan(y):
                    sumY += y
                    sumXY += x * y
                    n_valid += 1

            denom = W * sumX2 - sumX * sumX
            if denom != 0.0:
                a = (sumY * sumX2 - sumX * sumXY) / denom
                b = (W * sumXY - sumX * sumY) / denom
            else:
                a = 0.0
                b = 0.0

            mean_block = sumY / n_valid if n_valid > 0 else np.nan

            x_center = jj_center + 1.0
            fitted_center = a + b * x_center
            fitted[row, ii] = fitted_center
            y_center = data_padded[row, pad + ii]
            if not np.isnan(y_center):
                dtr = y_center - fitted_center + mean_block
                if dtr < 1.0:
                    dtr = 1.0
                detrended[row, ii] = dtr

            sum_sq = 0.0
            sum_sq2 = 0.0
            n_corrected = 0
            for jj in range(W):
                y = data_padded[row, lo + jj]
                if np.isnan(y):
                    continue
                x = jj + 1.0
                new_y = a + b * x
                corrected = y - new_y + mean_block
                if corrected < 1.0:
                    corrected = 1.0
                csq = corrected * corrected
                sum_sq += csq
                sum_sq2 += csq * csq
                n_corrected += 1

            if n_corrected > 0:
                mean_sq = sum_sq / n_corrected
                if n_corrected > 1:
                    sum_sq_dev = sum_sq2 - n_corrected * mean_sq * mean_sq
                    var = sum_sq_dev / (n_corrected - 1)
                    if var < 0.0:
                        var = 0.0
                else:
                    var = 0.0
                texture[row, ii] = np.sqrt(np.sqrt(var))

    return texture, fitted, detrended


def refl_texture_1d_with_fit(dbz: np.ndarray,
                             window: Union[WindowSpec, int],
                             spacing: Optional[np.ndarray] = None,
                             dbz_base: float = 0.0,
                             min_valid_dbz: float = -np.inf,
                             kernel_mode: str = "uniform",
                             fill: str = "linear",
                             min_frac_texture: float = 0.25,
                             min_frac_fit: float = 0.67,
                             edges=None):
    """
    DEBUG-ONLY entry point: same texture calculation as refl_texture_1d,
    but also returns the per-point fitted trend value and the detrended
    (clipped) value at each point -- i.e. "the fitted dbz prior to
    texture" -- so you can inspect why a point got the texture value it
    did without calling refl_texture_1d_debug() one index at a time.

    `texture` from this function is identical to refl_texture_1d(...)
    on the same inputs (see test_debug.py's cross-validation test).
    Not used by any production run() path unless return_intermediates=True
    is passed; costs nothing when that flag is left at its default False.

    Parameters
    ----------
    Same as refl_texture_1d.

    Returns
    -------
    texture, fitted_dbz, detrended_dbz : np.ndarray, each same shape as dbz
        fitted_dbz    -- value the local linear fit predicts at that point
        detrended_dbz -- fitted_dbz removed and re-centred on the window
                         mean, clipped to >= 1 (dbz_base already added
                         back) -- the value that gets squared into the
                         texture statistic. NaN wherever the original
                         input was NaN or the point falls in the un-
                         computed border (matching refl_texture_1d).
    """
    if kernel_mode not in ("uniform", "varying"):
        raise ValueError(
            f"kernel_mode must be 'uniform' or 'varying', got {kernel_mode!r}"
        )

    dbz = _as_float_array(dbz)
    # Same gating as refl_texture_1d (see there), compared in float64.
    if min_valid_dbz > -np.inf:
        dbz = np.where(dbz < np.float64(min_valid_dbz), np.nan, dbz)

    orig_shape = dbz.shape
    n = orig_shape[-1]

    if isinstance(window, int):
        window = WindowSpec(window)

    flat = dbz.reshape(-1, n)
    nRows = flat.shape[0]

    radius_rows = _resolve_radius_rows_1d(window, spacing, nRows, n, kernel_mode)
    pad = int(radius_rows.max()) if radius_rows.size else 0

    _check_edges(edges)
    padded = _pad_rows_float64(flat, pad)
    valid_core = _fill_padded(padded, pad, fill, edges)
    padded -= dbz_base
    radius_field_2d = radius_rows

    if valid_core:
        texture = np.full((nRows, n), np.nan)
        fitted = np.full((nRows, n), np.nan)
        detrended = np.full((nRows, n), np.nan)
        shared = radius_field_2d.shape[0] == 1
        blocks = [slice(None)] if shared else [slice(r, r + 1) for r in range(nRows)]
        for k, sl in enumerate(blocks):
            _sliding_texture_core_valid_into(
                padded[sl], radius_field_2d[0 if shared else k], pad,
                nRows if shared else 1, n, float(min_frac_texture), float(min_frac_fit),
                texture[sl], fitted[sl], detrended[sl], True)
    elif radius_field_2d.shape[0] == 1:
        texture, fitted, detrended = _sliding_texture_core_with_fit(
            padded, radius_field_2d[0], pad, nRows, n)
    else:
        texture = np.full((nRows, n), np.nan)
        fitted = np.full((nRows, n), np.nan)
        detrended = np.full((nRows, n), np.nan)
        for row in range(nRows):
            t, f, d = _sliding_texture_core_with_fit(
                padded[row:row + 1], radius_field_2d[row], pad, 1, n)
            texture[row:row + 1] = t
            fitted[row:row + 1] = f
            detrended[row:row + 1] = d

    nan_mask = np.isnan(flat)
    texture[nan_mask] = np.nan
    detrended[nan_mask] = np.nan

    return (texture.reshape(orig_shape), fitted.reshape(orig_shape) + dbz_base,
            detrended.reshape(orig_shape) + dbz_base)




# ---------------------------------------------------------------------------
# 2-D radial texture (used by EccoPy-3D)
# ---------------------------------------------------------------------------
#
# The kernel builders here are used throughout (including by
# eccopy.core.debug). The fraction/texture cores below them --
# _compute_fraction_active*, _compute_texture_one_level* -- are the
# EccoPy 1.0 cores. refl_texture_2d() no longer calls them (see "Prepared
# 2-D windows" further down); they are kept unchanged as the validated
# reference the 1.1 cores must reproduce bit for bit, and are themselves
# cross-validated against pure-Python references in
# tests/test_numba_cross_validation.py.

def _build_kernel_offsets_uniform(radius_km: float, dx_km: float, dy_km: float):
    """
    Pre-compute kernel offsets for a UNIFORM-spacing approximation,
    identical to ConvStratFinder::_computeKernels(). LROSE itself uses
    this approach even for lat/lon grids: a single dx_km/dy_km computed
    once at the domain's mean latitude (see refl_texture_2d's
    kernel_mode="uniform").

    Returns offsets as a list of (jdx, jdy, xx, yy) tuples. This is the
    interface used by eccopy.core.debug (which iterates the list
    directly); see _build_kernel_offsets_uniform_arrays() for the
    typed-array equivalent used internally by the JIT-compiled texture
    functions, which cannot accept Python lists of tuples.
    """
    r_km = radius_km
    ny_tex = int(np.floor(r_km / dy_km + 0.5))
    nx_tex = int(np.floor(r_km / dx_km + 0.5))
    while ny_tex < 2 or nx_tex < 2:
        r_km *= 1.1
        ny_tex = int(np.floor(r_km / dy_km + 0.5))
        nx_tex = int(np.floor(r_km / dx_km + 0.5))

    offsets = []
    for jdy in range(-ny_tex, ny_tex + 1):
        yy = jdy * dy_km
        for jdx in range(-nx_tex, nx_tex + 1):
            xx = jdx * dx_km
            if np.sqrt(yy * yy + xx * xx) <= r_km:
                offsets.append((jdx, jdy, xx, yy))
    return offsets, nx_tex, ny_tex


def _build_kernel_offsets_uniform_arrays(radius_km: float, dx_km: float, dy_km: float):
    """
    Same kernel as _build_kernel_offsets_uniform(), but returned as four
    typed NumPy arrays (jdx, jdy, xx, yy) instead of a list of tuples -
    the form the JIT-compiled texture functions need, since Numba's
    nopython mode cannot work with Python lists of heterogeneous tuples.
    """
    offsets, nx_tex, ny_tex = _build_kernel_offsets_uniform(radius_km, dx_km, dy_km)
    n = len(offsets)
    jdx_arr = np.empty(n, dtype=np.int64)
    jdy_arr = np.empty(n, dtype=np.int64)
    xx_arr = np.empty(n, dtype=np.float64)
    yy_arr = np.empty(n, dtype=np.float64)
    for k, (jdx, jdy, xx, yy) in enumerate(offsets):
        jdx_arr[k] = jdx
        jdy_arr[k] = jdy
        xx_arr[k] = xx
        yy_arr[k] = yy
    return jdx_arr, jdy_arr, xx_arr, yy_arr, nx_tex, ny_tex


@njit(cache=True)
def _max_half_width_core(radius_km: float, dx_km: np.ndarray, dy_km: np.ndarray):
    """
    JIT-compiled core for _max_half_width(). Uses an explicit scan for
    the minimum positive spacing rather than boolean-mask fancy indexing
    (dx_km[dx_km > 0]) - equivalent result, but the form Numba compiles
    most efficiently for this access pattern.
    """
    min_dy = np.inf
    found_dy = False
    for v in dy_km.flat:
        if v > 0 and v < min_dy:
            min_dy = v
            found_dy = True
    if not found_dy:
        min_dy = radius_km

    min_dx = np.inf
    found_dx = False
    for v in dx_km.flat:
        if v > 0 and v < min_dx:
            min_dx = v
            found_dx = True
    if not found_dx:
        min_dx = radius_km

    ny_tex = max(1, int(np.floor(radius_km / min_dy + 0.5)))
    nx_tex = max(1, int(np.floor(radius_km / min_dx + 0.5)))
    return nx_tex, ny_tex


def _warn_widened_kernel(radius_km: float, dx_km: float, dy_km: float) -> None:
    """A UserWarning when a texture radius spans under 2 grid points, so
    the uniform kernel is widened (x 1.1 until it spans 2), as
    ConvStratFinder::_computeKernels() does, rather than used as asked."""
    if not (dx_km > 0 and dy_km > 0):
        return
    r = float(radius_km)
    if np.floor(r / dy_km + 0.5) >= 2 and np.floor(r / dx_km + 0.5) >= 2:
        return
    while np.floor(r / dy_km + 0.5) < 2 or np.floor(r / dx_km + 0.5) < 2:
        r *= 1.1
    coarse = max(dx_km, dy_km)
    warnings.warn(f"The {radius_km:g} km texture radius spans under 2 grid points at this "
                  f"spacing (dy {dy_km:.3g} km, dx {dx_km:.3g} km), so EccoPy widens it to "
                  f"{r:.3g} km, as LROSE's ConvStratFinder does. "
                  f"presets.window_for_grid({coarse:.3g}) gives the radius the 3-D paper used "
                  "for a grid this coarse.", UserWarning, stacklevel=_caller_level())


def _max_half_width(radius_km: float, dx_km: np.ndarray, dy_km: np.ndarray):
    """
    Conservative (worst-case) half-width in grid cells needed to contain
    a `radius_km` circle anywhere on a varying-spacing grid - used to
    size the border that must be excluded from per-point kernel mode
    (the finest spacing anywhere in the grid determines the largest
    possible cell count).

    Uses the same floor(r/spacing + 0.5) convention as
    _build_kernel_offsets_uniform / _point_kernel_offsets, so that on a
    perfectly uniform grid this produces exactly the same margin as the
    uniform-kernel path (kernel_mode="uniform" and "varying" should
    agree exactly on a uniform grid).
    """
    return _max_half_width_core(radius_km, dx_km, dy_km)


def _point_kernel_offsets(radius_km: float, dx_km_pt: float, dy_km_pt: float):
    """
    Build kernel offsets for ONE point's local spacing (per-point mode).
    Returns a list of (jdx, jdy, xx, yy) tuples - the interface used by
    eccopy.core.debug; see _point_kernel_offsets_arrays() for the
    typed-array equivalent used internally by the JIT-compiled texture
    functions.
    """
    r_km = radius_km
    ny_tex = max(1, int(np.floor(r_km / dy_km_pt + 0.5)))
    nx_tex = max(1, int(np.floor(r_km / dx_km_pt + 0.5)))
    offsets = []
    for jdy in range(-ny_tex, ny_tex + 1):
        yy = jdy * dy_km_pt
        for jdx in range(-nx_tex, nx_tex + 1):
            xx = jdx * dx_km_pt
            if np.sqrt(yy * yy + xx * xx) <= r_km:
                offsets.append((jdx, jdy, xx, yy))
    return offsets, nx_tex, ny_tex


@njit(cache=True)
def _point_kernel_offsets_arrays(radius_km: float, dx_km_pt: float, dy_km_pt: float):
    """
    Same kernel as _point_kernel_offsets(), but returned as typed NumPy
    arrays instead of a list of tuples, and JIT-compiled directly since
    this gets called fresh at EVERY grid point in kernel_mode="varying"
    (unlike the uniform-grid kernel, which is built once and reused).
    """
    r_km = radius_km
    ny_tex = max(1, int(np.floor(r_km / dy_km_pt + 0.5)))
    nx_tex = max(1, int(np.floor(r_km / dx_km_pt + 0.5)))

    count = 0
    for jdy in range(-ny_tex, ny_tex + 1):
        yy = jdy * dy_km_pt
        for jdx in range(-nx_tex, nx_tex + 1):
            xx = jdx * dx_km_pt
            if np.sqrt(yy * yy + xx * xx) <= r_km:
                count += 1

    jdx_arr = np.empty(count, dtype=np.int64)
    jdy_arr = np.empty(count, dtype=np.int64)
    xx_arr = np.empty(count, dtype=np.float64)
    yy_arr = np.empty(count, dtype=np.float64)
    k = 0
    for jdy in range(-ny_tex, ny_tex + 1):
        yy = jdy * dy_km_pt
        for jdx in range(-nx_tex, nx_tex + 1):
            xx = jdx * dx_km_pt
            if np.sqrt(yy * yy + xx * xx) <= r_km:
                jdx_arr[k] = jdx
                jdy_arr[k] = jdy
                xx_arr[k] = xx
                yy_arr[k] = yy
                k += 1

    return jdx_arr, jdy_arr, xx_arr, yy_arr, nx_tex, ny_tex


@njit(cache=True)
def _compute_fraction_active_varying(dbz_col_max: np.ndarray,
                                      radius_km: float,
                                      dx_km: np.ndarray,
                                      dy_km: np.ndarray,
                                      min_valid_dbz: float,
                                      max_nx_tex: int,
                                      max_ny_tex: int) -> np.ndarray:
    """
    Coverage fraction array using a PER-POINT kernel, rebuilt from the
    local dx_km[y,x]/dy_km[y,x] at every grid point. Slower than the
    uniform-grid version but correct on grids where spacing varies
    significantly (e.g. large lat/lon domains).

    JIT-compiled, including the per-point kernel rebuild (via
    _point_kernel_offsets_arrays, itself @njit) - Numba supports calling
    one JIT-compiled function from another directly.
    """
    ny, nx = dbz_col_max.shape
    fraction = np.zeros((ny, nx), dtype=np.float64)

    for iy in range(max_ny_tex, ny - max_ny_tex):
        for ix in range(max_nx_tex, nx - max_nx_tex):
            jdx_arr, jdy_arr, xx_arr, yy_arr, _, _ = _point_kernel_offsets_arrays(
                radius_km, dx_km[iy, ix], dy_km[iy, ix]
            )
            n_kernel = len(jdx_arr)
            if n_kernel == 0:
                continue
            count = 0
            for k in range(n_kernel):
                if dbz_col_max[iy + jdy_arr[k], ix + jdx_arr[k]] >= min_valid_dbz:
                    count += 1
            fraction[iy, ix] = count / n_kernel

    return fraction


@njit(cache=True)
def _compute_texture_one_level_varying(dbz_level: np.ndarray,
                                        fraction_active: np.ndarray,
                                        radius_km: float,
                                        dx_km: np.ndarray,
                                        dy_km: np.ndarray,
                                        base_dbz: float,
                                        min_frac_texture: float,
                                        min_frac_fit: float,
                                        max_nx_tex: int,
                                        max_ny_tex: int) -> np.ndarray:
    """
    Per-point-kernel version of _compute_texture_one_level: the circular
    kernel footprint is rebuilt from the LOCAL dx_km[y,x]/dy_km[y,x] at
    every point, so the physical kernel radius stays consistent even
    when grid spacing varies substantially across the domain (e.g. a
    lat/lon grid spanning a wide latitude range, where dx shrinks with
    cos(latitude) but dy stays roughly constant).

    This is NOT what the validated LROSE ConvStratFinder algorithm does
    (LROSE uses a single dx_km/dy_km for the whole grid, computed at the
    domain's mean latitude - see _build_kernel_offsets_uniform). Results
    from this mode have not been validated against LROSE output and may
    differ from it on grids where LROSE's single-kernel approximation
    breaks down.

    JIT-compiled; see _compute_texture_one_level_core()'s docstring for
    the same notes on the normal-equations plane fit replacing
    np.linalg.lstsq (not supported in Numba's nopython mode), which
    apply identically here.
    """
    ny, nx = dbz_level.shape
    texture = np.full((ny, nx), np.nan, dtype=np.float64)

    for iy in range(max_ny_tex, ny - max_ny_tex):
        for ix in range(max_nx_tex, nx - max_nx_tex):
            if fraction_active[iy, ix] < min_frac_texture:
                continue
            center_val = dbz_level[iy, ix]
            if np.isnan(center_val):
                continue

            jdx_arr, jdy_arr, xx_arr, yy_arr, _, _ = _point_kernel_offsets_arrays(
                radius_km, dx_km[iy, ix], dy_km[iy, ix]
            )
            n_kernel = len(jdx_arr)
            if n_kernel == 0:
                continue

            min_pts_texture = int(min_frac_texture * n_kernel + 0.5)
            min_pts_fit = int(min_frac_fit * n_kernel + 0.5)

            vals = np.empty(n_kernel, dtype=np.float64)
            vxx = np.empty(n_kernel, dtype=np.float64)
            vyy = np.empty(n_kernel, dtype=np.float64)

            count = 0
            sum_dbz = 0.0
            for k in range(n_kernel):
                v = dbz_level[iy + jdy_arr[k], ix + jdx_arr[k]]
                if not np.isnan(v):
                    vals[count] = v
                    vxx[count] = xx_arr[k]
                    vyy[count] = yy_arr[k]
                    sum_dbz += v
                    count += 1

            if count < min_pts_texture:
                continue

            mean_dbz = sum_dbz / count
            if mean_dbz < 1.0:
                mean_dbz = 1.0

            if count >= min_pts_fit:
                Sx = 0.0; Sy = 0.0; Sxx = 0.0; Syy = 0.0; Sxy = 0.0
                Sz = 0.0; Sxz = 0.0; Syz = 0.0
                for i in range(count):
                    x = vxx[i]; y = vyy[i]; z = vals[i]
                    Sx += x; Sy += y
                    Sxx += x * x; Syy += y * y; Sxy += x * y
                    Sz += z; Sxz += x * z; Syz += y * z
                n = float(count)

                m00 = Sxx; m01 = Sxy; m02 = Sx
                m10 = Sxy; m11 = Syy; m12 = Sy
                m20 = Sx;  m21 = Sy;  m22 = n
                b0 = Sxz; b1 = Syz; b2 = Sz

                det = (m00 * (m11 * m22 - m12 * m21)
                       - m01 * (m10 * m22 - m12 * m20)
                       + m02 * (m10 * m21 - m11 * m20))

                if abs(det) > 1e-12:
                    aa = (b0 * (m11 * m22 - m12 * m21)
                          - m01 * (b1 * m22 - m12 * b2)
                          + m02 * (b1 * m21 - m11 * b2)) / det
                    bb = (m00 * (b1 * m22 - m12 * b2)
                          - b0 * (m10 * m22 - m12 * m20)
                          + m02 * (m10 * b2 - b1 * m20)) / det
                    for i in range(count):
                        vals[i] -= aa * vxx[i] + bb * vyy[i]

            sum_sq = 0.0
            sum_sq2 = 0.0
            nn = 0.0
            for i in range(count):
                val = vals[i] - base_dbz
                if val < 1.0:
                    val = 1.0
                dbz_sq = val * val
                sum_sq += dbz_sq
                sum_sq2 += dbz_sq * dbz_sq
                nn += 1.0

            n_missing = n_kernel - count
            if n_missing > 0:
                min_sq = mean_dbz * mean_dbz
                sum_sq += n_missing * min_sq
                sum_sq2 += n_missing * min_sq * min_sq
                nn += n_missing

            if nn < 1:
                continue

            mean_sq = sum_sq / nn
            var = sum_sq2 / nn - mean_sq * mean_sq
            if var < 0.0:
                var = 0.0
            tex = np.sqrt(np.sqrt(var))
            if not np.isnan(tex):
                texture[iy, ix] = tex

    return texture


@njit(cache=True)
def _compute_fraction_active_core(dbz_col_max: np.ndarray,
                                  jdx_arr: np.ndarray,
                                  jdy_arr: np.ndarray,
                                  nx_tex: int,
                                  ny_tex: int,
                                  min_valid_dbz: float) -> np.ndarray:
    """JIT-compiled core for _compute_fraction_active()."""
    ny, nx = dbz_col_max.shape
    n_kernel = len(jdx_arr)
    fraction = np.zeros((ny, nx), dtype=np.float64)

    for iy in range(ny_tex, ny - ny_tex):
        for ix in range(nx_tex, nx - nx_tex):
            count = 0
            for k in range(n_kernel):
                v = dbz_col_max[iy + jdy_arr[k], ix + jdx_arr[k]]
                if v >= min_valid_dbz:
                    count += 1
            fraction[iy, ix] = count / n_kernel

    return fraction


def _compute_fraction_active(dbz_col_max: np.ndarray,
                              offsets: list,
                              nx_tex: int,
                              ny_tex: int,
                              min_valid_dbz: float) -> np.ndarray:
    """
    Coverage fraction array from column-max DBZ (uniform-grid kernel).

    `offsets` is a list of (jdx, jdy, xx, yy) tuples, matching
    _build_kernel_offsets_uniform()'s return value - kept as the public
    interface (used directly by eccopy.core.debug) while the actual
    computation happens in the JIT-compiled _compute_fraction_active_core().
    """
    n = len(offsets)
    jdx_arr = np.empty(n, dtype=np.int64)
    jdy_arr = np.empty(n, dtype=np.int64)
    for k, (jdx, jdy, _, _) in enumerate(offsets):
        jdx_arr[k] = jdx
        jdy_arr[k] = jdy
    return _compute_fraction_active_core(dbz_col_max, jdx_arr, jdy_arr,
                                         nx_tex, ny_tex, min_valid_dbz)


@njit(cache=True)
def _compute_texture_one_level_core(dbz_level: np.ndarray,
                                    fraction_active: np.ndarray,
                                    jdx_arr: np.ndarray,
                                    jdy_arr: np.ndarray,
                                    xx_arr: np.ndarray,
                                    yy_arr: np.ndarray,
                                    nx_tex: int,
                                    ny_tex: int,
                                    base_dbz: float,
                                    min_frac_texture: float,
                                    min_frac_fit: float) -> np.ndarray:
    """
    JIT-compiled core for _compute_texture_one_level().

    Implementation notes vs. the original:
      - The plane fit (z = a*x + b*y, fit by least squares over the
        valid kernel points) is solved via the 2x2 normal equations
        instead of np.linalg.lstsq, since lstsq is not supported in
        Numba's nopython mode. This is mathematically equivalent to
        lstsq EXCEPT when the system is singular/rank-deficient (e.g.
        all valid points collinear) - the original handled that via
        `except np.linalg.LinAlgError: pass` (silently skip detrending);
        this version checks the normal-equations determinant directly
        and does the same thing if it's too close to zero to invert
        reliably.
      - Per-point working buffers (vals/xx/yy) are pre-allocated to the
        kernel size and reused, rather than appending to Python lists
        (also unsupported in nopython mode for this access pattern).
    """
    ny, nx = dbz_level.shape
    n_kernel = len(jdx_arr)
    texture = np.full((ny, nx), np.nan, dtype=np.float64)

    min_pts_texture = int(min_frac_texture * n_kernel + 0.5)
    min_pts_fit = int(min_frac_fit * n_kernel + 0.5)

    vals = np.empty(n_kernel, dtype=np.float64)
    vxx = np.empty(n_kernel, dtype=np.float64)
    vyy = np.empty(n_kernel, dtype=np.float64)

    for iy in range(ny_tex, ny - ny_tex):
        for ix in range(nx_tex, nx - nx_tex):
            if fraction_active[iy, ix] < min_frac_texture:
                continue
            center_val = dbz_level[iy, ix]
            if np.isnan(center_val):
                continue

            count = 0
            sum_dbz = 0.0
            for k in range(n_kernel):
                v = dbz_level[iy + jdy_arr[k], ix + jdx_arr[k]]
                if not np.isnan(v):
                    vals[count] = v
                    vxx[count] = xx_arr[k]
                    vyy[count] = yy_arr[k]
                    sum_dbz += v
                    count += 1

            if count < min_pts_texture:
                continue

            mean_dbz = sum_dbz / count
            if mean_dbz < 1.0:
                mean_dbz = 1.0

            if count >= min_pts_fit:
                # Plane fit z = a*x + b*y + c via 3x3 normal equations
                # (equivalent to np.linalg.lstsq for this 3-parameter
                # fit, except when singular - see docstring above).
                Sx = 0.0; Sy = 0.0; Sxx = 0.0; Syy = 0.0; Sxy = 0.0
                Sz = 0.0; Sxz = 0.0; Syz = 0.0
                for i in range(count):
                    x = vxx[i]; y = vyy[i]; z = vals[i]
                    Sx += x; Sy += y
                    Sxx += x * x; Syy += y * y; Sxy += x * y
                    Sz += z; Sxz += x * z; Syz += y * z
                n = float(count)

                m00 = Sxx; m01 = Sxy; m02 = Sx
                m10 = Sxy; m11 = Syy; m12 = Sy
                m20 = Sx;  m21 = Sy;  m22 = n
                b0 = Sxz; b1 = Syz; b2 = Sz

                det = (m00 * (m11 * m22 - m12 * m21)
                       - m01 * (m10 * m22 - m12 * m20)
                       + m02 * (m10 * m21 - m11 * m20))

                if abs(det) > 1e-12:
                    aa = (b0 * (m11 * m22 - m12 * m21)
                          - m01 * (b1 * m22 - m12 * b2)
                          + m02 * (b1 * m21 - m11 * b2)) / det
                    bb = (m00 * (b1 * m22 - m12 * b2)
                          - b0 * (m10 * m22 - m12 * m20)
                          + m02 * (m10 * b2 - b1 * m20)) / det
                    for i in range(count):
                        vals[i] -= aa * vxx[i] + bb * vyy[i]
                # else: singular system (e.g. all points collinear) -
                # skip detrending, same as the original's
                # `except np.linalg.LinAlgError: pass`.

            sum_sq = 0.0
            sum_sq2 = 0.0
            nn = 0.0
            for i in range(count):
                val = vals[i] - base_dbz
                if val < 1.0:
                    val = 1.0
                dbz_sq = val * val
                sum_sq += dbz_sq
                sum_sq2 += dbz_sq * dbz_sq
                nn += 1.0

            n_missing = n_kernel - count
            if n_missing > 0:
                min_sq = mean_dbz * mean_dbz
                sum_sq += n_missing * min_sq
                sum_sq2 += n_missing * min_sq * min_sq
                nn += n_missing

            if nn < 1:
                continue

            mean_sq = sum_sq / nn
            var = sum_sq2 / nn - mean_sq * mean_sq
            if var < 0.0:
                var = 0.0
            tex = np.sqrt(np.sqrt(var))
            if not np.isnan(tex):
                texture[iy, ix] = tex

    return texture


def _compute_texture_one_level(dbz_level: np.ndarray,
                                fraction_active: np.ndarray,
                                offsets: list,
                                nx_tex: int,
                                ny_tex: int,
                                base_dbz: float,
                                min_frac_texture: float,
                                min_frac_fit: float) -> np.ndarray:
    """
    2-D circular-neighbourhood texture with planar detrend, for one level.

    Exact port of ConvStratFinder::ComputeTexture::run() (see module
    docstring in the original validated implementation):
      1. Skip center if fractionActive < min_frac_texture or center missing.
      2. Collect valid kernel neighbours; fit a plane; subtract it.
      3. Clamp each value to >= 1; missing kernel points substituted
         with mean_dbz^2.
      4. texture = sqrt(sqrt(population_var(dbz^2)))

    `offsets` is a list of (jdx, jdy, xx, yy) tuples, matching
    _build_kernel_offsets_uniform()'s return value - kept as the public
    interface (used directly by eccopy.core.debug) while the actual
    computation happens in the JIT-compiled _compute_texture_one_level_core().
    """
    n = len(offsets)
    jdx_arr = np.empty(n, dtype=np.int64)
    jdy_arr = np.empty(n, dtype=np.int64)
    xx_arr = np.empty(n, dtype=np.float64)
    yy_arr = np.empty(n, dtype=np.float64)
    for k, (jdx, jdy, xx, yy) in enumerate(offsets):
        jdx_arr[k] = jdx
        jdy_arr[k] = jdy
        xx_arr[k] = xx
        yy_arr[k] = yy
    return _compute_texture_one_level_core(
        dbz_level, fraction_active, jdx_arr, jdy_arr, xx_arr, yy_arr,
        nx_tex, ny_tex, base_dbz, min_frac_texture, min_frac_fit,
    )


# ---------------------------------------------------------------------------
# Prepared 2-D windows (EccoPy 1.1): build each distinct window once
# ---------------------------------------------------------------------------
#
# The 1.0 cores above take ONE window for the whole grid ("uniform") or
# rebuild the window at EVERY point ("varying"). On a regular lat/lon grid
# the varying window depends only on the row, so the 1.0 varying path
# rebuilt the same couple of dozen windows tens of millions of times.
#
# _TextureKernels2D below stores each distinct window once, plus the
# window each row uses, and _fraction_active_rows()/_texture_rows() reuse
# it. Both kernel modes run through these cores: "uniform" is simply the
# case of one window shared by every row.
#
# Equivalence with the 1.0 cores is bit-for-bit, not approximate:
#
#   1. Which offsets a point's window contains is a monotone function of
#      that point's spacing. In _point_kernel_offsets_arrays() every test
#      -- floor(r/dx + 0.5), |jdx*dx|, sqrt(yy*yy + xx*xx) <= r -- is
#      monotone in dx and dy under IEEE arithmetic, so a larger spacing can
#      only remove offsets. Hence if the windows built from a row's
#      smallest and largest spacing are identical, every point in that
#      row has exactly that window, in the same order.
#   2. The plane-fit coordinates are still formed per point, as
#      jdx * dx[iy, ix] and jdy * dy[iy, ix] -- the same products the 1.0
#      cores formed -- and every sum is accumulated in the same order.
#
# A row whose smallest and largest spacing give different windows, or
# whose spacing is not finite and positive, is marked ROW_PER_POINT and
# keeps the 1.0 behaviour of rebuilding the window at each point. A grid
# whose spacing varies along x (not lat/lon) therefore falls back to the
# 1.0 arithmetic automatically.

ROW_SKIP = -1        # row is in the excluded border; nothing computed
ROW_PER_POINT = -2   # window rebuilt per point, exactly as in 1.0 "varying"


@dataclass(frozen=True, eq=False)
class _TextureKernels2D:
    """
    The windows refl_texture_2d() needs for one grid, resolved once.

    Kernel `k` occupies ``k_jdx[k_ptr[k]:k_ptr[k + 1]]`` (and the same
    slice of ``k_jdy``), in the order the 1.0 builders produce. Row `iy`
    uses kernel ``row_kernel[iy]``, or ROW_SKIP / ROW_PER_POINT. Texture
    and coverage are computed for rows with ``row_kernel >= 0`` or
    ROW_PER_POINT, and for columns ``ix0 <= ix < ix1``: the same region
    the 1.0 cores computed for the same kernel_mode.

    ``scale_y``/``scale_x`` are the spacings (km) the plane-fit
    coordinates are built from at each point: the median spacing
    broadcast over the grid in "uniform" mode, the local spacing in
    "varying" mode. Either may be a read-only broadcast view.

    Each stored window is also described as row runs, for counting
    coverage from prefix sums (_fraction_active_rows): window `k` covers,
    for each q in ``run_ptr[k]:run_ptr[k + 1]``, the cells
    ``(iy + run_dy[q], ix + run_lo[q] .. ix + run_hi[q])``. A circular
    window always is such a stack of contiguous runs; ``k_runs[k]`` is
    False for any window that is not, which is then counted cell by cell.
    ``halo_y`` bounds |jdy| over every window the grid can use.
    """
    kernel_mode: str
    radius_km: float
    shape: tuple
    k_ptr: np.ndarray
    k_jdx: np.ndarray
    k_jdy: np.ndarray
    row_kernel: np.ndarray
    ix0: int
    ix1: int
    scale_y: np.ndarray
    scale_x: np.ndarray
    max_kernel: int
    run_ptr: np.ndarray
    run_dy: np.ndarray
    run_lo: np.ndarray
    run_hi: np.ndarray
    k_runs: np.ndarray
    halo_y: int

    @property
    def n_kernels(self) -> int:
        """Number of distinct windows stored."""
        return len(self.k_ptr) - 1

    @property
    def n_rows_per_point(self) -> int:
        """Rows that rebuild the window at every point (1.0 behaviour)."""
        return int(np.count_nonzero(self.row_kernel == ROW_PER_POINT))


def _kernel_runs(k_ptr: np.ndarray, k_jdx: np.ndarray, k_jdy: np.ndarray):
    """
    Row-run form of each stored window (see _TextureKernels2D): for every
    distinct jdy in a window, in order, the jdx range it spans. A window
    whose offsets in some row are not one contiguous jdx range gets
    ``k_runs[k] = False`` and no runs.
    """
    n_k = len(k_ptr) - 1
    run_ptr = np.zeros(n_k + 1, dtype=np.int64)
    k_runs = np.ones(n_k, dtype=np.bool_)
    dys, los, his = [], [], []
    for k in range(n_k):
        jdx = k_jdx[k_ptr[k]:k_ptr[k + 1]]
        jdy = k_jdy[k_ptr[k]:k_ptr[k + 1]]
        runs = []
        i = 0
        ok = True
        while i < len(jdy):
            j = i
            while j < len(jdy) and jdy[j] == jdy[i]:
                j += 1
            row = jdx[i:j]
            if not np.array_equal(row, np.arange(row[0], row[0] + len(row))):
                ok = False
                break
            runs.append((int(jdy[i]), int(row[0]), int(row[-1])))
            i = j
        if not ok:
            k_runs[k] = False
            runs = []
        for dy_, lo, hi in runs:
            dys.append(dy_)
            los.append(lo)
            his.append(hi)
        run_ptr[k + 1] = run_ptr[k] + len(runs)
    as64 = lambda v: np.asarray(v, dtype=np.int64)
    return run_ptr, as64(dys), as64(los), as64(his), k_runs


def _nanmedian_all(a: np.ndarray) -> float:
    """
    ``float(np.nanmedian(a))`` over every element, without materialising
    a broadcast view.

    A stride-0 axis repeats every underlying value the same number of
    times, and repeating each value of a set m times leaves its median
    unchanged (the two middle positions of the repeated set fall on the
    same one or two underlying values), so the median is taken over the
    underlying values only. Arrays with no stride-0 axis are passed to
    np.nanmedian unchanged.
    """
    a = np.asarray(a)
    idx = tuple(0 if (stride == 0 and n > 1) else slice(None)
                for stride, n in zip(a.strides, a.shape))
    return float(np.nanmedian(a[idx]))


@njit(cache=True)
def _max_positive(arr: np.ndarray) -> float:
    """Largest strictly positive value in `arr`, or NaN if there is none."""
    best = -np.inf
    for v in arr.flat:
        if v > 0.0 and v > best:
            best = v
    if best == -np.inf:
        return np.nan
    return best


@njit(cache=True)
def _row_spacing_range(dy: np.ndarray, dx: np.ndarray,
                       iy0: int, iy1: int, ix0: int, ix1: int):
    """
    Per row iy0 <= iy < iy1, the smallest and largest dy and dx over
    columns ix0 <= ix < ix1, and whether every value there is finite and
    positive (`ok`). Rows that are not ok fall back to per-point windows.
    """
    n = iy1 - iy0
    ok = np.ones(n, dtype=np.bool_)
    dy_lo = np.empty(n, dtype=np.float64)
    dy_hi = np.empty(n, dtype=np.float64)
    dx_lo = np.empty(n, dtype=np.float64)
    dx_hi = np.empty(n, dtype=np.float64)
    for r in range(n):
        iy = iy0 + r
        ylo = np.inf
        yhi = -np.inf
        xlo = np.inf
        xhi = -np.inf
        good = True
        for ix in range(ix0, ix1):
            a = dy[iy, ix]
            b = dx[iy, ix]
            # NaN fails every comparison, so it is caught here too.
            if not (a > 0.0 and a < np.inf and b > 0.0 and b < np.inf):
                good = False
                break
            if a < ylo:
                ylo = a
            if a > yhi:
                yhi = a
            if b < xlo:
                xlo = b
            if b > xhi:
                xhi = b
        ok[r] = good
        dy_lo[r] = ylo
        dy_hi[r] = yhi
        dx_lo[r] = xlo
        dx_hi[r] = xhi
    return ok, dy_lo, dy_hi, dx_lo, dx_hi


def _resolve_radius_km(texture_radius) -> float:
    """refl_texture_2d's texture_radius (float km or length WindowSpec) in km."""
    if isinstance(texture_radius, (int, float)):
        return float(texture_radius)
    if isinstance(texture_radius, WindowSpec):
        if texture_radius.is_pixel:
            raise ValueError(
                "refl_texture_2d requires a physical (km) radius, not a "
                "bare pixel-count WindowSpec. Pass a float (km) or "
                "WindowSpec((radius, 'km'))."
            )
        # WindowSpec stores its physical size internally in base units
        # (metres for length); convert to km for this function's use.
        return texture_radius._base_value / 1000.0
    return float(texture_radius)


def _prepare_texture_2d(radius_km: float,
                        dy: np.ndarray,
                        dx: np.ndarray,
                        kernel_mode: str) -> _TextureKernels2D:
    """
    Resolve the windows refl_texture_2d() uses on a (ny, nx) grid.

    "uniform": one window from the median dy/dx, exactly as the 1.0
    uniform path built it, used by every row; the border is that window's
    own half-width. "varying": one window per row wherever a row's
    spacing admits only one window (see the section comment above), and
    ROW_PER_POINT elsewhere; the border is the worst-case half-width over
    the whole grid, as in the 1.0 varying path.

    Depends only on the grid, never on reflectivity, so it can be built
    once and reused for every frame on a fixed grid (see
    eccopy2d_h.prepare_grid()).
    """
    if kernel_mode not in ("uniform", "varying"):
        raise ValueError(
            f"kernel_mode must be 'uniform' or 'varying', got {kernel_mode!r}"
        )
    dy = np.asarray(dy, dtype=float)
    dx = np.asarray(dx, dtype=float)
    if dy.ndim != 2 or dy.shape != dx.shape:
        raise ValueError(
            f"dy and dx must be 2-D arrays of the same shape; got "
            f"dy.shape={dy.shape}, dx.shape={dx.shape}"
        )
    ny, nx = dy.shape

    if kernel_mode == "uniform":
        # Single representative dx_km/dy_km for the whole grid - matches
        # LROSE's own mean-latitude approach for lat/lon grids.
        dy_km = _nanmedian_all(dy)
        dx_km = _nanmedian_all(dx)
        _warn_widened_kernel(radius_km, dx_km, dy_km)
        jdx, jdy, _, _, nx_tex, ny_tex = _build_kernel_offsets_uniform_arrays(
            radius_km, dx_km, dy_km)
        row_kernel = np.full(ny, ROW_SKIP, dtype=np.int64)
        if ny - ny_tex > ny_tex:
            row_kernel[ny_tex:ny - ny_tex] = 0
        k_ptr = np.array([0, len(jdx)], dtype=np.int64)
        run_ptr, run_dy, run_lo, run_hi, k_runs = _kernel_runs(k_ptr, jdx, jdy)
        return _TextureKernels2D(
            kernel_mode="uniform", radius_km=float(radius_km), shape=(ny, nx),
            k_ptr=k_ptr, k_jdx=jdx, k_jdy=jdy, row_kernel=row_kernel,
            ix0=int(nx_tex), ix1=int(nx - nx_tex),
            scale_y=np.broadcast_to(np.float64(dy_km), (ny, nx)),
            scale_x=np.broadcast_to(np.float64(dx_km), (ny, nx)),
            max_kernel=int(len(jdx)),
            run_ptr=run_ptr, run_dy=run_dy, run_lo=run_lo, run_hi=run_hi,
            k_runs=k_runs, halo_y=int(ny_tex),
        )

    # --- kernel_mode == "varying" ---
    max_nx_tex, max_ny_tex = _max_half_width(radius_km, dx, dy)

    # Warn if the texture radius is smaller than the local grid spacing
    # anywhere in the domain - the kernel degenerates to just the center
    # point there, making texture meaningless (always 0) at those
    # locations regardless of kernel_mode.
    coarsest_dx = _max_positive(dx)
    coarsest_dy = _max_positive(dy)
    if (np.isfinite(coarsest_dx) and coarsest_dx > radius_km) or \
       (np.isfinite(coarsest_dy) and coarsest_dy > radius_km):
        warnings.warn(
            f"texture_radius ({radius_km:.2f} km) is smaller than the "
            f"local grid spacing at some points (max dx={coarsest_dx:.2f} "
            f"km, max dy={coarsest_dy:.2f} km). At those points the "
            f"kernel degenerates to a single cell and texture will be "
            f"exactly 0 there (no meaningful neighbourhood exists). "
            f"Use a larger texture_radius or coarsen the grid for "
            f"physically meaningful results everywhere.",
            stacklevel=3,
        )

    iy0, iy1 = int(max_ny_tex), int(ny - max_ny_tex)
    ix0, ix1 = int(max_nx_tex), int(nx - max_nx_tex)
    row_kernel = np.full(ny, ROW_SKIP, dtype=np.int64)
    jdx_parts: list = []
    jdy_parts: list = []
    seen: dict = {}
    if iy1 > iy0 and ix1 > ix0:
        ok, dy_lo, dy_hi, dx_lo, dx_hi = _row_spacing_range(
            dy, dx, iy0, iy1, ix0, ix1)
        for r in range(iy1 - iy0):
            if not ok[r]:
                row_kernel[iy0 + r] = ROW_PER_POINT
                continue
            jdx_a, jdy_a, _, _, _, _ = _point_kernel_offsets_arrays(
                radius_km, dx_lo[r], dy_lo[r])
            jdx_b, jdy_b, _, _, _, _ = _point_kernel_offsets_arrays(
                radius_km, dx_hi[r], dy_hi[r])
            if not (np.array_equal(jdx_a, jdx_b) and np.array_equal(jdy_a, jdy_b)):
                row_kernel[iy0 + r] = ROW_PER_POINT
                continue
            key = (jdx_a.tobytes(), jdy_a.tobytes())
            k = seen.get(key)
            if k is None:
                k = len(jdx_parts)
                seen[key] = k
                jdx_parts.append(jdx_a)
                jdy_parts.append(jdy_a)
            row_kernel[iy0 + r] = k

    sizes = [len(p) for p in jdx_parts]
    k_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    k_ptr[1:] = np.cumsum(sizes) if sizes else []
    k_jdx = np.concatenate(jdx_parts) if jdx_parts else np.empty(0, np.int64)
    k_jdy = np.concatenate(jdy_parts) if jdy_parts else np.empty(0, np.int64)
    # Per-point rows can need a larger window than any stored one; the
    # finest spacing anywhere bounds it.
    max_kernel = max(sizes) if sizes else 0
    if np.any(row_kernel == ROW_PER_POINT):
        max_kernel = max(max_kernel,
                         (2 * max_nx_tex + 1) * (2 * max_ny_tex + 1))
    k_jdx = k_jdx.astype(np.int64)
    k_jdy = k_jdy.astype(np.int64)
    run_ptr, run_dy, run_lo, run_hi, k_runs = _kernel_runs(k_ptr, k_jdx, k_jdy)
    return _TextureKernels2D(
        kernel_mode="varying", radius_km=float(radius_km), shape=(ny, nx),
        k_ptr=k_ptr, k_jdx=k_jdx, k_jdy=k_jdy,
        row_kernel=row_kernel, ix0=ix0, ix1=ix1,
        scale_y=dy, scale_x=dx, max_kernel=int(max_kernel),
        run_ptr=run_ptr, run_dy=run_dy, run_lo=run_lo, run_hi=run_hi,
        k_runs=k_runs, halo_y=int(max_ny_tex),
    )


@njit(cache=True, nogil=True)
def _fraction_active_rows(dbz_col_max: np.ndarray,
                          min_valid_dbz: float,
                          k_ptr: np.ndarray, k_jdx: np.ndarray,
                          k_jdy: np.ndarray, row_kernel: np.ndarray,
                          run_ptr: np.ndarray, run_dy: np.ndarray,
                          run_lo: np.ndarray, run_hi: np.ndarray,
                          k_runs: np.ndarray, halo_y: int,
                          scale_y: np.ndarray, scale_x: np.ndarray,
                          radius_km: float,
                          ix0: int, ix1: int,
                          row_start: int, row_stop: int,
                          fraction: np.ndarray) -> None:
    """
    Coverage fraction for rows row_start <= iy < row_stop, written into
    `fraction` (pre-filled with 0.0) in place. Same count and division as
    _compute_fraction_active_core() (a stored window) or
    _compute_fraction_active_varying() (a ROW_PER_POINT row).

    Which cells count. `dbz_col_max` is the column maximum of the
    UNMASKED reflectivity, NaN where a column has no data. The 1.0 path
    first masked values below min_valid_dbz to NaN, took the column
    maximum, filled NaN with -9999, and counted cells >= min_valid_dbz. A
    cell passes that test exactly when its unmasked maximum is
    >= min_valid_dbz, or when the -9999 fill itself passes
    (min_valid_dbz <= -9999, e.g. -inf) -- in which case every cell
    counts. Testing that directly needs neither the masked copy nor the
    filled one, and counts the same cells.

    How they are counted. A stored window is a stack of contiguous row
    runs (see _TextureKernels2D), so its count is a sum over runs of
    prefix-sum differences -- two reads per run (~13 for a 7 km window)
    instead of one per cell (~150-220) -- and it is the same integer.
    Rows whose window reaches no valid cell at all are skipped, leaving
    the 0.0 the count would give: on a typical continental composite
    most of the domain is such ground. ROW_PER_POINT rows and any window
    without runs are counted cell by cell, as in 1.0.
    """
    ny, nx = dbz_col_max.shape
    fill_valid = -9999.0 >= min_valid_dbz
    if fill_valid:
        # Every cell counts: count == n_kernel at every point.
        for iy in range(row_start, row_stop):
            kb = row_kernel[iy]
            if kb == ROW_SKIP:
                continue
            for ix in range(ix0, ix1):
                if kb >= 0:
                    n_kernel = k_ptr[kb + 1] - k_ptr[kb]
                else:
                    n_kernel = len(_point_kernel_offsets_arrays(
                        radius_km, scale_x[iy, ix], scale_y[iy, ix])[0])
                if n_kernel > 0:
                    fraction[iy, ix] = n_kernel / n_kernel
        return

    # Prefix sums of the valid-cell mask for every row this block's
    # windows can reach: psum[r - r0, c] = valid cells in row r, columns
    # 0 .. c-1. Local to the block, so blocks run independently.
    r0 = max(0, row_start - halo_y)
    r1 = min(ny, row_stop + halo_y)
    psum = np.zeros((max(r1 - r0, 0), nx + 1), dtype=np.int32)
    for r in range(r0, r1):
        acc = 0
        for c in range(nx):
            if dbz_col_max[r, c] >= min_valid_dbz:
                acc += 1
            psum[r - r0, c + 1] = acc

    for iy in range(row_start, row_stop):
        kb = row_kernel[iy]
        if kb == ROW_SKIP:
            continue
        if kb >= 0 and k_runs[kb]:
            n_kernel = k_ptr[kb + 1] - k_ptr[kb]
            if n_kernel == 0:
                continue
            rdy = run_dy[run_ptr[kb]:run_ptr[kb + 1]]
            rlo = run_lo[run_ptr[kb]:run_ptr[kb + 1]]
            rhi = run_hi[run_ptr[kb]:run_ptr[kb + 1]]
            n_runs = len(rdy)
            reachable = 0
            for q in range(n_runs):
                reachable += psum[iy + rdy[q] - r0, nx]
            if reachable == 0:
                continue          # no valid cell within reach: count is 0
            for ix in range(ix0, ix1):
                count = 0
                for q in range(n_runs):
                    rr = iy + rdy[q] - r0
                    count += psum[rr, ix + rhi[q] + 1] - psum[rr, ix + rlo[q]]
                fraction[iy, ix] = count / n_kernel
        elif kb >= 0:
            # Slice the stored window rather than indexing k_jdx[s:e] with
            # a loop from s: a loop index that starts at 0 lets Numba drop
            # its negative-index check on every read (~2x faster here).
            jdx_arr = k_jdx[k_ptr[kb]:k_ptr[kb + 1]]
            jdy_arr = k_jdy[k_ptr[kb]:k_ptr[kb + 1]]
            n_kernel = len(jdx_arr)
            if n_kernel == 0:
                continue
            for ix in range(ix0, ix1):
                count = 0
                for k in range(n_kernel):
                    if dbz_col_max[iy + jdy_arr[k], ix + jdx_arr[k]] >= min_valid_dbz:
                        count += 1
                fraction[iy, ix] = count / n_kernel
        else:
            for ix in range(ix0, ix1):
                jdx_arr, jdy_arr, _, _, _, _ = _point_kernel_offsets_arrays(
                    radius_km, scale_x[iy, ix], scale_y[iy, ix])
                n_kernel = len(jdx_arr)
                if n_kernel == 0:
                    continue
                count = 0
                for k in range(n_kernel):
                    if dbz_col_max[iy + jdy_arr[k], ix + jdx_arr[k]] >= min_valid_dbz:
                        count += 1
                fraction[iy, ix] = count / n_kernel


@njit(cache=True, nogil=True)
def _texture_at_point(dbz_level, iy, ix, jdx, jdy, dxp, dyp, min_valid_dbz,
                      base_dbz, min_pts_texture, min_pts_fit,
                      vals, vxx, vyy) -> float:
    """
    Texture at one point from the window (jdx, jdy), or NaN where the 1.0
    cores leave texture missing.

    The per-point body of _compute_texture_one_level_core() (see its
    docstring for the plane-fit notes), with its four walks over the
    window fused into two: the first gathers the valid values and forms
    the mean and the plane-fit sums, the second removes the plane, clamps
    and sums the squares. Every sum takes the same terms in the same order
    as in the 1.0 core, so the result is bit-identical. Two other
    differences, neither of which changes a value:
      - the plane-fit coordinates are formed here, as jdx*dxp and
        jdy*dyp, instead of being read from a precomputed xx/yy array;
        they are the same products the 1.0 kernel builders formed;
      - `dbz_level` is the unmasked reflectivity, and a value below
        min_valid_dbz is skipped here exactly as the 1.0 path's NaN-masked
        copy skipped it (see _refl_texture_2d_prepared).
    """
    n_kernel = len(jdx)
    count = 0
    sum_dbz = 0.0
    Sx = 0.0; Sy = 0.0; Sxx = 0.0; Syy = 0.0; Sxy = 0.0
    Sz = 0.0; Sxz = 0.0; Syz = 0.0
    for k in range(n_kernel):
        v = dbz_level[iy + jdy[k], ix + jdx[k]]
        # Valid exactly where the 1.0 masked copy was not NaN.
        if not (np.isnan(v) or v < min_valid_dbz):
            x = jdx[k] * dxp
            y = jdy[k] * dyp
            z = v * 1.0
            vals[count] = z
            vxx[count] = x
            vyy[count] = y
            sum_dbz += z
            Sx += x; Sy += y
            Sxx += x * x; Syy += y * y; Sxy += x * y
            Sz += z; Sxz += x * z; Syz += y * z
            count += 1

    if count < min_pts_texture:
        return np.nan

    mean_dbz = sum_dbz / count
    if mean_dbz < 1.0:
        mean_dbz = 1.0

    fitted = False
    aa = 0.0
    bb = 0.0
    if count >= min_pts_fit:
        n = float(count)

        m00 = Sxx; m01 = Sxy; m02 = Sx
        m10 = Sxy; m11 = Syy; m12 = Sy
        m20 = Sx;  m21 = Sy;  m22 = n
        b0 = Sxz; b1 = Syz; b2 = Sz

        det = (m00 * (m11 * m22 - m12 * m21)
               - m01 * (m10 * m22 - m12 * m20)
               + m02 * (m10 * m21 - m11 * m20))

        if abs(det) > 1e-12:
            aa = (b0 * (m11 * m22 - m12 * m21)
                  - m01 * (b1 * m22 - m12 * b2)
                  + m02 * (b1 * m21 - m11 * b2)) / det
            bb = (m00 * (b1 * m22 - m12 * b2)
                  - b0 * (m10 * m22 - m12 * m20)
                  + m02 * (m10 * b2 - b1 * m20)) / det
            fitted = True
        # else: singular system - skip detrending, as in 1.0.

    sum_sq = 0.0
    sum_sq2 = 0.0
    nn = 0.0
    for i in range(count):
        w = vals[i]
        if fitted:
            w -= aa * vxx[i] + bb * vyy[i]
        val = w - base_dbz
        if val < 1.0:
            val = 1.0
        dbz_sq = val * val
        sum_sq += dbz_sq
        sum_sq2 += dbz_sq * dbz_sq
        nn += 1.0

    n_missing = n_kernel - count
    if n_missing > 0:
        min_sq = mean_dbz * mean_dbz
        sum_sq += n_missing * min_sq
        sum_sq2 += n_missing * min_sq * min_sq
        nn += n_missing

    if nn < 1:
        return np.nan

    mean_sq = sum_sq / nn
    var = sum_sq2 / nn - mean_sq * mean_sq
    if var < 0.0:
        var = 0.0
    return np.sqrt(np.sqrt(var))


@njit(cache=True, nogil=True)
def _texture_rows(dbz_level: np.ndarray,
                  fraction_active: np.ndarray,
                  k_ptr: np.ndarray, k_jdx: np.ndarray,
                  k_jdy: np.ndarray, row_kernel: np.ndarray,
                  scale_y: np.ndarray, scale_x: np.ndarray,
                  radius_km: float, min_valid_dbz: float,
                  base_dbz: float, min_frac_texture: float,
                  min_frac_fit: float,
                  ix0: int, ix1: int,
                  row_start: int, row_stop: int,
                  max_kernel: int,
                  texture: np.ndarray) -> None:
    """
    Texture for rows row_start <= iy < row_stop of one level, written into
    `texture` (pre-filled with NaN) in place. Per point, identical to
    _compute_texture_one_level_core() (a stored window) or
    _compute_texture_one_level_varying() (a ROW_PER_POINT row) applied to
    the level with values below min_valid_dbz masked to NaN.
    """
    vals = np.empty(max(max_kernel, 1), dtype=np.float64)
    vxx = np.empty(max(max_kernel, 1), dtype=np.float64)
    vyy = np.empty(max(max_kernel, 1), dtype=np.float64)

    for iy in range(row_start, row_stop):
        kb = row_kernel[iy]
        if kb == ROW_SKIP:
            continue
        if kb >= 0:
            _texture_row_stored(
                dbz_level, fraction_active, iy,
                k_jdx[k_ptr[kb]:k_ptr[kb + 1]], k_jdy[k_ptr[kb]:k_ptr[kb + 1]],
                scale_y, scale_x, min_valid_dbz, base_dbz, min_frac_texture,
                min_frac_fit, ix0, ix1, vals, vxx, vyy, texture)
        else:
            _texture_row_per_point(
                dbz_level, fraction_active, iy, radius_km,
                scale_y, scale_x, min_valid_dbz, base_dbz, min_frac_texture,
                min_frac_fit, ix0, ix1, vals, vxx, vyy, texture)


# The two row bodies are separate functions so that each calls
# _texture_at_point() from exactly one place, which lets LLVM inline it;
# with two call sites in one function it did not, costing ~25%.

@njit(cache=True, nogil=True)
def _texture_row_stored(dbz_level, fraction_active, iy, jdx_arr, jdy_arr,
                        scale_y, scale_x, min_valid_dbz, base_dbz,
                        min_frac_texture, min_frac_fit, ix0, ix1,
                        vals, vxx, vyy, texture):
    """One row of _texture_rows() using a stored window."""
    n_kernel = len(jdx_arr)
    if n_kernel == 0:
        return
    min_pts_texture = int(min_frac_texture * n_kernel + 0.5)
    min_pts_fit = int(min_frac_fit * n_kernel + 0.5)
    for ix in range(ix0, ix1):
        if fraction_active[iy, ix] < min_frac_texture:
            continue
        c = dbz_level[iy, ix]
        if np.isnan(c) or c < min_valid_dbz:      # centre missing (or masked)
            continue
        tex = _texture_at_point(
            dbz_level, iy, ix, jdx_arr, jdy_arr,
            scale_x[iy, ix], scale_y[iy, ix], min_valid_dbz, base_dbz,
            min_pts_texture, min_pts_fit, vals, vxx, vyy)
        if not np.isnan(tex):
            texture[iy, ix] = tex


@njit(cache=True, nogil=True)
def _texture_row_per_point(dbz_level, fraction_active, iy, radius_km,
                           scale_y, scale_x, min_valid_dbz, base_dbz,
                           min_frac_texture, min_frac_fit, ix0, ix1,
                           vals, vxx, vyy, texture):
    """One ROW_PER_POINT row of _texture_rows(): the 1.0 varying body."""
    for ix in range(ix0, ix1):
        if fraction_active[iy, ix] < min_frac_texture:
            continue
        c = dbz_level[iy, ix]
        if np.isnan(c) or c < min_valid_dbz:      # centre missing (or masked)
            continue
        dxp = scale_x[iy, ix]
        dyp = scale_y[iy, ix]
        jdx_arr, jdy_arr, _, _, _, _ = _point_kernel_offsets_arrays(
            radius_km, dxp, dyp)
        n_kernel = len(jdx_arr)
        if n_kernel == 0:
            continue
        min_pts_texture = int(min_frac_texture * n_kernel + 0.5)
        min_pts_fit = int(min_frac_fit * n_kernel + 0.5)
        tex = _texture_at_point(
            dbz_level, iy, ix, jdx_arr, jdy_arr,
            dxp, dyp, min_valid_dbz, base_dbz, min_pts_texture, min_pts_fit,
            vals, vxx, vyy)
        if not np.isnan(tex):
            texture[iy, ix] = tex


def refl_texture_2d(dbz: np.ndarray,
                    texture_radius: Union["WindowSpec", float],
                    dy: np.ndarray,
                    dx: np.ndarray,
                    base_dbz: float = 0.0,
                    min_valid_dbz: float = 0.0,
                    min_frac_texture: float = 0.25,
                    min_frac_fit: float = 0.67,
                    n_threads: int = 1,
                    kernel_mode: str = "uniform",
                    dtype=np.float64) -> tuple:
    """
    2-D circular-neighbourhood texture with planar detrend, per horizontal
    level, for EccoPy-3D / EccoPy-2D-H.

    Port of ConvStratFinder::ComputeTexture::run() from lrose-core, with
    a choice of how to handle spatially-varying grid spacing (relevant
    for e.g. lat/lon grids, where dx shrinks with cos(latitude) but dy
    stays roughly constant):

    kernel_mode="uniform" (default)
        Builds ONE kernel from a single representative dx_km/dy_km
        (the median of the supplied dy/dx arrays), reused at every
        point. This is what the validated LROSE ConvStratFinder
        algorithm itself does for lat/lon grids - it computes one
        dxKm/dyKm pair at the domain's mean latitude and applies it
        everywhere, rather than adjusting per point. Fast (one kernel
        built once); matches validated behaviour; becomes increasingly
        approximate as the domain's latitude range grows (the kernel
        is the wrong physical size away from the representative
        latitude). Appropriate for radar-sized domains (up to a few
        hundred km) or any grid where spacing doesn't vary much.

    kernel_mode="varying"
        Resolves the kernel from the LOCAL dy[y,x]/dx[y,x] at every
        grid point, so the kernel's physical footprint stays correct
        everywhere regardless of domain size. This is NOT what LROSE
        does, and has not been validated against LROSE output - it is a
        genuine algorithmic extension for domains where the single-
        kernel approximation breaks down (e.g. continental or global
        lat/lon grids). Each distinct kernel is built once and reused:
        a row whose spacing admits only one kernel - every row of a
        regular lat/lon grid, whose spacing changes only with latitude -
        shares it, and costs about what "uniform" does. A row whose
        spacing changes the kernel along the row rebuilds it at every
        point, as EccoPy 1.0 did everywhere, which is much slower. The
        results are identical to 1.0's either way.

    Parameters
    ----------
    dbz : np.ndarray, shape (nz, ny, nx)
        Reflectivity volume. NaN where missing. float32 input is used as
        is, not copied to float64: every value is promoted exactly where
        it is read, and all sums are float64, so the result is identical
        to passing the same values as float64.
    texture_radius : WindowSpec or float (km)
    dy, dx : np.ndarray, shape (ny, nx)
        Local point-to-point spacing in km along y and x respectively
        (e.g. from eccopy.core.coords.latlon_to_xy_spacing, or derived
        from coordinate arrays via resolve_spacing()). May be read-only
        broadcast views (see latlon_grid_spacing()); they are not copied.
    base_dbz : float
    min_valid_dbz : float
    min_frac_texture : float
    min_frac_fit : float
    n_threads : int
        Threads for the computation. Rows are split into blocks that are
        processed in parallel, so a single level (nz=1) uses every
        thread too. Results are identical for any thread count.
    kernel_mode : {"uniform", "varying"}
        See above.
    dtype : {np.float64, np.float32}
        Floating type of the returned arrays. float32 halves their memory
        and changes nothing but the final rounding of each stored value:
        texture is still accumulated in float64, and coverage is kept in
        float64 until the end, so which points get a texture is decided
        exactly as in float64.

    Returns
    -------
    texture : np.ndarray, shape (nz, ny, nx)
    fraction_active : np.ndarray, shape (ny, nx)
    """
    if kernel_mode not in ("uniform", "varying"):
        raise ValueError(
            f"kernel_mode must be 'uniform' or 'varying', got {kernel_mode!r}"
        )

    dbz = _as_float_array(dbz)
    if dbz.ndim != 3:
        raise ValueError(
            f"refl_texture_2d expects a 3-D (nz, ny, nx) dbz array; "
            f"got shape {dbz.shape}"
        )
    nz, ny, nx = dbz.shape
    dy = np.asarray(dy, dtype=float)
    dx = np.asarray(dx, dtype=float)
    if dy.shape != (ny, nx) or dx.shape != (ny, nx):
        raise ValueError(
            f"dy/dx must have shape (ny, nx) = {(ny, nx)}; "
            f"got dy.shape={dy.shape}, dx.shape={dx.shape}"
        )

    radius_km = _resolve_radius_km(texture_radius)
    kernels = _prepare_texture_2d(radius_km, dy, dx, kernel_mode)
    return _refl_texture_2d_prepared(
        dbz, kernels, base_dbz=base_dbz, min_valid_dbz=min_valid_dbz,
        min_frac_texture=min_frac_texture, min_frac_fit=min_frac_fit,
        n_threads=n_threads, dtype=dtype,
    )


def _as_float_array(a) -> np.ndarray:
    """`a` as float32 or float64 without copying either; anything else
    (ints, lists, float16) is converted to float64, as 1.0 did for all."""
    a = np.asarray(a)
    if a.dtype not in (np.float32, np.float64):
        a = a.astype(np.float64)
    return a


def _resolve_dtype(dtype) -> np.dtype:
    dt = np.dtype(dtype)
    if dt not in (np.float32, np.float64):
        raise ValueError(f"dtype must be float32 or float64, got {dt}")
    return dt


@njit(cache=True, nogil=True)
def _level_has_echo(level: np.ndarray, min_valid_dbz: float) -> bool:
    """True if any value of the level is valid (not NaN, not below
    min_valid_dbz), the test the texture cores apply to each centre."""
    for v in level.flat:
        if not (np.isnan(v) or v < min_valid_dbz):
            return True
    return False


def _refl_texture_2d_prepared(dbz: np.ndarray,
                              kernels: _TextureKernels2D,
                              base_dbz: float = 0.0,
                              min_valid_dbz: float = 0.0,
                              min_frac_texture: float = 0.25,
                              min_frac_fit: float = 0.67,
                              n_threads: int = 1,
                              dtype=np.float64) -> tuple:
    """
    refl_texture_2d() on windows already resolved by _prepare_texture_2d().

    `dbz` is (nz, ny, nx) with (ny, nx) == kernels.shape. Returns
    (texture, fraction_active) exactly as refl_texture_2d() does.
    """
    out_dtype = _resolve_dtype(dtype)
    dbz = _as_float_array(dbz)
    nz, ny, nx = dbz.shape
    if (ny, nx) != tuple(kernels.shape):
        raise ValueError(
            f"dbz grid {(ny, nx)} does not match the prepared grid "
            f"{tuple(kernels.shape)}"
        )

    # Values below min_valid_dbz are treated as missing everywhere below:
    # in the coverage count, as texture neighbours and as the centre. Port
    # of ConvStratFinder::computeEchoType()'s prefiltering loop, which
    # nulls them before column-max, fraction_active and per-level texture
    # are computed. Gating only the fraction_active coverage count would
    # leave sub-threshold values (e.g. -25 dBZ when min_valid_dbz=0) still
    # participating as valid neighbours in the texture plane-fit/variance
    # calc, inflating texture and convectivity near the edges of valid-
    # data regions relative to the C++ reference. Found via SPOL LOW truth
    # comparison: ~191k pixels where truth=Missing but EccoPy assigned a
    # stratiform/mixed echo type.
    #
    # EccoPy 1.0 did this by building a NaN-masked copy of the volume (and
    # a -9999-filled copy of its column maximum). The cores now apply the
    # same test as they read each value, which selects exactly the same
    # values without either full-size copy; see _fraction_active_rows()
    # and _texture_at_point(). min_valid_dbz = -inf masks nothing, as before.
    min_valid_dbz = float(min_valid_dbz)

    if nz == 1:
        # The column maximum of one level is that level (NaN stays NaN).
        dbz_col_max = dbz[0]
    else:
        with warnings.catch_warnings():
            # An all-NaN column (no valid data at any level) is expected;
            # _fraction_active_rows() handles NaN. Suppress numpy's
            # "All-NaN slice encountered" RuntimeWarning.
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            dbz_col_max = np.nanmax(dbz, axis=0)

    k = kernels
    # Levels with no value at or above min_valid_dbz have no valid centre,
    # so their texture is missing everywhere: skip them. One scan per
    # level, stopping at the first valid value.
    has_echo = np.array([_level_has_echo(dbz[iz], min_valid_dbz) for iz in range(nz)])
    # Coverage stays float64 throughout: the texture stage compares it
    # against min_frac_texture, and that decision must not depend on the
    # output dtype. It is converted, if asked, only on the way out.
    fraction_active = np.zeros((ny, nx), dtype=np.float64)
    texture = np.full((nz, ny, nx), np.nan, dtype=out_dtype)

    def _process_rows(rows):
        # Coverage then texture for one block of rows, every level. Texture
        # at (iy, ix) reads coverage only at (iy, ix) itself, so a block
        # never waits on another; each writes only its own rows.
        row_start, row_stop = rows
        _fraction_active_rows(
            dbz_col_max, min_valid_dbz, k.k_ptr, k.k_jdx, k.k_jdy,
            k.row_kernel, k.run_ptr, k.run_dy, k.run_lo, k.run_hi,
            k.k_runs, k.halo_y, k.scale_y, k.scale_x, k.radius_km,
            k.ix0, k.ix1, row_start, row_stop, fraction_active,
        )
        for iz in range(nz):
            if not has_echo[iz]:
                continue
            _texture_rows(
                dbz[iz], fraction_active, k.k_ptr, k.k_jdx, k.k_jdy,
                k.row_kernel, k.scale_y, k.scale_x, k.radius_km,
                min_valid_dbz, float(base_dbz), float(min_frac_texture),
                float(min_frac_fit), k.ix0, k.ix1, row_start, row_stop,
                k.max_kernel, texture[iz],
            )

    n_threads = int(n_threads)
    if n_threads > 1 and ny > 1:
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(_process_rows, _row_blocks(ny, n_threads)))
    else:
        # Blocks even on one thread: each block's coverage prefix sums are
        # block-sized, so the transient stays a few MB instead of a full
        # (ny, nx + 1) array.
        for rows in _row_blocks(ny, 1):
            _process_rows(rows)

    if out_dtype != np.float64:
        fraction_active = fraction_active.astype(out_dtype)
    return texture, fraction_active


EDGE_MODES = (None, "missing")


def _check_edges(edges) -> None:
    if edges not in EDGE_MODES:
        raise ValueError(f"edges must be None (each module's reference behaviour) or "
                         f"'missing'; got {edges!r}")


def _edge_widths(kernels: _TextureKernels2D) -> Tuple[int, int]:
    """(hy, hx): how far the windows reach beyond a point - the border
    ConvStratFinder leaves without texture."""
    return int(kernels.halo_y), int(kernels.ix0)


def _padded_kernels(kernels: _TextureKernels2D, hy: int, hx: int) -> _TextureKernels2D:
    """
    The grid's windows on the grid padded by (hy, hx) on every side,
    computing texture at every original point - the old border included -
    and nowhere in the padding. "uniform" keeps its one window (and so its
    median spacing); "varying" resolves each row's windows again from the
    spacing, carried into the padding from the edge.
    """
    ny, nx = kernels.shape
    shape = (ny + 2 * hy, nx + 2 * hx)
    if kernels.kernel_mode == "uniform":
        rows = np.full(shape[0], ROW_SKIP, dtype=np.int64)
        if kernels.n_kernels:
            rows[hy:hy + ny] = 0
        return replace(kernels, shape=shape, row_kernel=rows, ix0=hx, ix1=hx + nx,
                       scale_y=np.broadcast_to(kernels.scale_y.flat[0], shape),
                       scale_x=np.broadcast_to(kernels.scale_x.flat[0], shape))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kp = _prepare_texture_2d(kernels.radius_km,
                                 np.pad(np.asarray(kernels.scale_y), ((hy, hy), (hx, hx)), mode="edge"),
                                 np.pad(np.asarray(kernels.scale_x), ((hy, hy), (hx, hx)), mode="edge"),
                                 "varying")
    rows = kp.row_kernel.copy()
    rows[:hy] = ROW_SKIP
    rows[hy + ny:] = ROW_SKIP
    return replace(kp, row_kernel=rows, ix0=hx, ix1=hx + nx)


class _PaddedSource:
    """
    A read-only view of a (nz, ny, nx) sliceable `src` padded by (hy, hx)
    on each horizontal side with NaN, read a slice at a time (for tiles):
    src[:, ya:yb, xa:xb] in padded coordinates. Only plain slices.
    """

    def __init__(self, src, hy: int, hx: int):
        self.src, self.hy, self.hx = src, int(hy), int(hx)
        nz, ny, nx = (int(n) for n in src.shape)
        self.shape = (nz, ny + 2 * self.hy, nx + 2 * self.hx)
        self._inner = (ny, nx)

    def __getitem__(self, key):
        zs, ys, xs = key
        nz = len(range(*zs.indices(self.shape[0])))
        y0, y1, _ = ys.indices(self.shape[1])
        x0, x1, _ = xs.indices(self.shape[2])
        ny, nx = self._inner
        out = np.full((nz, y1 - y0, x1 - x0), np.nan)
        sy0, sy1 = max(y0 - self.hy, 0), min(y1 - self.hy, ny)
        sx0, sx1 = max(x0 - self.hx, 0), min(x1 - self.hx, nx)
        if sy1 > sy0 and sx1 > sx0:
            part = np.asarray(self.src[zs, sy0:sy1, sx0:sx1])
            if part.dtype == np.float32:
                out = out.astype(np.float32)
            out[:, sy0 + self.hy - y0:sy1 + self.hy - y0,
                sx0 + self.hx - x0:sx1 + self.hx - x0] = part
        return out


def _refl_texture_2d_edges(dbz: np.ndarray, kernels: _TextureKernels2D, edges=None,
                           **kw) -> tuple:
    """
    _refl_texture_2d_prepared(), with `edges`: None leaves the half-window
    border without texture, as ConvStratFinder does; "missing" treats the
    domain's edge like any edge of echo - the grid is padded with missing
    values as wide as the windows reach, so every point gets texture when
    enough of its window holds data, by the same min_frac_texture and
    min_frac_fit rule as anywhere. Points whose windows lie inside the
    domain are unchanged.
    """
    _check_edges(edges)
    if edges is None:
        return _refl_texture_2d_prepared(dbz, kernels, **kw)
    dbz = _as_float_array(dbz)
    hy, hx = _edge_widths(kernels)
    nz, ny, nx = dbz.shape
    padded = np.full((nz, ny + 2 * hy, nx + 2 * hx), np.nan, dtype=dbz.dtype)
    padded[:, hy:hy + ny, hx:hx + nx] = dbz
    texture, fraction = _refl_texture_2d_prepared(padded, _padded_kernels(kernels, hy, hx), **kw)
    return (np.ascontiguousarray(texture[:, hy:hy + ny, hx:hx + nx]),
            np.ascontiguousarray(fraction[hy:hy + ny, hx:hx + nx]))


def _row_blocks(ny: int, n_threads: int, per_thread: int = 8):
    """
    Split rows 0..ny into contiguous blocks for n_threads workers.

    Several blocks per thread, handed out as threads free up, keep the
    load even when echo (and so work) is concentrated in a few rows. The
    split never changes results: every point is computed independently,
    by the same arithmetic, whichever block it falls in.
    """
    n_blocks = max(1, min(ny, n_threads * per_thread))
    edges = np.linspace(0, ny, n_blocks + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]