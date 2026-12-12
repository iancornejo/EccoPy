"""
EccoPy-3D public entry point.

Input shapes:
    dbz     : (Z, Y, X)
    coords_z: (Z,) or (Z, Y, X)  - vertical positions/spacing (km)
    coords_y: (Y,) or (Z, Y, X)  - N-S positions/spacing (km)
    coords_x: (X,) or (Z, Y, X)  - E-W positions/spacing (km)
    height  : (Z, Y, X), optional - height field, km
    temp    : (Z, Y, X), optional - temperature field, °C

Output echo type codes:
    Without height/temp - basic clumping only:
        1 = Stratiform,  2 = Mixed,  3 = Convective
    With height or temp - sub-classified:
        14 = Stratiform Low,   16 = Stratiform Mid,  18 = Stratiform High
        25 = Mixed
        32 = Convective Elevated,  34 = Convective Shallow,
        36 = Convective Mid,       38 = Convective Deep

Typical usage
-------------
    from eccopy import eccopy3d
    from eccopy.params import WindowSpec

    result = eccopy3d.run(
        dbz,
        coords_z=z_km, coords_y=y_km, coords_x=x_km,
        height=height_km,
        window=WindowSpec((7, 'km')),
    )
    echo = result.echo_type    # shape (Z, Y, X)
"""

from __future__ import annotations
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional, Union, cast

import numpy as np

from ..core.coords import resolve_spacing
from ..core.texture import (_TextureKernels2D, _as_float_array, _prepare_texture_2d,
                            _refl_texture_2d_edges, _resolve_dtype)
from .tiles import tiled_texture
from ..core.convectivity import texture_to_convectivity_linear
from ..core.classification import set_echo_type_3d
from ..core.temperature import broadcast_temp_field
from ..eccopy3d.clumping import find_clumps_3d
from ..params.window import WindowSpec
from ..params.config import run_config, window_to_config
from ..params import TextureParams, ClassificationParams, VerticalParams


@dataclass
class Result3D:
    """Output of eccopy3d.run()."""
    echo_type:       np.ndarray   # shape (Z, Y, X)
    convectivity:    np.ndarray   # shape (Z, Y, X)
    texture:         Optional[np.ndarray]   # shape (Z, Y, X); None if run(..., return_texture=False)
    fraction_active: Optional[np.ndarray]   # shape (Y, X)
    n_clumps:        int
    # Physical radius (km) of the texture window actually used, resolved
    # from the `window` argument against the grid spacing. Available for
    # plotting the window footprint (see core.colormaps.draw_window_ring()).
    # None only for a bare-pixel window on a unit-agnostic grid.
    texture_radius:  Optional[float] = None
    # Highest height at which reflectivity reaches tp.dbz_for_echo_tops,
    # per column - ConvStratFinder's echo-top product. Computed from
    # reflectivity, unlike stats.echo_top_height() which works from the
    # classification. Requires `height`; None otherwise.
    echo_top_km:     Optional[np.ndarray] = None   # shape (Y, X)
    # Populated ONLY when run(..., return_intermediates=True, levels=[...])
    # is passed; None otherwise (default, zero extra cost). Computed via
    # a slow, plain-Python per-point loop (core.debug.refl_texture_2d_
    # field_debug) -- see that function and run()'s `levels` parameter.
    fitted_dbz:    Optional[np.ndarray] = None   # shape (len(levels), Y, X)
    detrended_dbz: Optional[np.ndarray] = None   # shape (len(levels), Y, X)
    intermediate_levels: Optional[np.ndarray] = None   # the Z-indices fitted_dbz/detrended_dbz correspond to
    config: Optional[dict] = field(default=None, repr=False)   # the settings run() used; see eccopy.params.config


@dataclass(frozen=True, eq=False)
class Grid3D:
    """
    The horizontal (Y, X) grid of eccopy3d.run(), resolved once; see
    prepare_grid().

    Holds no data, so one Grid3D serves every volume on the same grid.
    Treat it as read-only: changing its arrays invalidates the windows
    resolved from them.
    """
    shape:          tuple          # (Y, X)
    spacing_y:      np.ndarray     # (Y,) N-S spacing, km
    spacing_x:      np.ndarray     # (X,) E-W spacing, km
    window:         Union[WindowSpec, float]
    texture_radius: float          # km, resolved from `window`
    coord_mode:     str
    kernel_mode:    str
    _kernels:       _TextureKernels2D = field(repr=False)

    @property
    def n_windows(self) -> int:
        """Distinct texture windows the grid uses (1 in "uniform" mode)."""
        return self._kernels.n_kernels


def _resolve_1d(arr, size, name, coord_mode):
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 1:
        raise ValueError(
            f"eccopy3d needs {name} as a 1-D array (one value per index "
            f"along its axis); got shape {arr.shape}. Full (Z, Y, X) "
            f"coordinate arrays are not supported."
        )
    if size is not None and arr.shape[0] != size:
        raise ValueError(f"{name} length {arr.shape[0]} != {size}")
    return resolve_spacing(arr, axis=0, mode=coord_mode)


def prepare_grid(coords_y: Union[np.ndarray, list],
                 coords_x: Union[np.ndarray, list],
                 window: Union[WindowSpec, int, float] = WindowSpec((7, 'km')),
                 coord_mode: str = "auto",
                 kernel_mode: str = "uniform") -> Grid3D:
    """
    Resolve a fixed horizontal grid once, for reuse by
    run(dbz, coords_z, grid=...) on every volume on that grid.

    Takes run()'s horizontal grid arguments, with the same meanings, and
    resolves the spacing, the texture radius and the texture windows
    (one per distinct row window in "varying" mode). run() with the grid
    returns exactly what run() with the same arguments does.
    """
    if kernel_mode not in ("uniform", "varying"):
        raise ValueError(
            f"kernel_mode must be 'uniform' or 'varying', got {kernel_mode!r}")
    sp_y_1d = _resolve_1d(coords_y, None, "coords_y", coord_mode)
    sp_x_1d = _resolve_1d(coords_x, None, "coords_x", coord_mode)
    ny, nx = sp_y_1d.shape[0], sp_x_1d.shape[0]
    # (Y, X) read-only views of the 1-D spacing: the texture stage only reads them.
    sp_y_2d = np.broadcast_to(sp_y_1d[:, np.newaxis], (ny, nx))
    sp_x_2d = np.broadcast_to(sp_x_1d[np.newaxis, :], (ny, nx))
    if isinstance(window, (int, float)):
        radius_km = float(window)
    elif isinstance(window, WindowSpec):
        if window.is_pixel:
            med_sp = float(np.nanmedian(np.stack([sp_y_2d, sp_x_2d])))
            radius_km = cast(int, window.size) * med_sp
        else:
            if window._base_kind != "length_m":
                raise ValueError(
                    "eccopy3d texture window must be a length unit (km); "
                    f"got unit kind '{window._base_kind}'."
                )
            radius_km = window._base_value / 1000.0
    else:
        radius_km = float(window)
    kernels = _prepare_texture_2d(radius_km, sp_y_2d, sp_x_2d, kernel_mode)
    return Grid3D(shape=(ny, nx), spacing_y=sp_y_1d, spacing_x=sp_x_1d, window=window,
                  texture_radius=radius_km, coord_mode=coord_mode,
                  kernel_mode=kernel_mode, _kernels=kernels)


def run(dbz: Any,
        coords_z: Union[np.ndarray, list],
        coords_y: Optional[Union[np.ndarray, list]] = None,
        coords_x: Optional[Union[np.ndarray, list]] = None,
        height: Optional[Union[np.ndarray, list]] = None,
        temp: Optional[Union[np.ndarray, list]] = None,
        terrain_ht: Optional[Union[np.ndarray, list]] = None,
        window: Optional[Union[WindowSpec, int, float]] = None,
        coord_mode: Optional[str] = None,
        kernel_mode: Optional[str] = None,
        texture_params: Optional[TextureParams] = None,
        class_params: Optional[ClassificationParams] = None,
        vert_params: Optional[VerticalParams] = None,
        n_threads: int = 1,
        return_intermediates: bool = False,
        levels: Optional[Union[list, np.ndarray]] = None,
        dtype=np.float64,
        return_texture: bool = True,
        tile: Optional[Union[int, tuple]] = None,
        grid: Optional[Grid3D] = None) -> Result3D:
    """
    Run EccoPy-3D: 2D radial texture → convectivity → 3D clumping →
    echo type classification.

    Parameters
    ----------
    dbz : array-like, shape (Z, Y, X)
        Reflectivity, dBZ. NaN where missing. float32 (as decoded from
        GRIB2/MRMS) is used as is rather than copied to float64; results
        are identical to passing the same values as float64.
    coords_z : array-like, shape (Z,)
        Vertical coordinate or spacing, km.
    coords_y : array-like, shape (Y,)
        N-S coordinate or spacing, km.
    coords_x : array-like, shape (X,)
        E-W coordinate or spacing, km. All three must be 1-D (one value
        per index along their axis); full (Z, Y, X) coordinate arrays are
        not supported, and raise ValueError (in 1.1 they failed with a
        broadcasting error).
    height : array-like, shape (Z, Y, X) or (Z,), optional
        Height field, km. AGL preferred; MSL acceptable if terrain flat.
        A (Z,) profile is used as a broadcast view, taking no memory per
        point. If provided, enables sub-classification into Low/Mid/High
        and Shallow/Mid/Deep/Elevated convective codes.
    temp : array-like, shape (Z, Y, X) or (Z,), optional
        Temperature field, °C. Used if `height` not provided. Accepts
        either a full (Z, Y, X) field, or a single vertical profile of
        shape (Z,) - e.g. a sounding - which is broadcast identically
        across every horizontal point.
    window : WindowSpec or float (km), default 7 km
        Texture window radius. Must be a length unit.
    coord_mode : {'auto', 'position', 'spacing'}, default 'auto'
        How to interpret coord arrays.
    kernel_mode : {'uniform', 'varying'}
        How to handle spatially-varying horizontal grid spacing (e.g.
        lat/lon grids, where dx shrinks with cos(latitude)):
          'uniform' (default) - one representative kernel for the whole
              grid, built from the median dy/dx at each level. Matches
              what the validated LROSE ConvStratFinder algorithm itself
              does for lat/lon grids (a single dx/dy computed at the
              domain's mean latitude). Fast; becomes approximate for
              domains spanning a wide latitude range.
          'varying' - resolves the kernel from the local spacing at
              every grid point, so the physical kernel size stays
              correct across large/non-uniform domains. This is NOT
              what LROSE does and is unvalidated against LROSE output.
              Each distinct kernel is built once and reused, so on a
              grid whose spacing varies only along y (lat/lon) it costs
              about what 'uniform' does; where spacing varies along x
              the kernel is rebuilt per point, which is much slower.
              Recommended only for domains where 'uniform' is known to
              break down (e.g. continental-scale lat/lon grids).
    texture_params, class_params, vert_params : optional param objects
    n_threads : int
        Threads for the texture stage. Rows are split across threads
        (every level of a block of rows per task). Results are identical
        for any thread count.
    return_intermediates : bool
        If True, also compute and attach `fitted_dbz` and `detrended_dbz`
        (the plane-fit value and detrended value at each point's own
        location, prior to texture) for the Z-levels listed in `levels`
        -- see core.debug.refl_texture_2d_field_debug(). This is SLOW (a
        plain Python double loop per level); default False skips it
        entirely at no cost. Ignored if `levels` is None/empty.
    levels : list or np.ndarray of int, optional
        Which Z-indices to compute fitted_dbz/detrended_dbz for when
        return_intermediates=True. Required (and must be non-empty) to
        actually get intermediates back -- there is no "all levels"
        default, since that would silently run the slow per-point loop
        over the entire volume. Ignored if return_intermediates=False.
    dtype : {np.float64, np.float32}, default np.float64
        Floating type of convectivity, texture and fraction_active.
        np.float32 halves their memory. Texture is still accumulated in
        float64, coverage is decided in float64, and every threshold is
        compared in float64, so only the rounding of each stored value
        changes: an echo type or clump can differ from float64 only where
        convectivity sits within float32 rounding (~3e-8) of a threshold.
        echo_type is int16 either way.
    return_texture : bool, default True
        False converts texture into convectivity in place and returns
        texture=None, so only one float array per voxel exists. The
        convectivity is the same.
    tile : int or (int, int), optional
        Compute texture, convectivity and echo tops in horizontal tiles of
        this many (Y, X) points, each read with a halo as wide as the
        texture window, so the result is identical to an untiled run. In
        this mode `dbz` may be any array-like that can be sliced, such as a
        netCDF4 or h5py variable, a zarr array, a lazily loaded xarray
        DataArray or a numpy memmap: only one tile and its halo is read
        at a time, so the full reflectivity volume never has to be in
        memory. Clumping and echo typing still use the full convectivity.
    grid : Grid3D, optional
        A horizontal grid from prepare_grid(), in place of coords_y,
        coords_x, window, coord_mode and kernel_mode, for runs on many
        volumes on the same grid: the spacing and texture windows are
        resolved once. Results are identical.

    Returns
    -------
    Result3D
    """
    src = None
    if tile is not None:
        # Tiled: read the source a tile at a time, never all of it.
        src = dbz
        shape = tuple(getattr(src, "shape", ()))
        if len(shape) != 3:
            raise ValueError(
                f"eccopy3d expects a 3-D (Z, Y, X) dbz array; got shape {shape}")
        dbz = None
    else:
        dbz = _as_float_array(dbz)
        if dbz.ndim != 3:
            raise ValueError(
                f"eccopy3d expects a 3-D (Z, Y, X) dbz array; got shape {dbz.shape}"
            )
        shape = dbz.shape
    nz, ny, nx = shape
    out_dtype = _resolve_dtype(dtype)

    tp = texture_params or TextureParams()
    cp = class_params   or ClassificationParams()
    vp = vert_params    or VerticalParams()

    # --- the horizontal grid: spacing, texture radius and windows ---
    if grid is None:
        if coords_y is None or coords_x is None:
            raise ValueError("eccopy3d.run() needs coords_y and coords_x, or a grid "
                             "from eccopy3d.prepare_grid().")
        _resolve_1d(coords_y, ny, "coords_y", coord_mode or "auto")
        _resolve_1d(coords_x, nx, "coords_x", coord_mode or "auto")
        grid = prepare_grid(coords_y, coords_x,
                            window=WindowSpec((7, 'km')) if window is None else window,
                            coord_mode=coord_mode or "auto",
                            kernel_mode=kernel_mode or "uniform")
    else:
        if coords_y is not None or coords_x is not None:
            raise ValueError("Pass either coords_y/coords_x or grid, not both: the grid "
                             "already carries its coordinates.")
        given = [n for n, v in (("window", window), ("coord_mode", coord_mode),
                                ("kernel_mode", kernel_mode)) if v is not None]
        if given:
            raise ValueError(f"{', '.join(given)} cannot be passed with grid=: the grid "
                             f"fixes them. Pass them to prepare_grid() instead.")
        if not isinstance(grid, Grid3D):
            raise TypeError(f"grid must come from eccopy3d.prepare_grid(); got "
                            f"{type(grid).__name__}")
    if tuple(grid.shape) != (ny, nx):
        raise ValueError(f"dbz grid {(ny, nx)} does not match the grid's shape "
                         f"{tuple(grid.shape)}")
    window, coord_mode, kernel_mode = grid.window, grid.coord_mode, grid.kernel_mode
    radius_km = grid.texture_radius
    sp_z_1d = _resolve_1d(coords_z, nz, "coords_z", coord_mode)
    sp_y_1d, sp_x_1d = grid.spacing_y, grid.spacing_x

    # 2D (Y, X) spacing for the texture stage, as read-only views of the
    # 1-D spacing: the texture stage only reads them.
    sp_y_2d = np.broadcast_to(sp_y_1d[:, np.newaxis], (ny, nx))
    sp_x_2d = np.broadcast_to(sp_x_1d[np.newaxis, :], (ny, nx))

    # --- dz for 3-D cell-volume / clump geometry: use the EXACT
    # ConvStratFinder/PjgGridGeom::dzKm() centered-difference convention
    # (iz=0: z[1]-z[0]; iz=last: z[last]-z[last-1]; else average of the
    # two neighbouring gaps) rather than resolve_spacing()'s simple
    # forward-difference. These are IDENTICAL for uniform Z grids (SPOL,
    # SEA) but diverge for non-uniform ones (e.g. WRF: 0.25 km near-
    # surface, coarsening aloft) -- a real bug found by comparing against
    # StormClump::computeGeom() in the C++ source. Scoped to this 3-D
    # volume-geometry path only; does NOT touch resolve_spacing() itself,
    # so the already-validated 2D-V texture-kernel spacing is unaffected.
    coords_z_arr = np.asarray(coords_z, dtype=float)
    dz_z_1d = sp_z_1d
    if nz > 1:
        diffs = np.diff(coords_z_arr)
        finite = diffs[np.isfinite(diffs)]
        if finite.size and (np.all(finite > 0) or np.all(finite < 0)):
            dz_z_1d = np.empty(nz, dtype=float)
            dz_z_1d[0] = coords_z_arr[1] - coords_z_arr[0]
            dz_z_1d[-1] = coords_z_arr[-1] - coords_z_arr[-2]
            if nz > 2:
                dz_z_1d[1:-1] = (coords_z_arr[2:] - coords_z_arr[:-2]) / 2.0
            dz_z_1d = np.abs(dz_z_1d)

    # Each cell's volume is (cbrt(dz * dy * dx))**3, the geometric mean of
    # its three spacings cubed. find_clumps_3d() forms it from these 1-D
    # spacings for clump voxels only, with the same arithmetic as the full
    # (Z, Y, X) array EccoPy 1.1 built here (32 B per voxel).
    spacing_1d = (dz_z_1d, sp_y_1d, sp_x_1d)

    # A (Z,) height profile is used as a broadcast view of the volume.
    height_arr = None
    if height is not None:
        height_arr = np.asarray(height, dtype=float)
        if height_arr.ndim == 1 and height_arr.shape[0] == nz:
            height_arr = np.broadcast_to(height_arr[:, np.newaxis, np.newaxis], shape)

    if src is not None:
        band_height = None
        if vp.min_valid_height > -np.inf or vp.max_valid_height < np.inf:
            band_height = (np.broadcast_to(height_arr, shape) if height_arr is not None
                           else np.broadcast_to(coords_z_arr.reshape(-1, 1, 1), shape))
        texture, conv, fraction_active, echo_top_km = tiled_texture(
            src, tile, radius_km, sp_y_2d, sp_x_2d, kernel_mode, tp, kernels=grid._kernels,
            band=(band_height, vp.min_valid_height, vp.max_valid_height),
            echo_top_height=(np.broadcast_to(height_arr, shape)
                             if height_arr is not None else None),
            out_dtype=out_dtype, return_texture=return_texture, n_threads=n_threads,
        )
    else:
        # 0. Restrict the analysis to the valid height band, matching
        # ConvStratFinder's min/max valid height. Applied BEFORE texture so
        # excluded levels cannot contribute to any downstream statistic. Uses
        # the `height` field when one is supplied, otherwise the vertical
        # coordinate. The defaults (0 to 25 km) span any realistic radar or
        # model grid, so this is inert unless deliberately narrowed.
        if vp.min_valid_height > -np.inf or vp.max_valid_height < np.inf:
            if height_arr is not None:
                height_for_band = np.broadcast_to(height_arr, dbz.shape)
            else:
                height_for_band = np.broadcast_to(
                    coords_z_arr.reshape(-1, 1, 1) if coords_z_arr.ndim == 1
                    else np.asarray(coords_z_arr, dtype=float), dbz.shape)
            outside = ((height_for_band < vp.min_valid_height)
                       | (height_for_band > vp.max_valid_height))
            if outside.any():
                dbz = np.where(outside, np.nan, dbz)

        # Echo top: highest level at which reflectivity reaches
        # dbz_for_echo_tops, matching the topKm loop in
        # ConvStratFinder::_computeDbzColMax(). Needs a height field.
        echo_top_km = None
        if height_arr is not None:
            height_3d = np.broadcast_to(height_arr, dbz.shape)
            # One level at a time (a running maximum, which is exact), with
            # the threshold compared in float64 whatever dbz's dtype. -inf
            # rather than NaN as the fill, so columns with no qualifying echo
            # do not trigger numpy's all-NaN-slice warning.
            thr = np.float64(tp.dbz_for_echo_tops)
            top = np.full((ny, nx), -np.inf)
            any_reach = np.zeros((ny, nx), dtype=bool)
            for iz in range(nz):
                lvl = dbz[iz]
                reaches = np.isfinite(lvl) & (lvl >= thr)
                np.maximum(top, np.where(reaches, height_3d[iz], -np.inf), out=top)
                any_reach |= reaches
            echo_top_km = np.where(any_reach, top, np.nan)

        # 1. 2D radial texture per level
        if tp.use_dbz_col_max:
            # Compute texture once from the column-maximum reflectivity and copy
            # it to every level that has echo - ConvStratFinder's _useDbzColMax
            # branch. Cheaper than a per-level texture, and appropriate when the
            # classification is meant to be columnar.
            col_max = np.where(np.isfinite(dbz).any(axis=0),
                               np.nanmax(dbz, axis=0), np.nan)
            texture_2d, fraction_active = _refl_texture_2d_edges(
                col_max[np.newaxis, :, :],
                grid._kernels,
                edges=tp.edges,
                base_dbz=tp.dbz_base,
                min_valid_dbz=tp.resolve_min_valid_dbz(0.0),
                min_frac_texture=tp.min_frac_texture,
                min_frac_fit=tp.min_frac_fit,
                n_threads=n_threads,
                dtype=out_dtype,
            )
            texture = np.where(np.isfinite(dbz), texture_2d[0][np.newaxis, :, :],
                               np.nan).astype(out_dtype, copy=False)
        else:
            texture, fraction_active = _refl_texture_2d_edges(
                dbz,
                grid._kernels,
                edges=tp.edges,
                base_dbz=tp.dbz_base,
                min_valid_dbz=tp.resolve_min_valid_dbz(0.0),
                min_frac_texture=tp.min_frac_texture,
                min_frac_fit=tp.min_frac_fit,
                n_threads=n_threads,
                dtype=out_dtype,
            )

        # 2. Convectivity (in texture's own array when texture isn't returned)
        conv = texture_to_convectivity_linear(
            texture,
            upper_lim=tp.texture_limit_high,
            lower_lim=tp.texture_limit_low,
            out=None if return_texture else texture,
        )
        if not return_texture:
            texture = None

    # 3. 3D clumping. A (Z,) temperature profile stays a broadcast view:
    # nothing below modifies it.
    temp_arr = broadcast_temp_field(temp, shape, copy=False) if temp is not None else None
    terrain_ht_arr = np.asarray(terrain_ht, dtype=float) if terrain_ht is not None else None

    # Resolve which field assigns vertical levels. find_clumps_3d() and
    # set_echo_type_3d() both prefer height whenever it is supplied, so
    # honouring vert_levels_type="by_temp" means withholding height from
    # them. Do it here rather than inside those functions so the choice is
    # made once, visibly, at the entry point.
    if vp.vert_levels_type == "by_temp":
        if temp_arr is None:
            raise ValueError(
                "vert_params.vert_levels_type='by_temp' requires a temp field, "
                "but temp=None was passed."
            )
        if height_arr is not None:
            warnings.warn(
                "vert_params.vert_levels_type='by_temp', so vertical levels are "
                "assigned from `temp` and the `height` field you supplied is NOT "
                "used for that purpose. Pass vert_levels_type='by_height' to use "
                "height instead.",
                UserWarning, stacklevel=2,
            )
            height_arr = None
    # "by_height" with no height supplied falls through to temp, silently:
    # passing temp alone is an unambiguous request, not a mistake, and the
    # default value of vert_levels_type cannot be distinguished from an
    # explicit one.

    clumps = find_clumps_3d(
        conv,
        spacing=None,
        spacing_1d=spacing_1d,
        min_conv=cp.min_convectivity_for_convective,
        min_vol_km3=cp.min_valid_volume_for_convective,
        height_km=height_arr,
        temp=temp_arr,
        shallow_threshold_ht=vp.shallow_threshold_ht,
        deep_threshold_ht=vp.deep_threshold_ht,
        shallow_threshold_temp=vp.shallow_threshold_temp,
        deep_threshold_temp=vp.deep_threshold_temp,
        use_dual_thresholds=cp.use_dual_thresholds,
        secondary_threshold=cp.secondary_convectivity,
        all_subclumps_min_area_frac=cp.all_subclumps_min_area_frac,
        each_subclump_min_area_frac=cp.each_subclump_min_area_frac,
        each_subclump_min_area_km2=cp.each_subclump_min_area_km2,
        min_overlap=cp.min_overlap_for_convective_clumps,
        dx_km=float(np.median(sp_x_1d)),
        dy_km=float(np.median(sp_y_1d)),
        dz0_km=float(dz_z_1d[0]),
    )

    # 4. Assign echo type codes
    echo = set_echo_type_3d(
        conv,
        clumps=clumps,
        height_km=height_arr,
        temp=temp_arr,
        shallow_threshold_ht=vp.shallow_threshold_ht,
        deep_threshold_ht=vp.deep_threshold_ht,
        shallow_threshold_temp=vp.shallow_threshold_temp,
        deep_threshold_temp=vp.deep_threshold_temp,
        terrain_ht_km=terrain_ht_arr,
        min_ht_agl_for_mid=cp.min_ht_km_agl_for_mid,
        min_ht_agl_for_deep=cp.min_ht_km_agl_for_deep,
        max_conv_for_strat=cp.max_convectivity_for_stratiform,
        min_conv_for_conv=cp.min_convectivity_for_convective,
        min_vol_km3=cp.min_valid_volume_for_convective,
        min_vert_extent_km=cp.min_vert_extent_for_convective,
        min_conv_frac_deep=cp.min_conv_fraction_for_deep,
        min_conv_frac_shallow=cp.min_conv_fraction_for_shallow,
        max_shallow_frac_elevated=cp.max_shallow_conv_fraction_for_elevated,
        max_deep_frac_elevated=cp.max_deep_conv_fraction_for_elevated,
        min_strat_frac_strat_below=cp.min_strat_fraction_for_strat_below,
    )

    fitted_dbz = detrended_dbz = intermediate_levels = None
    if return_intermediates and levels is not None and len(levels) > 0:
        from ..core.debug import refl_texture_2d_field_debug
        intermediate_levels = np.asarray(levels, dtype=int)
        fitted_list, detrended_list = [], []
        for iz in intermediate_levels:
            level = dbz[iz] if src is None else _as_float_array(np.asarray(src[iz]))
            if src is not None and band_height is not None:
                level = np.where((band_height[iz] < vp.min_valid_height)
                                 | (band_height[iz] > vp.max_valid_height), np.nan, level)
            f, d, _ = refl_texture_2d_field_debug(
                level, radius_km, dy=sp_y_2d, dx=sp_x_2d,
                base_dbz=tp.dbz_base, min_valid_dbz=tp.resolve_min_valid_dbz(0.0),
                min_frac_texture=tp.min_frac_texture, min_frac_fit=tp.min_frac_fit,
                kernel_mode=kernel_mode,
            )
            fitted_list.append(f)
            detrended_list.append(d)
        fitted_dbz = np.stack(fitted_list, axis=0)
        detrended_dbz = np.stack(detrended_list, axis=0)

    return Result3D(
        echo_type=echo,
        convectivity=conv,
        texture=texture,
        fraction_active=fraction_active,
        n_clumps=len(clumps),
        texture_radius=radius_km,
        echo_top_km=echo_top_km,
        fitted_dbz=fitted_dbz,
        detrended_dbz=detrended_dbz,
        intermediate_levels=intermediate_levels,
        config=run_config(
            "eccopy3d", window=window_to_config(window, "km"), coord_mode=coord_mode,
            kernel_mode=kernel_mode, dtype=out_dtype, texture_params=tp, class_params=cp,
            vert_params=vp, return_texture=bool(return_texture),
            texture_radius_km=float(radius_km),
        ),
    )
