"""
EccoPy-2D-V - classification of vertical cross-sections.

Operates on a (Z, X) slice: an RHI, a gridded cross-section, or a
column-versus-time curtain. Texture slides along the X axis only; the
vertical direction never enters the window.

Upstream analogues (lrose-ecco @ ad85c56):
    texture              f_reflTexture.m
    basic classification f_classBasic.m
    sub-classification   f_classSub.m
    driver               run_ecco_v_RHI_spol_gridded.m

Input shapes
------------
    dbz     : (Z, X)
    coords_z: (Z,) or (Z, X)   vertical positions/spacing (km)
    coords_x: (X,) or (Z, X)   horizontal positions/spacing (km)
    height  : (Z, X)           height field, km (MSL or AGL)
    melt    : (Z, X) or (Z,)   melting-layer field
    temp    : (Z, X) or (Z,)   temperature field, degC

Echo type codes
---------------
    Basic (height, melt or temp absent):
        1 Stratiform    2 Mixed    3 Convective

    Sub-classified (height, melt and temp all present):
        14 Stratiform Low     16 Stratiform Mid     18 Stratiform High
        25 Mixed
        30 Convective         32 Convective Elevated
        34 Convective Shallow 36 Convective Mid     38 Convective Deep

    Code 30 is reachable only by calling class_sub_2d() directly with its
    `elev`/`first_row` arguments, which correspond to f_classSub.m's
    airborne-radar branch. run() does not pass them.

Sub-classification inputs are all-or-nothing
--------------------------------------------
`height`, `melt` and `temp` must be supplied together. f_classSub.m uses
all three and has no path that takes a subset: melt drives the
shallow/low decision, temp separates mid from deep/high, and height
supplies the near-surface test. Given an incomplete subset this function
returns basic codes rather than running a reduced variant of the
algorithm.

VerticalParams does not apply here. Its thresholds are read only by the
3-D path. The sizes and thresholds f_classBasic.m and f_classSub.m fix
in their code are fields of ClassificationParams instead, each defaulting
to the MATLAB value: min_feature_area, connect_line_px, close_mixed,
close_conv, erode_radius and the rain_check_* values for the basic
classification; divergence_temp_c (-25 degC), near_surface_m (500 m),
min_ht_km_agl_for_mid/_deep (2 and 4 km) and the near_radar_* values for
the sub-classification, with surf_alt_lim. f_classSub.m's melt threshold
of 15 stays fixed: it belongs to the melt field's coding.

Typical usage
-------------
    from eccopy import eccopy2d_v
    from eccopy.params import WindowSpec

    result = eccopy2d_v.run(
        dbz, coords_z=z_km, coords_x=x_km,
        height=height_km, melt=melt_field, temp=temp_c,
        window=WindowSpec((7, 'km')),
    )
    echo = result.echo_type   # shape (Z, X)
"""

from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np

from ..core.coords import resolve_spacing
from ..core.texture import (refl_texture_1d, refl_texture_1d_with_fit, vel_texture_1d,
                            fill_options, _as_float_array, _resolve_dtype)
from ..core.convectivity import combined_convectivity, texture_to_convectivity_linear
from ..core.classification import (class_basic, class_basic_options, class_sub_2d,
                                   class_sub_options)
from ..core.temperature import broadcast_temp_field
from ..params.window import WindowSpec
from ..params.config import run_config, window_to_config
from ..params import TextureParams, ClassificationParams


@dataclass
class Result2DV:
    """Output of eccopy2d_v.run()."""
    echo_type:    np.ndarray   # shape (Z, X)
    convectivity: np.ndarray   # shape (Z, X)
    texture:      np.ndarray   # shape (Z, X)
    # Populated only when run(..., return_intermediates=True).
    fitted_dbz:    Optional[np.ndarray] = None   # (Z, X) local linear fit at each point
    detrended_dbz: Optional[np.ndarray] = None   # (Z, X) fit removed, re-centred, clipped >= 1
    echo_basic:    Optional[np.ndarray] = None   # (Z, X) basic 1/2/3 codes, pre sub-classification
    config: Optional[dict] = field(default=None, repr=False)   # the settings run() used; see eccopy.params.config
    vel_texture:   Optional[np.ndarray] = None   # (Z, X) radial-velocity texture, when run() had `vel`


def run(dbz: Union[np.ndarray, list],
        coords_z: Union[np.ndarray, list],
        coords_x: Union[np.ndarray, list],
        height: Optional[Union[np.ndarray, list]] = None,
        melt: Optional[Union[np.ndarray, list]] = None,
        temp: Optional[Union[np.ndarray, list]] = None,
        topo: Optional[Union[np.ndarray, list]] = None,
        window: Union[WindowSpec, int] = WindowSpec((7, 'km')),
        coord_mode: str = "auto",
        texture_params: Optional[TextureParams] = None,
        class_params: Optional[ClassificationParams] = None,
        kernel_mode: str = "uniform",
        remove_surface_echo: bool = False,
        return_intermediates: bool = False,
        dtype=np.float64,
        vel: Optional[Union[np.ndarray, list]] = None,
        elevation: Optional[Union[float, np.ndarray, list]] = None,
        first_gate: Optional[int] = None,
        surf_alt_lim: Optional[Union[float, np.ndarray, list]] = None) -> Result2DV:
    """
    Run EccoPy-2D-V: texture -> convectivity -> classification.

    Sub-classification runs only when `height`, `melt` and `temp` are all
    supplied; otherwise basic codes are returned. See the module
    docstring.

    Parameters
    ----------
    dbz : array-like, shape (Z, X)
        Reflectivity, dBZ. NaN where missing.
    coords_z : array-like, shape (Z,) or (Z, X)
        Vertical coordinate or spacing, km.
    coords_x : array-like, shape (X,) or (Z, X)
        Horizontal coordinate or spacing, km.
    height : array-like, shape (Z, X), optional
        Height field, km. AGL if `topo` is supplied, otherwise taken as
        given. Required with `melt` and `temp` for sub-classification.
    melt : array-like, shape (Z, X) or (Z,), optional
        Melting-layer field, either a full field or a single profile
        broadcast across every column. f_classSub.m thresholds it at 15;
        the SPOL driver supplies a binary field of 10 (above freezing)
        and 20 (below). Also enables f_classBasic.m's rain-below-melting-
        layer correction. Required with `height` and `temp`.
    temp : array-like, shape (Z, X) or (Z,), optional
        Temperature, degC. Separates mid from deep/high once `melt` has
        placed a point above the melting layer. Required with `height`
        and `melt`.
    topo : array-like, shape (X,) or (Z, X), optional
        Terrain height, km, or for a fixed-elevation RHI the
        earth-curvature beam-height correction per range gate -
        f_classSub.m's `topo` argument. Used only with `height`, where
        `height - topo` becomes the AGL height throughout class_sub_2d.
    window : WindowSpec or int
        Texture window half-width along X.
    coord_mode : {'auto', 'position', 'spacing'}
        How to interpret coords_z / coords_x.
    texture_params : TextureParams, optional
    class_params : ClassificationParams, optional
        `surf_alt_lim` (metres) drives two independent things: the
        near-surface convective test inside class_sub_2d, and - only when
        `remove_surface_echo=True` - the pre-texture masking below.
    kernel_mode : {"uniform", "varying"}
        How a physical window size becomes a pixel radius when `coords_x`
        spacing is non-uniform.

        "uniform" resolves one radius for the whole array from its global
        median spacing. This matches f_reflTexture.m, which takes a
        single `pixRad`, and is the default.

        "varying" resolves a radius per point, and per Z row when
        `coords_x` is 2-D. Physically closer for genuinely non-uniform
        range-gate spacing, but has no upstream counterpart. The two are
        identical when spacing is uniform.
    remove_surface_echo : bool
        Set dbz to NaN where the `coords_z` altitude is below
        `cp.surf_alt_lim`, before texture. Reproduces the driver-level
        masking in run_ecco_v_RHI_spol_gridded.m. Off by default because
        not every upstream driver applies it. The caller's array is not
        mutated.
    return_intermediates : bool
        Also attach `fitted_dbz`, `detrended_dbz` and `echo_basic` to the
        result. Default False leaves them None.
    dtype : {np.float64, np.float32}, default np.float64
        Floating type of echo_type, convectivity and texture. np.float32
        halves their memory. The fill and every texture sum stay float64
        and every threshold is compared in float64, so only the rounding
        of each stored value changes: an echo type can differ from
        float64 only where convectivity sits within float32 rounding
        (~3e-8) of a threshold. float32 `dbz` is used as is either way.

    vel : array-like, shape (Z, X), optional
        Radial velocity, m/s, of a vertically pointing Doppler radar. With
        it, convectivity combines reflectivity and velocity texture as
        ECCO-V does (paper Sec. 3a; f_velTexture.m and
        run_ecco_v_cloudnet.m): (TDBZ / texture_limit_high) x
        (TVEL / vel_texture_limit_high), capped at 1, and reflectivity-only
        where velocity texture is missing. The velocity texture uses the
        same window, with `texture_params.vel_base` subtracted. The paper
        scales TDBZ by 12 dBZ when velocity is used (texture_limit_high=12)
        and TVEL by 5 m/s. Velocity is not masked by `remove_surface_echo`,
        matching the driver. The texture is returned as
        `Result2DV.vel_texture`.
    elevation : float or array-like, shape (X,), optional
        Ray elevation angle of each column, degrees (+90 zenith, -90
        nadir); a scalar applies to every column. With `first_gate`,
        enables f_classSub.m's near-radar check for airborne and
        vertically pointing radars: a convective area with more than 10
        pixels in the first gate - not counting those within 500 m of the
        ground on upward rays - is given code 30, convective without a
        sub-type, as its full vertical extent is not observed. Shallow and
        mid areas always get the check; elevated and deep areas only when
        the median elevation of their columns is above 0. Used only with
        sub-classification (`height`, `melt` and `temp`).
    first_gate : int, optional
        Row of the range gate next to the radar, a Python index (negative
        counts from the end). The ECCO-V APR-3 and Cloudnet drivers use
        their first row (firstGate=1 in MATLAB, row 0 here). Give with
        `elevation`.
    surf_alt_lim : float or array-like, shape (X,), optional
        Near-surface limit, metres, replacing `class_params.surf_alt_lim`:
        a number, or one value per column for a radar whose lowest usable
        height changes along the curtain (a spaceborne radar's clutter-free
        bottom, say). A convective area reaching below `near_surface_m`
        plus its columns' values counts as reaching the surface, and
        `remove_surface_echo` masks below each column's own value. NaN in
        a column falls back to `class_params.surf_alt_lim`. A number is
        recorded in the result's config with the other class parameters;
        for an array the config records only that there was one.

    Returns
    -------
    Result2DV
    """
    dbz = _as_float_array(dbz)
    if dbz.ndim != 2:
        raise ValueError(f"eccopy2d_v expects a 2-D (Z, X) dbz array; got shape {dbz.shape}")
    nz, nx = dbz.shape
    out_dtype = _resolve_dtype(dtype)

    tp = texture_params or TextureParams()
    cp = class_params   or ClassificationParams()

    # A per-column near-surface limit (or a number replacing cp's).
    surf_cols = None
    if surf_alt_lim is not None:
        surf_in = np.asarray(surf_alt_lim, dtype=float)
        if surf_in.ndim == 0:
            cp = dataclasses.replace(cp, surf_alt_lim=float(surf_in))
        elif surf_in.shape != (nx,):
            raise ValueError(f"surf_alt_lim must be a number or have shape (X,) = ({nx},); "
                             f"got {surf_in.shape}")
        else:
            surf_cols = np.where(np.isnan(surf_in), cp.surf_alt_lim, surf_in)
    surf_for_mask = cp.surf_alt_lim if surf_cols is None else surf_cols

    # --- resolve coords to per-point spacing (km) ---
    coords_z = np.asarray(coords_z, dtype=float)
    coords_x = np.asarray(coords_x, dtype=float)

    if coords_z.ndim == 1:
        if coords_z.shape[0] != nz:
            raise ValueError(f"coords_z length {coords_z.shape[0]} != Z={nz}")
    elif coords_z.shape != (nz, nx):
        raise ValueError(
            f"coords_z shape {coords_z.shape} must be (Z,) or (Z, X) = {(nz, nx)}"
        )

    sp_x_1d = None
    if coords_x.ndim == 1:
        if coords_x.shape[0] != nx:
            raise ValueError(f"coords_x length {coords_x.shape[0]} != X={nx}")
        sp_x_1d = resolve_spacing(coords_x, axis=0, mode=coord_mode)
    else:
        sp_x = resolve_spacing(coords_x, axis=1, mode=coord_mode)

    # Pre-texture surface-echo removal, matching the driver-level step in
    # run_ecco_v_RHI_spol_gridded.m:
    #     data.DBZ_F(data.Z .* 1000 < surfAltLim) = nan;
    # Masking is on altitude (coords_z), not AGL: the driver does not
    # subtract topo here. This is a distinct role from surf_alt_lim's use
    # inside class_sub_2d. Opt-in because upstream drivers disagree - the
    # SeaPol RHI driver leaves reflectivity unmasked and applies
    # surfAltLim only in f_classSub.m.
    if remove_surface_echo:
        alt_km = coords_z if coords_z.ndim == 2 else coords_z[:, np.newaxis]
        # np.where returns a new array; the caller's dbz is not mutated.
        dbz = np.where(alt_km < (surf_for_mask / 1000.0), np.nan, dbz)

    # Texture slides along X, so the window resolves against the X
    # spacing. 1-D coords_x stays 1-D (km -> m is the same per-element
    # product), shared by every row as a broadcast view rather than a
    # full (Z, X) copy.
    to_base = (1000.0 if isinstance(window, WindowSpec) and not window.is_pixel
               and window.base_kind == "length_m" else None)
    if sp_x_1d is not None:
        sp_x_1d_base = sp_x_1d * to_base if to_base is not None else sp_x_1d
        sp_x_for_window = np.broadcast_to(sp_x_1d_base[np.newaxis, :], (nz, nx))
    else:
        sp_x_for_window = sp_x * to_base if to_base is not None else sp_x

    # 1. Texture - f_reflTexture.m, sliding along the last axis.
    # min_valid_dbz resolves to no gating here: it ports a
    # ConvStratFinder prefilter that f_reflTexture.m does not have. An
    # explicit value is still honoured.
    min_valid = tp.resolve_min_valid_dbz(-np.inf)

    fitted_dbz = detrended_dbz = None
    if return_intermediates:
        texture, fitted_dbz, detrended_dbz = refl_texture_1d_with_fit(
            dbz, window, spacing=sp_x_for_window, dbz_base=tp.dbz_base,
            min_valid_dbz=min_valid, kernel_mode=kernel_mode, **fill_options(tp),
        )
        texture = texture.astype(out_dtype, copy=False)
    else:
        texture = refl_texture_1d(
            dbz, window, spacing=sp_x_for_window, dbz_base=tp.dbz_base,
            min_valid_dbz=min_valid, kernel_mode=kernel_mode, dtype=out_dtype,
            **fill_options(tp),
        )

    # 2. Convectivity: reflectivity texture alone, or with velocity texture
    # (f_velTexture.m and the convectivity block of run_ecco_v_cloudnet.m).
    vel_tex = None
    if vel is not None:
        vel = _as_float_array(vel)
        if vel.shape != dbz.shape:
            raise ValueError(f"vel shape {vel.shape} != dbz shape {dbz.shape}")
        vel_tex = vel_texture_1d(vel, window, spacing=sp_x_for_window, vel_base=tp.vel_base,
                                 kernel_mode=kernel_mode, dtype=out_dtype, **fill_options(tp))
        conv = combined_convectivity(texture, vel_tex, tp.texture_limit_high,
                                     tp.vel_texture_limit_high, tp.texture_limit_low)
    else:
        conv = texture_to_convectivity_linear(
            texture,
            upper_lim=tp.texture_limit_high,
            lower_lim=tp.texture_limit_low,
        )

    # Melt broadcasts like temp: a full field or a (Z,) profile. It is
    # taken as given - melt is never derived from temp here. Use
    # core.temperature.melt_layer_from_temp() to build one.
    # Read only by class_basic, and copied by class_sub_2d before it is
    # modified, so a profile stays a broadcast view here.
    melt_arr = broadcast_temp_field(melt, dbz.shape, copy=False) if melt is not None else None

    # 3. Basic classification - f_classBasic.m. Passing melt enables its
    # rain-below-melting-layer correction.
    # Morphology sizes in the coordinates' units: pixels per size unit,
    # from the grid's median spacing across (X) and down (Z).
    scale = None
    if cp.pixel_size is not None:
        dx_med = float(np.nanmedian(sp_x_1d if sp_x_1d is not None else sp_x))
        dz_med = float(np.nanmedian(resolve_spacing(coords_z, axis=0, mode=coord_mode)))
        scale = (cp.pixel_size[0] / dx_med, cp.pixel_size[1] / dz_med)

    echo_basic = class_basic(
        conv,
        strat_mixed=cp.max_convectivity_for_stratiform,
        mixed_conv=cp.min_convectivity_for_convective,
        melt=melt_arr, dtype=out_dtype, scale=scale, **class_basic_options(cp),
    )

    # f_classSub.m's near-radar check (code 30) takes the ray elevation
    # angles and the row next to the radar together.
    if (elevation is None) != (first_gate is None):
        raise ValueError("elevation and first_gate go together: give both or neither")
    elev_arr = first_row = None
    if elevation is not None:
        if height is None or melt is None or temp is None:
            raise ValueError("elevation and first_gate apply to sub-classification only; "
                             "give height, melt and temp too")
        elev_arr = np.asarray(elevation, dtype=float)
        if elev_arr.ndim == 0:
            elev_arr = np.full(nx, float(elev_arr))
        elif elev_arr.shape != (nx,):
            raise ValueError(f"elevation must be a scalar or shape (X,) = ({nx},); "
                             f"got {elev_arr.shape}")
        assert first_gate is not None
        first_row = int(first_gate)
        if not -nz <= first_row < nz:
            raise ValueError(f"first_gate {first_gate} is outside the {nz} rows")
        first_row %= nz

    # Sub-classification needs all three inputs; a partial subset returns
    # basic codes. See the module docstring.
    config = run_config(
        "eccopy2d_v", window=window_to_config(window, None), coord_mode=coord_mode,
        kernel_mode=kernel_mode, dtype=out_dtype, texture_params=tp, class_params=cp,
        remove_surface_echo=bool(remove_surface_echo), velocity=vel is not None,
        first_gate=None if first_gate is None else int(first_gate),
    )
    if surf_cols is not None:
        config["surf_alt_lim_per_column"] = True
    if height is None or melt is None or temp is None:
        return Result2DV(echo_type=echo_basic, convectivity=conv, texture=texture,
                          fitted_dbz=fitted_dbz, detrended_dbz=detrended_dbz,
                          echo_basic=echo_basic if return_intermediates else None,
                          config=config, vel_texture=vel_tex)

    # f_classSub.m works in metres throughout (`data.Z .* 1000`), so
    # class_sub_2d does too. EccoPy's public contract is km; convert once
    # here, at the boundary.
    height_arr = np.asarray(height, dtype=float) * 1000.0
    # No topo is a scalar 0 broadcast by class_sub_2d: height - 0 gives the
    # same values as subtracting a full array of zeros.
    topo_arr = np.asarray(topo, dtype=float) * 1000.0 if topo is not None else 0.0
    # class_sub_2d copies temp before clamping it, so a view is enough.
    temp_arr = broadcast_temp_field(temp, dbz.shape, copy=False)

    assert melt_arr is not None    # melt was checked above
    echo_sub = class_sub_2d(
        echo_basic,
        height=height_arr,
        topo=topo_arr,
        melt=melt_arr,
        temp=temp_arr,
        elev=elev_arr,
        first_row=first_row,
        dtype=out_dtype,
        **dict(class_sub_options(cp), surf_alt_lim=surf_for_mask),
    )

    return Result2DV(echo_type=echo_sub, convectivity=conv, texture=texture,
                      fitted_dbz=fitted_dbz, detrended_dbz=detrended_dbz,
                      echo_basic=echo_basic if return_intermediates else None,
                      config=config, vel_texture=vel_tex)