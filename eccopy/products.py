"""
eccopy.products - column composites and convective reflectivity.

The 2-D products LROSE's Ecco application writes beside its 3-D fields,
computed from any EccoPy result with a vertical first axis (eccopy3d's
(Z, Y, X) or eccopy2d_v's (Z, X)):

    comp = products.composite(result, dbz=dbz, heights=z_km)
    comp.echo_type       # EchoTypeComp  (Y, X)
    comp.convectivity    # ConvectivityComp
    comp.texture         # DbzTextureComp (None if run(return_texture=False))
    comp.dbz             # DbzComp (column-maximum reflectivity)
    comp.conv_top_km     # ConvTops
    comp.strat_top_km    # StratTops
    comp.echo_top_km     # EchoTops (from the result, when it has one)
    comp.fraction_active # FractionActive (eccopy3d only)

    dbz_conv = products.convective_dbz(result, dbz)   # DbzConv, (Z, Y, X)

Definitions follow ConvStratFinder::_set2DFields() (LROSE):

- The composite echo type is each column's highest code. EccoPy's codes
  are ordered so that this is the priority order of the 3-D ECCO paper's
  ECCO-COMP (Dixon & Romatschke 2022, Sec. 3e): deep (38), mid (36),
  shallow (34) and elevated (32) convective, mixed (25), then high (18),
  mid (16) and low (14) stratiform.
- Texture and convectivity composites are column maxima.
- The convective top is the highest level whose code is shallow, mid or
  deep convective (34-38) - elevated convection (32) is not counted, as in
  LROSE - and the stratiform top the highest stratiform level (14-18).
  In eccopy2d_v results the near-aircraft convective code (30) counts
  toward the convective top too (LROSE has no such code).
- In eccopy3d results, these are left missing in columns whose
  fraction_active is below min_frac_texture (0.25 by default), where LROSE
  computes no texture; the column-maximum reflectivity is computed
  everywhere, as LROSE does.

convective_dbz() is reflectivity where the echo type is convective (codes
30-38). LROSE's DbzConv also keeps the points of clumps it found but
demoted to mixed (too small or too shallow); EccoPy's result doesn't keep
clump membership, so those points are left out.

Everything is computed one level at a time, so no full-size temporary is
made beyond the output itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .core.classification import (
    CATEGORY_MISSING, CATEGORY_STRATIFORM_LOW, CATEGORY_STRATIFORM_HIGH,
    CATEGORY_CONVECTIVE, CATEGORY_CONVECTIVE_SHALLOW, CATEGORY_CONVECTIVE_DEEP,
)

#: LROSE Ecco field name for each Composite field (and for convective_dbz).
LROSE_NAMES = {
    "echo_type": "EchoTypeComp",
    "convectivity": "ConvectivityComp",
    "texture": "DbzTextureComp",
    "dbz": "DbzComp",
    "conv_top_km": "ConvTops",
    "strat_top_km": "StratTops",
    "echo_top_km": "EchoTops",
    "fraction_active": "FractionActive",
    "convective_dbz": "DbzConv",
}


@dataclass
class Composite:
    """Column composites of one result; see the module docstring."""
    echo_type: np.ndarray
    convectivity: np.ndarray
    texture: Optional[np.ndarray] = None
    dbz: Optional[np.ndarray] = None
    conv_top_km: Optional[np.ndarray] = None
    strat_top_km: Optional[np.ndarray] = None
    echo_top_km: Optional[np.ndarray] = None
    fraction_active: Optional[np.ndarray] = None


def _level_heights(heights, nz: int, plane_shape: tuple):
    """A function iz -> heights of level iz, broadcastable to the plane."""
    h = np.asarray(heights, dtype=float)
    if h.ndim == 1:
        if h.shape[0] != nz:
            raise ValueError(f"heights has {h.shape[0]} levels, the result {nz}")
        return lambda iz: h[iz]
    if h.shape[0] != nz or h.shape[1:] != plane_shape:
        h = np.broadcast_to(h, (nz,) + plane_shape)
    return lambda iz: h[iz]


def _codes(level: np.ndarray) -> np.ndarray:
    """One level's echo-type codes as int16, missing (NaN or 0) as 0."""
    if level.dtype.kind == "f":
        return np.where(np.isfinite(level), level, CATEGORY_MISSING).astype(np.int16)
    return level.astype(np.int16, copy=False)


def _column_max(field: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """NaN-aware column maximum along axis 0, NaN where a column is all NaN."""
    if field is None:
        return None
    out = np.full(field.shape[1:], np.nan, dtype=field.dtype)
    for iz in range(field.shape[0]):
        np.fmax(out, field[iz], out=out)
    return out


def composite(result, dbz: Optional[np.ndarray] = None,
              heights: Optional[np.ndarray] = None,
              min_frac_texture: Optional[float] = None) -> Composite:
    """
    Column composites of an eccopy3d or eccopy2d_v result.

    Parameters
    ----------
    result : Result3D or Result2DV (anything with echo_type, convectivity
        and texture whose first axis is vertical).
    dbz : array, same shape as result.echo_type, optional
        The reflectivity classified; gives the column maximum (DbzComp).
    heights : array, optional
        Height of each level, km: (Z,) or the full field. Gives the
        convective and stratiform tops. Use the same heights as the run's
        `height` so the tops match its echo_top_km.
    min_frac_texture : float, optional
        Columns of an eccopy3d result whose fraction_active is below this
        get missing composites. Default: the value the run used (from
        result.config), else 0.25.

    Returns
    -------
    Composite
        echo_type is int16 with 0 for missing when the result's is int16
        (eccopy3d), else float with NaN; the rest are float.
    """
    echo = np.asarray(result.echo_type)
    nz = echo.shape[0]
    plane = echo.shape[1:]
    int_codes = echo.dtype.kind in "iu"

    comp = np.zeros(plane, dtype=np.int16)
    conv_top: Optional[np.ndarray] = None
    strat_top: Optional[np.ndarray] = None
    if heights is not None:
        level_h = _level_heights(heights, nz, plane)
        conv_top = np.full(plane, -np.inf)
        strat_top = np.full(plane, -np.inf)
    for iz in range(nz):
        codes = _codes(echo[iz])
        np.maximum(comp, codes, out=comp)
        if heights is not None:
            h = level_h(iz)
            is_conv = (((codes >= CATEGORY_CONVECTIVE_SHALLOW) & (codes <= CATEGORY_CONVECTIVE_DEEP))
                       | (codes == CATEGORY_CONVECTIVE))
            is_strat = (codes >= CATEGORY_STRATIFORM_LOW) & (codes <= CATEGORY_STRATIFORM_HIGH)
            assert conv_top is not None and strat_top is not None
            np.maximum(conv_top, np.where(is_conv, h, -np.inf), out=conv_top)
            np.maximum(strat_top, np.where(is_strat, h, -np.inf), out=strat_top)

    conv_comp = _column_max(np.asarray(result.convectivity))
    assert conv_comp is not None
    tex = getattr(result, "texture", None)
    tex_comp = _column_max(np.asarray(tex)) if tex is not None else None
    if conv_top is not None and strat_top is not None:
        conv_top[np.isneginf(conv_top)] = np.nan
        strat_top[np.isneginf(strat_top)] = np.nan

    frac = getattr(result, "fraction_active", None)
    if frac is not None:
        if min_frac_texture is None:
            cfg = getattr(result, "config", None) or {}
            min_frac_texture = (cfg.get("texture_params") or {}).get("min_frac_texture", 0.25)
        inactive = ~(np.asarray(frac) >= min_frac_texture)
        comp[inactive] = CATEGORY_MISSING
        for arr in (conv_comp, tex_comp, conv_top, strat_top):
            if arr is not None:
                arr[inactive] = np.nan

    if int_codes:
        echo_comp = comp
    else:
        echo_comp = np.where(comp == CATEGORY_MISSING, np.nan, comp).astype(echo.dtype)

    return Composite(
        echo_type=echo_comp,
        convectivity=conv_comp,
        texture=tex_comp,
        dbz=_column_max(np.asarray(dbz)) if dbz is not None else None,
        conv_top_km=conv_top,
        strat_top_km=strat_top,
        echo_top_km=getattr(result, "echo_top_km", None),
        fraction_active=frac,
    )


def convective_dbz(result, dbz: np.ndarray) -> np.ndarray:
    """
    Reflectivity where the echo type is convective (codes 30-38), NaN
    elsewhere; same shape and floating type as `dbz`. See the module
    docstring for how this differs from LROSE's DbzConv.
    """
    dbz = np.asarray(dbz)
    echo = np.asarray(result.echo_type)
    if dbz.shape != echo.shape:
        raise ValueError(f"dbz shape {dbz.shape} != echo_type shape {echo.shape}")
    out = np.empty(dbz.shape, dtype=dbz.dtype if dbz.dtype.kind == "f" else np.float64)
    for iz in range(dbz.shape[0]):
        codes = _codes(echo[iz])
        conv = (codes >= CATEGORY_CONVECTIVE) & (codes <= CATEGORY_CONVECTIVE_DEEP)
        out[iz] = np.where(conv, dbz[iz], np.nan)
    return out
