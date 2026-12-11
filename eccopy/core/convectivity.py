"""
Texture to convectivity transfer function.

Port of ConvStratFinder::_computeConvectivity(). Convectivity is missing
rather than zero where texture falls below texture_limit_low. The
coverage condition the C++ applies alongside it - missing where
fractionActive < minValidFractionForTexture - is applied upstream by
refl_texture_2d(), which returns NaN texture at those points.
"""

from __future__ import annotations
from typing import Optional

import numpy as np


def texture_to_convectivity_linear(texture: np.ndarray,
                                   upper_lim: float,
                                   lower_lim: float = 0.0,
                                   out: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Linear scaling of texture onto convectivity.

        texture <  lower_lim   -> NaN (missing)
        texture >  upper_lim   -> 1.0
        otherwise              -> (texture - lower_lim) / (upper_lim - lower_lim)

    Port of the convectivity loop in ConvStratFinder::_computeConvectivity().
    At the default lower_lim of 0 this reduces to texture / upper_lim
    clipped to [0, 1].

    NaN where texture is NaN. The result has texture's floating dtype
    (float32 stays float32; anything else is computed in float64) and is
    built in one array, without intermediate copies. Pass out=texture to
    convert texture into convectivity in place, with no second array.
    """
    span = upper_lim - lower_lim
    if span <= 0:
        raise ValueError(
            f"texture_limit_high ({upper_lim}) must exceed texture_limit_low "
            f"({lower_lim})"
        )
    texture = np.asarray(texture)
    dt = texture.dtype if texture.dtype in (np.float32, np.float64) else np.float64
    if out is not None and out.dtype != dt:
        raise ValueError(f"out must have dtype {dt}, got {out.dtype}")
    # Below lower_lim is missing, not zero - matching the C++, which leaves
    # convectivity at its missing value rather than flooring it. Decided
    # before `out` (which may be texture itself) is overwritten, comparing
    # in float64 whatever texture's dtype.
    below = texture < np.float64(lower_lim) if lower_lim > 0.0 else None
    # The same operations as (texture - lower_lim) / span, then clip, done
    # in place on one array: same values, a third of the memory.
    conv = np.subtract(texture, lower_lim, dtype=dt, out=out)
    np.divide(conv, span, out=conv)
    np.clip(conv, 0.0, 1.0, out=conv)
    if below is not None:
        conv[below] = np.nan
    return conv


def combined_convectivity(texture_dbz: np.ndarray,
                          texture_vel: np.ndarray,
                          upper_dbz: float,
                          upper_vel: float,
                          lower_dbz: float = 0.0) -> np.ndarray:
    """
    ECCO-V convectivity from reflectivity and radial-velocity texture.

        conv = (TDBZ - lower_dbz) / (upper_dbz - lower_dbz) * TVEL / upper_vel

    capped at 1 (Romatschke and Dixon 2022, Sec. 3a; the convectivity
    block of run_ecco_v_cloudnet.m). The two factors are multiplied
    unclipped, as in the driver. Where the velocity texture is missing,
    convectivity falls back to the reflectivity-only value,
    texture_to_convectivity_linear(TDBZ). The driver leaves that fallback
    unclipped, so it can exceed 1 there; it is clipped here like every
    other convectivity, which changes no echo type (any value of 1 or
    more is convective either way). Missing where TDBZ is missing or
    below lower_dbz, as in the reflectivity-only form.

    The products are formed in float64; the result has texture_dbz's
    floating dtype.
    """
    if upper_vel <= 0:
        raise ValueError(f"vel_texture_limit_high must be positive; got {upper_vel}")
    texture_dbz = np.asarray(texture_dbz)
    texture_vel = np.asarray(texture_vel)
    if texture_vel.shape != texture_dbz.shape:
        raise ValueError(f"velocity texture shape {texture_vel.shape} != "
                         f"reflectivity texture shape {texture_dbz.shape}")
    conv = texture_to_convectivity_linear(texture_dbz, upper_dbz, lower_dbz)
    product = np.subtract(texture_dbz, lower_dbz, dtype=np.float64)
    product /= (upper_dbz - lower_dbz)
    product *= np.divide(texture_vel, upper_vel, dtype=np.float64)
    ok = np.isfinite(product) & np.isfinite(conv)
    conv[ok] = np.clip(product[ok], 0.0, 1.0)
    return conv
