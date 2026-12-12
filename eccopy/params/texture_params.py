"""Texture calculation parameters - defaults match ConvStratFinder constructor."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from ._serialize import _Serializable


@dataclass
class TextureParams(_Serializable):
    """
    Parameters controlling texture calculation.

    The texture window itself is a `run()` argument, not a field here:
    every module takes `window=WindowSpec(...)`.

    Defaults follow the ConvStratFinder constructor.
    ------------------------------------------------
    dbz_base             : float       Subtracted before texture.      Default: 0.
    min_frac_texture     : float       Min coverage for texture (2-D-H,
                                       3-D; 1-D and 2-D-V with
                                       fill="none").                  Default: 0.25.
    min_frac_fit         : float       Min coverage for the planar (or
                                       line) fit, likewise.           Default: 0.67.
    texture_limit_low    : float       Texture below this -> convectivity
                                       is missing. Convectivity is scaled
                                       across [low, high].            Default: 0.
    texture_limit_high   : float       Texture -> conv=1 above this.   Default: 30.
    use_dbz_col_max      : bool        Compute texture once from the
                                       column-maximum reflectivity and
                                       copy it to every level
                                       (eccopy3d only).               Default: False.
    min_valid_dbz        : float|None  DBZ below this → missing, applied
                                       before texture is computed.
                                       Default: None = use each module's
                                       reference default (see below).
    dbz_for_echo_tops    : float       Reflectivity threshold defining
                                       echo top; populates Result3D.
                                       echo_top_km.                   Default: 18.

    Gap filling before texture (eccopy1d and eccopy2d_v)
    ---------------------------------------------------
    fill                 : str         "linear" (f_reflTexture.m's
                                       fillmissing: straight lines across
                                       gaps, end values carried outward),
                                       "nearest" (the ECCO-V paper's text,
                                       Sec. 3a: the closest valid value,
                                       the earlier on a tie) or "none"
                                       (nothing filled; each window uses
                                       its valid points, needing
                                       min_frac_texture of them for texture
                                       and min_frac_fit for the line fit,
                                       as the 3-D paper does). eccopy2d_h
                                       and eccopy3d always use the valid
                                       points.                         Default: "linear".

    Domain edges (every module)
    ---------------------------
    edges                : str|None    None: each module's reference
                                       behaviour - eccopy1d and eccopy2d_v
                                       carry the end values outward
                                       (f_reflTexture.m), eccopy2d_h and
                                       eccopy3d leave a border half a
                                       window wide without texture, so
                                       without a class (ConvStratFinder).
                                       "missing": the domain's edge is
                                       treated like any edge of echo, so a
                                       point there gets texture when
                                       enough of its window holds data
                                       (min_frac_texture, min_frac_fit).
                                       Neither paper describes edges.  Default: None.

    Velocity texture (eccopy2d_v with `vel` only; ECCO-V paper Sec. 3a,
    f_velTexture.m and run_ecco_v_cloudnet.m). Ignored without `vel`.
    -----------------------------------------------------------------
    vel_base             : float       Subtracted from velocity before
                                       texture (velBase), m/s.         Default: -20.
    vel_texture_limit_high : float     Velocity texture scale
                                       (upperLimVEL), m/s.             Default: 5.
    """

    dbz_base:          float = 0.0
    min_frac_texture:  float = 0.25
    min_frac_fit:      float = 0.67
    texture_limit_low: float = 0.0
    texture_limit_high: float = 30.0
    use_dbz_col_max:   bool  = False
    min_valid_dbz:     Optional[float] = None
    dbz_for_echo_tops: float = 18.0
    vel_base:          float = -20.0
    vel_texture_limit_high: float = 5.0
    fill:              str   = "linear"
    edges:             Optional[str] = None

    def __post_init__(self):
        if self.fill not in ("linear", "nearest", "none"):
            raise ValueError(f"fill must be 'linear', 'nearest' or 'none'; got {self.fill!r}")
        if self.edges not in (None, "missing"):
            raise ValueError(f"edges must be None or 'missing'; got {self.edges!r}")

    def resolve_min_valid_dbz(self, module_default: float) -> float:
        """
        Resolve `min_valid_dbz` for a calling module.

        `None` means "use this module's reference default", which differs
        because the parameter has a different provenance in each family:

          eccopy2d_h / eccopy3d : 0.0
              ConvStratFinder::computeEchoType() prefilters the volume at
              this threshold before computing anything downstream.
          eccopy1d / eccopy2d_v : -inf (no gating)
              f_reflTexture.m has no equivalent prefilter. EccoPy-2D-V
              agrees with real MATLAB ECCO-V output at 99.4-100% without
              one; gating at 0 dBZ moves that output by roughly 13%.

        Any value the caller sets explicitly is honoured by every module.
        """
        if self.min_valid_dbz is None:
            return module_default
        return float(self.min_valid_dbz)
