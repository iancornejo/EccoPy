"""Classification parameters - defaults match ConvStratFinder constructor,
except enlarge_mixed/enlarge_conv, which come from a different codebase
entirely (MATLAB ECCO-V's f_classBasic.m) -- confirmed against that source.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ._serialize import _Serializable


@dataclass
class ClassificationParams(_Serializable):
    """
    Parameters controlling basic and sub-classification.
    Most defaults are taken directly from ConvStratFinder constructor in
    lrose-core. enlarge_mixed/enlarge_conv are the one exception: they do
    not appear anywhere in ConvStratFinder.cc or paramdef.ConvStrat (checked
    directly against source) -- they come from the separate MATLAB ECCO-V
    codebase (f_classBasic.m) instead, and their defaults below are taken
    from that source.

    Basic (EccoPy-1D / EccoPy-2D)
    --------------------------
    enlarge_mixed : int        Dilation radius for mixed (pixels).      Default: 5
    enlarge_conv  : int        Dilation radius for convective (pixels). Default: 5
                                (matches MATLAB f_classBasic.m; NOTE an
                                earlier revision of this package incorrectly
                                defaulted this to 3, which was never the
                                real MATLAB default and was only ever
                                validated at 5 -- see core/classification.py
                                module docstring for the validated data-file
                                radius set)

                                *** These are LITERAL PIXEL/GATE COUNTS,
                                not physical distances -- unlike the
                                texture WindowSpec, class_basic() never
                                looks at a spacing array. On a non-uniform
                                grid (e.g. an RHI with elevation-angle-
                                dependent range-gate spacing), the SAME
                                enlarge_conv represents a DIFFERENT
                                physical cleanup radius at different rows.
                                This is not a bug -- see core/classification.py
                                module docstring "PIXEL COUNTS, NOT
                                PHYSICAL UNITS" for why there's no
                                physically-correct alternative to offer,
                                and core.classification.resolve_enlarge_
                                radius_px() for a uniform-grid-only
                                km-to-pixel convenience if you want to
                                target a physical radius on a grid that's
                                at least approximately uniform. ***

    f_classBasic.m's fixed sizes and thresholds (EccoPy-1D / EccoPy-2D-V)
    ---------------------------------------------------------------------
    Each defaults to the MATLAB value, so the defaults reproduce it. Sizes
    are pixels, like enlarge_*.

    min_feature_area : int     Mixed-or-convective areas (8-connected)
                               with fewer pixels are dropped first
                               (bwareaopen; 1 drops nothing). The ECCO-V
                               paper (Sec. 3b) used 500 for HCR.  Default: 1
    connect_line_px  : int     Length of the horizontal line that decides
                               which vertical pieces of an enlarged area
                               stay (strel('line', 100, 0)).    Default: 100
    close_mixed      : int|None  Closing radius for mixed; None means
                               3 x enlarge_mixed.               Default: None
    close_conv       : int|None  Closing radius for convective; None
                               means 5 x enlarge_conv.          Default: None
    erode_radius     : int     Disk the filled areas are eroded with and
                               dilated with again.              Default: 3
    rain_check_below_frac    : float  Rain-below-melting-layer check
                               (with `melt`): share of a mixed area below
                               the melting layer for the check. Default: 0.8
    rain_check_strat_frac    : float  Share of the column above that must
                               be stratiform to drop it.        Default: 0.8
    rain_check_min_thickness : int    Median thickness (pixels) that
                               column must exceed.              Default: 5

    pixel_size       : (float, float)|None  What one pixel of the sizes
                               above (and enlarge_*) stands for, across and
                               down, in the units of the run's coordinates
                               (coords_x and coords_z: km, or s for a time
                               axis). None (default) keeps MATLAB's shapes,
                               sizes in the data's own pixels. Set, every
                               disk becomes a Euclidean ellipse of radius x
                               pixel_size, scaled to the grid's spacing, so
                               the same settings mean the same distances on
                               any grid; e.g. (1.0, 0.25) makes enlarge 5 a
                               5 km by 1.25 km ellipse.         Default: None

    f_classSub.m's fixed heights and thresholds (EccoPy-2D-V)
    ---------------------------------------------------------
    Its 2- and 4-km minimum heights are min_ht_km_agl_for_mid and
    min_ht_km_agl_for_deep below, the same quantities eccopy3d reads.

    near_surface_m      : float  A convective area with a pixel lower than
                                 this + surf_alt_lim (m AGL) reaches the
                                 surface; else it is elevated.   Default: 500
    divergence_temp_c   : float  The divergence level's temperature (deg C):
                                 mid vs deep convection, mid vs high
                                 stratiform (ECCO-V paper Sec. 3b). For a
                                 level set by height, see
                                 core.temperature.levels_from_heights().
                                                                 Default: -25
    near_radar_pixels   : int    Near-radar check (elevation/first_gate):
                                 code 30 needs more than this many first-
                                 gate pixels.                    Default: 10
    near_radar_ground_m : float  First-gate pixels this close to the
                                 ground on upward rays don't count.
                                                                 Default: 500

    Shared
    ------
    surf_alt_lim : float       Near-surface altitude limit [m].         Default: 0
                               Two roles, both keyed off this one value:
                               (1) class_sub_2d's near-surface convective
                               test (dist_asl_topo < 500 + surf_alt_lim),
                               always active in sub-classification; (2)
                               optional pre-texture surface-echo removal,
                               applied ONLY when a caller opts in
                               (eccopy2d_v.run(remove_surface_echo=True)).
                               It does NOT by itself gate whether a point is
                               classified -- masking is opt-in, matching the
                               real ECCO-V drivers, some of which skip it
                               (e.g. SeaPol RHI). Role (1) uses AGL
                               (height-topo); role (2) uses raw altitude.
    min_convectivity_for_convective : float                            Default: 0.5
    max_convectivity_for_stratiform : float                            Default: 0.4

    3-D volume/extent filters (from ConvStratFinder constructor)
    -------------------------------------------------------------
    min_valid_volume_for_convective : float   km³  Default: 20.0
    min_vert_extent_for_convective  : float   km   Default: 1.0

    Terrain AGL adjustments (from ConvStratParams; also f_classSub.m's)
    --------------------------------------------------------------------
    min_ht_km_agl_for_mid  : float   km   Default: 2.0
    min_ht_km_agl_for_deep : float   km   Default: 4.0
        Read by eccopy3d and, since 1.2, by EccoPy-2D-V's sub-
        classification, where f_classSub.m fixes the same heights: below
        the first nothing is above the melting layer, below the second
        nothing is colder than the divergence level.

    3-D clumping (dual-threshold)
    -----------------------------
    use_dual_thresholds             : bool   Default: True
    secondary_convectivity          : float  Default: 0.65
    all_subclumps_min_area_frac     : float  Default: 0.33
    each_subclump_min_area_frac     : float  Default: 0.02
    each_subclump_min_area_km2      : float  Default: 2.0
    min_overlap_for_convective_clumps : int  Default: 1
        TITAN/LROSE interval-clumping overlap for the primary convective
        clumps (eccopy3d, eccopy2d_h): runs of convective points along x
        in neighbouring rows or levels join a clump when they overlap by
        this many grid points; 0 joins runs whose corners touch
        diagonally and -n joins runs up to n points apart, as in TITAN.
        At 1 this is face connectivity (6-connected in 3-D, 4 in 2-D).
        The dual-threshold steps always use 1, as LROSE does.

    3-D sub-type thresholds (from ConvStratFinder constructor)
    ----------------------------------------------------------
    min_conv_fraction_for_deep              : float  Default: 0.05
    min_conv_fraction_for_shallow           : float  Default: 0.95
    max_shallow_conv_fraction_for_elevated  : float  Default: 0.05
    max_deep_conv_fraction_for_elevated     : float  Default: 0.25
    min_strat_fraction_for_strat_below      : float  Default: 0.9
    """

    # Basic (2D morphological) -- enlarge_mixed/enlarge_conv from MATLAB
    # f_classBasic.m, NOT ConvStratFinder (see module/class docstring).
    # PIXEL/GATE COUNTS, not physical distances -- see class docstring
    # and core/classification.py's "PIXEL COUNTS, NOT PHYSICAL UNITS".
    enlarge_mixed: int  = 5
    enlarge_conv:  int  = 5    # FIXED: was 3, confirmed against MATLAB
                                # source to be wrong; real MATLAB default
                                # is 5, matching enlarge_mixed
    surf_alt_lim:  float = 0.0

    # Point-wise convectivity thresholds
    min_convectivity_for_convective: float = 0.5
    max_convectivity_for_stratiform: float = 0.4

    # Volume / extent filters
    min_valid_volume_for_convective:  float = 20.0   # was 4.0 - FIXED
    min_vert_extent_for_convective:   float = 1.0    # was 1.5 - FIXED

    # Terrain AGL
    min_ht_km_agl_for_mid:  float = 2.0    # new
    min_ht_km_agl_for_deep: float = 4.0    # new

    # Dual-threshold clumping
    use_dual_thresholds:              bool  = True
    secondary_convectivity:           float = 0.65
    all_subclumps_min_area_frac:      float = 0.33
    each_subclump_min_area_frac:      float = 0.02
    each_subclump_min_area_km2:       float = 2.0
    min_overlap_for_convective_clumps: int  = 1

    # Sub-type classification
    min_conv_fraction_for_deep:             float = 0.05   # was 0.1  - FIXED
    min_conv_fraction_for_shallow:          float = 0.95   # was 0.1  - FIXED
    max_shallow_conv_fraction_for_elevated: float = 0.05   # was 0.1  - FIXED
    max_deep_conv_fraction_for_elevated:    float = 0.25   # was 0.1  - FIXED
    min_strat_fraction_for_strat_below:     float = 0.9    # was 0.5  - FIXED

    # f_classBasic.m's fixed sizes and thresholds, MATLAB's values as
    # defaults (added at the end so positional construction keeps working).
    min_feature_area:         int = 1
    connect_line_px:          int = 100
    close_mixed:              Optional[int] = None
    close_conv:               Optional[int] = None
    erode_radius:             int = 3
    rain_check_below_frac:    float = 0.8
    rain_check_strat_frac:    float = 0.8
    rain_check_min_thickness: int = 5

    # f_classSub.m's fixed heights and thresholds (its 2 and 4 km are
    # min_ht_km_agl_for_mid/_deep above).
    near_surface_m:      float = 500.0
    divergence_temp_c:   float = -25.0
    near_radar_pixels:   int = 10
    near_radar_ground_m: float = 500.0

    # Morphology sizes in the data's units instead of pixels.
    pixel_size: Optional[Tuple[float, float]] = None

    def __post_init__(self):
        """Reject parameter values that cannot be used."""
        mo = self.min_overlap_for_convective_clumps
        if isinstance(mo, bool) or int(mo) != mo:
            raise ValueError(
                f"min_overlap_for_convective_clumps must be an integer; got {mo!r}")
        self.min_overlap_for_convective_clumps = int(mo)
        for name, low in (("min_feature_area", 0), ("connect_line_px", 1),
                          ("erode_radius", 0), ("rain_check_min_thickness", 0),
                          ("near_radar_pixels", 0), ("close_mixed", 0), ("close_conv", 0)):
            value = getattr(self, name)
            if value is None and name.startswith("close_"):
                continue
            setattr(self, name, _whole_number(name, value, low))
        if self.pixel_size is not None:
            ps = tuple(float(v) for v in self.pixel_size)
            if len(ps) != 2 or not all(np.isfinite(v) and v > 0 for v in ps):
                raise ValueError("pixel_size must be two positive numbers, (across, down); "
                                 f"got {self.pixel_size!r}")
            self.pixel_size = (ps[0], ps[1])


def _whole_number(name: str, value, low: int) -> int:
    """`value` as an int, if it is a whole number of at least `low`."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or int(value) != value or value < low:
        raise ValueError(f"{name} must be a whole number of at least {low}; got {value!r}")
    return int(value)
