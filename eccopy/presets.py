"""
Settings from the ECCO papers and the upstream ECCO-V drivers.

    from eccopy import eccopy2d_v, presets
    result = eccopy2d_v.run(dbz, z, x, vel=vel, **presets.get("cloudnet").kwargs())

`get(name)` returns a `Preset`; `Preset.kwargs()` gives the matching
`run()` keyword arguments (window, texture_params, class_params and any
other run() option the source sets). Override any of them as usual.
`available()` lists the names.

Two helpers cover guidance the papers give in prose:

- `dbz_base_for_band(band)`: 0 dBZ for S, C, X and Ku band, -10 dBZ for
  Ka and W band (Dixon and Romatschke 2022; the comment on dbzBase in
  run_ecco_v_cloudnet.m adds Ku).
- `window_for_grid(spacing_km)`: a texture radius for a coarser grid,
  after Dixon and Romatschke (2022) Sec. 3f.

Each preset records where its numbers come from (`source`) and what the
source assumes or does that EccoPy does not (`notes`). ECCO-V pixel
windows are in the instrument's native sampling, or the driver's own
regridding, as the notes say.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Union

from .params import ClassificationParams, TextureParams, WindowSpec

__all__ = ["Preset", "available", "get", "dbz_base_for_band", "window_for_grid"]

_ECCO_V = "lrose-ecco ecco-v/"
_PAPER_V = ("Romatschke and Dixon (2022), doi:10.1175/JTECH-D-22-0019.1")
_PAPER_3D = ("Dixon and Romatschke (2022), doi:10.1175/JTECH-D-22-0018.1")


@dataclass(frozen=True)
class Preset:
    """One instrument's settings. `kwargs()` gives run() arguments."""
    name: str
    module: str
    instrument: str
    source: str
    window: Union[int, WindowSpec]
    texture: Dict[str, Any] = field(default_factory=dict)
    classification: Dict[str, Any] = field(default_factory=dict)
    run_options: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def texture_params(self) -> TextureParams:
        return TextureParams(**self.texture)

    def class_params(self) -> ClassificationParams:
        return ClassificationParams(**self.classification)

    def kwargs(self) -> dict:
        """Keyword arguments for the module's run(); fresh objects each call."""
        return dict(window=self.window, texture_params=self.texture_params(),
                    class_params=self.class_params(), **self.run_options)


def _ecco_v(conv_strat=0.4, conv_conv=0.5, **kw):
    return dict(max_convectivity_for_stratiform=conv_strat,
                min_convectivity_for_convective=conv_conv, **kw)


_RHI_GRID = ("Its pixel window is on the driver's Cartesian regrid of the polar RHI "
             "(nearest neighbour; x step = range-gate spacing / 4, z step = 100 m), so "
             "regrid the same way for the same window.")

_PRESETS: Dict[str, Preset] = {p.name: p for p in (
    Preset(
        name="spol_rhi", module="eccopy2d_v", instrument="NSF NCAR S-Pol RHI (S band)",
        source=_ECCO_V + "ecco-v_RHI_spol/run_ecco_v_RHI_spol.m",
        window=132,
        texture=dict(dbz_base=0.0, texture_limit_high=35.0),
        classification=_ecco_v(enlarge_mixed=5, enlarge_conv=5, surf_alt_lim=1000.0),
        run_options=dict(remove_surface_echo=True),
        notes=_RHI_GRID + " The driver's grid starts at surf_alt_lim (1 km); "
              "remove_surface_echo masks below it instead."),
    Preset(
        name="seapol_rhi", module="eccopy2d_v", instrument="SEA-POL RHI (C band)",
        source=_ECCO_V + "ecco-v_RHI_seapol/run_ecco_v_RHI_seapol.m",
        window=105,
        texture=dict(dbz_base=0.0, texture_limit_high=30.0),
        classification=_ecco_v(enlarge_mixed=3, enlarge_conv=3, surf_alt_lim=1500.0),
        notes=_RHI_GRID + " The grid starts at 0 km and reflectivity is not masked; "
              "surf_alt_lim (1.5 km) enters sub-classification only."),
    Preset(
        name="spol_rhi_gridded", module="eccopy2d_v",
        instrument="S-Pol RHI on a 250-m Cartesian grid (S band)",
        source=_ECCO_V + "ecco-v_RHI_spol_gridded/run_ecco_v_RHI_spol_gridded.m",
        window=19,
        texture=dict(dbz_base=0.0, texture_limit_high=29.0),
        classification=_ecco_v(enlarge_mixed=5, enlarge_conv=3, surf_alt_lim=200.0),
        run_options=dict(remove_surface_echo=True),
        notes="19 pixels is 4.75 km on the 250-m grid the driver reads (the product in "
              "notebooks/data/spol_rhi_20220526.nc); on another grid, "
              "WindowSpec((4.75, 'km')) keeps that radius."),
    Preset(
        name="apr3", module="eccopy2d_v", instrument="NASA APR-3, Ku band (airborne, nadir)",
        source=_ECCO_V + "ecco-v_apr3/run_ecco_v_apr3.m",
        window=5,
        texture=dict(dbz_base=0.0, texture_limit_high=30.0),
        classification=_ecco_v(enlarge_mixed=4, enlarge_conv=3, surf_alt_lim=1000.0),
        run_options=dict(remove_surface_echo=True),
        notes="Pixels are APR-3's native rays. The driver also removes echoes smaller than "
              "10 pixels before texture, which EccoPy does not, and applies the near-radar "
              "check from its first gate: pass elevation= (per ray) and first_gate= (the "
              "row next to the aircraft in your array) for that."),
    Preset(
        name="cloudsat", module="eccopy2d_v", instrument="CloudSat CPR (W band, spaceborne)",
        source=_ECCO_V + "ecco-v_cloudSatCPR/run_ecco_v_cloudSatCPR.m",
        window=3,
        texture=dict(dbz_base=-20.0, texture_limit_high=20.0),
        classification=_ecco_v(enlarge_mixed=5, enlarge_conv=3, surf_alt_lim=0.0),
        notes="Pixels are CloudSat's native profiles. The driver first drops reflectivity "
              "where CPR_Cloud_mask < 30. It has no temperature: it builds the melting layer "
              "and temperature from fixed heights (3.5 and 6 km in its file), as "
              "core.temperature.levels_from_heights() does; the paper (Sec. 4b) put the "
              "divergence level 4 km above the freezing level."),
    Preset(
        name="cloudnet", module="eccopy2d_v",
        instrument="Cloudnet vertically pointing cloud radar (Ka or W band, Doppler)",
        source=_ECCO_V + "ecco-v_cloudnet/run_ecco_v_cloudnet.m",
        window=19,
        texture=dict(dbz_base=-10.0, texture_limit_high=12.0, vel_base=-20.0,
                     vel_texture_limit_high=5.0),
        classification=_ecco_v(enlarge_mixed=1, enlarge_conv=1, surf_alt_lim=0.0),
        notes="Pass vel= (radial velocity) for the velocity texture the driver combines with "
              "reflectivity texture; without it convectivity is TDBZ / 12 dBZ alone. Pixels "
              "are Cloudnet's native time steps. The driver's near-radar check (elevation "
              "90, first gate) has no effect when the first gate is below 500 m."),
    Preset(
        name="hcr", module="eccopy2d_v",
        instrument="NSF NCAR HIAPER Cloud Radar (W band, airborne, Doppler)",
        source=_PAPER_V + ", Sec. 3",
        window=WindowSpec((5, "s")),
        texture=dict(dbz_base=-10.0, texture_limit_high=12.0, vel_base=-20.0,
                     vel_texture_limit_high=5.0),
        classification=_ecco_v(min_feature_area=500),
        notes="Values from the paper's text: 10-s running windows (a 5-s half-width; give "
              "coords_x in seconds), TDBZ scaled by 12 dBZ and TVEL by 5 m/s, dbz_base -10, "
              "vel_base -20, thresholds 0.4 and 0.5, and mixed and convective features under "
              "500 points removed (min_feature_area). Pass vel=. It gives no other "
              "morphology sizes, so f_classBasic.m's are used."),
    Preset(
        name="gpm_dpr_3d", module="eccopy3d",
        instrument="GPM DPR Ku resampled to a 0.025-degree (~2.5 km) grid",
        source=_PAPER_3D + ", GPM comparison",
        window=WindowSpec((7, "km")),
        texture=dict(dbz_base=0.0, texture_limit_high=25.0),
        notes="The paper lowered texture_limit_high to 25 dBZ so convectivity from GPM "
              "compares with MRMS's. It states no texture radius for GPM; EccoPy's 7-km "
              "default is used. For DPR curtains in eccopy2d_v these settings are untested."),
)}


def available() -> List[str]:
    """Names of the presets."""
    return sorted(_PRESETS)


def get(name: str) -> Preset:
    """The preset called `name` (see available())."""
    try:
        return _PRESETS[name.lower()]
    except KeyError:
        raise KeyError(f"no preset {name!r}; available: {', '.join(available())}") from None


_BAND_BASE = {"s": 0.0, "c": 0.0, "x": 0.0, "ku": 0.0, "ka": -10.0, "w": -10.0}


def dbz_base_for_band(band: str) -> float:
    """
    `TextureParams.dbz_base` for a radar band: 0 dBZ for S, C, X and Ku,
    -10 dBZ for Ka and W (Dixon and Romatschke 2022, which notes W band
    could go lower; the dbzBase comment in run_ecco_v_cloudnet.m lists
    Ku with S, C and X).
    """
    try:
        return _BAND_BASE[band.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown band {band!r}; use one of S, C, X, Ku, Ka, W") from None


# Dixon and Romatschke (2022) Sec. 3f: to keep the convective fraction
# nearly constant from a 1-km to a 5-km grid, the texture radius goes from
# 7 to 12.5 km.
_GRID_ANCHORS = ((1.0, 7.0), (5.0, 12.5))


def window_for_grid(spacing_km: float) -> WindowSpec:
    """
    A texture radius for a horizontal grid spacing, after Dixon and
    Romatschke (2022) Sec. 3f: 7 km on a 1-km grid, 12.5 km on a 5-km grid
    (which keeps the convective fraction nearly constant), straight-line
    in between and 7 km on finer grids. The paper prefers this to lowering
    texture_limit_high.

    The paper's intermediate values (its Table 1) could not be read, so
    the straight line between its two stated points is an assumption.
    EccoPy checked it by coarsening two 1-km cases to 2-5 km: the radius
    that best keeps the 1-km convective fraction was within one kernel
    step of this line, and equal to 12.5 km at 5 km on the 3-D case.

    Beyond 5 km the line is extended with a warning: the paper did not go
    coarser.
    """
    dx = float(spacing_km)
    if not dx > 0:
        raise ValueError(f"spacing_km must be positive; got {spacing_km}")
    (x0, r0), (x1, r1) = _GRID_ANCHORS
    if dx > x1:
        warnings.warn(f"window_for_grid: {dx:g} km is coarser than the 5-km grid the paper "
                      "tested; extending its straight line", stacklevel=2)
    radius = r0 + (r1 - r0) * (max(dx, x0) - x0) / (x1 - x0)
    return WindowSpec((round(radius, 3), "km"))
