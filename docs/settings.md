# Settings for a new radar

EccoPy's defaults are the reference implementations' own: ground-based
S- and C-band radars, with grids near 1 km or the instrument's native
sampling. A different radar, band or grid needs a few settings checked.
The [presets](api/presets.md) hold what each upstream ECCO-V driver and
paper used (`eccopy presets` lists them), and each records its source and
what it assumes.

## Reflectivity base: `TextureParams.dbz_base`

Texture is computed from reflectivity minus `dbz_base`, so the base sets
the texture's scale. The 3-D paper (Dixon and Romatschke 2022) uses 0 dBZ
for S, C and X band and −10 dBZ for Ka and W band, noting W could go
lower. The ECCO-V drivers' comments list Ku with S, C and X, and suggest
−20 dBZ for W, which the CloudSat driver uses.
`presets.dbz_base_for_band("Ka")` gives the paper's value.

## Texture window: `window`

The window should span several grid points along each texture axis. On a
coarse grid the default 7 km may not:

- **`eccopy2d_h` and `eccopy3d`**: a radius under 2 grid points is widened
  in steps of 10 % until it spans 2, as LROSE's ConvStratFinder does, so
  7 km acts as about 7.7 km on a 4.9-km grid.
- **`eccopy1d` and `eccopy2d_v`**: a window of 1 point each side gives
  texture from 3 points, and one under half a grid step gives none.

EccoPy warns in each case. `presets.window_for_grid(spacing_km)` gives the
radius the 3-D paper (Sec. 3f) used to keep the convective fraction on
coarser grids: 7 km at 1 km, 12.5 km at 5 km, straight-line between.

On a narrow domain, such as a spaceborne radar's swath, mind the edges:
`eccopy2d_h` and `eccopy3d` leave a border half a window wide without
texture, as ConvStratFinder does, which on a 9-km swath is everything.
`TextureParams(edges="missing")` treats the domain's edge like any edge of
echo, so points there get texture when enough of their window holds data.

## Texture scale: `TextureParams.texture_limit_high`

Convectivity is texture divided by `texture_limit_high` (capped at 1), so
the limit decides how much texture counts as convective. The drivers use
29–35 dBZ for the S- and C-band ground radars and APR-3, 20 for CloudSat
and 12 for the Doppler cloud radars that add velocity texture; the 3-D
paper used 25 for GPM. The presets carry each.

## Morphology sizes

`enlarge_mixed`, `enlarge_conv` and the sizes from `min_feature_area` on
(see [Parameters](api/params.md)) are **pixels**, as in `f_classBasic.m`. On
a grid unlike the drivers' they span very different distances: on GPM
DPR's curtains (4.9 km between footprints, 125 m bins) the default
enlarge of 5 reaches 24 km along track but 625 m vertically, and the
100-pixel connection line 488 km.

`ClassificationParams.pixel_size` gives the sizes in the data's own units
instead: the (across, down) distance one pixel of the sizes stands for.
Each disk becomes a Euclidean ellipse scaled to the grid, so the same
settings mean the same distances on any grid; `pixel_size=(1.0, 0.125)`
makes an enlarge of 5 a 5 km by 625 m ellipse on DPR's grid as on any
other. Removing small features first with `min_feature_area` helps too
(the ECCO-V paper removed features under 500 points for HCR).

## Near the surface: `surf_alt_lim`

A convective area counts as reaching the surface when it comes within
`near_surface_m` (500 m) plus `surf_alt_lim` of the ground; otherwise it
is elevated. A radar that can't see the lowest levels (a spaceborne
radar's ground clutter, a high RHI beam) should set `surf_alt_lim` to the
lowest usable height, and `eccopy2d_v.run(surf_alt_lim=...)` takes one
value per column where that height changes along the curtain.

## Melting layer and divergence level

`eccopy2d_v`'s sub-types need `height`, `melt` and `temp`. The melting
layer separates shallow from mid; the divergence level (the −25 °C
isotherm, `ClassificationParams.divergence_temp_c`) separates mid from
deep. Without a temperature profile, build both from heights with
`core.temperature.levels_from_heights()`, as the CloudSat driver does; the
ECCO-V paper put CloudSat's divergence level 4 km above the freezing level.
