# Differences from the MATLAB and C++

EccoPy follows the ECCO papers first, and the reference code where the
papers say nothing (Romatschke and Dixon 2022 for ECCO-V; Dixon and
Romatschke 2022 for 3-D ECCO). These are the places where it knowingly
differs from the reference code, or where the code differs from the papers.

## Where EccoPy differs from the code

- **The last column of `f_reflTexture.m`.** Its loop stops one column short,
  so MATLAB never computes texture in the last column; EccoPy does. Run
  through GNU Octave, `f_reflTexture.m` matches EccoPy everywhere else to
  5e-12 dB (see `validation/`).
- **The 100-pixel connection line in `f_classBasic.m`.** MATLAB's
  `strel('line', 100, 0)` is probably 101 pixels long, as MATLAB centres a
  line on a middle pixel; EccoPy uses 100, the length it was validated
  with. `ClassificationParams(connect_line_px=101)` gives the other.
- **Disks below radius 3** (fixed in 1.2). MATLAB's `strel('disk', r)` is
  the Euclidean disk below radius 3; EccoPy used to build a filled square,
  so `enlarge` values of 0–2 misbehaved.
- **Isotherm heights** (`core.temperature.isotherm_height`). `Ecco.cc`
  anchors its interpolation at the upper of the two levels, which puts the
  height one level off; EccoPy anchors at the lower and also bridges
  missing levels.
- **The order of 3-D region growing.** ConvStratFinder grows regions one
  cell at a time in random order; EccoPy grows them in every direction at
  once. The difference is negligible but not bit for bit.
- **Velocity texture's fallback.** Where velocity texture is missing,
  convectivity falls back to reflectivity alone, clipped at 1; the Cloudnet
  driver leaves it unclipped. No echo type changes.

## Where the code differs from the papers

- **Filling gaps before texture.** The ECCO-V paper fills clear air from
  the closest non-missing neighbour in time; `f_reflTexture.m` (and EccoPy
  by default) fills linearly. The 3-D paper fills nothing.
- **Small features.** The ECCO-V paper removes mixed and convective
  features smaller than a set number of points (500 for HCR);
  `f_classBasic.m` uses 1, which removes nothing. Both are available
  (`min_feature_area`).
- **Heights in the sub-classification.** The 2- and 4-km minimum heights,
  the 500 m near-surface test and the near-radar rule are in
  `f_classSub.m` but not in the paper. They are parameters now, with the
  code's values as defaults.
- **The divergence level.** The paper uses the −25 °C isotherm, and 4 km
  above the freezing level for CloudSat; the CloudSat driver uses fixed
  heights. Both are possible (`divergence_temp_c`,
  `core.temperature.levels_from_heights()`).

## Behaviour the papers don't describe

- **Narrow texture windows.** A radius under 2 grid points is widened by
  10 % steps until it spans 2, as ConvStratFinder does (`eccopy2d_h`,
  `eccopy3d`). EccoPy warns when that happens, and when a 1-D or 2-D-V
  window spans fewer than 2 points each side.
- **Domain edges.** ConvStratFinder skips a border half a window wide
  (no texture, so no class there), and EccoPy does the same in `eccopy2d_h`
  and `eccopy3d`. `f_reflTexture.m` extends the edge values outward, and
  EccoPy does the same in `eccopy1d` and `eccopy2d_v`.
  `TextureParams(edges="missing")` treats the edge like any edge of echo
  instead, in every module.
- **Reflectivity floor.** ConvStratFinder drops reflectivity below 0 dBZ
  before texture; `f_reflTexture.m` keeps everything. EccoPy follows each
  (`TextureParams.min_valid_dbz`).
