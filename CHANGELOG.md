# Changelog

All notable changes to EccoPy are documented here. Format loosely
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.2.0] - 2026-12-11

1.2.0 reads and writes NetCDF and xarray, runs from the command line,
makes LROSE Ecco's column composites, records each run's settings in its
result and file, and holds the ECCO-V drivers' and papers' settings as
presets. It adds float32 and much lower memory throughout, tiled 3-D runs
and faster texture and classification; ECCO-V's velocity texture and
near-radar check; TITAN's interval clumping; and, from the GPM DPR work
(S17), the MATLAB code's fixed sizes as parameters, a per-column surface
limit, gap-filling and domain-edge options, morphology sizes in the data's
units and warnings for narrow texture windows. Default results are
unchanged, except with enlarge radii of 0 to 2, which now follow MATLAB.
Tests run on GitHub Actions, and the documentation is at
https://iancornejo.github.io/EccoPy/.

### Added
- **Morphology sizes in the data's units**
  (`ClassificationParams.pixel_size`, `eccopy2d_v` and `eccopy1d`). The
  basic classification's sizes (`enlarge_*` and the sizes from
  `min_feature_area` on) are pixels, as in `f_classBasic.m`, so they span
  different distances on different grids: on a GPM DPR curtain the default
  enlarge reaches 24 km along track and 625 m vertically. `pixel_size`
  gives the (across, down) distance one pixel of those sizes stands for, in
  the units of the run's coordinates; each disk then becomes a Euclidean
  ellipse scaled to the grid's spacing and each closing one step with it
  (`class_basic(scale=...)`). `None` (default) keeps MATLAB's shapes. On the
  same grid the Euclidean shapes alone change 4.5 % of echo pixels on the
  S-Pol RHI and 6.1 % on a Cloudnet-like day. On the synthetic DPR curtain,
  pixel sizes call 44 % of echo convective at 4.9-km columns and 24 % at
  1-km columns (the same footprints repeated), and agree on the basic class
  for 57 % of echo pixels; with `pixel_size=(1.0, 0.125)` the two give
  26 % and 26 % and agree on 83 %.
- **A choice of what happens at the domain's edges**
  (`TextureParams.edges`, every module). `None` (default) keeps each
  module's reference behaviour: `eccopy1d` and `eccopy2d_v` carry the end
  values outward, as `f_reflTexture.m` does, and `eccopy2d_h` and
  `eccopy3d` leave a border half a window wide without texture, and so
  without a class, as ConvStratFinder does. `"missing"` treats the edge
  like any edge of echo: a point there gets texture when enough of its
  window holds data (`min_frac_texture`, `min_frac_fit`). In 2-D-H and
  3-D the grid is padded with missing values as wide as the windows reach
  (tiled runs read the padding a tile at a time, and give the same result
  as untiled ones), and in 1-D and 2-D-V the end windows use the points
  inside the array only. Neither paper describes edges. Points whose
  windows lie inside the domain keep their texture bit for bit. Effect:
  the MRMS composite gains 8,146 classified echo points at its border
  (3.3 %) with none changed elsewhere; the WRF volume gains 13 % (its
  domain is small), and 0.009 % change elsewhere through clumping; a
  DPR-like swath (49 columns of 5 km, 12.5-km window) gains 12.5 %, and an
  INCUS-like 9-km swath at 1 km goes from no echo classified to all of it.
  In 2-D-V, 0.42 % of the S-Pol RHI's echo pixels change at its two ends.
- **A choice of gap filling before the 1-D texture**
  (`TextureParams.fill`, for `eccopy1d` and `eccopy2d_v`, radial velocity
  included): `"linear"` (default, `f_reflTexture.m`'s `fillmissing`:
  straight lines across gaps, end values carried outward), `"nearest"`
  (the ECCO-V paper's Sec. 3a: the closest valid value along the texture
  axis, the earlier on a tie) or `"none"` (nothing filled: each window uses
  its valid points, needing `min_frac_texture` of them for texture and
  `min_frac_fit` for the line fit, as the 3-D paper and ConvStratFinder
  do). With `"none"` the line is fitted over the valid points only; fitting
  it over the whole window with missing points left out, as the code does,
  would leave texture of 21.6 on a clean ramp beside a gap. Away from gaps
  and the array's ends all three give identical texture, bit for bit. Effect
  against `"linear"`: `"nearest"` changes 0.19 % of echo pixels on the S-Pol
  RHI, 0.26 % on the synthetic DPR curtain (3.9 % at 1-km columns), 0.00 %
  on a Cloudnet-like day and 0.6 % on the disdrometer series; `"none"`
  changes 5.7 %, 2.4 % (6.1 %), 0.4 % and 7.1 %, all within a window of a
  gap or end, mostly towards convective at echo edges. On the DPR curtain
  `"none"` also lowers the share of convective footprints whose lowest bin
  comes out stratiform (the ragged-bottom effect S17 found) from 58 % to
  49 % (3.0 % to 1.3 % at 1-km columns).
- **A warning for texture windows narrower than 2 grid points.** In
  `eccopy2d_h` and `eccopy3d` such a radius is widened in 10 % steps until
  it spans 2 points, as LROSE's ConvStratFinder does (7 km acts as about
  7.7 km on a 4.9-km grid); in `eccopy1d` and `eccopy2d_v` a window of
  1 point each side gives texture from 3 points, and one under half a
  grid step gives none. Each now warns, naming the spacing and, for
  length windows, `presets.window_for_grid()`. The warning points at the
  caller's own line. Results are unchanged.
- **Two guides on the documentation site.** "Settings for a new radar":
  `dbz_base` by band (the 3-D paper's values and the ECCO-V drivers'),
  the texture window on coarse grids, `texture_limit_high`, morphology
  sizes in pixels, the near-surface limit and the melting layer and
  divergence level. "Differences from MATLAB and C++": where EccoPy
  knowingly departs from the reference code (the last column
  `f_reflTexture.m` never computes; `strel('line', 100, 0)`, probably
  101 pixels; the isotherm interpolation; 3-D region growing order;
  velocity texture's fallback), where the code departs from the papers
  (gap filling, small features, the sub-classification heights, the
  divergence level) and what neither paper describes (narrow windows,
  domain edges, the reflectivity floor). The README links both.
- **A near-surface limit per column** for `eccopy2d_v`:
  `run(surf_alt_lim=...)` takes one value per column (metres, shape (X,))
  for a radar whose lowest usable height changes along the curtain, as a
  spaceborne radar's clutter-free bottom does, or a number that replaces
  `class_params.surf_alt_lim`. Both of its roles follow the column: the
  near-surface test in `class_sub_2d` (which now also accepts the array)
  and `remove_surface_echo`. NaN falls back to `class_params.surf_alt_lim`.
  The config records a number with the class parameters and an array only
  as `surf_alt_lim_per_column`; `eccopy run --surf-alt-lim VAR|NUMBER`
  and `eccopy.xr.run(surf_alt_lim=...)` take it, and `--config` asks for
  the variable again. Defaults unchanged. On the synthetic DPR curtain
  (clutter-free bottom 0.8–1.4 km), the stock 500 m test calls every
  convective pixel elevated; a value per column (the bottom plus one
  125 m bin) calls 3.8 % elevated, the same echo types as the one value
  per curtain S17 used, which over-allows only where the bottom varies by
  more than the margin.
- **f_classBasic.m's and f_classSub.m's fixed sizes and thresholds as
  parameters** (`eccopy2d_v`; the basic ones in `eccopy1d` too). New
  `ClassificationParams` fields, each defaulting to the MATLAB literal so
  default results are unchanged: `min_feature_area` (`bwareaopen`'s 1;
  the ECCO-V paper, Sec. 3b, removed features under 500 points for HCR,
  which the `hcr` preset now does), `connect_line_px` (the 100-pixel
  line), `close_mixed` and `close_conv` (3 × and 5 × enlarge),
  `erode_radius` (3), the rain-below-melting-layer check's
  `rain_check_below_frac`, `rain_check_strat_frac` and
  `rain_check_min_thickness` (0.8, 0.8, 5), `near_surface_m` (500 m),
  `divergence_temp_c` (−25 °C, the paper's Sec. 3b) and the near-radar
  check's `near_radar_pixels` and `near_radar_ground_m` (10, 500 m).
  f_classSub.m's 2- and 4-km minimum heights are the existing
  `min_ht_km_agl_for_mid` and `min_ht_km_agl_for_deep`, which eccopy3d
  already read for the same purpose. The melt threshold of 15 stays
  fixed: it belongs to the melt field's coding (10 below, 20 above).
  `core.temperature.levels_from_heights()` builds the melting-layer and
  temperature fields from fixed heights, as the CloudSat driver does, for
  a divergence level set by height (the paper's Sec. 4b put CloudSat's 4 km
  above the freezing level). Effect against the defaults: `min_feature_area`
  50 or 500 changes 0.63 % of echo pixels on the S-Pol RHI, 0.01 % on a
  Cloudnet-like day and 59 % / 73 % on the synthetic DPR curtain, where the
  5-pixel enlarge spreads small features 24 km along track;
  `divergence_temp_c` −20 / −30 changes 3.8 % / 82 % on the S-Pol RHI,
  whose one convective area tops out at −29.4 °C, so −30 turns it from
  deep to mid.
- **The documentation site in Ian's "Art glass" design**, the one
  iancornejo.github.io and precip.science share: their design tokens
  copied verbatim into `docs/assets/stylesheets/artglass.css` (a third
  copy to keep in step), the Geom font self-hosted from the same subset
  (SIL OFL, licence beside it), the radar mark as logo and favicon, a
  paper header and footer with 1px rules, tracked red caps for section
  labels and square corners. Parameters render as lists rather than
  tables, which read better on a phone, and signatures are wrapped by
  Black (added to the `docs` extra). The site's address,
  https://iancornejo.github.io/EccoPy/, is in `mkdocs.yml` (`site_url`),
  the package's links and the README.
- **`eccopy3d.prepare_grid()`**, as `eccopy2d_h` has: resolve a fixed
  horizontal grid (spacing, texture radius, windows) once and pass it to
  `eccopy3d.run(dbz, coords_z, grid=grid)` for every volume on that grid,
  with identical results (checked with pixel, km and varying windows,
  float32, column-max texture and tiles). Small saving: preparing takes
  0.001 s (uniform) to 0.012 s (varying) on a 700 × 1000 grid and about
  0.25 s (varying) on the CONUS MRMS grid, saved on each run after the
  first. `run()`'s `coords_y`, `coords_x`, `window`, `coord_mode` and
  `kernel_mode` now default to None, meaning the old defaults (7 km,
  "auto", "uniform").
- **Validation harnesses for the two modules without reference output**
  (`validation/`). `eccopy1d`'s texture now has one: the upstream
  `f_reflTexture.m`, run in GNU Octave 8, matches `refl_texture_1d` to
  4.8e-12 dB on the bundled S-Pol RHI rows and 2.0e-13 dB on the bundled
  disdrometer series, with the same points missing (Octave lacks
  `fillmissing` and `sum(..., 'omitnan')`; a documented shim and a copy
  without `'omitnan'` stand in, neither changing a value). Octave cannot
  check the classification (its `strel('disk')` has no `n = 4`
  approximation), so `validation/matlab_1d/` holds a MATLAB script and a
  compare script for `eccopy1d`'s classification, and
  `validation/lrose_2d_h/` exports the MRMS composite as a one-level grid
  for LROSE Ecco and compares its output with `eccopy2d_h`. Both need a
  MATLAB or LROSE run; `validation/README.md` gives the steps.
- **An API reference site**: `mkdocs.yml` and `docs/` build the README,
  an API page per module from the docstrings (mkdocstrings) and the
  CHANGELOG; `.github/workflows/docs.yml` publishes it with GitHub Pages
  on every push to `main` (Pages must be set to "GitHub Actions" in the
  repository settings). `pip install -e ".[docs]"`, then `mkdocs serve`.
- **Type information for users**: a `py.typed` marker (PEP 561), shipped in
  the wheel, so type checkers read EccoPy's annotations. `mypy` passes on
  the package (settings in `pyproject.toml`; CI runs it). The pass fixed
  annotations only, no behaviour: `haversine_distance` accepts arrays,
  `texture_to_convectivity_linear(out=)` is optional, `eccopy3d.run`'s
  `dbz` is any array-like (sliceable with `tile=`), and
  `Result3D`/`Result2DH.fraction_active` may be None (it is when read
  back from some files).
- **Continuous integration**: `.github/workflows/tests.yml` runs the fast
  suite on Python 3.10–3.13 for every pull request and push to `main`
  (Numba's cache kept between runs with identical sources), and the slow
  tests on Python 3.12.
- **`benchmarks/run_benchmarks.py`**: time and peak memory of every module
  on fixed, seeded synthetic cases (float64 and float32; 3-D also without
  texture and tiled), one process per case after Numba is warmed up, so the
  numbers quoted in a CHANGELOG can be reproduced. On this machine: 2-D-V
  176 × 7900 0.77 s / 40 B per point (float32 24); 2-D-H 1750 × 3500
  0.94 s / 37 (float32 22); 3-D 33 × 700 × 1000 1.75 s / 20 (float32
  without texture 8.8, and 7.2 tiled at 256).
- **`examples/example_gpm_dpr_3d.py`**: the 3-D paper's GPM comparison
  for one DPR granule. Reads 2A-DPR or 2A-Ku files of version 7 (FS group)
  or 6 (NS group) with h5py, resamples the swath to the paper's
  0.025-degree grid (nearest footprint within 3 km, linear between range
  bins), runs `eccopy3d` with the `gpm_dpr_3d` preset and tabulates ECCO's
  composite echo type against GPM's `typePrecip`, beside the paper's 84% /
  88% agreement. Without a file it runs on a synthetic swath. The reader
  is tested on fake granules of both layouts; it has not been run on a
  real granule here.
- **Tiled `eccopy3d` for very large grids**: `eccopy3d.run(..., tile=512)`
  computes texture, convectivity and echo tops one horizontal tile at a
  time, each read with a halo as wide as the texture window and textured
  with the windows prepared for the whole grid, so the result is
  identical to an untiled run (checked for every module setting and tile
  sizes from 5 to larger than the grid). `dbz` may then be anything
  sliceable (netCDF4/h5py variables, zarr, lazily opened xarray, memmaps):
  only one tile and its halo is read at a time. On a 33 × 1200 × 1800
  float32 volume read from disk, peak memory falls from 12.9 bytes per
  voxel (loaded, untiled) to 9.1 with 512-point tiles and 7.7 with 256,
  at the same run time. Clumping and echo typing still hold the full
  convectivity, so about 7.5 bytes per voxel remains (~6 GB for a CONUS
  MRMS volume). `eccopy.xr.run(da, tile=...)` keeps a lazily opened
  DataArray lazy, and `eccopy run --tile N` reads the input file tile by
  tile.
- **`min_overlap_for_convective_clumps` other than 1** (`eccopy3d`,
  `eccopy2d_h`). `core/interval_clumping.py` ports TITAN's interval
  clumping from lrose-core's libs/euclid step by step (finding intervals,
  the overlap scan with its moving start index, the seed fill in scan
  order), so any integer overlap gives LROSE's clumps; 1 still uses the
  face-connectivity labelling, which it equals exactly (labels included,
  checked on random masks). Overlap 0 equals connectivity with diagonal
  neighbours along x, and other values match a plain all-pairs reading of
  the C code. One TITAN detail is kept: for two runs that begin at the same
  column, the overlap test uses the other run's length, so the link can
  hold one way only. As in LROSE, only the primary clumps use the setting;
  the dual-threshold steps use 1. On the bundled WRF volume, overlaps of
  0, 2, 3 and 5 change 1.0%, 0.1%, 0.3% and 1.2% of echo voxels against 1.
  Values other than integers raise `ValueError` (other values used to raise
  `NotImplementedError`).
- **Instrument presets** (`eccopy.presets`): `presets.get(name).kwargs()`
  gives the `run()` arguments of each upstream ECCO-V driver (`spol_rhi`,
  `seapol_rhi`, `spol_rhi_gridded`, `apr3`, `cloudsat`, `cloudnet`), of
  the ECCO-V paper's HCR settings (`hcr`) and of the 3-D paper's GPM
  comparison (`gpm_dpr_3d`). Each records its source file or section and,
  in `notes`, what the source assumes or does that EccoPy does not (pixel
  windows on native or regridded data, speckle removal, the near-radar
  check). `eccopy run --preset NAME` and `eccopy presets` on the command
  line.
- **`presets.dbz_base_for_band(band)`**: 0 dBZ for S, C, X and Ku band,
  −10 dBZ for Ka and W band (3-D paper; the Cloudnet driver adds Ku).
- **`presets.window_for_grid(spacing_km)`**: a texture radius for coarser
  grids after the 3-D paper's Sec. 3f (7 km on a 1-km grid, 12.5 km on a
  5-km grid, straight-line between, 7 km below 1 km; warns beyond 5 km).
  The paper's intermediate values (its Table 1) could not be read, so the
  straight line is an assumption. Checked by coarsening two 1-km cases to
  2–5 km and finding the radius that best keeps the 1-km convective
  fraction: on the bundled MRMS composite (2-D-H) 9.0, 9.5, 11.0 and
  11.0 km against the line's 8.3, 9.6, 11.0 and 12.3 km; on the bundled
  WRF volume (3-D) 8.0, 9.0, 9.0 and 12.5 km against 8.4, 9.8, 11.1 and
  12.5 km, within one kernel step at each grid. With the radius kept at
  7 km the convective fraction fell from 9.2% to 3.5% (2-D-H) and from
  34% to 15% (3-D) at 5 km. The paper's other option, a lower
  `texture_limit_high`, is not offered: the text gives 23.7 dBZ without
  the grid it belongs to.
- **The near-radar check (code 30) through `eccopy2d_v.run()`**: new
  `elevation` (ray elevation angle in degrees, a scalar or one per column)
  and `first_gate` (the row next to the radar). With them,
  sub-classification applies `f_classSub.m`'s check for airborne and
  vertically pointing radars: a convective area with more than 10 pixels in
  the first gate, not counting those within 500 m of the ground on upward
  rays, is code 30, convective without a sub-type, because the radar does
  not see its full vertical extent (shallow and mid always; elevated and
  deep only when the rays point up). `class_sub_2d` already had the check
  but `run()` could not reach it. `class_sub_2d`, this branch included, now
  matches a line-by-line reading of `f_classSub.m` on 64 random cases.
  Also `eccopy.xr.run(elevation=...)` and `eccopy run --elevation
  --first-gate`; `first_gate` is recorded in `config`. Results without
  them are unchanged.
- **Radial-velocity texture for Doppler vertically pointing radars**:
  `eccopy2d_v.run(..., vel=...)`. A port of `f_velTexture.m` (the echo
  mask eroded with MATLAB's `strel('disk', 5)`, texture as for
  reflectivity with `vel_base` subtracted, the eroded edge refilled from
  the nearest pixel of the same echo region) and of the combined
  convectivity of ECCO-V Sec. 3a and `run_ecco_v_cloudnet.m`:
  (TDBZ / `texture_limit_high`) × (TVEL / `vel_texture_limit_high`),
  capped at 1, and reflectivity-only where velocity texture is missing.
  New `TextureParams.vel_base` (−20 m/s) and `vel_texture_limit_high`
  (5 m/s), `Result2DV.vel_texture`, written by `eccopy.io` as
  `vel_texture` (`VEL_TEXTURE` with LROSE names), `eccopy.xr.run(vel=...)`
  and `eccopy run --vel`. Identical to a line-by-line reading of
  `f_velTexture.m` on 12 test curtains, ties in the refill included. One
  deliberate difference: the driver leaves the reflectivity-only fallback
  unclipped, so its convectivity can exceed 1 where velocity is missing;
  EccoPy clips it to 1 like every other convectivity, which changes no
  echo type. Cost: the erosion and refill add about half the texture time
  (0.39 s against 0.18 s for a 500 × 2880 curtain; 6.8 s against 4.6 s for
  770 × 20 000). Results without `vel` are unchanged.
- **An `eccopy` command** (also `python -m eccopy`): `eccopy run IN.nc
  OUT.nc --var DBZ [--module 3d] [--window "7 km"] [--dtype float32]
  [--texture-params JSON|@file] [--names lrose] ...` classifies a variable
  of any file xarray opens and writes the result; `--config` repeats the
  run recorded in an earlier EccoPy output (or a JSON config), with any
  other options overriding it; `eccopy info OUT.nc` prints what a file
  holds. Needs `eccopy[xarray]`.
- **`eccopy.xr`: run EccoPy on xarray DataArrays.** `xr.run(da, ...)` takes
  coordinates from the DataArray (m or km to km; datetime64 or s/min/h to
  seconds; degrees of latitude/longitude to spacing via
  `latlon_grid_spacing()`), infers the module from the dimensions unless
  told, and returns an xarray Dataset holding exactly what
  `io.write_netcdf()` writes, with the input's own coordinates and
  encodings set, so `ds.to_netcdf()` writes the same file.
  `xr.to_dataset(result)` converts any result and `xr.from_dataset(ds)`
  reads a Dataset (or any EccoPy NetCDF file opened with xarray) back
  into the module's result. Tested equal, bit for bit, to the array API
  for all four modules. `pip install "eccopy[xarray]"`.
- **`eccopy.io`: write results to NetCDF and read them back.**
  `io.write_netcdf(result, path, coords=..., dbz=...)` writes any module's
  result as CF-1.10 NetCDF-4: the echo type as a byte variable with
  `flag_values`/`flag_meanings` (0 missing), floats in the run's dtype with
  NaN fill, zlib compression and chunking, optional lat/lon, the input
  reflectivity, the `eccopy.products` composites for eccopy3d/eccopy2d_v,
  and the run's full `config` as JSON (so `run_kwargs_from_config()`
  repeats the run from the file). `names="lrose"` uses the original
  software's field names - LROSE Ecco's (`EchoType3D`, `Convectivity3D`,
  `EchoTypeComp`, `ConvTops`, `DbzConv`, ...) for eccopy3d and eccopy2d_h,
  ECCO-V's (`ECHO_TYPE_2D`, `CONVECTIVITY`, `ECHO_TYPE_1D`) for eccopy2d_v
  and eccopy1d. `io.read_netcdf()` reads either back into the module's
  result class, bit for bit. Needs netCDF4: `pip install "eccopy[io]"`.
- **`eccopy.products`: the 2-D composites LROSE's Ecco writes.**
  `products.composite(result, dbz=, heights=)` gives the composite echo
  type (each column's highest code, which is the ECCO-COMP priority order
  of the 3-D paper: deep, mid, shallow, elevated convective, mixed, high,
  mid, low stratiform), column-maximum convectivity, texture and
  reflectivity, and convective and stratiform tops, following
  `ConvStratFinder::_set2DFields()`: the convective top counts shallow to
  deep convection but not elevated, and eccopy3d columns below
  `min_frac_texture` coverage are missing. `products.convective_dbz()` is
  reflectivity where convective. Works on eccopy3d and eccopy2d_v results;
  `products.LROSE_NAMES` maps each field to its LROSE name.
- **Every result carries the settings that produced it**, as `result.config`:
  the EccoPy version, the module, the window, coordinate and kernel modes,
  the dtype, every parameter object and each option that changes results
  (not `n_threads` or other settings that don't). It is plain, JSON-safe
  data, and `eccopy.params.run_kwargs_from_config(result.config)` turns it
  back into keyword arguments that repeat the run exactly.
- `to_dict()`, `from_dict()`, `to_json()` and `from_json()` on
  `TextureParams`, `ClassificationParams`, `VerticalParams` and
  `WindowSpec`; `from_dict()` rejects unknown keys and still validates.
  `WindowSpec.from_string()` reads `'7 km'`, `'15min'` or `'5'` (pixels),
  and `str(window)` writes the same form.
- **`dtype=np.float32` for `eccopy1d.run()`, `eccopy2d_v.run()` and
  `eccopy3d.run()`**, as `eccopy2d_h.run()` has had since 1.1 (and for
  `refl_texture_1d()`, `class_basic()` and `class_sub_2d()`). Float outputs
  come back as float32 at half the memory; `eccopy3d`'s `echo_type` stays
  int16. The 1-D fill and every texture sum stay float64, coverage is
  decided in float64, and every threshold is compared in float64, so only
  the rounding of each stored value changes - at most about 1.6e-6 dB in
  texture and 6e-8 in convectivity. On the bundled S-Pol RHI (5 windows
  and options), disdrometer series and WRF volume (8 configurations), a
  2 x 2 tiled WRF volume, a sparse MRMS-like volume built from the bundled
  composite and synthetic GPM-DPR curtains (about 18 million classified
  points in all), one voxel changed echo type - its float64 convectivity
  was 0.4999999973, which float32 rounds to the 0.5 threshold - and no
  clump count changed. Opt-in; the default stays float64.
- **`eccopy3d.run(return_texture=False)`** converts texture into
  convectivity in place and returns `texture=None`, so one float array per
  voxel exists instead of two. Convectivity and echo types are unchanged.
  `texture_to_convectivity_linear()` takes `out=` for this.
- `eccopy3d.run()` accepts `height` as a `(Z,)` profile, used as a
  broadcast view, as `temp` already could be.
- `broadcast_temp_field(..., copy=False)` returns a read-only view.

### Changed
- **Faster `eccopy2d_v` and `eccopy1d` classification on long, sparse
  curtains, with identical results.** `class_basic()` now grows the mixed
  and convective areas one stretch of columns at a time, where stretches
  lie farther apart than any of its steps can reach (the enlarge and
  closing disks, the final dilation and half the connection line;
  `independent_stretches()`), and still decides its two whole-array
  fallbacks over every stretch together. Each area's pixels are now found
  once per labelling rather than with a pass over the whole array per area
  (`class_basic`'s rain check, `class_sub_2d`). On the synthetic DPR
  curtain `eccopy2d_v.run()` takes 0.27 s instead of 1.27 s (7,900
  footprints) and 1.04 s instead of 8.19 s (39,500 1-km columns); the
  S-Pol RHI and a Cloudnet-like day, with echo throughout, are unchanged.
  `class_basic(stretches=False)` runs every step on the whole array.
  Checked identical on the DPR curtains with five sets of sizes, the S-Pol
  RHI, a Cloudnet-like day and 100 random sparse fields.
- **The texture stage skips levels with no echo** (no value at or above
  `min_valid_dbz`), whose texture is missing everywhere anyway; each level
  is scanned once, stopping at its first valid value. Bit-identical; 2%
  faster on a 33-level volume with 19 empty levels (3.10 s to 3.04 s).
- **Faster texture for `eccopy2d_h` and `eccopy3d`, bit-identical.** The
  per-point texture walks its window twice instead of four times (gather
  with the mean and plane-fit sums, then detrend with the sum of squares);
  every sum keeps its terms and order, so all 97 captured arrays still
  match 1.1.0 exactly, in float64 and float32. About 8% faster on a
  33-level 700 × 1000 volume (3.0 s to 2.8 s).
- **`eccopy3d` labels convective clumps only inside the box that holds
  convection.** The int32 label array was the largest allocation in
  clumping; on the sparse MRMS-like case peak memory falls from 10.4 to
  9.5 bytes per voxel. Same clumps in the same order (bit-identical).
- **`eccopy3d` holds about a third of the memory, with bit-identical
  results.** float32 reflectivity is used as is (no float64 copy). Cell
  volumes for clumping are formed from the 1-D axis spacing for clump
  voxels only, with the same arithmetic as the full (Z, Y, X) spacing
  arrays 1.1 built (32 B per voxel). Clump indices are int32 (12 B per
  clump voxel instead of 24), each sub-clump is labelled within its own
  columns' bounding box, the envelope's column maximum is taken without a
  float copy of the box, the echo top is a running maximum over levels,
  and `set_echo_type_3d()`'s second pass runs one level at a time. Peak
  memory above the input, per voxel, on a dense tiled WRF volume (16
  million voxels): 92.8 B in 1.1, 26.7 B now, 18.6 B with float32 and
  14.6 B with float32 and `return_texture=False`; on a sparse MRMS-like
  volume (36 million voxels): 67.7, 22.3, 14.4 and 10.4 B. Checked bit for
  bit against frozen copies of the 1.1.0 clumping and echo-type code
  (`tests/_reference_impls/clumping_3d_v1_1_0.py`) and against 1.1.0 itself
  on the cases above.
- **Sub-clump region growing (`_grow_regions`, shared by `eccopy3d` and
  `eccopy2d_h`) runs in Numba**, visiting each cell when it is reached
  instead of sweeping the whole box with `np.roll` at every step; the same
  steps in the same order, so identical results, including ties. With
  per-label sizes from one `np.bincount`, clumping on the dense WRF volume
  drops from 3.95 s to 0.65 s.
- **Less memory in `eccopy2d_v` and `eccopy1d`, with bit-identical
  results.** float32 reflectivity is used as is, 1-D horizontal spacing
  stays a broadcast view instead of a full (Z, X) copy, the padded fill is
  built once and shifted in place, and melt and temperature profiles are
  views. `class_basic()` copies convectivity once instead of twice and no
  longer builds a full-size array for every mixed area it checks for rain
  below the melting layer. Peak memory on a synthetic DPR curtain at 1 km
  columns (7 million pixels): 110 B per pixel in 1.1, 70 B now, 54 B with
  float32.
- `texture_to_convectivity_linear()` compares texture against a nonzero
  `texture_limit_low` in float64 for float32 texture too, like every other
  threshold. Nothing changes for float64.

### Fixed
- **Disk structuring elements below radius 3 now follow MATLAB.** MATLAB's
  `strel('disk', r)` does not use its periodic-line approximation below
  r = 3; it returns the Euclidean disk (r = 1 the 3×3 plus, r = 2 a
  13-pixel 5×5 disk, r = 0 a single pixel). EccoPy returned a filled
  (2r−1) square instead (warning that it was unverified): r = 1 gave a
  single pixel, so `enlarge_mixed` or `enlarge_conv` of 1 did nothing, and
  r = 0 gave an empty element, so an enlarge of 0 removed every mixed and
  convective pixel, where MATLAB leaves the mask as is. The shapes follow
  MATLAB's strel source; the bundled MATLAB exports cover r ≥ 3 only, and
  `examples/export_disk_strels.m` with `RADII=1,2` would confirm them.
  Effect, `eccopy2d_v` on the bundled S-Pol RHI / a Cloudnet-like curtain:
  enlarge 1 changes 11.9% / 9.9% of echo pixels (convective fraction
  0.333 → 0.409 / 0.438 → 0.535), enlarge 2 changes 6.0% / 3.7%, and
  enlarge 0 now keeps the 31% / 30% convective echo it used to erase.
  Radii of 3 and more, including the default enlarge of 5 and every
  closing radius at those settings, are unchanged.
  `class_basic_isotropic` keeps its documented enlarge-0 behaviour.
- `eccopy3d.run()` documented `coords_z`/`coords_y`/`coords_x` as `(Z,)` or
  `(Z, Y, X)`, but full (Z, Y, X) coordinate arrays failed with a
  broadcasting error. Coordinates must be 1-D; anything else now raises a
  `ValueError` saying so.

## [1.1.0] - 2026-11-22

Speed and memory for the 2-D texture stage that `eccopy2d_h` and `eccopy3d`
share, prompted by running `eccopy2d_h` on every MRMS CONUS composite. No
default result changes: everything below either reproduces EccoPy 1.0.1 bit
for bit, checked against a frozen copy of the 1.0.1 code, or is opt-in. On
the full CONUS grid (3500 x 7000) at 7 % echo cover, with a prepared grid,
`kernel_mode="varying"` drops from 31 s to about 2.8 s on one core and 1.5 s
on two, and `"uniform"` from 5.3 s to 2.5 s and 1.6 s (2-core cloud VM).

### Added
- conda-forge install instructions and status badges (PyPI version,
  conda-forge version, supported Python versions, license) in `README.md`.
  EccoPy is now available as `conda install -c conda-forge eccopy`.
- **`eccopy2d_h.prepare_grid()` and `run(dbz, grid=...)`.** Everything
  `run()` derives from the coordinates - the spacing, the texture radius and
  the texture windows - depends only on the grid, so a caller classifying a
  stream of frames on one grid (an operational mosaic, a fixed radar's
  Cartesian grid) can resolve it once and pass it to every call.
  `run(dbz, grid=prepare_grid(...))` returns exactly what `run()` returns
  for the same arguments. To make that unambiguous, `coords_y`, `coords_x`,
  `window`, `coord_mode` and `kernel_mode` now default to `None`, meaning
  the same defaults as before; passing any of them together with `grid=`
  raises instead of being silently ignored.
- **`dtype=np.float32` for `eccopy2d_h.run()`** (and for `refl_texture_2d()`
  and `assign_echo_type_2d()`): echo type, convectivity, texture and
  coverage come back as float32, at half the memory. Texture is still
  accumulated in float64, coverage stays float64 until the end, and every
  threshold is applied in float64, so only the rounding of each stored value
  changes - at most about 1e-6 dB in texture and 6e-8 in convectivity. On
  the bundled composite, a CONUS-size grid at 1, 7 and 14 % echo cover in
  both kernel modes, and every level of the bundled WRF volume at three
  window sizes (about 15 million echo points), no echo type and no clump
  count changed. Opt-in; the default stays float64.
- **`latlon_grid_spacing(lat, lon)`**: the N-S and E-W spacing of a regular
  lat/lon grid from its 1-D coordinates, as read-only broadcast views. The
  same haversine distances `latlon_to_xy_spacing()` gives on the meshgrid
  (along its first column), for a few kB instead of about 400 MB on the
  CONUS grid.

### Changed
- **`kernel_mode="varying"` builds each distinct texture window once.** 1.0
  rebuilt the window at every grid point. On a regular lat/lon grid the
  window depends only on latitude - the full MRMS CONUS grid needs 23
  distinct windows at 7 km - so the same few windows were rebuilt tens of
  millions of times. Rows now share a window wherever the row's spacing
  admits only one, which is every row of a lat/lon grid; a row whose
  spacing changes the window along the row keeps the per-point rebuild, so
  grids that are not lat/lon fall back automatically. Both kernel modes now
  run through the same cores (`"uniform"` is the one-window case). Results
  are bit-for-bit identical to 1.0 in both modes, checked against a frozen
  copy of the 1.0.1 code on random grids, the bundled datasets and a
  CONUS-size grid. On that grid at 7 % echo cover, `"varying"` drops from
  31 s to about 6 s, the cost of `"uniform"`.
- **`n_threads` splits rows across threads, not height levels**, and the
  texture cores release the GIL while they run. `eccopy2d_h`, which has
  one level, now uses every thread; before, its `n_threads` was accepted
  but ignored. Results are identical at any thread count.
- **Less memory in `eccopy2d_h` and the shared texture stage, with
  bit-identical results.** float32 reflectivity is used as is rather than
  copied to float64 (each value is promoted exactly where it is read).
  Values below `min_valid_dbz` are skipped inside the texture cores instead
  of in a NaN-masked copy of the input, and the column maximum is no longer
  copied to replace NaN with -9999. Spacing built from 1-D coordinates is a
  broadcast view rather than a full-size copy, in `eccopy3d` too.
  Convectivity is built in one array, and clump area is formed one bounding
  box at a time. On the CONUS grid, peak memory above the input drops from
  about 1.4 GB to 0.8 GB (0.5 GB with `dtype=np.float32`).
- **Coverage (`fraction_active`) is counted from per-row prefix sums, and
  rows whose window reaches no echo are skipped.** A circular window is a
  stack of contiguous row runs, so its count takes two reads per run (13
  for a 7 km window) instead of one per cell (150-220), and gives the same
  integer. On the CONUS grid coverage drops from 2.7 s to 0.5 s. Results are
  bit-for-bit unchanged.

### Fixed
- **`eccopy3d`'s `n_threads` had almost no effect.** Its per-level threads
  all waited on the GIL, which the Numba texture cores held: two threads
  ran about 13 % faster than one. Threads now run in parallel.

## [1.0.1] - 2026-08-07

Documentation and packaging metadata only. No code changes; EccoPy 1.0.1
behaves identically to 1.0.0.

### Changed
- **`authors` is now Ian Christian Cornejo <ian.cornejo@colostate.edu>.**
  1.0.0 shipped `NCAR-EOL <romatschke@ucar.edu>`, which PyPI renders under
  Credits as the package author and which is no longer a current address.
  EccoPy is an implementation of the ECCO algorithm, not the algorithm
  itself; M. J. Dixon and U. Romatschke are credited through the two paper
  references and the acknowledgements, matching `CITATION.cff`. The
  redundant `maintainers` entry is removed.

### Fixed
- **README links now absolute.** `CONTRIBUTING.md`, `CHANGELOG.md`,
  `LICENSE` and `notebooks/data/README.md` were relative, so they resolved
  against `pypi.org/project/eccopy/` and 404'd on the PyPI page.
- **The workflow diagram now renders on PyPI.** It was a Mermaid code
  block, which GitHub renders but PyPI displays as raw source. Replaced
  with `docs/workflow.svg`, referenced by absolute URL so it renders in
  both places.
- `conda-recipe/meta.yaml` pinned `setuptools >=68` in its host section
  while `pyproject.toml`'s build-system requires `>=77` for PEP 639 SPDX
  license expressions. Because the recipe builds with
  `--no-build-isolation`, a conda build could resolve a setuptools too old
  to parse the license field.

### Added
- Zenodo DOI badge and citation details in `README.md` and
  `CITATION.cff`. The concept DOI (10.5281/zenodo.21840860) resolves to
  the latest release; the v1.0.0 version DOI is 10.5281/zenodo.21840861.

## [1.0.0] - 2026-08-07

First stable release. The public API is now covered by semantic
versioning: breaking changes require a major version bump.

The entries below cover everything since 0.1.0. In summary: three
silently-inert parameters were made functional, several dead or duplicated
ones removed, a stats bug that miscounted every 3-D result was fixed, the
four plotting modules were dropped in favour of the colormaps users
actually need, and the documentation, notebooks and examples were rebuilt
around real bundled data.

### Added
- **`eccopy/tests/test_notebooks.py`** — structural checks on the committed
  notebooks: no error outputs, well-formed markdown tables, no cell that
  calls `print()`/`plt.show()` without output, and one notebook per module.
  These catch rendering faults that are otherwise invisible until someone
  opens the file on GitHub. Skipped when `notebooks/` is absent.
- **`notebooks/eccopy1d_workflow.ipynb`** — full walkthrough of the 1-D
  pipeline on the bundled disdrometer record: deriving reflectivity from a
  drop-size distribution, unit-typed time windows, wind-advected distance
  coordinates via `time_to_distance_km()`, `min_convective_length`, and a
  sweep helper. Completes one notebook per module; the synthetic-data
  notebooks under `notebooks/workflow_examples/` are removed, and
  `notebooks/README.md` indexes the four that replace them.
- **`eccopy.time_to_distance_km`** is now exported from `eccopy` and
  `eccopy.core`, alongside `haversine_distance`, `latlon_to_xy_spacing`
  and `resolve_spacing`. It was public, tested, and recommended by
  `eccopy1d`'s own docstring, but reachable only as
  `eccopy.core.coords.time_to_distance_km`.
- **`notebooks/eccopy2d_h_workflow.ipynb`** — full walkthrough of the 2-D-H
  pipeline on the bundled MRMS composite: lat/lon to physical spacing via
  `latlon_to_xy_spacing()`, the `kernel_mode` comparison (this is the one
  bundled dataset with genuinely non-uniform spacing), 2-D clumping, and a
  sweep helper reporting clump count alongside echo-type change.
- **`notebooks/eccopy3d_workflow.ipynb`** — full walkthrough of the 3-D
  pipeline on the bundled WRF volume: clump-based sub-typing, the int16
  sentinel convention, every parameter the 3-D path consumes with a
  measured sensitivity tier, and a sweep helper that reports clump count
  alongside echo-type change.
- **`notebooks/eccopy2d_v_workflow.ipynb`** — full walkthrough of the
  2-D-V pipeline on the bundled S-Pol RHI: every intermediate array, every
  tunable parameter with its direction, mechanism and a measured
  sensitivity tier, statistics, and a reusable parameter-sweep helper.
  Replaces the synthetic-data notebook under `workflow_examples/`.
- **Sample datasets** under `notebooks/data/` (4.5 MB total), one per
  module, with `make_sample_data.py` documenting provenance and subset
  selection and a `README.md` carrying attribution. Committed to the
  repository but excluded from the built wheel and sdist.
- **`eccopy.__version__`**, single-sourced from `eccopy/__init__.py`.
  `pyproject.toml` now declares `dynamic = ["version"]` and reads the
  attribute, so the version is defined in exactly one place.
- **`eccopy.core.disk`**: pure-Python generation of MATLAB
  `strel('disk', r)` neighborhoods and their `getsequence()`
  decompositions (the default `n=4` periodic-line octagon, Adams 1993),
  for **any** radius. Validated bit-exact against the MATLAB-exported
  ground truth (`tests/test_disk_generator.py`, 84 cases). An `n=0`
  Euclidean-disk option is exposed for callers who explicitly want it.

- **Redundant and unimplemented parameter fields**, found in a
  pre-release audit of every file:
  - `TextureParams.window_1d`, `TextureParams.texture_radius` and
    `TextureParams.upper_lim_dbz` - the first two superseded by the
    `window` argument every `run()` takes, the third having no
    ConvStratFinder counterpart and being superseded by
    `texture_limit_high`.
  - `ClassificationParams.strat_mixed` and `.mixed_conv`, which shadowed
    `max_convectivity_for_stratiform` and
    `min_convectivity_for_convective` with identical defaults while being
    read by nothing.
  - `texture_to_convectivity_piecewise()`, uncalled and made fully
    redundant by `texture_to_convectivity_linear()`'s new `lower_lim`.
    The coverage condition it additionally applied is already applied
    upstream by `refl_texture_2d()`.
  - `col_max_convectivity()` in `eccopy3d.clumping`, uncalled and
    unexported.
  - The unused `param_name` argument of `resolve_enlarge_radius_px()`,
    plus five unused imports.

### Removed
- **`VerticalParams.min_valid_dbz`.** It was read by no code and shadowed
  `TextureParams.min_valid_dbz`, which is the live parameter the 3-D path
  actually consumes -- so setting it looked correct and did nothing. The
  reflectivity floor now has exactly one home.
- **The four `plot.py` modules and their `plot_result()` functions**
  (`eccopy1d`, `eccopy2d_h`, `eccopy2d_v`, `eccopy3d`), plus
  `tests/test_plot_result.py`. Every EccoPy output has the same shape as
  the reflectivity input, so any code that can plot the input can plot the
  result; the four modules were 400 lines of near-duplicate layout opinion
  (38-53% pairwise line similarity) that had to be fixed four times over
  whenever anything changed. `eccopy.core.colormaps` is **retained** --
  the echo-type code/colour/label mapping and the threshold-aligned
  convectivity colormap are the parts with real value. The workflow
  notebooks now serve as the plotting reference.
- **`topo` / `topo_km` from the 3-D path** (`eccopy3d.run()`,
  `find_clumps_3d()`, `set_echo_type_3d()`). It performed a literal
  `height_km - topo_km` AGL subtraction with no analog in
  `ConvStratFinder`, which handles terrain solely via `terrainHt` by
  *raising the shallow/deep threshold boundaries* — already implemented
  as `terrain_ht_km`. The 3-D path therefore carried two terrain
  mechanisms where the reference has one, the extra being an
  unvalidated carry-over from the 2-D `f_classSub.m` port and unexercised
  by any validation case. **Breaking:** `eccopy3d.run(..., topo=...)` now
  raises `TypeError`; use `terrain_ht=` instead. `topo` is unchanged in
  `eccopy2d_v`, where it is faithful to `f_classSub.m`.
- **`eccopy.core.fill` / `fill_regions_closest_pixel()`** — a port of
  `f_fillRegionsClosestPixel.m`, which belongs to ECCO-V's *velocity*
  texture path. It had no callers inside EccoPy and no test coverage.
- **`vel_cmap()` / `_VEL_COLORS`** (`eccopy.core.colormaps`) — HCR
  velocity colormap (port of `velCols.m`), unused by any EccoPy
  classification or plotting path.
- **`scikit-learn` runtime dependency**, which existed solely to supply
  `KDTree` to `fill_regions_closest_pixel()`.
- Duplicate `strel('disk', r)` fixtures under `examples/disk_strels/`
  (byte-identical to the copies under `eccopy/core/data/disk_strels/`,
  plus a `disk.zip` holding a third copy). The MATLAB export scripts are
  retained as the provenance record and now default to writing into
  `eccopy/core/data/disk_strels/`.

### Fixed
- **`examples/example_2d_v.py` was broken**, passing a `vert_params`
  argument removed from `eccopy2d_v.run()`, and nothing exercised it.
  `tests/test_examples.py` now checks every keyword each example passes to
  a `run()` against that module's real signature, and runs each script
  end to end under the `slow` marker.
- **`conda-recipe/meta.yaml` still required `scikit-learn`**, removed as a
  dependency in this release, and pointed its `home`/`doc_url`/`dev_url` at
  a non-existent repository. The recipe-maintainers placeholder is also
  filled in.
- **A malformed row in the 3-D notebook's sub-typing table.** One row was
  missing its Mechanism cell, and GitHub-flavoured markdown rejects an
  entire table when any row's column count differs from the header -- so
  the whole block rendered as a run-on paragraph on GitHub while the two
  tables above it in the same cell rendered normally.
- **The 1-D notebook's echo-type strip rendered as an empty axis.** A
  single-row `pcolormesh` gives matplotlib no way to infer cell height;
  replaced with `imshow` and an explicit extent.
- **`draw_window_ring()` drew a wildly oversized footprint on
  latitude/longitude panels.** It placed a circle of radius `radius_km`
  directly in axis units, so a 7 km window on a degree-based axis was drawn
  as a 7 *degree* circle -- roughly a hundredfold overstatement, and
  plausible enough to pass a glance. A `coord_units` argument now selects
  between `"km"` (unchanged, still a circle) and `"degrees"`, which draws
  the physically correct ellipse sized from the ring centre's latitude
  using the same earth radius as `core.coords`. An unrecognised value
  raises rather than guessing.
- **`eccopy.stats` miscounted every `eccopy3d` result.** The validity test
  was `~np.isnan(echo_type)`, but `eccopy3d` returns `int16` with
  `CATEGORY_MISSING` (0) as its no-echo sentinel rather than NaN, so every
  sentinel voxel counted as valid. `n_valid` came back as the full array
  size and all three category fractions were divided by that inflated
  denominator -- on the bundled WRF volume, convective coverage was
  reported as 21.5% instead of 33.8%, and the three fractions summed to
  0.64 rather than 1.0. Affected `echo_type_fractions()`,
  `convective_percentage()`, `stratiform_percentage()`,
  `mixed_percentage()`, `codes_for_category()`'s basic/sub auto-detection,
  and `summarize()`. Float/NaN results from the other three modules were
  never affected and their numbers are unchanged.
- **`VerticalParams.vert_levels_type` was a silent no-op.** It was
  declared, typed and documented, but read by no code: the height-vs-
  temperature choice was made implicitly by which array the caller
  supplied, so `vert_levels_type="by_temp"` did nothing whenever a
  `height` field was also passed. It is now authoritative --
  `"by_temp"` assigns vertical levels from temperature and emits a
  `UserWarning` stating that the supplied `height` is not used for that
  purpose, and raises `ValueError` if no `temp` field is given. Passing
  `temp` alone under the default `"by_height"` still falls through to
  temperature silently, since that is an unambiguous request rather than
  a mistake. Default-parameter output is byte-identical to the previous
  release.
- `pyproject.toml` `Repository` URL and the `CHANGELOG` release link
  pointed at upstream/placeholder repositories rather than EccoPy's own.
- `CONTRIBUTING.md` quoted a stale test count.
- `.gitignore` did not cover `build/`, `dist/`, `*.egg-info/`,
  `.pytest_cache/` or coverage output, so a local `python -m build` or
  `pytest --cov` left artefacts staged for commit.
- `build` added to the `dev` extra: `test_packaging.py` `importorskip`s
  it, so a documented dev install previously skipped the wheel-build
  check and reported a lower test count than a full run.

- **`examples/` rewritten** to mirror the workflow notebooks: each script
  now runs on the real bundled data, spells out every parameter that
  module consumes with its default, prints the intermediates and
  statistics, and optionally writes a figure with `--outdir`. Adds
  `examples/README.md`.

### Changed
- **`texture_limit_low`, `use_dbz_col_max` and `dbz_for_echo_tops` are now
  implemented.** All three were declared and documented but read by no
  code. `texture_limit_low` scales convectivity across
  `[low, high]` and makes sub-low texture missing rather than zero, per
  `ConvStratFinder::_computeConvectivity()`. `use_dbz_col_max` computes
  texture once from the column-maximum reflectivity and copies it to every
  level. `dbz_for_echo_tops` populates a new `Result3D.echo_top_km` field -
  an echo top derived from reflectivity, distinct from
  `stats.echo_top_height()`, which works from the classification. Each is
  inert at its default, and output with default parameters is
  byte-identical to the previous release in all four modules.
- **README rewritten** for v1.0: 693 lines to 351. Adds full citations for
  both algorithm papers, a Mermaid diagram of the texture ->
  convectivity -> classification chain, a per-module parameter matrix with
  defaults, and an acknowledgements section. Drops the validation-status
  section and the per-module quick starts, which the workflow notebooks
  now cover.
- **Comment and docstring rewrite, part 3 of 3** (`params/`, `stats/`,
  and the test suite), completing the pass. Comments across the package
  now describe behaviour and name their upstream counterpart rather than
  recording development history. Regression tests keep their description
  of the behaviour they pin, since that is the point of the test, but
  drop the temporal framing.
- **Comment and docstring rewrite, part 2 of 3** (`eccopy/core/`).
  `classification.py` drops from 1244 to 1027 lines and `texture.py` from
  1426 to 1397, with no functional change; the validation-history and
  open-item narrative in their module docstrings is replaced by
  descriptions of the conventions the code actually relies on -
  `border_value=1` on erosion, `_sequential_close()` over
  `binary_closing()`, and MATLAB's octagonal disk over a Euclidean one.
- **Comment and docstring rewrite, part 1 of 3** (the four module
  packages, plus a repository-wide typographic pass). Comments now
  describe what the code does and name the upstream function it
  corresponds to, rather than recording the history of how it came to be
  written. Each module header lists its upstream analogues once, with the
  source commit pinned (`lrose-ecco @ ad85c56`, `lrose-core @ b29264bf`),
  so individual references stay short and do not go stale. Em- and
  en-dashes are normalised to ASCII hyphens throughout (176 occurrences).
  No functional change; all tests pass unmodified.
- **`VerticalParams.min_valid_height` / `max_valid_height` are now
  implemented.** Both were declared but read by no code. Levels whose
  height falls outside the band are treated as missing *before* texture is
  computed, so excluded data cannot leak back in through the texture
  kernel -- matching ConvStratFinder, and verified equal to pre-masking the
  input by hand. The band is applied against the `height` field when one is
  supplied, otherwise `coords_z`. The defaults (0 to 25 km) span any
  realistic radar or model grid, so default-parameter output is
  byte-identical to the previous release.
- **`ClassificationParams.surf_alt_lim` now defaults to `0.0` m** (was
  `200.0`), so no near-surface adjustment is applied unless a caller asks
  for one. `class_sub_2d()`'s own default changes to match. The parameter
  sets the near-surface convective test at `echo base < 500 m +
  surf_alt_lim`, so convection based between 500 m and 700 m AGL now
  classifies as elevated (32) rather than surface-based; outside that band
  nothing changes, and the bundled S-Pol case is unaffected.
- **`min_valid_dbz` is now honoured by `eccopy1d` and `eccopy2d_v`.** It
  was declared in `TextureParams` and consumed by `eccopy2d_h`/`eccopy3d`,
  but `refl_texture_1d()` had no such parameter, so setting it silently
  did nothing on the 1-D and 2-D-V paths. Both 1-D texture entry points
  now accept and apply it.

  Its default changes from `0.0` to `None`, meaning "use the calling
  module's reference default", resolved by
  `TextureParams.resolve_min_valid_dbz()`:

  | Module | `None` resolves to | Provenance |
  |---|---|---|
  | `eccopy2d_h`, `eccopy3d` | `0.0` | `ConvStratFinder::computeEchoType()` prefilter |
  | `eccopy1d`, `eccopy2d_v` | no gating | `f_reflTexture.m` has no prefilter |

  An explicitly-set value is honoured by all four modules. Output with
  default parameters is byte-identical to the previous release in every
  module. Gating the 2-D-V path at 0 dBZ moves its output by roughly 13%,
  which is why the default must not do so: that module agrees with real
  MATLAB ECCO-V output at 99.4-100% without gating.
- **`min_overlap_for_convective_clumps` now raises `NotImplementedError`
  for any value other than 1.** The parameter was declared and documented
  but never read by any code, so a non-default value silently did nothing.
  EccoPy's `scipy.ndimage.label` clumping reproduces TITAN/LROSE interval
  clumping only at `min_overlap=1`, where the two are exactly equivalent.
  The name is retained for TDRP correspondence; validation lives in a new
  `ClassificationParams.__post_init__`.
- **`enlarge_mixed`/`enlarge_conv` are no longer limited to pre-exported
  radii.** `_disk()` / `_load_decomp()` generate the strel and closing
  decomposition on demand via `eccopy.core.disk` (using a bundled `.mat`
  as a byte-identical override when present), so previously-unusable
  values like `enlarge_conv=15` now work instead of raising
  `FileNotFoundError`. Results for the previously-validated radii `{3, 5}`
  are byte-identical.
- **`resolve_enlarge_radius_px()`** now resolves to the exact rounded
  pixel radius (no snapping to a bundled set, no mismatch warning), since
  any radius is generatable.
- The bundled `disk_strel`/`disk_decomp` `.mat` files are demoted from a
  runtime dependency to optional bit-exact regression fixtures.

## [0.1.0] — v0.1 pre-release

First public pre-release. Four data-agnostic, array-in/array-out
classification modules (`eccopy1d`, `eccopy2d_v`, `eccopy2d_h`,
`eccopy3d`), plus supporting statistics, plotting, and debugging
utilities.

### Fixed
- **`plot_result()` rendered nothing in notebooks / interactive sessions.**
  All four modules' `plot_result()` forced `matplotlib.use("Agg")` and
  then closed the figure unconditionally, so a cell would execute without
  error but display no figure (only code that plotted inline outside
  `plot_result` showed up). `plot_result()` no longer switches the global
  backend, and now closes the figure only when writing to `outfile`;
  interactive calls (no `outfile`, `show=False`) return an open figure
  that renders inline. Regression-tested in `test_plot_result.py`. The
  workflow-example notebooks have been re-executed, so their stored
  figures now include the previously-missing texture/convectivity/echo-type
  panels.

### Added
- **Intermediate/debug field outputs**: `run(..., return_intermediates=True)`
  on all four modules, exposing `fitted_dbz`/`detrended_dbz` (the
  per-point values computed just before texture) and, for `eccopy2d_v`,
  `echo_basic` (classification before sub-classification). Fast (same
  Numba core) for `eccopy1d`/`eccopy2d_v`; a slower explicit
  plain-Python path for `eccopy2d_h`/`eccopy3d` (the latter requires an
  explicit `levels=[...]` list).
- **`eccopy.stats` subpackage**: generic, data-agnostic statistics —
  `convective_percentage`, `stratiform_percentage`, `mixed_percentage`,
  `n_clumps`, `clump_sizes`, `convective_depth`,
  `convective_top_height`, `convective_base_height`, `summarize()` — all
  operating on any module's `echo_type` output.
- **`convectivity_cmap()`/`convectivity_norm()`**: a colormap for the
  0-1 convectivity field that ramps continuously within each class
  (dark→light blue, dark→light teal, light→dark red) but breaks hard at
  the strat/mixed and mixed/conv thresholds, so a convectivity panel can
  be read for class directly. Breaks default to 0.4/0.5 and are
  overridable via `convectivity_cmap(strat_mixed, mixed_conv)` for
  non-default `ClassificationParams`; they are positioned to match the
  classifier's inclusive-upper comparison, so color and `echo_type`
  never disagree at a threshold. The existing basic/sub-classification
  colormaps remain coincident for their shared categories; that
  invariant is regression-tested.
- **Texture-window footprint overlay**: `core.colormaps.draw_window_ring()`,
  plus a `show_window=True` (default) option on the `eccopy2d_h` and
  `eccopy3d` `plot_result()` functions, drawing the texture
  neighbourhood as a dashed circle at each plan-view panel's centre so
  users can see the window size relative to their features. Both
  `Result2DH` and `Result3D` now carry a `texture_radius` field (km, the
  physical radius actually used) that the overlay reads; it is None only
  for a bare-pixel window on a unit-agnostic grid, in which case the ring
  is silently skipped.
- **`eccopy1d.plot.plot_result()`**: brings EccoPy-1D to parity with
  the other three modules' plotting helpers.
- **Workflow example notebooks** (`notebooks/workflow_examples/`): one
  self-contained, synthetic-data notebook per module covering every
  parameter option and plotting with EccoPy's colormaps.
- Packaging: `LICENSE`, `.gitignore`, `MANIFEST.in`, GitHub Actions CI
  (`test` across Python 3.10-3.12 / Linux/macOS/Windows, plus a
  `packaging` job), `CONTRIBUTING.md`, this changelog, and a
  `conda-recipe/meta.yaml`.

### Fixed
- **Packaging bug**: the `.mat` disk-strel/disk-decomp reference data
  files (required at runtime by `class_basic()`/`class_basic_isotropic()`
  whenever `enlarge_conv`/`enlarge_mixed` load a strel) were silently
  missing from built wheels/sdists — no `package-data` configuration
  existed. Anyone installing EccoPy via `pip install eccopy` rather than
  running from the source tree would have hit a runtime `FileNotFoundError`.
  Fixed via `[tool.setuptools.package-data]` in `pyproject.toml`; a
  regression test (`test_packaging.py`) now builds a real wheel/sdist
  and confirms the files are present.
- **Hard matplotlib dependency**: `import eccopy` transitively required
  `matplotlib` even though it's declared as an optional `[plot]` extra,
  because `eccopy/core/__init__.py` imported colormap functions eagerly.
  Fixed by resolving those names lazily via `__getattr__` (PEP 562);
  `import eccopy` and all classification work no longer require
  matplotlib at all.

### Known limitations (see README "Validation status" for full detail)
- `eccopy1d` / `eccopy2d_h`: not yet validated against real reference
  output (only share code paths with validated modules).
- `eccopy3d`: `min_overlap_for_convective_clumps > 1` is unimplemented
  and rejected at construction time.
- `stats.n_clumps()` labels connectivity on the *final* `echo_type`
  array and will not numerically match `Result3D.n_clumps` (computed
  earlier, on convectivity, by the dual-threshold clumping algorithm).

[0.1.0]: https://github.com/iancornejo/EccoPy/releases/tag/v0.1.0
[1.0.0]: https://github.com/iancornejo/EccoPy/releases/tag/v1.0.0
[1.0.1]: https://github.com/iancornejo/EccoPy/releases/tag/v1.0.1
