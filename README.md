# EccoPy

[![PyPI](https://img.shields.io/pypi/v/eccopy.svg)](https://pypi.org/project/eccopy/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/eccopy.svg)](https://anaconda.org/conda-forge/eccopy)
[![Python versions](https://img.shields.io/pypi/pyversions/eccopy.svg)](https://pypi.org/project/eccopy/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://github.com/iancornejo/EccoPy/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21840860.svg)](https://doi.org/10.5281/zenodo.21840860)

Data-agnostic Python implementation of **ECCO** (Echo Classification from
COnvectivity), which separates convective from stratiform radar echo.

EccoPy operates purely on NumPy arrays. It never reads or writes files and
makes no assumption about coordinate system, file format, or radar type: you
supply reflectivity plus coordinate or spacing arrays, and get back
classification arrays of the same shape.

Documentation, with the API reference: <https://iancornejo.github.io/EccoPy/>

```python
from eccopy import eccopy3d
from eccopy.params import WindowSpec

result = eccopy3d.run(dbz, coords_z=z_km, coords_y=y_km, coords_x=x_km,
                      height=height_km, temp=temp_c,
                      window=WindowSpec((7, "km")))

result.echo_type      # classification codes, same shape as dbz
result.convectivity   # 0-1 continuous score
result.texture        # reflectivity variability
```

## Algorithm references

Dixon, M. J., and U. Romatschke, 2022: *Three-Dimensional
Convective-Stratiform Echo-Type Classification and Convectivity Retrieval
from Radar Reflectivity.* J. Atmos. Oceanic Technol., **39**, 11.
[doi:10.1175/JTECH-D-22-0018.1](https://doi.org/10.1175/JTECH-D-22-0018.1)

Romatschke, U., and M. J. Dixon, 2022: *Vertically Resolved
Convective-Stratiform Echo-Type Identification and Convectivity Retrieval
for Vertically Pointing Radars.* J. Atmos. Oceanic Technol., **39**, 11,
1705-1716.
[doi:10.1175/JTECH-D-22-0019.1](https://doi.org/10.1175/JTECH-D-22-0019.1)

Reference implementations, which EccoPy ports:
[NCAR/lrose-ecco](https://github.com/NCAR/lrose-ecco) (MATLAB ECCO-V) and
[NCAR/lrose-core](https://github.com/NCAR/lrose-core) (C++ ConvStratFinder).

## Installation

```bash
conda install -c conda-forge eccopy
```

or

```bash
pip install eccopy
pip install "eccopy[plot]"   # adds matplotlib for eccopy.core.colormaps
```

Requires Python 3.10+, NumPy, SciPy and Numba. `eccopy.core.colormaps`
additionally needs matplotlib, which the `[plot]` extra installs; with conda,
`conda install -c conda-forge matplotlib-base`.

## The workflow

Every module runs the same three stages.

![reflectivity to texture to convectivity to echo type](https://raw.githubusercontent.com/iancornejo/EccoPy/main/docs/workflow.svg)

**Texture** measures how much reflectivity varies within a window, after a
local linear trend is removed. Convection is spatially rough; stratiform
precipitation is smooth. Removing the trend stops a broad, uniform gradient
from registering as roughness.

**Convectivity** rescales texture onto 0-1 by dividing by
`texture_limit_high` and clipping. With the default of 30, a texture of 15
gives exactly 0.5. An error of *e* in texture therefore produces an error of
*e*/30 in convectivity.

**Echo type** thresholds convectivity into stratiform, mixed and convective,
then cleans the result up - by morphological closing in the 1-D and 2-D-V
paths, by dual-threshold clumping in 2-D-H and 3-D. Where the necessary
fields are available, categories are further split by sub-type.

## The four modules

| Module | Input shape | For |
|---|---|---|
| `eccopy1d` | `(N,)` | A single ordered sequence: a disdrometer or profiler time series, one radar ray, a transect through a grid. |
| `eccopy2d_v` | `(Z, X)` | A vertical cross-section: an RHI, a gridded cross-section, a column-versus-time curtain. |
| `eccopy2d_h` | `(Y, X)` | A horizontal field: a composite reflectivity mosaic, a single CAPPI level. |
| `eccopy3d` | `(Z, Y, X)` | A full Cartesian volume. |

They share the texture and convectivity stages and differ in how
classification is finished:

- **`eccopy1d` and `eccopy2d_v`** follow the MATLAB ECCO-V path. Texture
  slides along one axis, and the classification is cleaned with
  morphological closing. `eccopy2d_v` sub-classifies from the melting layer
  and temperature when `height`, `melt` and `temp` are supplied together.
- **`eccopy2d_h` and `eccopy3d`** follow the C++ ConvStratFinder path.
  Texture uses a 2-D radial kernel, and contiguous convective regions become
  *clumps* that are split by a secondary threshold. `eccopy3d` sub-classifies
  each clump from its own geometry - how tall it is, and what fraction sits
  above the shallow and deep boundaries.

### Echo type codes

Basic, returned when the fields needed for sub-classification are absent:

```
1 Stratiform    2 Mixed    3 Convective
```

Sub-classified, from `eccopy2d_v` and `eccopy3d`:

```
14 Stratiform Low       16 Stratiform Mid       18 Stratiform High
25 Mixed
32 Convective Elevated  34 Convective Shallow
36 Convective Mid       38 Convective Deep
30 Convective, no sub-type (eccopy2d_v with `elevation` and `first_gate`:
   cut off by the radar, so its vertical extent is not observed)
```

Codes are non-contiguous because they come from the reference
implementations. `eccopy.core.colormaps.remap_echo_type()` converts them to
contiguous indices for plotting.

`eccopy3d` returns `int16` with `0` marking no echo; the other three return
float arrays using `NaN`. Mask 3-D output with
`np.isin(echo_type, CLASSES)`, not `np.isfinite()`.

## Coordinates and windows

Coordinates may be positions or per-point spacings, in kilometres, and may be
1-D per axis or full 2-D/3-D fields. `coord_mode` controls the
interpretation: `"auto"` (default), `"position"`, or `"spacing"`.

`WindowSpec` sizes the texture window in physical units, resolved against the
spacing you supplied:

```python
WindowSpec((7, "km"))    # 7 km radius
WindowSpec((15, "min"))  # 15-minute radius; coords in seconds
WindowSpec(28)           # 28 samples, regardless of spacing
```

For geographic grids, `latlon_to_xy_spacing()` converts 2-D latitude and
longitude fields to north-south and east-west spacings. For a regular lat/lon
grid, `latlon_grid_spacing()` gives the same spacings from 1-D latitude and
longitude, as views that take almost no memory. `time_to_distance_km()`
converts a time axis to wind-advected distance.

### `kernel_mode`

On a grid whose spacing is not uniform - a lat/lon mesh, or range gates that
change with elevation angle - a fixed physical window covers different
numbers of cells in different places. `kernel_mode` decides how that is
handled:

- **`"uniform"`** (default) resolves one kernel from the domain's median
  spacing and applies it everywhere. This is what the reference
  implementations do: `f_reflTexture.m` takes a single scalar `pixRad`, and
  ConvStratFinder builds one kernel for the grid.
- **`"varying"`** resolves the kernel separately at each point from that
  point's local spacing.

The two are identical on evenly spaced grids. On a non-uniform grid they
differ, and neither is a ground truth for the other - `"uniform"` reproduces
the reference, `"varying"` is arguably closer to the physical intent. Treat
any comparison between them as a sensitivity study.

In `eccopy2d_h` and `eccopy3d`, `"varying"` builds each distinct window once
and reuses it. On a regular lat/lon grid the window depends only on latitude
(the full MRMS CONUS grid needs 23 windows at 7 km), so `"varying"` costs
about what `"uniform"` does. Where spacing also varies along x, the window is
rebuilt at every point, as EccoPy 1.0 did everywhere, which is much slower.
The results are the same either way.

### Fixed grids

For a stream of frames on one grid, resolve the grid once with
`prepare_grid()` and pass it to every call:

```python
from eccopy import eccopy2d_h

grid = eccopy2d_h.prepare_grid(dy_km, dx_km, coord_mode="spacing",
                               window=WindowSpec((7, "km")),
                               kernel_mode="varying")
for dbz in frames:
    result = eccopy2d_h.run(dbz, grid=grid)
```

`run(dbz, grid=grid)` returns exactly what `run()` returns when given the
same coordinates and settings directly; the grid saves resolving them again
on every call.

## Parameters

Defaults come from the reference implementations. Columns mark which modules
read each parameter.

### `TextureParams`

| Parameter | Default | 1D | 2D-V | 2D-H | 3D |
|---|---|:-:|:-:|:-:|:-:|
| `dbz_base` | `0.0` | X | X | X | X |
| `texture_limit_high` | `30.0` | X | X | X | X |
| `min_valid_dbz` | `None` | X | X | X | X |
| `min_frac_texture` | `0.25` | (X) | (X) | X | X |
| `min_frac_fit` | `0.67` | (X) | (X) | X | X |
| `texture_limit_low` | `0.0` | X | X | X | X |
| `use_dbz_col_max` | `False` | | | | X |
| `dbz_for_echo_tops` | `18.0` | | | | X |
| `vel_base` | `-20.0` | | X | | |
| `vel_texture_limit_high` | `5.0` | | X | | |
| `fill` | `"linear"` | X | X | | |
| `edges` | `None` | X | X | X | X |

Convectivity is scaled across `[texture_limit_low, texture_limit_high]`;
texture below the low limit gives missing convectivity rather than zero.
`use_dbz_col_max` computes texture once from column-maximum reflectivity
and copies it to every level. `dbz_for_echo_tops` sets the reflectivity
threshold defining `Result3D.echo_top_km`. The two velocity parameters apply
only when `eccopy2d_v.run()` is given radial velocity (`vel=`): as in ECCO-V
for Doppler vertically pointing radars, convectivity is then
(TDBZ / `texture_limit_high`) × (TVEL / `vel_texture_limit_high`), capped at
1, and reflectivity-only where velocity texture is missing. The paper scales
TDBZ by 12 dBZ when velocity is used.

`fill` decides how `eccopy1d` and `eccopy2d_v` treat missing values
before texture: `"linear"` (default) is `f_reflTexture.m`'s fill, straight
lines across gaps with the end values carried outward; `"nearest"` is the
ECCO-V paper's text, the closest valid value (the earlier on a tie); and
`"none"` fills nothing, so each window uses only its valid points, with
`min_frac_texture` and `min_frac_fit` (the (X) above) as in `eccopy2d_h`
and `eccopy3d`. Texture away from gaps and the array's ends is identical in
all three.

`edges` decides what happens at the domain's edges. `None` keeps each
module's reference behaviour: `eccopy1d` and `eccopy2d_v` carry the end
values outward (`f_reflTexture.m`), and `eccopy2d_h` and `eccopy3d` leave a
border half a window wide without texture, and so without a class
(ConvStratFinder). `"missing"` treats the edge like any edge of echo, so a
point there gets texture when enough of its window holds data
(`min_frac_texture`, `min_frac_fit`), which matters for narrow swaths: a
9-km swath at 1 km has no texture at all with a 7-km window otherwise.

`min_valid_dbz` nulls reflectivity below the threshold before texture is
computed. `None` means "use this module's reference default": `0.0` for
`eccopy2d_h` and `eccopy3d`, matching ConvStratFinder's prefilter, and no
gating for `eccopy1d` and `eccopy2d_v`, matching `f_reflTexture.m`, which has
no equivalent. An explicit value is honoured everywhere.

### `ClassificationParams`

| Parameter | Default | 1D | 2D-V | 2D-H | 3D |
|---|---|:-:|:-:|:-:|:-:|
| `max_convectivity_for_stratiform` | `0.4` | X | X | X | X |
| `min_convectivity_for_convective` | `0.5` | X | X | X | X |
| `enlarge_mixed` | `5` | X | X | | |
| `enlarge_conv` | `5` | X | X | | |
| `surf_alt_lim` | `0.0` | | X | | |
| `use_dual_thresholds` | `True` | | | X | X |
| `secondary_convectivity` | `0.65` | | | X | X |
| `all_subclumps_min_area_frac` | `0.33` | | | X | X |
| `each_subclump_min_area_frac` | `0.02` | | | X | X |
| `each_subclump_min_area_km2` | `2.0` | | | X | X |
| `min_valid_volume_for_convective` | `20.0` | | | | X |
| `min_vert_extent_for_convective` | `1.0` | | | | X |
| `min_conv_fraction_for_shallow` | `0.95` | | | | X |
| `min_conv_fraction_for_deep` | `0.05` | | | | X |
| `max_shallow_conv_fraction_for_elevated` | `0.05` | | | | X |
| `max_deep_conv_fraction_for_elevated` | `0.25` | | | | X |
| `min_strat_fraction_for_strat_below` | `0.9` | | | | X |
| `min_ht_km_agl_for_mid` | `2.0` | | X | | X |
| `min_ht_km_agl_for_deep` | `4.0` | | X | | X |
| `min_overlap_for_convective_clumps` | `1` | | | X | X |
| `min_feature_area` | `1` | X | X | | |
| `connect_line_px` | `100` | X | X | | |
| `close_mixed`, `close_conv` | `None` | X | X | | |
| `erode_radius` | `3` | X | X | | |
| `rain_check_below_frac`, `rain_check_strat_frac` | `0.8` | | X | | |
| `rain_check_min_thickness` | `5` | | X | | |
| `near_surface_m` | `500.0` | | X | | |
| `divergence_temp_c` | `-25.0` | | X | | |
| `near_radar_pixels`, `near_radar_ground_m` | `10`, `500.0` | | X | | |
| `pixel_size` | `None` | X | X | | |

Convectivity below `max_convectivity_for_stratiform` is stratiform, at or
above `min_convectivity_for_convective` is convective, and the gap between
them is mixed.

`enlarge_mixed` and `enlarge_conv` are **pixel counts**, as in
`f_classBasic.m` - so on a non-uniform grid the same value spans a different
physical distance in different places.

`each_subclump_min_area_km2` denotes a true **area** in `eccopy2d_h` and a
pseudo-**volume** in `eccopy3d`. A single `ClassificationParams` shared
between the two will not behave identically at the same numeric value.

`min_ht_km_agl_for_mid` and `min_ht_km_agl_for_deep` are heights above the
ground. In `eccopy3d` they apply only when `terrain_ht` is supplied, where
they raise the boundaries to `max(threshold, terrain + value)`; in
`eccopy2d_v` they are `f_classSub.m`'s 2 and 4 km (below the first nothing
is above the melting layer, below the second nothing is colder than the
divergence level).

The fields from `min_feature_area` down are the sizes and thresholds
`f_classBasic.m` and `f_classSub.m` fix in their code, and default to the
MATLAB values, so leaving them alone reproduces MATLAB. Sizes are pixels.
`min_feature_area` drops mixed and convective areas smaller than that
before anything else (the ECCO-V paper removed features under 500 points
for HCR; the `hcr` preset does). `connect_line_px` is the horizontal line
that decides which vertical pieces of an enlarged area stay;
`close_mixed` and `close_conv` are the closing radii (None: 3 × and
5 × the enlarge radius); `erode_radius` is the disk the filled areas are
eroded and re-dilated with. The `rain_check_*` values belong to the
rain-below-melting-layer check, which runs only with `melt`.
`divergence_temp_c` separates mid from deep convection and mid from high
stratiform (the paper's −25 °C isotherm); for a divergence level set by
height, as the paper did for CloudSat, build `melt` and `temp` with
`core.temperature.levels_from_heights()`. `near_surface_m` plus
`surf_alt_lim` is how close to the ground a convective area must reach to
count as reaching the surface (`eccopy2d_v.run(surf_alt_lim=...)` also
takes one value per column, for a radar whose lowest usable height changes
along the curtain, as a spaceborne radar's clutter-free bottom does), and `near_radar_*` belong to the near-radar
check (`elevation`, `first_gate`). `f_classSub.m`'s melt threshold of 15
stays fixed: it belongs to the melt field's coding (10 below, 20 above).

`pixel_size` puts the morphology sizes (`enlarge_*` and the sizes from
`min_feature_area` on) in the data's own units instead of pixels: the
(across, down) distance one pixel of those sizes stands for, in the units
of `coords_x` and `coords_z` (km, or s for a time axis). Each disk then
becomes a Euclidean ellipse scaled to the grid's spacing, and each closing
one step with it, so the same settings mean the same distances on any
grid: `pixel_size=(1.0, 0.25)` makes `enlarge_mixed=5` a 5 km by 1.25 km
ellipse. `None` (default) keeps MATLAB's shapes in the data's own pixels.

`min_overlap_for_convective_clumps` is TITAN's interval-clumping overlap
for the primary convective clumps: runs of convective points along x in
neighbouring rows or levels join when they overlap by that many points (0
joins runs touching at a corner, −n runs up to n points apart). At the
default of 1 this is face connectivity (6-connected in 3-D, 4 in 2-D).

### `VerticalParams` (`eccopy3d` only)

| Parameter | Default |
|---|---|
| `vert_levels_type` | `"by_height"` |
| `shallow_threshold_ht` | `4.5` km |
| `deep_threshold_ht` | `9.0` km |
| `shallow_threshold_temp` | `0.0` °C |
| `deep_threshold_temp` | `-12.0` °C |
| `min_valid_height` | `0.0` km |
| `max_valid_height` | `25.0` km |

`vert_levels_type` selects whether clump sub-typing uses the height or the
temperature pair. Under `"by_temp"` a supplied `height` field is not used for
that purpose, and EccoPy warns to say so. The height band is inert at its
defaults, which span any realistic grid.

### `run()` arguments

Every module takes `window`, `coord_mode`, `kernel_mode` and
`return_intermediates`. Beyond those:

| Module | Additional arguments |
|---|---|
| `eccopy1d` | `min_convective_length`, `dtype` |
| `eccopy2d_v` | `height`, `melt`, `temp`, `topo`, `remove_surface_echo`, `dtype`, `vel`, `elevation`, `first_gate`, `surf_alt_lim` |
| `eccopy2d_h` | `min_convective_area`, `n_threads`, `grid`, `dtype` |
| `eccopy3d` | `height`, `temp`, `terrain_ht`, `n_threads`, `levels`, `dtype`, `return_texture` |

## Performance

Every hot loop - the sliding-window texture cores, the per-level texture
computation, coverage-fraction accounting, and isotherm-height search - is
JIT-compiled with [Numba](https://numba.pydata.org). Each compiled routine is
cross-validated in the test suite against a frozen reference - pure Python,
or, for the 2-D texture cores rewritten in 1.1, the 1.0.1 code they replaced,
which they must match bit for bit - so the acceleration is checked rather
than assumed.

The first call in a session pays a one-off compilation cost of a few seconds.

`eccopy2d_h` and `eccopy3d` take `n_threads` for the texture stage, which is
most of their run time. Rows are split across threads, so a single composite
uses all of them, and the result is the same at any thread count. (In EccoPy
1.0, `n_threads` did nothing for `eccopy2d_h` and very little for `eccopy3d`.)

For very large grids - full-CONUS MRMS is 3500 x 7000 - process one file at a
time and reduce as you go rather than opening many at once.

On the full MRMS CONUS grid at 7 % echo cover, `eccopy2d_h.run()` takes
2.5-3 s on one core and 1.5-2 s on two, in either kernel mode, against
5.3 s (`"uniform"`) and 31 s (`"varying"`) for EccoPy 1.0 (measured on a
2-core cloud VM; the lower figures are with a prepared grid).

To keep memory down on large grids, keep reflectivity in float32 (every
module uses it as is) and, for `eccopy2d_h`, pass spacing as broadcast views
(`latlon_grid_spacing()` builds them for a lat/lon grid); neither changes the
result. Every module takes `dtype=np.float32`, which halves its float
outputs. It changes only the rounding of each stored value: texture sums,
coverage and every threshold comparison stay float64, so an echo type can
differ from float64 only where convectivity sits within float32 rounding of
a threshold. On the bundled datasets and synthetic DPR, WRF and MRMS-like
volumes (about 18 million classified points), one voxel changed type and no
clump count changed. It stays opt-in until it has been validated more
widely.

`eccopy3d` holds about 22-27 bytes per voxel at its peak (clumping), against
68-93 in EccoPy 1.1: about 14-19 with `dtype=np.float32`, and 10-15 with
`return_texture=False` as well, which turns texture into convectivity in
place. For a CONUS MRMS volume (3500 x 7000 x 33 levels, 808 million voxels)
that is roughly 8-15 GB instead of 55-75 GB. Pass `height` (and `temp`) as a
`(Z,)` profile where they don't vary horizontally; it is used as a view.

For many volumes on one fixed grid, `grid = eccopy3d.prepare_grid(y, x)`
resolves the spacing and texture windows once, and
`eccopy3d.run(dbz, z, grid=grid)` reuses them.

For grids too large to hold twice over, `eccopy3d.run(..., tile=512)` reads
and textures the volume in 512 × 512 tiles with a halo, giving the same
result; `dbz` can then be a netCDF4, h5py or zarr variable, a lazily opened
xarray DataArray or a memmap, of which only one tile is read at a time.

## Presets

`eccopy.presets` holds the settings of the upstream ECCO-V drivers and the
papers, ready to pass to `run()`:

```python
from eccopy import eccopy2d_v, presets

presets.available()        # ['apr3', 'cloudnet', 'cloudsat', 'gpm_dpr_3d', 'hcr', ...]
p = presets.get("cloudnet")
print(p.source, p.notes)   # where the numbers come from, what they assume
result = eccopy2d_v.run(dbz, z, t, vel=vel, **p.kwargs())
```

`presets.dbz_base_for_band("Ka")` gives `dbz_base` for a band (0 dBZ for
S, C, X and Ku; −10 dBZ for Ka and W), and `presets.window_for_grid(3.0)`
a texture radius for a coarser horizontal grid, after the 3-D paper's
Sec. 3f (7 km at 1 km, 12.5 km at 5 km). EccoPy warns when a texture
window spans fewer than 2 grid points. On the command line,
`eccopy run in.nc out.nc --var DBZ --preset cloudsat` and `eccopy presets`.

For a radar the presets don't cover, the documentation site's
[Settings for a new radar](https://iancornejo.github.io/EccoPy/settings/)
goes through what to check, and
[Differences from MATLAB and C++](https://iancornejo.github.io/EccoPy/fidelity/)
lists where EccoPy knowingly departs from the reference code, and where
that code departs from the papers.

## Composites and saving results

`eccopy.products.composite(result, dbz=dbz, heights=z)` gives the 2-D
fields LROSE's Ecco writes beside its 3-D ones: the composite echo type
(each column's highest code, which is the 3-D ECCO paper's ECCO-COMP
priority order), column-maximum convectivity, texture and reflectivity, and
convective and stratiform tops. `products.convective_dbz(result, dbz)` is
reflectivity where the echo is convective.

`eccopy.io` writes any result to CF-compliant NetCDF-4 and reads it back
(`pip install "eccopy[io]"`):

```python
from eccopy import eccopy3d, io
from eccopy.params import run_kwargs_from_config

r = eccopy3d.run(dbz, z, y, x, height=z, dtype=np.float32)
io.write_netcdf(r, "ecco.nc", coords={"z": z, "y": y, "x": x}, dbz=dbz)

back = io.read_netcdf("ecco.nc")
back.result.echo_type, back.composite.echo_type
again = eccopy3d.run(dbz, z, y, x, height=z, **run_kwargs_from_config(back.config))
```

Each file holds the run's full settings (`result.config`, also on every
result in memory), so the run can be repeated from the file alone.
`names="lrose"` writes LROSE Ecco's field names (`EchoType3D`,
`Convectivity3D`, `EchoTypeComp`, ...) or, for curtains, ECCO-V's
(`ECHO_TYPE_2D`, `CONVECTIVITY`), for direct comparison with their output.

With xarray (`pip install "eccopy[xarray]"`), `eccopy.xr.run(da)` runs on a
DataArray, reading its coordinates and units (lat/lon grids included), and
returns a Dataset ready for `.to_netcdf()`:

```python
import xarray as xr
from eccopy import xr as exr

ds = exr.run(xr.open_dataset("mrms3d.nc")["reflectivity"], dtype=np.float32)
ds.to_netcdf("ecco.nc")
```

From the shell, `eccopy run in.nc out.nc --var DBZ --window "7 km"`
classifies one variable of a NetCDF file and writes the result;
`eccopy run in2.nc out2.nc --var DBZ --config out.nc` repeats that run on
other data, and `eccopy info out.nc` describes a file (`eccopy run --help`
lists every option).

## Plotting

EccoPy draws no figures. Every output array has the same shape as the
reflectivity you passed in, so whatever you already use to plot your data
works unchanged on `result.echo_type`.

What it does provide is `eccopy.core.colormaps`, which supplies matching
colormaps, norms and labels - the echo-type codes are not contiguous, and the
convectivity colormap breaks exactly at the classification thresholds:

```python
from eccopy.core.colormaps import (
    echo_type_cmap, echo_type_norm, ECHO_TYPE_LABELS, remap_echo_type,
    convectivity_cmap, convectivity_norm, draw_window_ring,
)

ax.pcolormesh(x, y, remap_echo_type(result.echo_type),
              cmap=echo_type_cmap(), norm=echo_type_norm())
```

`draw_window_ring()` overlays the texture-window footprint; pass
`coord_units="degrees"` on a lat/lon panel.

## Notebooks

`notebooks/` holds one worked example per module, each running end-to-end on
real data bundled under `notebooks/data/` - a disdrometer record, an S-Pol
RHI with a co-located sounding, an MRMS composite, and a WRF volume. They
walk the full chain, show every intermediate array, document the parameters
that module consumes, and end with a helper for sweeping parameters on your
own data.

## Example scripts

`examples/` holds the same four walkthroughs as runnable scripts, for
anyone who would rather not use Jupyter:

```bash
python examples/example_2d_v.py                # print results
python examples/example_2d_v.py --outdir figs  # also save a figure
```

`examples/example_gpm_dpr_3d.py` repeats the 3-D paper's GPM comparison on
one DPR granule: it reads a 2A-DPR or 2A-Ku file (needs `h5py`), resamples
it to the paper's 0.025° grid, runs `eccopy3d` with the paper's settings
(`presets.get("gpm_dpr_3d")`) and tabulates ECCO's composite echo type
against GPM's `typePrecip`. Without a file it runs on a synthetic swath.

## Statistics

`eccopy.stats` works on any classified array:

```python
from eccopy import stats

stats.echo_type_fractions(echo_type)       # coverage by category
stats.convective_percentage(echo_type)
stats.n_clumps(echo_type, "convective")
stats.convective_top_height(echo_type, height, axis=0)
stats.summarize(echo_type, height=height, axis=0)
```

Height-aware functions need a vertical axis, so they apply to `eccopy2d_v`
and `eccopy3d` output only.

## Tests

```bash
pip install -e ".[dev,plot]"
pytest eccopy/tests/
```

## Citing EccoPy

Archived on Zenodo. Cite the concept DOI, which always resolves to the
latest release:

> [10.5281/zenodo.21840860](https://doi.org/10.5281/zenodo.21840860)

For exact reproducibility, cite the DOI of the specific version you used
instead - v1.1.0 is [10.5281/zenodo.24448209](https://doi.org/10.5281/zenodo.24448209).

`CITATION.cff` in the repository root carries the full software citation,
which GitHub renders as a "Cite this repository" button. Please cite the
two algorithm papers above alongside it: EccoPy is an implementation, and
the method is theirs.

## Acknowledgements

The ECCO algorithm is the work of Michael Dixon and Ulrike Romatschke at
NCAR; EccoPy is a port, not a new method. The sample datasets bundled with
the notebooks were provided by the individuals and campaigns credited in
[notebooks/data/README.md](https://github.com/iancornejo/EccoPy/blob/main/notebooks/data/README.md).

Portions of the v1.0 refactor were developed with assistance from
Anthropic's Claude.

## Contributing

Contributions are very welcome - bug reports, new test cases, documentation,
support for new instruments and file conventions, or performance work. If you
use EccoPy on a dataset it was not designed around and something breaks or
looks wrong, that is worth an issue on its own.

[CONTRIBUTING.md](https://github.com/iancornejo/EccoPy/blob/main/CONTRIBUTING.md) describes the development workflow. The one
thing to read before changing the classification path is the ground-truth
standard: changes there are verified against real MATLAB or C++ reference
output, not against physical reasoning alone.

Release history is in [CHANGELOG.md](https://github.com/iancornejo/EccoPy/blob/main/CHANGELOG.md).

## License

See [LICENSE](https://github.com/iancornejo/EccoPy/blob/main/LICENSE).
