# Validation harnesses

EccoPy's standard is agreement with real reference output from the
upstream code (CONTRIBUTING.md, "The ground-truth-first standard"). Where
each module stands:

| Module | Reference | Status |
|---|---|---|
| `eccopy3d` | LROSE Ecco (ConvStratFinder), 5 runs on 3 cases | 99.8–99.98% agreement |
| `eccopy2d_v` | MATLAB ECCO-V, SEA-POL and S-Pol cases | 99.4–100% agreement |
| `eccopy1d` texture | `f_reflTexture.m` run in GNU Octave | identical to 5e-12 dB (below) |
| `eccopy1d` classification | MATLAB `f_classBasic.m` | harness ready: `matlab_1d/` |
| `eccopy2d_h` | LROSE Ecco on a one-level grid | harness ready: `lrose_2d_h/` |

## `eccopy1d` texture in Octave (runs here)

```bash
python validation/octave_texture_check.py /path/to/lrose-ecco/ecco-v/ecco-v_functions
```

runs the upstream `f_reflTexture.m` in Octave 8 on the bundled S-Pol RHI
(each row a series, `pixRad` 19) and the bundled disdrometer series
(`pixRad` 7) and compares it with `refl_texture_1d`, the texture of
`eccopy1d` and `eccopy2d_v`. On 2026-12-11: 21 611 and 815 points, the same
points missing, largest difference 4.8e-12 dB and 2.0e-13 dB. Octave cannot
check the classification: its `strel('disk', r)` has no `n = 4`
approximation, which `f_classBasic.m` relies on.

## `eccopy1d` classification in MATLAB (`matlab_1d/`)

```bash
python validation/compare_1d.py export input_1d.mat
# MATLAB, with lrose-ecco's ecco-v/ecco-v_functions on the path:
#   run_ecco_v_1d('input_1d.mat', 'matlab_1d.mat')
python validation/compare_1d.py compare input_1d.mat matlab_1d.mat
```

The series is the bundled disdrometer reflectivity; the settings are
EccoPy's defaults (`pixRad` 7 points, 30 dBZ, 0.4 / 0.5, enlarge 5 / 5),
written into the file so both sides read the same ones. The comparison
reports the largest texture difference and the share of points with the
same echo type. eccopy1d's own short-run filter has no MATLAB counterpart
and is left off.

## `eccopy2d_h` against LROSE Ecco (`lrose_2d_h/`)

```bash
python validation/lrose_2d_h/export_for_ecco.py mrms_one_level.nc
Ecco -print_params > Ecco.2dh.params     # then edit as below
Ecco -params Ecco.2dh.params -f mrms_one_level.nc
python validation/lrose_2d_h/compare_2d_h.py <Ecco output file>.nc
```

The export writes the bundled MRMS composite as a one-level CF grid
(`DBZ` on latitude/longitude, south to north). In the parameter file set
`dbz_field_name = "DBZ"`, `min_valid_volume_for_convective = 0`,
`min_vert_extent_for_convective = 0`, `use_terrain_ht_data = FALSE`,
`vert_levels_type = VERT_LEVELS_BY_HT`, `write_partition = TRUE`,
`write_convectivity = TRUE` and an `output_url`; leave the texture and
clumping parameters at their defaults, which are EccoPy's. With one level
and no volume threshold, ConvStratFinder's steps are the ones `eccopy2d_h`
takes, so convectivity should match closely and echo types, reduced to
stratiform / mixed / convective, should agree. One known source of
difference: Ecco builds its window from the grid's mean latitude, and
`eccopy2d_h` from the median spacing.
