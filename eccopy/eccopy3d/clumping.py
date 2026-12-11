"""
3-D clumping for EccoPy-3D.

Port of the two-stage dual-threshold clumping algorithm from lrose-core
@ b29264bf466d9b702dcea8825aa2486ebf0b8554:
    codebase/libs/euclid/src/clump/ClumpingMgr.cc         (loadClumpVector)
    codebase/libs/euclid/src/clump/ClumpingDualThresh.cc  (compute, _growSubAreas)
    codebase/libs/euclid/src/clump/ClumpProps.cc          (volumeKm3, nPoints2D)
    codebase/libs/radar/src/convstrat/ConvStratFinder.cc  (_performClumping,
                                                           StormClump::computeGeom)

ALGORITHM (dual-threshold clumping):

  Stage 1 - PRIMARY ENVELOPE
    3-D connected-component labeling of convectivity >= min_convectivity_
    for_convective (the PRIMARY threshold), 6-connectivity (face-adjacent),
    matching LROSE's interval clumping at min_overlap=1, the TDRP default
    for min_overlap_for_convective_clumps. Other values use the port of
    TITAN's interval clumping in core/interval_clumping.py.
    Clumps below min_valid_volume_for_convective are dropped entirely at
    this stage - never split, never emitted - matching loadClumpVector's
    outer volume check, which gates entry to the dual-threshold split.

  Stage 2 - PER-CLUMP DUAL-THRESHOLD SPLIT (_dual_threshold_split)
    For each surviving primary clump, restricted to its 3-D bounding box:
      a. Build a 2-D "composite" grid: for each (y,x) column touched by
         the clump, the MAX convectivity among just that clump's OWN
         member voxels in that column (not the full column of the input
         grid) -- ClumpingDualThresh::_fillComposite().
      b. 2-D connected-component label the composite at the SECONDARY
         threshold (0.65 default), 4-connectivity -- candidate sub-clumps.
      c. A sub-clump is VALID if its pixel-count fraction of the envelope
         footprint >= each_subclump_min_area_frac, AND its pixel count *
         dx_km * dy_km * dz_km[0] (see note below) >= each_subclump_min_
         area_km2.
      d. If the summed pixel-count fraction of ALL candidate sub-clumps
         (valid or not) < all_subclumps_min_area_frac, OR fewer than 2
         valid sub-clumps exist -- give up splitting; use the ORIGINAL
         primary clump unchanged (ClumpingDualThresh::compute() returns 1).
      e. Otherwise, GROW each valid sub-clump seed back out to fill the
         full envelope footprint via iterative highest-neighbour-value
         flood fill, 4-connected (_growSubAreas()) -- ties broken by
         value, not by original C++'s randomized visit order (negligible
         difference on real float data).
      f. Re-mask the PRIMARY clump's own 3-D voxels by which grown 2-D
         sub-region each column falls under, then 3-D-label each masked
         sub-volume (6-connectivity). If a sub-region's voxels are not
         3-D-connected, ONLY THE LARGEST fragment is kept -- smaller
         fragments are silently dropped, matching _computeSubClump()'s
         "keep max-points fragment" behaviour.

  Stage 3 -- FINAL VOLUME FILTER
    Each object emitted by stage 2 (whether the original unsplit clump
    or an individual sub-clump) is filtered AGAIN against min_valid_
    volume_for_convective. This is a real second, independent filter in
    the C++ (ConvStratFinder::_performClumping(), after loadClumpVector
    returns) -- sub-clumps that individually fall below the volume floor
    are dropped even though their PARENT clump passed the same test.

QUIRK, faithfully reproduced (found in ClumpProps.cc::_computeProps()):
  each_subclump_min_area_km2 is nominally an AREA (km^2), but the C++
  compares it against a value computed as
      n_pixels_2d * dx_km * dy_km * dz_km_of_LEVEL_ZERO
  -- i.e. an actual VOLUME using the grid's z-spacing at index 0 of the
  FULL grid, regardless of the sub-clump's real vertical position. This
  looks like a latent unit-convention artifact of ClumpProps being reused
  for a 2-D-only computation, but since the C++ output is our ground
  truth, we reproduce it exactly rather than "fixing" it.

CONNECTIVITY: at min_overlap_for_convective_clumps = 1, the TDRP default
used by all three validation cases (SPOL, WRF, SEA), TITAN's interval
clumping is exactly 6-connectivity (3-D) / 4-connectivity (2-D), so
scipy.ndimage.label does the primary clumping. Other values go through
core/interval_clumping.py, a step-by-step port of TITAN's interval
clumping. The dual-threshold steps always use 1, as LROSE does.

ARRAY CONVENTION: (Z, Y, X), matching EccoPy-3D's data-agnostic shape
contract (see eccopy3d.classify.run()).

TERRAIN: terrain handling lives in set_echo_type_3d() as `terrain_ht_km`,
which raises the shallow/deep threshold boundaries over elevated terrain,
matching ConvStratFinder's `terrainHt`. The height field itself is never
modified here.

PERFORMANCE: per-clump work is restricted to each clump's tight bounding
box via scipy.ndimage.find_objects(), as before -- cost scales with total
clump volume, not n_clumps x grid_size. Since 1.2, each sub-clump is
labelled within its own columns' bounding box, region growing is a
Numba queue rather than whole-box sweeps, and cell spacing can come from
1-D axis spacing (`spacing_1d`) instead of a full (Z, Y, X) array. All
of it gives the same clumps, bit for bit.

MEMORY: float32 convectivity is used as is. A clump's `index` holds int32
arrays (12 B per clump voxel instead of 24); the grid is far below 2**31
cells per axis.
"""

from __future__ import annotations
from typing import List, Optional, Sequence, Tuple
import numpy as np
from numba import njit
from scipy.ndimage import label, find_objects, generate_binary_structure

_STRUCT_6 = np.zeros((3, 3, 3), dtype=int)
_STRUCT_6[1, 1, :] = 1
_STRUCT_6[1, :, 1] = 1
_STRUCT_6[:, 1, 1] = 1

_STRUCT_4 = generate_binary_structure(2, 1)  # 2-D cross (4-connectivity)


def _label_primary(active: np.ndarray, min_overlap: int):
    """Primary clumps: face connectivity at min_overlap 1 (scipy, as
    before), TITAN interval clumping otherwise."""
    if min_overlap == 1:
        return label(active, structure=_STRUCT_6)
    from ..core.interval_clumping import interval_labels
    return interval_labels(active, min_overlap)


def _active_bbox(active: np.ndarray):
    """The smallest box holding every set voxel, as a tuple of slices, or
    None if none is set. Labelling only this box keeps the int32 label
    array (the largest allocation in clumping) to where convection is."""
    zy = active.any(axis=2)                      # (Z, Y)
    z_any = zy.any(axis=1)
    if not z_any.any():
        return None
    y_any = zy.any(axis=0)
    x_any = active.any(axis=(0, 1))
    box = []
    for a in (z_any, y_any, x_any):
        idx = np.flatnonzero(a)
        box.append(slice(int(idx[0]), int(idx[-1]) + 1))
    return tuple(box)


def _cropped(active: np.ndarray, crop) -> np.ndarray:
    """`active` within `crop`: the array itself when the box is the whole
    volume, else a contiguous copy, so labelling never copies the full
    mask a second time."""
    if all(c.start == 0 and c.stop == n for c, n in zip(crop, active.shape)):
        return active
    return np.ascontiguousarray(active[crop])


def _shift(crop, lbox):
    """A box found within `crop`, in the full volume's indices."""
    return tuple(slice(c.start + l.start, c.start + l.stop) for c, l in zip(crop, lbox))


def find_clumps_3d(convectivity: np.ndarray,
                   spacing: Optional[np.ndarray],
                   min_conv: float,
                   min_vol_km3: float,
                   height_km: Optional[np.ndarray] = None,
                   temp: Optional[np.ndarray] = None,
                   shallow_threshold_ht: float = 4.5,
                   deep_threshold_ht: float = 9.0,
                   shallow_threshold_temp: float = 0.0,
                   deep_threshold_temp: float = -12.0,
                   use_dual_thresholds: bool = True,
                   secondary_threshold: float = 0.65,
                   all_subclumps_min_area_frac: float = 0.33,
                   each_subclump_min_area_frac: float = 0.02,
                   each_subclump_min_area_km2: float = 2.0,
                   dx_km: Optional[float] = None,
                   dy_km: Optional[float] = None,
                   dz0_km: Optional[float] = None,
                   spacing_1d: Optional[Sequence[np.ndarray]] = None,
                   min_overlap: int = 1) -> List[dict]:
    """
    Find 3-D convective clumps using the real two-stage dual-threshold
    algorithm (see module docstring for the full port description).

    Parameters
    ----------
    convectivity : np.ndarray, shape (Z, Y, X)
        float32 or float64; float32 is used as is, and both thresholds are
        compared in float64 either way.
    spacing : np.ndarray, shape (Z, Y, X), or None
        Local point-to-point spacing, km, whose cube is each cell's volume
        (eccopy3d passes the geometric mean of dz, dy and dx). Pass None
        together with `spacing_1d` to form those values only for clump
        voxels instead of holding a full-size array.
    min_conv : float
        PRIMARY threshold, used to build the outer
        envelope clumps (stage 1), unlike the previous version.
    min_vol_km3 : float
        Volume filter, applied BOTH before splitting (stage 1) and after
        (stage 3) -- see module docstring.
    height_km, temp : see previous version; unchanged semantics.
    shallow_threshold_ht, deep_threshold_ht : float, km
    shallow_threshold_temp, deep_threshold_temp : float, °C
    use_dual_thresholds : bool
        If False, falls back to single-threshold clumping at min_conv
        with no splitting -- matches loadClumpVector's non-dual-threshold
        branch.
    secondary_threshold : float
    all_subclumps_min_area_frac, each_subclump_min_area_frac,
    each_subclump_min_area_km2 : float
        See ClassificationParams / TDRP all_subclumps_min_area_fraction,
        each_subclump_min_area_fraction, each_subclump_min_area_km2.
    dx_km, dy_km : float, optional
        Representative (scalar) horizontal grid spacing, km. Required if
        use_dual_thresholds=True. For non-uniform horizontal grids, pass
        a representative value (e.g. median spacing) -- matches the C++,
        which also uses a single dx/dy "at centroid" per clump, not a
        genuinely spatially-varying one.
    dz0_km : float, optional
        Z-spacing at vertical level 0 of the FULL grid. Required if
        use_dual_thresholds=True. Used ONLY to reproduce the
        each_subclump_min_area_km2 quirk described in the module
        docstring -- deliberately NOT the sub-clump's own local dz.
    spacing_1d : (dz, dy, dx), optional
        1-D spacing along each axis, km (lengths Z, Y, X), used when
        `spacing` is None: a cell's spacing is cbrt(dz[z] * dy[y] * dx[x]),
        the same product, in the same order, eccopy3d used to build the
        full array from.

    Returns
    -------
    clumps : list of dicts, each with:
        index (a (iz_arr, iy_arr, ix_arr) tuple of int32 index arrays -
            use as echo_type[clump['index']] = ...),
        volume_km3, vert_extent_km,
        n_pts_total, n_pts_shallow, n_pts_mid, n_pts_deep
    """
    convectivity = np.asarray(convectivity)
    if convectivity.dtype not in (np.float32, np.float64):
        convectivity = convectivity.astype(np.float64)
    # Thresholds as float64 scalars, so float32 convectivity is compared in
    # float64 (a float32 0.65 is 0.64999998); a no-op for float64 input.
    min_conv = np.float64(min_conv)
    secondary_threshold = np.float64(secondary_threshold)

    if spacing is not None:
        spacing = np.asarray(spacing, dtype=float)
        if spacing.shape != convectivity.shape:
            raise ValueError(
                f"spacing shape {spacing.shape} must match convectivity shape "
                f"{convectivity.shape}"
            )
        cell_spacing = None
    else:
        if spacing_1d is None:
            raise ValueError("Pass either `spacing` or `spacing_1d`.")
        cell_spacing = tuple(np.asarray(a, dtype=float) for a in spacing_1d)
        if len(cell_spacing) != 3 or any(
                a.ndim != 1 or a.shape[0] != n
                for a, n in zip(cell_spacing, convectivity.shape)):
            raise ValueError(
                "spacing_1d must be three 1-D arrays (dz, dy, dx) whose "
                f"lengths match convectivity's shape {convectivity.shape}"
            )

    use_height = height_km is not None
    use_temp = (not use_height) and (temp is not None)
    if use_height:
        height_km = np.asarray(height_km, dtype=float)
    elif use_temp:
        temp = np.asarray(temp, dtype=float)

    def _masked_spacing(gbox, mask):
        """Spacing of the voxels of `mask` (a boolean array over the global
        box `gbox`), in the order `arr[gbox][mask]` gives them."""
        if cell_spacing is None:
            return spacing[gbox][mask]
        return _masked_cell_spacing(mask, gbox, *cell_spacing)

    def _geom_for_mask(mask, gbox):
        return _compute_geom(
            mask, gbox, _masked_spacing(gbox, mask),
            height_km[gbox][mask] if use_height else None,
            temp[gbox][mask] if use_temp else None,
            shallow_threshold_ht, deep_threshold_ht,
            shallow_threshold_temp, deep_threshold_temp,
        )

    # NaN fails >=, so this is (~isnan(c) & (c >= min_conv)) without the
    # two full-size temporaries.
    active = convectivity >= min_conv

    # ------------------------------------------------------------
    # Fallback: no dual thresholds -- single-stage labeling at min_conv,
    # straight volume filter. Matches loadClumpVector's non-dual branch.
    # ------------------------------------------------------------
    crop = _active_bbox(active)
    if crop is None:
        return []
    if not use_dual_thresholds:
        active = _cropped(active, crop)
        labeled, n_clumps = _label_primary(active, min_overlap)
        del active
        if n_clumps == 0:
            return []
        bboxes = find_objects(labeled, max_label=n_clumps)
        fallback: List[dict] = []
        for cid, lbox in enumerate(bboxes, start=1):
            if lbox is None:
                continue
            clump = _geom_for_mask(labeled[lbox] == cid, _shift(crop, lbox))
            if clump['volume_km3'] >= min_vol_km3:
                fallback.append(clump)
        return fallback

    # ------------------------------------------------------------
    # Stage 1: primary envelope clumping
    # ------------------------------------------------------------
    if dx_km is None or dy_km is None or dz0_km is None:
        raise ValueError(
            "dx_km, dy_km, and dz0_km are required when use_dual_thresholds=True"
        )

    # Labelled within the box that holds all convective voxels only: the
    # same clumps, numbered in the same order, as labelling the volume.
    active = _cropped(active, crop)
    labeled_primary, n_primary = _label_primary(active, min_overlap)
    del active
    if n_primary == 0:
        return []

    bboxes = find_objects(labeled_primary, max_label=n_primary)

    clumps: List[dict] = []
    for cid, lbox in enumerate(bboxes, start=1):
        if lbox is None:
            continue

        bbox = _shift(crop, lbox)
        primary_mask = labeled_primary[lbox] == cid
        local_conv = convectivity[bbox]

        primary_vol = float(np.sum(_masked_spacing(bbox, primary_mask) ** 3))
        if primary_vol < min_vol_km3:
            # Dropped entirely -- never split, never emitted (matches the
            # outer volume check gating entry to _dualT->compute()).
            continue

        # ------------------------------------------------------------
        # Stage 2: dual-threshold split within this clump's bbox
        # ------------------------------------------------------------
        sub_masks = _dual_threshold_split(
            primary_mask, local_conv,
            secondary_threshold=secondary_threshold,
            all_frac=all_subclumps_min_area_frac,
            each_frac=each_subclump_min_area_frac,
            each_km2=each_subclump_min_area_km2,
            dx_km=dx_km, dy_km=dy_km, dz0_km=dz0_km,
        )

        # ------------------------------------------------------------
        # Stage 3: final volume filter, applied to EACH emitted piece
        # ------------------------------------------------------------
        for sub_box, sub_mask in sub_masks:
            gbox = tuple(slice(b.start + s.start, b.start + s.stop)
                         for b, s in zip(bbox, sub_box))
            clump = _geom_for_mask(sub_mask, gbox)
            if clump['volume_km3'] >= min_vol_km3:
                clumps.append(clump)

    return clumps


def _masked_cell_spacing(mask: np.ndarray, gbox: Tuple[slice, slice, slice],
                         dz: np.ndarray, dy: np.ndarray,
                         dx: np.ndarray) -> np.ndarray:
    """
    cbrt(dz[z] * dy[y] * dx[x]) for every voxel of `mask` (over the global
    box `gbox`), in C order -- the values, and the order, that indexing a
    full array np.cbrt(sp_z * sp_y * sp_x) with the mask gives, computed
    one level at a time for the clump's own voxels only.
    """
    z0, y0, x0 = gbox[0].start, gbox[1].start, gbox[2].start
    parts = []
    for k in range(mask.shape[0]):
        iy, ix = np.nonzero(mask[k])
        if iy.size:
            parts.append(np.cbrt(dz[z0 + k] * dy[y0 + iy] * dx[x0 + ix]))
    return np.concatenate(parts) if parts else np.empty(0)


def _dual_threshold_split(primary_mask: np.ndarray,
                          local_conv: np.ndarray,
                          secondary_threshold: float,
                          all_frac: float,
                          each_frac: float,
                          each_km2: float,
                          dx_km: float,
                          dy_km: float,
                          dz0_km: float) -> List[Tuple[tuple, np.ndarray]]:
    """
    Port of ClumpingDualThresh::compute() for ONE primary clump, already
    restricted to its local bounding box.

    Returns a list of (box, mask) pairs, one per accepted sub-clump: `box`
    is a tuple of slices within the primary clump's bounding box and
    `mask` a boolean array over that box. If splitting wasn't valid, the
    one pair is the whole box and primary_mask unchanged.
    """
    whole = tuple(slice(0, n) for n in primary_mask.shape)

    # (a) composite: max convectivity among the CLUMP'S OWN member voxels
    # per (y, x) column (not the whole column of the input grid). The
    # `where=` reduction gives the values np.where(mask, conv, -inf).max()
    # gives, without a float copy of the box.
    composite = np.max(local_conv, axis=0, where=primary_mask, initial=-np.inf)
    footprint = np.any(primary_mask, axis=0)
    composite = np.where(footprint, composite, np.nan)

    n_comp = int(np.sum(footprint))  # envelope footprint size (pixels)
    if n_comp == 0:
        return [(whole, primary_mask)]

    # (b) 2-D label the composite at the secondary threshold
    active_secondary = footprint & (composite >= secondary_threshold)
    labeled_sec, n_secondary = label(active_secondary, structure=_STRUCT_4)

    if n_secondary == 0:
        return [(whole, primary_mask)]

    # (c) validity of each candidate sub-clump
    sizes = np.bincount(labeled_sec.ravel(), minlength=n_secondary + 1)[1:]
    sum_size = float(np.sum(sizes))
    frac_all_parts = sum_size / n_comp

    pseudo_vol_km3 = sizes.astype(float) * dx_km * dy_km * dz0_km  # QUIRK, see module docstring
    frac_each = sizes.astype(float) / n_comp
    valid = (frac_each >= each_frac) & (pseudo_vol_km3 >= each_km2)
    n_large_enough = int(np.sum(valid))

    # (d) give up splitting -> use original clump unchanged
    if (frac_all_parts < all_frac) or (n_large_enough < 2):
        return [(whole, primary_mask)]

    # renumber valid sub-clumps 1..n_large_enough, in original label order
    lut = np.zeros(n_secondary + 1, dtype=int)
    lut[1:][valid] = np.arange(1, n_large_enough + 1)
    valid_grid = lut[labeled_sec]
    next_id = n_large_enough

    # (e) grow valid sub-clumps back out to fill the full envelope
    grown_grid = _grow_regions(valid_grid, composite, footprint)

    # (f) re-mask the primary clump's own 3-D voxels by grown sub-region,
    # 3-D label each, keep only the largest fragment if it splits. Each
    # sub-region is labelled within its own columns' bounding box: cropping
    # keeps the raster order of every voxel, so the labels, and the
    # largest-fragment choice, are those of the whole box.
    out_masks = []
    for sub_id, cols in enumerate(find_objects(grown_grid, max_label=next_id), start=1):
        if cols is None:
            continue
        column_mask = grown_grid[cols] == sub_id  # (y, x) within the sub-box
        sub_mask_3d = primary_mask[(slice(None),) + cols] & column_mask[np.newaxis, :, :]
        if not np.any(sub_mask_3d):
            continue
        box = (whole[0],) + cols
        labeled_3d, n3d = label(sub_mask_3d, structure=_STRUCT_6)
        if n3d <= 1:
            out_masks.append((box, sub_mask_3d))
        else:
            # keep only the largest connected fragment
            counts = np.bincount(labeled_3d.ravel())
            counts[0] = 0  # ignore background
            best = int(np.argmax(counts))
            out_masks.append((box, labeled_3d == best))

    if not out_masks:
        # shouldn't normally happen, but fall back safely
        return [(whole, primary_mask)]

    return out_masks


def _grow_regions(seed_grid: np.ndarray,
                  value_grid: np.ndarray,
                  footprint: np.ndarray) -> np.ndarray:
    """
    Port of ClumpingDualThresh::_growSubAreas(): iteratively grow the
    labeled seed regions in `seed_grid` (0 = unassigned) out to fill the
    full `footprint`, 4-connected. Each still-unassigned footprint cell
    adopts the label of whichever already-assigned neighbour has the
    HIGHEST value_grid value, repeating until nothing changes.

    All cells reached in one step are decided together, from the labels
    the previous step left (rather than the C++'s randomized single-cell
    visit order). Ties (identical composite values among competing
    neighbours) go to the first neighbour in the order below, (y+1, x),
    (y-1, x), (y, x+1), (y, x-1) -- a negligible difference on real
    floating-point convectivity data.

    EccoPy 1.1 swept the whole box with np.roll once per step; since 1.2 a
    Numba queue visits each cell only when it is reached. Same steps, same
    order, same result.
    """
    grown = np.array(seed_grid, dtype=np.int64, copy=True)
    # value grid used for comparisons; out-of-footprint cells act as
    # always-losing neighbours (-inf) so they never propagate.
    vals = np.where(footprint, value_grid, -np.inf).astype(np.float64, copy=False)
    _grow_regions_core(grown, vals, np.ascontiguousarray(footprint, dtype=np.bool_))
    return grown


@njit(cache=True)
def _grow_regions_core(grown, vals, footprint):
    ny, nx = grown.shape
    dys = (1, -1, 0, 0)
    dxs = (0, 0, 1, -1)
    queued = np.zeros((ny, nx), dtype=np.bool_)
    fy = np.empty(ny * nx, dtype=np.int64)
    fx = np.empty(ny * nx, dtype=np.int64)
    gy = np.empty(ny * nx, dtype=np.int64)
    gx = np.empty(ny * nx, dtype=np.int64)
    new_id = np.empty(ny * nx, dtype=np.int64)

    # First step: unassigned footprint cells next to an assigned cell.
    nf = 0
    for iy in range(ny):
        for ix in range(nx):
            if not footprint[iy, ix] or grown[iy, ix] != 0:
                continue
            for d in range(4):
                jy = iy + dys[d]
                jx = ix + dxs[d]
                if 0 <= jy < ny and 0 <= jx < nx and grown[jy, jx] > 0:
                    fy[nf] = iy
                    fx[nf] = ix
                    nf += 1
                    queued[iy, ix] = True
                    break

    while nf > 0:
        # Decide every cell of this step from the labels as they stand...
        for k in range(nf):
            iy = fy[k]
            ix = fx[k]
            best_val = -np.inf
            best = 0
            for d in range(4):
                jy = iy + dys[d]
                jx = ix + dxs[d]
                if 0 <= jy < ny and 0 <= jx < nx:
                    nid = grown[jy, jx]
                    if nid > 0 and vals[jy, jx] > best_val:
                        best_val = vals[jy, jx]
                        best = nid
            new_id[k] = best
        # ...then apply them all, and queue the cells they newly reach.
        for k in range(nf):
            grown[fy[k], fx[k]] = new_id[k]
        ng = 0
        for k in range(nf):
            if new_id[k] == 0:
                continue
            for d in range(4):
                jy = fy[k] + dys[d]
                jx = fx[k] + dxs[d]
                if (0 <= jy < ny and 0 <= jx < nx and footprint[jy, jx]
                        and grown[jy, jx] == 0 and not queued[jy, jx]):
                    queued[jy, jx] = True
                    gy[ng] = jy
                    gx[ng] = jx
                    ng += 1
        fy, gy = gy, fy
        fx, gx = gx, fx
        nf = ng


def _compute_geom(local_mask: np.ndarray,
                  bbox: Tuple[slice, slice, slice],
                  masked_spacing: np.ndarray,
                  masked_height_km: Optional[np.ndarray],
                  masked_temp: Optional[np.ndarray],
                  shallow_threshold_ht: float,
                  deep_threshold_ht: float,
                  shallow_threshold_temp: float,
                  deep_threshold_temp: float) -> dict:
    """
    Compute volume, vertical extent, and shallow/mid/deep point counts
    for ONE clump. `local_mask` is a boolean array over the global box
    `bbox`; `masked_spacing`, `masked_height_km` and `masked_temp` hold
    the values of the mask's voxels, in the order arr[bbox][local_mask]
    gives them -- so every operation here touches only the clump itself.
    """
    iz_local, iy_local, ix_local = np.nonzero(local_mask)
    n_total = len(iz_local)

    z0 = bbox[0].start
    y0 = bbox[1].start
    x0 = bbox[2].start
    iz_arr = (iz_local + z0).astype(np.int32)
    iy_arr = (iy_local + y0).astype(np.int32)
    ix_arr = (ix_local + x0).astype(np.int32)
    del iy_local, ix_local

    cell_vol = masked_spacing ** 3
    vol = float(np.sum(cell_vol))

    if masked_height_km is not None:
        h = masked_height_km
        vert_extent = float(np.nanmax(h) - np.nanmin(h))
        # NOTE: <= for shallow (not <) to match ConvStratFinder::
        # StormClump::computeGeom() exactly: "zKm <= shallowBoundaryKm".
        n_shallow = int(np.sum(h <= shallow_threshold_ht))
        n_deep = int(np.sum(h >= deep_threshold_ht))
        n_mid = n_total - n_shallow - n_deep
    elif masked_temp is not None:
        t = masked_temp
        vert_extent = float((iz_local.max() - iz_local.min() + 1)
                            * np.nanmedian(masked_spacing))
        n_shallow = int(np.sum(t >= shallow_threshold_temp))
        n_deep = int(np.sum(t < deep_threshold_temp))
        n_mid = n_total - n_shallow - n_deep
    else:
        vert_extent = float((iz_local.max() - iz_local.min() + 1)
                            * np.nanmedian(masked_spacing)) if n_total else 0.0
        n_shallow = n_deep = 0
        n_mid = n_total

    return {
        'index':          (iz_arr, iy_arr, ix_arr),
        'volume_km3':     vol,
        'vert_extent_km': vert_extent,
        'n_pts_total':    n_total,
        'n_pts_shallow':  n_shallow,
        'n_pts_mid':      n_mid,
        'n_pts_deep':     n_deep,
    }
