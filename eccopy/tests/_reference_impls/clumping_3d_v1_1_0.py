"""
Frozen copy of EccoPy 1.1.0's 3-D clumping (find_clumps_3d and its
helpers) and set_echo_type_3d(), for cross-validation only. DO NOT use in
production.

EccoPy 1.2 forms cell spacing from 1-D axis spacing instead of a full
(Z, Y, X) array, labels each sub-clump within its own columns, grows
sub-clumps with a Numba queue instead of np.roll sweeps, stores clump
indices as int32 and runs set_echo_type_3d's second pass level by level.
All of that must reproduce this code bit for bit; test_lightweight_3d.py
compares the two.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import label, find_objects

from eccopy.eccopy3d.clumping import _STRUCT_4, _STRUCT_6
from eccopy.core.classification import (
    CATEGORY_MISSING, CATEGORY_MIXED, CATEGORY_STRATIFORM_LOW,
    CATEGORY_STRATIFORM_MID, CATEGORY_STRATIFORM_HIGH,
    CATEGORY_CONVECTIVE_ELEVATED, CATEGORY_CONVECTIVE_SHALLOW,
    CATEGORY_CONVECTIVE_MID, CATEGORY_CONVECTIVE_DEEP,
)


def find_clumps_3d_v1_1_0(convectivity: np.ndarray,
                   spacing: np.ndarray,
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
                   dz0_km: Optional[float] = None) -> List[dict]:
    """
    Find 3-D convective clumps using the real two-stage dual-threshold
    algorithm (see module docstring for the full port description).

    Parameters
    ----------
    convectivity : np.ndarray, shape (Z, Y, X)
    spacing : np.ndarray, shape (Z, Y, X)
        Local point-to-point spacing, km. Used to compute each grid
        cell's volume (spacing^3) for volume filters and geometry.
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

    Returns
    -------
    clumps : list of dicts, each with:
        index (a (iz_arr, iy_arr, ix_arr) tuple of integer index arrays -
            use as echo_type[clump['index']] = ...),
        volume_km3, vert_extent_km,
        n_pts_total, n_pts_shallow, n_pts_mid, n_pts_deep
    """
    convectivity = np.asarray(convectivity, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != convectivity.shape:
        raise ValueError(
            f"spacing shape {spacing.shape} must match convectivity shape "
            f"{convectivity.shape}"
        )

    use_height = height_km is not None
    use_temp = (not use_height) and (temp is not None)
    if use_height:
        height_km = np.asarray(height_km, dtype=float)
    elif use_temp:
        temp = np.asarray(temp, dtype=float)

    def _geom_for_mask(local_mask, bbox, local_spacing, local_height, local_temp):
        return _compute_geom(
            local_mask, bbox, local_spacing, local_height, local_temp,
            shallow_threshold_ht, deep_threshold_ht,
            shallow_threshold_temp, deep_threshold_temp,
        )

    # ------------------------------------------------------------
    # Fallback: no dual thresholds -- single-stage labeling at min_conv,
    # straight volume filter. Matches loadClumpVector's non-dual branch.
    # ------------------------------------------------------------
    if not use_dual_thresholds:
        active = (~np.isnan(convectivity)) & (convectivity >= min_conv)
        labeled, n_clumps = label(active, structure=_STRUCT_6)
        if n_clumps == 0:
            return []
        bboxes = find_objects(labeled, max_label=n_clumps)
        clumps = []
        for cid, bbox in enumerate(bboxes, start=1):
            if bbox is None:
                continue
            local_mask = labeled[bbox] == cid
            local_spacing = spacing[bbox]
            local_height = height_km[bbox] if use_height else None
            local_temp = temp[bbox] if use_temp else None
            clump = _geom_for_mask(local_mask, bbox, local_spacing, local_height, local_temp)
            if clump['volume_km3'] >= min_vol_km3:
                clumps.append(clump)
        return clumps

    # ------------------------------------------------------------
    # Stage 1: primary envelope clumping
    # ------------------------------------------------------------
    if dx_km is None or dy_km is None or dz0_km is None:
        raise ValueError(
            "dx_km, dy_km, and dz0_km are required when use_dual_thresholds=True"
        )

    active_primary = (~np.isnan(convectivity)) & (convectivity >= min_conv)
    labeled_primary, n_primary = label(active_primary, structure=_STRUCT_6)
    if n_primary == 0:
        return []

    bboxes = find_objects(labeled_primary, max_label=n_primary)

    clumps: List[dict] = []
    for cid, bbox in enumerate(bboxes, start=1):
        if bbox is None:
            continue

        primary_mask = labeled_primary[bbox] == cid
        local_conv = convectivity[bbox]
        local_spacing = spacing[bbox]
        local_height = height_km[bbox] if use_height else None
        local_temp = temp[bbox] if use_temp else None

        primary_vol = float(np.sum(local_spacing[primary_mask] ** 3))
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
        for sub_mask in sub_masks:
            clump = _geom_for_mask(sub_mask, bbox, local_spacing, local_height, local_temp)
            if clump['volume_km3'] >= min_vol_km3:
                clumps.append(clump)

    return clumps


def _dual_threshold_split(primary_mask: np.ndarray,
                          local_conv: np.ndarray,
                          secondary_threshold: float,
                          all_frac: float,
                          each_frac: float,
                          each_km2: float,
                          dx_km: float,
                          dy_km: float,
                          dz0_km: float) -> List[np.ndarray]:
    """
    Port of ClumpingDualThresh::compute() for ONE primary clump, already
    restricted to its local bounding box.

    Returns a list of 3-D boolean masks (same local shape as
    primary_mask), one per accepted sub-clump -- or a single-element list
    containing primary_mask unchanged if splitting wasn't valid.
    """
    # (a) composite: max convectivity among the CLUMP'S OWN member voxels
    # per (y, x) column (not the whole column of the input grid).
    masked_conv = np.where(primary_mask, local_conv, -np.inf)
    composite = np.max(masked_conv, axis=0)
    footprint = np.any(primary_mask, axis=0)
    composite = np.where(footprint, composite, np.nan)

    n_comp = int(np.sum(footprint))  # envelope footprint size (pixels)
    if n_comp == 0:
        return [primary_mask]

    # (b) 2-D label the composite at the secondary threshold
    active_secondary = footprint & (composite >= secondary_threshold)
    labeled_sec, n_secondary = label(active_secondary, structure=_STRUCT_4)

    if n_secondary == 0:
        return [primary_mask]

    # (c) validity of each candidate sub-clump
    sizes = np.array([np.sum(labeled_sec == i) for i in range(1, n_secondary + 1)])
    sum_size = float(np.sum(sizes))
    frac_all_parts = sum_size / n_comp

    pseudo_vol_km3 = sizes.astype(float) * dx_km * dy_km * dz0_km  # QUIRK, see module docstring
    frac_each = sizes.astype(float) / n_comp
    valid = (frac_each >= each_frac) & (pseudo_vol_km3 >= each_km2)
    n_large_enough = int(np.sum(valid))

    # (d) give up splitting -> use original clump unchanged
    if (frac_all_parts < all_frac) or (n_large_enough < 2):
        return [primary_mask]

    # renumber valid sub-clumps 1..n_large_enough, in original label order
    valid_grid = np.zeros_like(labeled_sec, dtype=int)
    next_id = 0
    for i in range(1, n_secondary + 1):
        if valid[i - 1]:
            next_id += 1
            valid_grid[labeled_sec == i] = next_id

    # (e) grow valid sub-clumps back out to fill the full envelope
    grown_grid = _grow_regions(valid_grid, composite, footprint)

    # (f) re-mask the primary clump's own 3-D voxels by grown sub-region,
    # 3-D label each, keep only the largest fragment if it splits
    out_masks = []
    for sub_id in range(1, next_id + 1):
        column_mask = (grown_grid == sub_id)  # (Y, X)
        sub_mask_3d = primary_mask & column_mask[np.newaxis, :, :]
        if not np.any(sub_mask_3d):
            continue
        labeled_3d, n3d = label(sub_mask_3d, structure=_STRUCT_6)
        if n3d <= 1:
            out_masks.append(sub_mask_3d)
        else:
            # keep only the largest connected fragment
            counts = np.bincount(labeled_3d.ravel())
            counts[0] = 0  # ignore background
            best = int(np.argmax(counts))
            out_masks.append(labeled_3d == best)

    if not out_masks:
        # shouldn't normally happen, but fall back safely
        return [primary_mask]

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

    Vectorized: each iteration considers all 4 neighbour directions at
    once (rather than the C++'s randomized single-cell visit order).
    Ties (identical composite values among competing neighbours) are
    broken by direction-scan order -- a negligible difference on real
    floating-point convectivity data.
    """
    grown = seed_grid.copy()
    # value grid used for comparisons; unassigned/out-of-footprint cells
    # act as always-losing neighbours (-inf) so they never propagate.
    vals = np.where(footprint, value_grid, -np.inf)

    unassigned = footprint & (grown == 0)
    if not np.any(unassigned):
        return grown

    while True:
        best_val = np.full(grown.shape, -np.inf)
        best_id = np.zeros(grown.shape, dtype=int)

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb_id = np.roll(np.roll(grown, dy, axis=0), dx, axis=1)
            nb_val = np.roll(np.roll(vals, dy, axis=0), dx, axis=1)
            # zero-out wrapped-around edges (roll wraps; we don't want that)
            if dy == -1:
                nb_id[-1, :] = 0; nb_val[-1, :] = -np.inf
            elif dy == 1:
                nb_id[0, :] = 0; nb_val[0, :] = -np.inf
            if dx == -1:
                nb_id[:, -1] = 0; nb_val[:, -1] = -np.inf
            elif dx == 1:
                nb_id[:, 0] = 0; nb_val[:, 0] = -np.inf

            better = (nb_id > 0) & (nb_val > best_val)
            best_val = np.where(better, nb_val, best_val)
            best_id = np.where(better, nb_id, best_id)

        can_grow = unassigned & (best_id > 0)
        if not np.any(can_grow):
            break  # converged (or isolated unreachable cells -- shouldn't
                    # happen since footprint is 4-connected by construction
                    # of the original clump's projection, but be safe)

        grown = np.where(can_grow, best_id, grown)
        unassigned = footprint & (grown == 0)
        if not np.any(unassigned):
            break

    return grown


def _compute_geom(local_mask: np.ndarray,
                  bbox: Tuple[slice, slice, slice],
                  local_spacing: np.ndarray,
                  local_height_km: Optional[np.ndarray],
                  local_temp: Optional[np.ndarray],
                  shallow_threshold_ht: float,
                  deep_threshold_ht: float,
                  shallow_threshold_temp: float,
                  deep_threshold_temp: float) -> dict:
    """
    Compute volume, vertical extent, and shallow/mid/deep point counts
    for ONE clump, given arrays already cropped to that clump's bounding
    box - so every operation here touches only the clump's small local
    volume, not the full grid.
    """
    iz_local, iy_local, ix_local = np.where(local_mask)
    n_total = len(iz_local)

    z0 = bbox[0].start
    y0 = bbox[1].start
    x0 = bbox[2].start
    iz_arr = iz_local + z0
    iy_arr = iy_local + y0
    ix_arr = ix_local + x0

    cell_vol = local_spacing[local_mask] ** 3
    vol = float(np.sum(cell_vol))

    if local_height_km is not None:
        h = local_height_km[local_mask]
        vert_extent = float(np.nanmax(h) - np.nanmin(h))
        # NOTE: <= for shallow (not <) to match ConvStratFinder::
        # StormClump::computeGeom() exactly: "zKm <= shallowBoundaryKm".
        n_shallow = int(np.sum(h <= shallow_threshold_ht))
        n_deep = int(np.sum(h >= deep_threshold_ht))
        n_mid = n_total - n_shallow - n_deep
    elif local_temp is not None:
        t = local_temp[local_mask]
        vert_extent = float((iz_local.max() - iz_local.min() + 1)
                            * np.nanmedian(local_spacing[local_mask]))
        n_shallow = int(np.sum(t >= shallow_threshold_temp))
        n_deep = int(np.sum(t < deep_threshold_temp))
        n_mid = n_total - n_shallow - n_deep
    else:
        vert_extent = float((iz_local.max() - iz_local.min() + 1)
                            * np.nanmedian(local_spacing[local_mask])) if n_total else 0.0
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


def set_echo_type_3d_v1_1_0(convectivity: np.ndarray,
                     clumps: list,
                     height_km: Optional[np.ndarray] = None,
                     temp: Optional[np.ndarray] = None,
                     shallow_threshold_ht: float = 4.5,
                     deep_threshold_ht: float = 9.0,
                     shallow_threshold_temp: float = 0.0,
                     deep_threshold_temp: float = -12.0,
                     terrain_ht_km: Optional[np.ndarray] = None,
                     min_ht_agl_for_mid: float = 2.0,
                     min_ht_agl_for_deep: float = 4.0,
                     max_conv_for_strat: float = 0.4,
                     min_conv_for_conv: float = 0.5,
                     min_vol_km3: float = 20.0,
                     min_vert_extent_km: float = 1.0,
                     min_conv_frac_deep: float = 0.05,
                     min_conv_frac_shallow: float = 0.95,
                     max_shallow_frac_elevated: float = 0.05,
                     max_deep_frac_elevated: float = 0.25,
                     min_strat_frac_strat_below: float = 0.9) -> np.ndarray:
    """
    Assign 3-D echo type codes.

    *** WARNING: this function has NOT been re-validated against this
    session's findings (border_value fix, exact disk masks, sequential
    closing mechanism). It still uses height-threshold logic for
    shallow/mid/deep, which does not apply to the 2-D case
    (class_sub_2d) -- the real algorithm there uses melt/temp instead.
    Whether the 3-D C++ reference (ConvStratFinder) genuinely differs
    from the 2-D MATLAB reference (f_classSub.m) in this respect, or
    whether this function has the same undiscovered bug, has not been
    checked. Do not treat this function as validated. ***

    Exact port of ConvStratFinder::_setEchoType3D() two-pass structure:

    Pass 1: For each clump, call _clump_category() - sets convective pixels.
    Pass 2: Loop all remaining pixels:
              - conv missing or 0 → skip (stays MISSING)
              - conv > max_conv_for_strat → MIXED
              - conv <= max_conv_for_strat → low/mid/high stratiform code,
                based on EITHER height_km OR temp (whichever is supplied)

    If both height_km and temp are None, every non-clump, non-mixed point
    with valid convectivity is simply MIXED-or-missing - pass a basic
    classification mode (CATEGORY_MIXED only, no low/mid/high distinction)
    by leaving both arguments unset; clump pixels are still differentiated
    into shallow/mid/deep/elevated.

    Parameters
    ----------
    convectivity : np.ndarray, shape (nz, ny, nx)
    clumps : list of dicts (see find_clumps_3d / _clump_category)
    height_km : np.ndarray, shape (nz, ny, nx), optional
        Height field, km MSL.
    temp : np.ndarray, shape (nz, ny, nx), optional
        Temperature field, °C.
    shallow_threshold_ht, deep_threshold_ht : float, km
    shallow_threshold_temp, deep_threshold_temp : float, °C
    terrain_ht_km : np.ndarray, shape (ny, nx), optional
    min_ht_agl_for_mid, min_ht_agl_for_deep : float, km
    max_conv_for_strat, min_conv_for_conv, min_vol_km3,
    min_vert_extent_km, min_conv_frac_deep, min_conv_frac_shallow,
    max_shallow_frac_elevated, max_deep_frac_elevated,
    min_strat_frac_strat_below : float

    Returns
    -------
    echo_type : np.ndarray, shape (nz, ny, nx), int16
    """
    nz, ny, nx = convectivity.shape
    echo_type = np.zeros((nz, ny, nx), dtype=np.int16)

    use_height = height_km is not None
    use_temp = (not use_height) and (temp is not None)

    if use_height:
        height_km = np.asarray(height_km, dtype=float)
        shallow_bnd = np.full((ny, nx), shallow_threshold_ht)
        deep_bnd = np.full((ny, nx), deep_threshold_ht)
        if terrain_ht_km is not None:
            terrain_ht_km = np.asarray(terrain_ht_km, dtype=float)
            shallow_bnd = np.maximum(shallow_bnd, terrain_ht_km + min_ht_agl_for_mid)
            deep_bnd = np.maximum(deep_bnd, terrain_ht_km + min_ht_agl_for_deep)
    elif use_temp:
        temp = np.asarray(temp, dtype=float)

    # Pass 1 - assign convective pixels via clumps
    for clump in clumps:
        category = _clump_category(
            clump, min_vol_km3, min_vert_extent_km,
            min_conv_frac_deep, min_conv_frac_shallow,
            max_shallow_frac_elevated, max_deep_frac_elevated,
            min_strat_frac_strat_below,
            convectivity, min_conv_for_conv,
        )
        echo_type[clump['index']] = category

    # Pass 2 - stratiform/mixed for remaining points
    unassigned = (echo_type == CATEGORY_MISSING)
    has_conv = unassigned & ~np.isnan(convectivity) & (convectivity != 0)

    mixed_mask = has_conv & (convectivity > max_conv_for_strat)
    echo_type[mixed_mask] = CATEGORY_MIXED

    strat_mask = has_conv & ~mixed_mask
    if use_height:
        ht_broadcast = height_km
        sh_b = shallow_bnd[np.newaxis, :, :]
        dp_b = deep_bnd[np.newaxis, :, :]
        echo_type[strat_mask & (ht_broadcast <= sh_b)] = CATEGORY_STRATIFORM_LOW
        echo_type[strat_mask & (ht_broadcast >= dp_b)] = CATEGORY_STRATIFORM_HIGH
        echo_type[strat_mask & (ht_broadcast > sh_b) & (ht_broadcast < dp_b)] = CATEGORY_STRATIFORM_MID
    elif use_temp:
        echo_type[strat_mask & (temp >= shallow_threshold_temp)] = CATEGORY_STRATIFORM_LOW
        echo_type[strat_mask & (temp < shallow_threshold_temp)
                  & (temp >= deep_threshold_temp)] = CATEGORY_STRATIFORM_MID
        echo_type[strat_mask & (temp < deep_threshold_temp)] = CATEGORY_STRATIFORM_HIGH
    else:
        echo_type[strat_mask] = CATEGORY_MIXED

    return echo_type


def _clump_category(clump: dict,
                    min_vol_km3: float,
                    min_vert_extent_km: float,
                    min_conv_frac_deep: float,
                    min_conv_frac_shallow: float,
                    max_shallow_frac_elevated: float,
                    max_deep_frac_elevated: float,
                    min_strat_frac_strat_below: float,
                    convectivity: np.ndarray,
                    min_conv_for_conv: float) -> int:
    """
    Determine echo type category for one clump.
    Port of ConvStratFinder::StormClump::setEchoType().

    Decision tree (matching C++ exactly):
      1. vol < min_vol_km3 OR vert_extent < min_vert_extent → MIXED
      2. fracShallow < max_shallow_frac_elevated
         AND stratiformBelow()
           → if fracDeep < max_deep_frac_elevated → ELEVATED
           → else → MIXED
      3. fracShallow > min_conv_frac_shallow → SHALLOW
      4. fracDeep > min_conv_frac_deep → DEEP
      5. else → MID
    """
    if (clump['volume_km3'] < min_vol_km3 or
            clump['vert_extent_km'] < min_vert_extent_km):
        return CATEGORY_MIXED

    n_total = max(clump['n_pts_total'], 1)
    frac_shallow = clump['n_pts_shallow'] / n_total
    frac_deep    = clump['n_pts_deep']    / n_total

    if frac_shallow < max_shallow_frac_elevated:
        if _strat_below(clump['index'], convectivity, min_conv_for_conv,
                        min_strat_frac_strat_below):
            if frac_deep < max_deep_frac_elevated:
                return CATEGORY_CONVECTIVE_ELEVATED
            else:
                return CATEGORY_MIXED

    if frac_shallow > min_conv_frac_shallow:
        return CATEGORY_CONVECTIVE_SHALLOW
    if frac_deep > min_conv_frac_deep:
        return CATEGORY_CONVECTIVE_DEEP
    return CATEGORY_CONVECTIVE_MID


def _strat_below(index: Tuple[np.ndarray, np.ndarray, np.ndarray],
                 convectivity: np.ndarray,
                 min_conv_for_conv: float,
                 min_strat_frac: float) -> bool:
    """
    Check for stratiform echo in the plane IMMEDIATELY below each clump pixel.

    Port of ConvStratFinder::StormClump::stratiformBelow():
      - If any clump pixel is at iz==0, return False immediately.
      - For each (iz, iy, ix) in clump, look at convectivity[iz-1, iy, ix].
      - missing → nMiss++
      - < min_conv_for_conv → nStrat++
      - fractionStrat = nStrat / (nMiss + nStrat) > min_strat_frac → True

    Parameters
    ----------
    index : tuple of (iz_arr, iy_arr, ix_arr) - matches clump['index']
        from find_clumps_3d(), shape (Z, Y, X) convention.
    convectivity : np.ndarray, shape (Z, Y, X)

    `index` is a (Z, Y, X)-ordered tuple from np.where(); the vertical
    step decrements iz_arr, the first axis.
    """
    iz_arr, iy_arr, ix_arr = index
    if len(iz_arr) == 0:
        return False
    if iz_arr.min() == 0:
        return False

    below = convectivity[iz_arr - 1, iy_arr, ix_arr]
    n_miss = int(np.sum(np.isnan(below)))
    n_strat = int(np.sum(below < min_conv_for_conv))  # NaN-safe: NaN < x is False

    n_total = n_miss + n_strat
    if n_total == 0:
        return False
    return (n_strat / n_total) > min_strat_frac