"""TITAN interval clumping (min_overlap_for_convective_clumps)."""

import numpy as np
import pytest
from scipy.ndimage import generate_binary_structure, label

from eccopy import eccopy2d_h, eccopy3d
from eccopy.core.interval_clumping import interval_labels
from eccopy.params import ClassificationParams

from ._reference_impls.interval_clumping_reference import interval_labels_reference


def _masks():
    rng = np.random.default_rng(0)
    for shape in ((4, 20, 30), (25, 40), (1, 15, 60)):
        for p in (0.35, 0.55, 0.7):
            yield rng.random(shape) < p


def test_overlap_one_is_face_connectivity():
    for m in _masks():
        got, n = interval_labels(m, 1)
        want, nw = label(m, structure=generate_binary_structure(m.ndim, 1))
        assert n == nw and np.array_equal(got, want)


def test_overlap_zero_joins_diagonal_runs():
    # Runs in neighbouring rows or levels touching at a corner join:
    # neighbours are x +-1 in the row, and x-1..x+1 one row or level away.
    for m in _masks():
        st = np.zeros((3,) * m.ndim, dtype=bool)
        if m.ndim == 2:
            st[1, :] = True
            st[0, :] = st[2, :] = True
        else:
            st[1, 1, :] = True
            st[1, 0, :] = st[1, 2, :] = True
            st[0, 1, :] = st[2, 1, :] = True
        got, n = interval_labels(m, 0)
        want, nw = label(m, structure=st)
        assert n == nw and np.array_equal(got, want)


@pytest.mark.parametrize("overlap", [2, 3, 5, -1, -2])
def test_matches_plain_reference(overlap):
    for m in _masks():
        got, n = interval_labels(m, overlap)
        want, nw = interval_labels_reference(m, overlap)
        assert n == nw and np.array_equal(got, want)


def test_overlap_counts_columns():
    m = np.zeros((2, 12), dtype=bool)
    m[0, 0:6] = True
    m[1, 4:10] = True                         # overlap of 2 columns
    assert interval_labels(m, 2)[1] == 1
    assert interval_labels(m, 3)[1] == 2


def test_equal_begin_link_is_one_way_as_in_titan():
    a = np.zeros((2, 25), dtype=bool)
    a[0, 5] = True
    a[1, 5:21] = True
    # Seeded from the short run, the link (the other run's length, 16)
    # holds; seeded from the long run, it does not (length 1 < 3).
    assert interval_labels(a, 3)[1] == 1
    assert interval_labels(a[::-1], 3)[1] == 2


def test_runs_through_eccopy3d_and_eccopy2d_h():
    rng = np.random.default_rng(4)
    nz, ny, nx = 6, 60, 60
    yy, xx = np.mgrid[0:ny, 0:nx]
    base = 20 + 25 * np.exp(-((yy - 30) ** 2 + (xx - 30) ** 2) / 120.0)
    dbz = np.stack([base + rng.normal(0, 4, (ny, nx)) for _ in range(nz)])
    z = np.arange(nz) + 0.5
    kw = dict(height=z, window=5.0)
    r1 = eccopy3d.run(dbz, z, np.arange(ny) * 1.0, np.arange(nx) * 1.0, **kw)
    cp1 = ClassificationParams(min_overlap_for_convective_clumps=1)
    same = eccopy3d.run(dbz, z, np.arange(ny) * 1.0, np.arange(nx) * 1.0, class_params=cp1, **kw)
    assert np.array_equal(r1.echo_type, same.echo_type)
    cp3 = ClassificationParams(min_overlap_for_convective_clumps=3)
    r3 = eccopy3d.run(dbz, z, np.arange(ny) * 1.0, np.arange(nx) * 1.0, class_params=cp3, **kw)
    assert r3.config["class_params"]["min_overlap_for_convective_clumps"] == 3
    conv = lambda e: np.isin(e, [30, 32, 34, 36, 38]).sum()
    assert conv(r3.echo_type) <= conv(r1.echo_type)
    h = eccopy2d_h.run(dbz[2], coords_y=np.arange(ny) * 1.0, coords_x=np.arange(nx) * 1.0,
                       window=5.0, class_params=cp3)
    assert np.isfinite(h.echo_type).any()
