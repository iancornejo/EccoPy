"""class_basic() grows areas one independent stretch of columns at a time
(1.2): the same result as the whole array, much faster on long, sparse
curtains. The whole-array fallbacks are still decided over every stretch."""

import numpy as np
import pytest
from scipy.ndimage import label

from eccopy import eccopy2d_v
from eccopy.core.classification import (_CONN8, _pixels_by_label, class_basic,
                                        independent_stretches)
from eccopy.params import WindowSpec


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def _sparse(seed, nz=30):
    rng = np.random.default_rng(seed)
    nx = int(rng.integers(200, 1500))
    conv = np.full((nz, nx), np.nan)
    for _ in range(int(rng.integers(1, 7))):
        c0 = int(rng.integers(0, nx - 20))
        w, h = int(rng.integers(1, 20)), int(rng.integers(1, nz))
        conv[:h, c0:c0 + w] = rng.uniform(0, 0.9, (h, w))
    return conv


@pytest.mark.parametrize("seed", range(40))
def test_stretches_equal_the_whole_array(seed):
    conv = _sparse(seed)
    rng = np.random.default_rng(1000 + seed)
    kw = dict(enlarge_mixed=int(rng.integers(0, 6)), enlarge_conv=int(rng.integers(0, 6)),
              min_feature_area=int(rng.choice([1, 1, 5])),
              connect_line_px=int(rng.choice([100, 100, 9])),
              erode_radius=int(rng.choice([3, 3, 1])))
    melt = np.where(np.arange(conv.shape[0])[:, None] < 12, 10.0, 20.0) + 0 * conv
    for m in (None, melt):
        assert _same(class_basic(conv, 0.4, 0.5, melt=m, stretches=False, **kw),
                     class_basic(conv, 0.4, 0.5, melt=m, **kw))


def test_the_erosion_fallback_is_decided_over_every_stretch():
    # Left: a lone mixed pixel the 3-pixel erosion removes. Right, far away:
    # a large area that survives. On the whole array the erosion leaves
    # something, so there is no fallback and the lone pixel goes, not just
    # within its own stretch.
    conv = np.full((20, 1200), np.nan)
    conv[:, :40] = 0.1
    conv[5, 20] = 0.45
    conv[:, 1000:1100] = 0.1
    conv[2:18, 1020:1080] = 0.45
    whole = class_basic(conv, 0.4, 0.5, stretches=False)
    assert len(independent_stretches(np.nanmax(conv, axis=0) >= 0.4, 100, [(0, 0), (0, 0)], 3)) == 2
    assert whole[5, 20] == 1
    assert _same(class_basic(conv, 0.4, 0.5), whole)
    # Only lone pixels: the erosion leaves nothing anywhere, so both keep them.
    conv[2:18, 1020:1080] = 0.1
    conv[9, 1050] = 0.45
    whole = class_basic(conv, 0.4, 0.5, stretches=False)
    assert whole[5, 20] == 2 and whole[9, 1050] == 2
    assert _same(class_basic(conv, 0.4, 0.5), whole)


def test_independent_stretches_cover_every_active_column_apart():
    active = np.zeros(3000, bool)
    active[[10, 11, 50, 900, 901, 2990]] = True
    segs = independent_stretches(active, 100, [(5, 15), (5, 25)], 3)
    covered = np.zeros(3000, bool)
    for s in segs:
        assert not covered[s].any()          # no overlap
        covered[s] = True
    assert covered[active].all()
    assert len(segs) == 3                    # 10-50, 900-901 and 2990
    assert independent_stretches(np.zeros(10, bool), 100, [(5, 15)], 3) == []


@pytest.mark.parametrize("seed", range(5))
def test_pixels_by_label_matches_np_where(seed):
    mask = np.random.default_rng(seed).random((40, 90)) < 0.35
    lab, n = label(mask, structure=_CONN8)
    got = _pixels_by_label(lab, n)
    assert len(got) == n
    for ii in range(1, n + 1):
        assert np.array_equal(got[ii - 1], np.where((lab == ii).ravel())[0])


def test_run_on_a_long_sparse_curtain():
    rng = np.random.default_rng(4)
    nz, nx = 60, 6000
    z = np.arange(nz) * 0.25
    x = np.arange(nx) * 1.0
    dbz = np.full((nz, nx), np.nan)
    for c0 in (100, 1500, 1580, 4000, 5900):
        w = int(rng.integers(20, 90))
        dbz[:40, c0:c0 + w] = 25 + 12 * np.cos(np.arange(w) / 3.0)[None, :] \
            + rng.normal(0, 2, (40, w))
    temp = 25 - 6.5 * z
    melt = np.where(temp <= 0, 20.0, 10.0)
    height = np.broadcast_to(z[:, None], (nz, nx)).copy()
    r = eccopy2d_v.run(dbz, z, x, height=height, melt=melt, temp=temp,
                       window=WindowSpec((5, "km")), return_intermediates=True)
    whole = class_basic(r.convectivity, 0.4, 0.5,
                        melt=np.broadcast_to(melt[:, None], dbz.shape), enlarge_mixed=5,
                        enlarge_conv=5, stretches=False)
    assert _same(r.echo_basic, whole)
