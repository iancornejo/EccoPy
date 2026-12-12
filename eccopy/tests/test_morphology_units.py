"""ClassificationParams.pixel_size (1.2): morphology sizes in the data's
units, as Euclidean ellipses scaled to the grid, so the same settings mean
the same distances on any grid. None keeps MATLAB's pixel shapes."""

import numpy as np
import pytest

from eccopy import eccopy1d, eccopy2d_v
from eccopy.core.classification import _ellipse, class_basic
from eccopy.core.disk import disk_neighborhood
from eccopy.params import ClassificationParams, WindowSpec, run_kwargs_from_config


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("r", range(0, 9))
def test_equal_axes_give_the_euclidean_disk(r):
    assert np.array_equal(_ellipse(float(r), float(r)), disk_neighborhood(r, n=0))


def test_ellipse_shapes():
    e = _ellipse(4.0, 1.5)
    assert e.shape == (3, 9) and e[1].all() and e[0, 4] and not e[0, 0]
    assert _ellipse(0.4, 3.0).shape == (7, 1)          # a vertical line
    assert _ellipse(0.2, 0.3).tolist() == [[True]]


def _conv(seed, nz=40, nx=400):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:nz, 0:nx]
    conv = rng.uniform(0, 0.35, (nz, nx))
    for _ in range(10):
        cy, cx = rng.uniform(0, nz), rng.uniform(0, nx)
        conv[((yy - cy) / rng.uniform(2, 10)) ** 2 + ((xx - cx) / rng.uniform(2, 20)) ** 2 < 1] = \
            rng.uniform(0.45, 0.9)
    conv[:, 180:260] = np.nan
    return conv


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("scale", [(1.0, 1.0), (0.3, 4.0), (2.5, 0.5)])
def test_scaled_shapes_stretches_equal_the_whole_array(seed, scale):
    conv = _conv(seed)
    melt = np.where(np.arange(40)[:, None] < 15, 10.0, 20.0) + 0 * conv
    kw = dict(enlarge_mixed=4, enlarge_conv=3, melt=melt, scale=scale, min_feature_area=6)
    assert _same(class_basic(conv, 0.4, 0.5, stretches=False, **kw),
                 class_basic(conv, 0.4, 0.5, **kw))


def test_scale_one_is_close_to_matlabs_shapes():
    # Same sizes, Euclidean disks and one-step closings instead of MATLAB's
    # octagons and decomposed closings: close, not identical.
    conv = _conv(1)
    a = class_basic(conv, 0.4, 0.5, enlarge_mixed=5, enlarge_conv=5)
    b = class_basic(conv, 0.4, 0.5, enlarge_mixed=5, enlarge_conv=5, scale=(1.0, 1.0))
    m = np.isfinite(a)
    assert 0 < np.mean(a[m] != b[m]) < 0.15


def _curtain(dx_km):
    """One convective core 10 km wide on a grid of dx_km columns, 125 m bins."""
    nx = int(round(400 / dx_km))
    x = np.arange(nx) * dx_km
    z = np.arange(80) * 0.125 + 0.0625
    rng = np.random.default_rng(0)
    dbz = 20 + rng.normal(0, 0.5, (80, nx))
    core = np.abs(x - 200) < 5
    dbz[:60, core] = np.where(np.arange(core.sum()) % 2, 30.0, 55.0)[None, :]
    return dbz, z, x


def test_pixel_size_gives_the_same_reach_on_any_grid():
    cp = ClassificationParams(enlarge_mixed=5, enlarge_conv=5, pixel_size=(1.0, 0.125))
    widths = {}
    for dx in (1.0, 2.5, 5.0):
        dbz, z, x = _curtain(dx)
        r = eccopy2d_v.run(dbz, z, x, window=WindowSpec((5, "km")), class_params=cp)
        conv_cols = x[(r.echo_type == 3).any(axis=0)]
        widths[dx] = conv_cols.max() - conv_cols.min()
        assert r.config["class_params"]["pixel_size"] == [1.0, 0.125]
    # In pixels the convective area spreads 5 columns either side: 10 km at
    # 1 km, 50 km at 5 km. In km it stays within a few km of the same width.
    assert max(widths.values()) - min(widths.values()) < 10.0
    dbz, z, x = _curtain(5.0)
    px = eccopy2d_v.run(dbz, z, x, window=WindowSpec((5, "km")),
                        class_params=ClassificationParams(enlarge_mixed=5, enlarge_conv=5))
    cols = x[(px.echo_type == 3).any(axis=0)]
    assert cols.max() - cols.min() > widths[5.0] + 20


def test_run_config_round_trip_and_eccopy1d():
    dbz, z, x = _curtain(2.0)
    cp = ClassificationParams(pixel_size=(1.0, 0.25))
    r = eccopy2d_v.run(dbz, z, x, window=WindowSpec((5, "km")), class_params=cp)
    again = eccopy2d_v.run(dbz, z, x, **run_kwargs_from_config(r.config))
    assert _same(again.echo_type, r.echo_type)
    a = eccopy1d.run(dbz[10], x, window=WindowSpec((5, "km")))
    b = eccopy1d.run(dbz[10], x, window=WindowSpec((5, "km")),
                     class_params=ClassificationParams(pixel_size=(4.0, 1.0)))
    assert not _same(a.echo_type, b.echo_type)


def test_pixel_size_validation():
    for bad in ((1.0,), (1.0, 0.0), (-1, 1), ("a", 1)):
        with pytest.raises((ValueError, TypeError)):
            ClassificationParams(pixel_size=bad)
    cp = ClassificationParams(pixel_size=[2, 0.5])
    assert cp.pixel_size == (2.0, 0.5)
    assert ClassificationParams.from_dict(cp.to_dict()) == cp
