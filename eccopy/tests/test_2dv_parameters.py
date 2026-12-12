"""f_classBasic.m's and f_classSub.m's fixed sizes and thresholds as
ClassificationParams fields (1.2): the defaults reproduce the MATLAB
literals, and other values reach the step they belong to."""

import numpy as np
import pytest

from eccopy import eccopy1d, eccopy2d_v, presets
from eccopy.core.classification import (_bwareaopen, class_basic, class_basic_options,
                                        class_sub_2d, class_sub_options)
from eccopy.core.temperature import levels_from_heights
from eccopy.params import ClassificationParams, run_kwargs_from_config

from ._reference_impls.class_sub_reference import _regions_8, class_sub_reference
from .test_near_radar import _inputs


def _conv_field(seed, nz=50, nx=240):
    """Convectivity with blobs of every size, missing pixels and a gap."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:nz, 0:nx]
    conv = rng.uniform(0.0, 0.35, (nz, nx))
    for _ in range(14):
        cy, cx = rng.uniform(0, nz), rng.uniform(0, nx)
        ry, rx = rng.uniform(0.6, 10), rng.uniform(0.6, 20)
        conv[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1] = rng.uniform(0.42, 0.9)
    conv[rng.random((nz, nx)) < 0.02] = np.nan
    conv[:, 110:118] = np.nan
    return conv


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


# ---------------------------------------------------------------- defaults

def test_defaults_are_the_matlab_literals():
    cp = ClassificationParams()
    assert (cp.min_feature_area, cp.connect_line_px, cp.close_mixed, cp.close_conv,
            cp.erode_radius) == (1, 100, None, None, 3)
    assert (cp.rain_check_below_frac, cp.rain_check_strat_frac,
            cp.rain_check_min_thickness) == (0.8, 0.8, 5)
    sub = class_sub_options(cp)
    assert sub == dict(surf_alt_lim=0.0, min_ht_mid_m=2000.0, min_ht_deep_m=4000.0,
                       near_surface_m=500.0, divergence_temp_c=-25.0,
                       near_radar_pixels=10, near_radar_ground_m=500.0)


@pytest.mark.parametrize("seed", range(4))
def test_class_basic_options_from_default_params_change_nothing(seed):
    conv = _conv_field(seed)
    melt = np.where(np.arange(conv.shape[0])[:, None] < 20, 10.0, 20.0) + 0 * conv
    for m in (None, melt):
        plain = class_basic(conv, 0.4, 0.5, melt=m, enlarge_mixed=5, enlarge_conv=5)
        opts = class_basic(conv, 0.4, 0.5, melt=m, **class_basic_options(ClassificationParams()))
        assert _same(plain, opts)


@pytest.mark.parametrize("seed", range(4))
def test_explicit_closing_radii_equal_matlabs_multiples(seed):
    conv = _conv_field(seed)
    for e in (2, 3, 5):
        plain = class_basic(conv, 0.4, 0.5, enlarge_mixed=e, enlarge_conv=e)
        explicit = class_basic(conv, 0.4, 0.5, enlarge_mixed=e, enlarge_conv=e,
                               close_mixed=3 * e, close_conv=5 * e)
        assert _same(plain, explicit)


# ---------------------------------------------------- min_feature_area (6a)

@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("min_area", [0, 1, 2, 5, 23])
def test_bwareaopen_matches_an_8_connected_reference(seed, min_area):
    mask = np.random.default_rng(seed).random((30, 50)) < 0.3
    want = np.zeros_like(mask)
    for pix in _regions_8(mask):
        if len(pix) >= min_area:
            want[pix[:, 0], pix[:, 1]] = True
    assert np.array_equal(_bwareaopen(mask, min_area), want)


def test_min_feature_area_drops_small_areas_and_only_them():
    nz, nx = 40, 200
    conv = np.full((nz, nx), 0.2)
    conv[10:13, 30:33] = 0.7               # 9 pixels, far from the rest
    conv[5:30, 120:160] = 0.7              # 1000 pixels
    plain = class_basic(conv, 0.4, 0.5, enlarge_mixed=5, enlarge_conv=5)
    cut = class_basic(conv, 0.4, 0.5, enlarge_mixed=5, enlarge_conv=5, min_feature_area=10)
    assert plain[11, 31] == 3 and cut[11, 31] == 1
    assert np.all(cut[:, :80] == 1)        # nothing left of the small area
    assert _same(plain[:, 80:], cut[:, 80:])
    assert _same(class_basic(conv, 0.4, 0.5, enlarge_mixed=5, enlarge_conv=5,
                             min_feature_area=9), plain)


# ------------------------------------------------ the other basic sizes

@pytest.mark.parametrize("kw", [dict(connect_line_px=8), dict(erode_radius=1),
                                dict(close_mixed=0), dict(close_conv=4)])
def test_each_basic_size_reaches_class_basic(kw):
    changed = [not _same(class_basic(_conv_field(s), 0.4, 0.5, enlarge_mixed=3, enlarge_conv=3),
                         class_basic(_conv_field(s), 0.4, 0.5, enlarge_mixed=3, enlarge_conv=3,
                                     **kw))
               for s in range(6)]
    assert any(changed)


def test_rain_check_thresholds():
    nz, nx = 20, 10
    conv = np.full((nz, nx), 0.2)
    conv[2:5, :] = 0.6                      # a band below the melting layer
    melt = np.full((nz, nx), 10.0)
    melt[10:, :] = 20.0
    none = class_basic(conv, 0.4, 0.5, enlarge_mixed=5, enlarge_conv=5)
    default = class_basic(conv, 0.4, 0.5, melt=melt, enlarge_mixed=5, enlarge_conv=5)
    assert not _same(default, none)        # the check drops the band
    for kw in (dict(rain_check_min_thickness=50), dict(rain_check_strat_frac=1.0),
               dict(rain_check_below_frac=1.0)):
        kept = class_basic(conv, 0.4, 0.5, melt=melt, enlarge_mixed=5, enlarge_conv=5, **kw)
        assert _same(kept, none), kw


# ------------------------------------------------------- sub-classification

_SUB_CASES = [
    {},
    dict(ht_mid=1500, ht_deep=6000),
    dict(near_surf=1200),
    dict(div=-15),
    dict(div=-40, ht_deep=0),
    dict(near_pix=2, near_ground=1500),
]
_NAMES = dict(ht_mid="min_ht_mid_m", ht_deep="min_ht_deep_m", near_surf="near_surface_m",
              div="divergence_temp_c", near_pix="near_radar_pixels",
              near_ground="near_radar_ground_m")


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("case", _SUB_CASES)
def test_class_sub_2d_parameters_match_the_line_by_line_reference(seed, case):
    cls, asl, topo, melt, temp, elev = _inputs(seed)
    kw = {_NAMES[k]: v for k, v in case.items()}
    for el in (elev, None):
        want = class_sub_reference(cls, asl, topo, melt, temp, el, 0, 200.0, **case)
        got = class_sub_2d(cls, asl, topo, melt, temp, elev=el,
                           first_row=None if el is None else 0, surf_alt_lim=200.0, **kw)
        assert _same(got, want)


def test_class_sub_parameters_change_the_codes_they_should():
    # Stratiform everywhere, one convective tower from the ground to 7 km
    # and one elevated cell from 2 to 6 km; 6.5 K/km from 25 degC.
    nz, nx = 60, 40
    asl = np.repeat((np.arange(nz) * 200.0 + 100)[:, None], nx, axis=1)
    temp = 25 - asl / 1000 * 6.5
    melt = np.where(temp <= 0, 20.0, 10.0)
    cls = np.ones((nz, nx))
    cls[:35, 5:10] = 3
    cls[10:30, 25:30] = 3
    base = class_sub_2d(cls, asl, 0.0, melt, temp)
    assert base[0, 7] == 36 and base[20, 27] == 32
    # A warmer divergence level: the tower is deep, more stratiform is high.
    warm = class_sub_2d(cls, asl, 0.0, melt, temp, divergence_temp_c=-15.0)
    assert warm[0, 7] == 38 and np.sum(warm == 18) > np.sum(base == 18)
    # A deeper near-surface layer: the elevated cell reaches the surface.
    assert class_sub_2d(cls, asl, 0.0, melt, temp, near_surface_m=2500.0)[20, 27] == 36
    # The 4-km floor moved up to 8 km: nothing below 8 km is deep or high.
    high_floor = class_sub_2d(cls, asl, 0.0, melt, temp, divergence_temp_c=-15.0,
                              min_ht_deep_m=8000.0)
    assert high_floor[0, 7] == 36
    assert not np.any(high_floor[asl < 8000] == 18)


# ------------------------------------------------------- through run()

def _curtain():
    rng = np.random.default_rng(5)
    nz, nx = 60, 500
    z = np.arange(nz) * 0.25 + 0.125
    x = np.arange(nx) * 0.5
    dbz = 18 + rng.normal(0, 1.0, (nz, nx))
    for c0 in (60, 200, 340):
        w = 30
        dbz[:44, c0:c0 + w] = 30 + 14 * np.cos(np.arange(w) / 3.0)[None, :]
    dbz[z > 11.0] = np.nan
    temp = 28 - 6.5 * z
    melt = np.where(temp <= 0, 20.0, 10.0)
    height = np.broadcast_to(z[:, None], (nz, nx)).copy()
    return dbz, z, x, height, melt, temp


def test_run_passes_the_new_fields_and_records_them():
    dbz, z, x, height, melt, temp = _curtain()
    kw = dict(height=height, melt=melt, temp=temp, window=WindowSpecKm(4))
    base = eccopy2d_v.run(dbz, z, x, **kw)
    warm = eccopy2d_v.run(dbz, z, x, class_params=ClassificationParams(divergence_temp_c=-5.0),
                          **kw)
    assert np.sum(warm.echo_type == 18) > np.sum(base.echo_type == 18)
    cp = ClassificationParams(divergence_temp_c=-5.0, min_feature_area=40, erode_radius=2)
    new = eccopy2d_v.run(dbz, z, x, class_params=cp, **kw)
    assert not _same(warm.echo_type, new.echo_type)
    assert new.config["class_params"]["divergence_temp_c"] == -5.0
    assert new.config["class_params"]["min_feature_area"] == 40
    again = eccopy2d_v.run(dbz, z, x, height=height, melt=melt, temp=temp,
                           **run_kwargs_from_config(new.config))
    assert _same(again.echo_type, new.echo_type)


def test_eccopy1d_reads_min_feature_area():
    rng = np.random.default_rng(2)
    n = 2000
    dbz = 20 + rng.normal(0, 1, n)
    dbz[300:304] += np.array([18, -14, 18, -14])     # a short convective burst
    dbz[1200:1300] += 15 * np.cos(np.arange(100))     # a long one
    x = np.arange(n) * 0.1
    base = eccopy1d.run(dbz, x, window=WindowSpecKm(1))
    cut = eccopy1d.run(dbz, x, window=WindowSpecKm(1),
                       class_params=ClassificationParams(min_feature_area=30))
    assert np.any(base.echo_type[280:330] > 1) and np.all(cut.echo_type[280:330] == 1)
    assert np.array_equal(base.echo_type[1150:1350], cut.echo_type[1150:1350])


def test_class_params_reject_bad_sizes():
    for kw in (dict(min_feature_area=2.5), dict(connect_line_px=0), dict(erode_radius=-1),
               dict(close_mixed=True), dict(near_radar_pixels="10")):
        with pytest.raises(ValueError):
            ClassificationParams(**kw)
    cp = ClassificationParams(min_feature_area=500.0, close_conv=np.int64(4))
    assert cp.min_feature_area == 500 and type(cp.min_feature_area) is int
    assert ClassificationParams.from_dict(cp.to_dict()) == cp


# -------------------------------------------- divergence level by height

def test_levels_from_heights_reproduces_the_cloudsat_driver():
    asl = np.flipud(np.repeat((np.arange(105) * 240.0)[:, None], 7, axis=1))   # m, as the driver
    melt, temp = levels_from_heights(asl / 1000.0, 3.5, 6.0)
    want_melt = np.where(asl >= 3500, 20.0, 10.0)
    want_temp = np.where(asl >= 6000, -30.0, 10.0)
    assert np.array_equal(melt, want_melt) and np.array_equal(temp, want_temp)
    # Per column, and with a different divergence temperature.
    m2, t2 = levels_from_heights(asl / 1000.0, np.full(7, 3.5), np.linspace(5, 8, 7),
                                 divergence_temp_c=-15.0)
    assert np.array_equal(m2, melt) and set(np.unique(t2)) == {-20.0, 20.0}


def test_divergence_by_height_through_run():
    dbz, z, x, height, _, _ = _curtain()
    melt, temp = levels_from_heights(height, 4.3, 4.3 + 4.0)     # the paper's CloudSat rule
    r = eccopy2d_v.run(dbz, z, x, height=height, melt=melt, temp=temp, window=WindowSpecKm(4))
    low_div = eccopy2d_v.run(dbz, z, x, height=height, melt=melt,
                             temp=levels_from_heights(height, 4.3, 5.0)[1],
                             window=WindowSpecKm(4))
    assert np.sum(low_div.echo_type == 38) >= np.sum(r.echo_type == 38)
    assert np.sum(low_div.echo_type == 18) > np.sum(r.echo_type == 18)


def test_hcr_preset_removes_features_under_500_points():
    assert presets.get("hcr").class_params().min_feature_area == 500


def WindowSpecKm(km):
    from eccopy.params import WindowSpec
    return WindowSpec((km, "km"))
