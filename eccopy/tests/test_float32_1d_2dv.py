"""
Opt-in float32 for eccopy1d and eccopy2d_v (EccoPy 1.2), and the memory
changes behind it in the shared 1-D texture and class_basic/class_sub_2d.

Default behaviour must be unchanged, bit for bit: float32 reflectivity is
used as is (the fill and every sum stay float64), spacing shared by every
row stays a broadcast view, and temperature/melt profiles are views.
dtype=np.float32 changes only the rounding of each stored value.
"""

import numpy as np
import pytest

from eccopy import eccopy1d, eccopy2d_v
from eccopy.core.classification import class_basic
from eccopy.core.temperature import broadcast_temp_field, melt_layer_from_temp
from eccopy.core.texture import (refl_texture_1d, _sliding_texture_core,
                                 _sliding_texture_core_into)
from eccopy.params import ClassificationParams, WindowSpec



def _same(a, b):
    return np.array_equal(np.asarray(a, dtype=np.float64),
                          np.asarray(b, dtype=np.float64), equal_nan=True)


def _curtain(seed, nz=40, nx=400):
    """(Z, X) curtain with rain, a bright band and a few cells; float32."""
    rng = np.random.default_rng(seed)
    z = np.arange(nz) * 0.25
    x = np.arange(nx) * 1.0
    d = np.full((nz, nx), np.nan)
    for _ in range(4):
        w = int(rng.integers(20, 80)); x0 = int(rng.integers(0, nx - w))
        col = np.where(z < 4.5, 30.0, 28.0 - 6.0 * (z - 4.5))
        col = col + 5 * np.exp(-((z - 4.2) / 0.3) ** 2)
        d[:, x0:x0 + w] = col[:, None]
        for _ in range(int(rng.integers(1, 3))):
            c0 = int(rng.integers(x0, x0 + w - 3))
            d[:, c0:c0 + 3] = np.where(z < 9, 48 - 2.5 * z, np.nan)[:, None]
    d += rng.normal(0, 1.5, d.shape)
    d[d < 12] = np.nan
    temp = 25.0 - 6.5 * z
    return d.astype(np.float32), z, x, temp


@pytest.mark.parametrize("kernel_mode", ["uniform", "varying"])
@pytest.mark.parametrize("window", [WindowSpec((3, "km")), WindowSpec((7, "km")), 5])
def test_refl_texture_1d_float32_input_is_exact(kernel_mode, window):
    d32, z, x, _ = _curtain(0)
    sp = np.full(x.size, 1000.0)
    a = refl_texture_1d(d32.astype(np.float64), window, spacing=sp, kernel_mode=kernel_mode)
    b = refl_texture_1d(d32, window, spacing=sp, kernel_mode=kernel_mode)
    assert b.dtype == np.float64 and _same(a, b)
    c = refl_texture_1d(d32, window, spacing=sp, kernel_mode=kernel_mode, dtype=np.float32)
    assert c.dtype == np.float32
    assert np.array_equal(c, a.astype(np.float32), equal_nan=True)


def test_refl_texture_1d_broadcast_spacing_matches_materialised():
    d32, z, x, _ = _curtain(1)
    sp1 = np.linspace(800.0, 1200.0, x.size)
    view = np.broadcast_to(sp1[None, :], d32.shape)
    for km in ("uniform", "varying"):
        a = refl_texture_1d(d32, WindowSpec((7, "km")), spacing=np.array(view), kernel_mode=km)
        b = refl_texture_1d(d32, WindowSpec((7, "km")), spacing=view, kernel_mode=km)
        assert _same(a, b)


def test_sliding_core_wrapper_matches_core_into():
    """_sliding_texture_core keeps its signature (and its cross-validation
    against the pure-Python reference in test_numba_cross_validation.py)
    as a wrapper around _sliding_texture_core_into: same bits; a float32
    output array holds the float64 results rounded."""
    rng = np.random.default_rng(3)
    data = rng.normal(30, 5, (6, 80))
    data[:, 30:40] = np.nan
    pad = 4
    padded = np.pad(data, ((0, 0), (pad, pad)), mode="edge")
    rf = rng.integers(0, pad + 1, 80)
    a = _sliding_texture_core(padded, rf, pad, 6, 80)
    b = np.full((6, 80), np.nan)
    _sliding_texture_core_into(padded, rf, pad, 6, 80, b)
    c = np.full((6, 80), np.nan, dtype=np.float32)
    _sliding_texture_core_into(padded, rf, pad, 6, 80, c)
    assert _same(a, b)
    assert np.array_equal(c, a.astype(np.float32), equal_nan=True)


@pytest.mark.parametrize("seed", range(4))
def test_eccopy2d_v_float32_mode(seed):
    d32, z, x, temp = _curtain(seed)
    melt = melt_layer_from_temp(temp)
    height = np.broadcast_to(z[:, None], d32.shape).copy()
    kw = dict(height=height, melt=melt, temp=temp, window=WindowSpec((7, "km")))
    a = eccopy2d_v.run(d32.astype(np.float64), z, x, **kw)
    b = eccopy2d_v.run(d32, z, x, **kw)
    for f in ("echo_type", "convectivity", "texture"):
        assert _same(getattr(a, f), getattr(b, f)), f        # float32 input: exact
    c = eccopy2d_v.run(d32, z, x, dtype=np.float32, **kw)
    for f in ("echo_type", "convectivity", "texture"):
        assert getattr(c, f).dtype == np.float32, f
    np.testing.assert_allclose(c.texture, a.texture, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(c.convectivity, a.convectivity, rtol=0, atol=1e-6)
    assert np.array_equal(np.isnan(a.texture), np.isnan(c.texture))
    assert _same(a.echo_type, c.echo_type)


def test_eccopy2d_v_float32_with_topo_and_surface_echo():
    d32, z, x, temp = _curtain(5)
    melt = melt_layer_from_temp(temp)
    height = np.broadcast_to(z[:, None], d32.shape).copy()
    topo = np.linspace(0.0, 0.3, x.size)
    cp = ClassificationParams(surf_alt_lim=500.0)
    kw = dict(height=height, melt=melt, temp=temp, topo=topo, class_params=cp,
              remove_surface_echo=True, return_intermediates=True)
    a = eccopy2d_v.run(d32, z, x, **kw)
    b = eccopy2d_v.run(d32, z, x, dtype=np.float32, **kw)
    assert b.texture.dtype == np.float32 and _same(a.echo_type, b.echo_type)
    assert _same(a.echo_basic, b.echo_basic)


@pytest.mark.parametrize("window", [WindowSpec((15, "min")), WindowSpec((5, "min"))])
def test_eccopy1d_float32_mode(window):
    rng = np.random.default_rng(11)
    t = np.arange(1440) * 60.0
    dbz = 25 + 10 * np.sin(t / 5000.0) + rng.normal(0, 3, t.size)
    dbz[300:340] += 20
    dbz[rng.random(t.size) < 0.05] = np.nan
    a = eccopy1d.run(dbz, t, window=window, min_convective_length=WindowSpec((10, "min")))
    b = eccopy1d.run(dbz.astype(np.float32), t, window=window, dtype=np.float32,
                     min_convective_length=WindowSpec((10, "min")))
    for f in ("echo_type", "convectivity", "texture"):
        assert getattr(b, f).dtype == np.float32, f
    np.testing.assert_allclose(b.convectivity, a.convectivity, rtol=0, atol=1e-6)
    assert _same(a.echo_type, b.echo_type)


def test_class_basic_float32_compares_in_float64():
    # 0.4 is not exact in float32: float32(0.4) > 0.4. A value equal to
    # float32(0.4) is >= 0.4 in float64 too, and the result must match the
    # float64 call on the same (float32-valued) convectivity.
    conv = np.full((12, 30), 0.1)
    conv[4:8, 10:20] = np.float32(0.4)
    conv[5:7, 13:16] = 0.7
    a = class_basic(conv.astype(np.float32).astype(np.float64), 0.4, 0.5,
                    enlarge_mixed=1, enlarge_conv=1)
    b = class_basic(conv.astype(np.float32), 0.4, 0.5, enlarge_mixed=1, enlarge_conv=1,
                    dtype=np.float32)
    assert b.dtype == np.float32 and _same(a, b)


def test_broadcast_temp_field_copy_flag():
    prof = np.linspace(25, -40, 10)
    full = broadcast_temp_field(prof, (10, 7))
    view = broadcast_temp_field(prof, (10, 7), copy=False)
    assert full.flags.writeable and not view.flags.writeable
    assert _same(full, view)


def test_dtype_rejects_non_float():
    d = np.full((10, 50), 30.0)
    z, x = np.arange(10) * 0.25, np.arange(50) * 1.0
    with pytest.raises(ValueError, match="float32 or float64"):
        eccopy2d_v.run(d, z, x, dtype=np.int16)
    with pytest.raises(ValueError, match="float32 or float64"):
        eccopy1d.run(d[0], x, dtype=np.float16)
