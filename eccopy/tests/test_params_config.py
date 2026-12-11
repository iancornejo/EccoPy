"""Parameter objects to/from dicts and JSON, and every result's `config`."""

import json

import numpy as np
import pytest

from eccopy import eccopy1d, eccopy2d_h, eccopy2d_v, eccopy3d
from eccopy.params import (ClassificationParams, TextureParams, VerticalParams,
                           WindowSpec, run_kwargs_from_config)


@pytest.mark.parametrize("obj", [
    TextureParams(dbz_base=-10.0, texture_limit_high=25.0, min_valid_dbz=-np.inf),
    ClassificationParams(surf_alt_lim=1000.0, enlarge_conv=3),
    VerticalParams(vert_levels_type="by_temp", deep_threshold_temp=-25.0),
])
def test_params_round_trip(obj):
    cls = type(obj)
    assert cls.from_dict(obj.to_dict()) == obj
    assert cls.from_json(obj.to_json()) == obj
    json.loads(obj.to_json())          # plain JSON (Infinity allowed)


def test_params_from_dict_rejects_unknown_and_keeps_defaults():
    with pytest.raises(ValueError, match="Unknown TextureParams"):
        TextureParams.from_dict({"dbz_base": 0.0, "not_a_field": 1})
    assert TextureParams.from_dict({"dbz_base": -10.0}) == TextureParams(dbz_base=-10.0)


def test_numpy_values_serialise():
    tp = TextureParams(dbz_base=np.float32(-10.0), texture_limit_high=np.int64(25))
    d = tp.to_dict()
    assert type(d["texture_limit_high"]) is int and json.dumps(d)


@pytest.mark.parametrize("text, expect", [
    ("7", WindowSpec(7)), ("7 km", WindowSpec((7.0, "km"))), ("2.5km", WindowSpec((2.5, "km"))),
    ("15min", WindowSpec((15.0, "min"))), ("180 s", WindowSpec((180.0, "s"))),
])
def test_window_from_string(text, expect):
    w = WindowSpec.from_string(text)
    assert w == expect
    assert WindowSpec.from_string(str(w)) == w
    assert WindowSpec.from_dict(w.to_dict()) == w
    assert WindowSpec.from_json(w.to_json()) == w


@pytest.mark.parametrize("bad", ["", "km", "7.5", "7 furlongs", "-3 km"])
def test_window_from_string_rejects(bad):
    with pytest.raises(ValueError):
        WindowSpec.from_string(bad)


def _same(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


def test_every_result_repeats_from_its_config():
    rng = np.random.default_rng(0)
    d3 = rng.normal(30, 8, (6, 40, 50)).astype(np.float32)
    z = np.arange(6) * 0.5 + 0.5
    y, x = np.arange(40) * 1.0, np.arange(50) * 1.0
    runs = [
        (eccopy3d.run, (d3, z, y, x), dict(height=z, window=7.0, dtype=np.float32,
                                           return_texture=False,
                                           vert_params=VerticalParams(deep_threshold_ht=8.0))),
        (eccopy2d_h.run, (d3[0],), dict(coords_y=y, coords_x=x, kernel_mode="varying",
                                         min_convective_area=4.0)),
        (eccopy2d_v.run, (d3[:, 0, :], z, x), dict(window=3, remove_surface_echo=True,
                                                    class_params=ClassificationParams(surf_alt_lim=800.0))),
        (eccopy1d.run, (d3[2, 5, :], x), dict(window=WindowSpec((5, "km")),
                                              min_convective_length=WindowSpec((3, "km")))),
    ]
    for fn, args, kw in runs:
        r = fn(*args, **kw)
        assert r.config["module"] == fn.__module__.split(".")[1]
        json.dumps(r.config)
        extra = {k: v for k, v in kw.items() if k in ("height", "coords_y", "coords_x")}
        again = fn(*args, **extra, **run_kwargs_from_config(r.config))
        assert _same(r.echo_type, again.echo_type)
        assert _same(r.convectivity, again.convectivity)
