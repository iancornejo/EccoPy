"""
The settings a run() used, as plain data, and back again.

Every module's run() puts a `config` dict on its result: the EccoPy
version, the module, the window, coordinate and kernel modes, the dtype,
every parameter object (as a dict) and any option that changes the
result. It is plain Python (JSON-safe), so eccopy.io writes it into each
output file, and run_kwargs_from_config() turns it back into keyword
arguments that repeat the run:

    r = eccopy3d.run(dbz, z, y, x, window=WindowSpec((7, "km")))
    again = eccopy3d.run(dbz, z, y, x, **run_kwargs_from_config(r.config))

Settings that don't change results (n_threads, return_intermediates,
levels, a prepared grid object) are left out. Inputs that are data rather
than settings (radial velocity, a per-column surf_alt_lim) are only noted
as used ("velocity", "surf_alt_lim_per_column"); give them again to repeat
the run.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._serialize import _Serializable, _to_builtin
from .window import WindowSpec
from .texture_params import TextureParams
from .classification_params import ClassificationParams
from .vertical_params import VerticalParams

_PARAM_CLASSES: dict = {
    "texture_params": TextureParams,
    "class_params": ClassificationParams,
    "vert_params": VerticalParams,
}
_WINDOW_KEYS = ("window", "min_convective_length")


def window_to_config(window: Any, bare_number_unit: Optional[str]) -> Any:
    """
    A run()'s `window` (or `min_convective_length`) as a WindowSpec dict.
    A bare number means a pixel radius in eccopy1d/eccopy2d_v
    (bare_number_unit=None) and a radius in km in eccopy2d_h/eccopy3d
    (bare_number_unit='km'); recording the unit makes the dict mean the
    same thing to any module.
    """
    if window is None:
        return None
    if isinstance(window, WindowSpec):
        return window.to_dict()
    if bare_number_unit is None:
        return WindowSpec(int(window)).to_dict()
    return {"value": float(window), "unit": bare_number_unit}


def run_config(module: str, **items: Any) -> dict:
    """Build the `config` dict a run() attaches to its result."""
    from .. import __version__
    cfg: dict = {"eccopy_version": __version__, "module": module}
    for key, value in items.items():
        if isinstance(value, _Serializable):
            value = value.to_dict()
        elif key == "dtype":
            value = np.dtype(value).name
        else:
            value = _to_builtin(value)
        cfg[key] = value
    return cfg


def run_kwargs_from_config(config: dict) -> dict:
    """
    Keyword arguments that make a module's run() repeat the run `config`
    describes (`config` from a result, or read back from an EccoPy NetCDF
    file). Parameter dicts become parameter objects again and windows
    become WindowSpecs; the version and module entries are dropped.
    """
    kwargs: dict = {}
    for key, value in config.items():
        if key in ("eccopy_version", "module", "texture_radius_km", "velocity",
                   "surf_alt_lim_per_column"):
            continue
        if key in _PARAM_CLASSES:
            kwargs[key] = None if value is None else _PARAM_CLASSES[key].from_dict(value)
        elif key in _WINDOW_KEYS:
            kwargs[key] = None if value is None else WindowSpec.from_dict(value)
        elif key == "dtype":
            kwargs[key] = np.dtype(value).type
        else:
            kwargs[key] = value
    return kwargs
