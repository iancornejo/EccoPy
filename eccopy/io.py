"""
eccopy.io - write EccoPy results to NetCDF and read them back.

    from eccopy import eccopy3d, io
    r = eccopy3d.run(dbz, z, y, x, height=z)
    io.write_netcdf(r, "ecco.nc", coords={"z": z, "y": y, "x": x}, dbz=dbz)
    back = io.read_netcdf("ecco.nc")
    back.result.echo_type, back.composite.echo_type, back.config

Files follow the CF conventions (1.10): the echo type is a byte variable
with `flag_values`/`flag_meanings` (0 is missing), floats keep the run's
dtype (run with dtype=np.float32 for half-size files) with NaN as the fill
value, everything is zlib-compressed and chunked, and the run's full
`result.config` is stored as JSON in the global attribute `eccopy_config`,
so `eccopy.params.run_kwargs_from_config(back.config)` repeats the run.

For eccopy3d and eccopy2d_v results the column composites from
eccopy.products are written too (composites=False to skip), and, given
`dbz`, the input reflectivity and its column maximum.

names="lrose" uses the field names of the original software instead of
EccoPy's: LROSE Ecco's for eccopy3d (EchoType3D, Convectivity3D,
DbzTexture3D, EchoTypeComp, ...) and eccopy2d_h (EchoTypeComp,
ConvectivityComp, ...), and the ECCO-V MATLAB drivers' for eccopy2d_v and
eccopy1d (ECHO_TYPE_2D, CONVECTIVITY, ECHO_TYPE_1D, ...), so files can be
compared directly with theirs. read_netcdf() reads either.

Needs the netCDF4 package: pip install "eccopy[io]".
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from . import products

#: Default dimension names for each module's arrays.
DEFAULT_DIMS = {
    "eccopy1d": ("x",),
    "eccopy2d_v": ("z", "x"),
    "eccopy2d_h": ("y", "x"),
    "eccopy3d": ("z", "y", "x"),
}

_SUB_FLAGS = ([14, 16, 18, 25, 30, 32, 34, 36, 38],
              "strat_low strat_mid strat_high mixed conv conv_elevated "
              "conv_shallow conv_mid conv_deep")
_BASIC_FLAGS = ([1, 2, 3], "stratiform mixed convective")

# EccoPy name -> (long_name, units)
_META = {
    "echo_type": ("echo type", None),
    "echo_basic": ("basic echo type, before sub-classification", None),
    "convectivity": ("convectivity", "1"),
    "texture": ("reflectivity texture", "dBZ"),
    "vel_texture": ("radial velocity texture", "m s-1"),
    "fraction_active": ("fraction of the texture window with echo", "1"),
    "echo_top_km": ("echo top height", "km"),
    "fitted_dbz": ("reflectivity of the local linear or plane fit", "dBZ"),
    "detrended_dbz": ("detrended reflectivity", "dBZ"),
    "dbz": ("reflectivity", "dBZ"),
    "convective_dbz": ("reflectivity where convective", "dBZ"),
    "echo_type_comp": ("composite echo type (column highest code)", None),
    "convectivity_comp": ("column-maximum convectivity", "1"),
    "texture_comp": ("column-maximum reflectivity texture", "dBZ"),
    "dbz_comp": ("column-maximum reflectivity", "dBZ"),
    "conv_top_km": ("convective top height (shallow to deep)", "km"),
    "strat_top_km": ("stratiform top height", "km"),
}

_LROSE = {
    "eccopy3d": {
        "echo_type": "EchoType3D", "convectivity": "Convectivity3D",
        "texture": "DbzTexture3D", "fraction_active": "FractionActive",
        "echo_top_km": "EchoTops", "dbz": "Dbz3D", "convective_dbz": "DbzConv",
        "echo_type_comp": "EchoTypeComp", "convectivity_comp": "ConvectivityComp",
        "texture_comp": "DbzTextureComp", "dbz_comp": "DbzComp",
        "conv_top_km": "ConvTops", "strat_top_km": "StratTops",
        "fitted_dbz": "DbzFitted", "detrended_dbz": "DbzDetrended",
    },
    "eccopy2d_h": {
        "echo_type": "EchoTypeComp", "convectivity": "ConvectivityComp",
        "texture": "DbzTextureComp", "fraction_active": "FractionActive",
        "dbz": "DbzComp", "fitted_dbz": "DbzFitted", "detrended_dbz": "DbzDetrended",
    },
    "eccopy2d_v": {
        "echo_type": "ECHO_TYPE_2D", "convectivity": "CONVECTIVITY",
        "texture": "DBZ_TEXTURE", "echo_basic": "ECHO_TYPE_BASIC", "dbz": "DBZ",
        "vel_texture": "VEL_TEXTURE",
        "convective_dbz": "DBZ_CONV", "echo_type_comp": "ECHO_TYPE_1D",
        "convectivity_comp": "CONVECTIVITY_MAX", "texture_comp": "DBZ_TEXTURE_MAX",
        "dbz_comp": "DBZ_MAX", "conv_top_km": "CONV_TOP", "strat_top_km": "STRAT_TOP",
        "fitted_dbz": "DBZ_FITTED", "detrended_dbz": "DBZ_DETRENDED",
    },
    "eccopy1d": {
        "echo_type": "ECHO_TYPE_1D", "convectivity": "CONVECTIVITY",
        "texture": "DBZ_TEXTURE", "dbz": "DBZ",
        "fitted_dbz": "DBZ_FITTED", "detrended_dbz": "DBZ_DETRENDED",
    },
}

_RESULT_ARRAYS = ("echo_type", "convectivity", "texture", "fraction_active",
                  "echo_top_km", "fitted_dbz", "detrended_dbz", "echo_basic", "vel_texture")
_ECHO_NAMES = ("echo_type", "echo_basic", "echo_type_comp")
_COMPOSITE_FIELDS = {
    "echo_type_comp": "echo_type", "convectivity_comp": "convectivity",
    "texture_comp": "texture", "dbz_comp": "dbz",
    "conv_top_km": "conv_top_km", "strat_top_km": "strat_top_km",
}

PAPERS = ("Dixon, M., and U. Romatschke, 2022: Three-dimensional convective-stratiform "
          "echo-type classification and convectivity retrieval from radar reflectivity. "
          "J. Atmos. Oceanic Technol., 39, doi:10.1175/JTECH-D-22-0018.1. "
          "Romatschke, U., and M. Dixon, 2022: Vertically resolved convective-stratiform "
          "echo-type identification and convectivity retrieval for vertically pointing "
          "radars. J. Atmos. Oceanic Technol., 39, doi:10.1175/JTECH-D-22-0019.1.")


def _netcdf4():
    try:
        import netCDF4
    except ImportError as exc:  # pragma: no cover - exercised without netCDF4
        raise ImportError(
            "eccopy.io needs the netCDF4 package: pip install \"eccopy[io]\" "
            "(or conda install -c conda-forge netcdf4)"
        ) from exc
    return netCDF4


def _module_of(result) -> str:
    cfg = getattr(result, "config", None) or {}
    module = cfg.get("module")
    if module in DEFAULT_DIMS:
        return module
    name = type(result).__name__
    guess = {"Result1D": "eccopy1d", "Result2DV": "eccopy2d_v",
             "Result2DH": "eccopy2d_h", "Result3D": "eccopy3d"}.get(name)
    if guess is None:
        raise ValueError(f"Can't tell which EccoPy module produced a {name}")
    return guess


def _flags(echo: np.ndarray, module: str):
    codes = echo[np.isfinite(echo)] if echo.dtype.kind == "f" else echo[echo != 0]
    if codes.size == 0:
        return _SUB_FLAGS if module in ("eccopy3d", "eccopy2d_v") else _BASIC_FLAGS
    return _SUB_FLAGS if codes.max() >= 14 else _BASIC_FLAGS


def _as_codes(echo: np.ndarray) -> np.ndarray:
    """Echo type as int8 with 0 for missing."""
    if echo.dtype.kind == "f":
        return np.where(np.isfinite(echo), echo, 0).astype(np.int8)
    return echo.astype(np.int8)


def _chunks(shape: tuple) -> tuple:
    if len(shape) == 3:
        return (1, min(shape[1], 1024), min(shape[2], 1024))
    if len(shape) == 2:
        return (shape[0], min(shape[1], 4096)) if shape[0] <= 512 else (min(shape[0], 1024), min(shape[1], 1024))
    return (min(shape[0], 65536),) if shape else ()


@dataclass
class _Var:
    """One variable to write: its file name, EccoPy name, data, dims, attrs."""
    name: str
    eccopy_name: str
    data: np.ndarray
    dims: tuple
    attrs: dict
    is_echo: bool = False


def _collect(result, *, coords=None, dims=None, coord_units=None, lat=None, lon=None,
             dbz=None, heights=None, composites=True, convective_dbz=False,
             names="eccopy"):
    """
    Everything write_netcdf() and eccopy.xr.to_dataset() write, independent
    of the library that writes it: (module, data variables, coordinate
    variables, global attributes). Echo-type data stay as the result holds
    them (int16 with 0, or float with NaN); writers store them as int8
    with fill value 0.
    """
    if names not in ("eccopy", "lrose"):
        raise ValueError(f"names must be 'eccopy' or 'lrose', got {names!r}")
    module = _module_of(result)
    echo = np.asarray(result.echo_type)
    dims = tuple(dims) if dims is not None else DEFAULT_DIMS[module]
    if len(dims) != echo.ndim:
        raise ValueError(f"{len(dims)} dims {dims} for a {echo.ndim}-D result")
    coords = dict(coords or {})
    coord_units = dict(coord_units or {})
    rename = _LROSE[module] if names == "lrose" else {}

    fields: dict = {}
    for name in _RESULT_ARRAYS:
        arr = getattr(result, name, None)
        if arr is None:
            continue
        arr = np.asarray(arr)
        if name in ("fitted_dbz", "detrended_dbz") and module == "eccopy3d":
            lv = getattr(result, "intermediate_levels", None)
            fields[name] = (arr, ("level_index",) + dims[1:])
            if lv is not None:
                coords.setdefault("level_index", np.asarray(lv))
                coord_units.setdefault("level_index", "1")
            continue
        fields[name] = (arr, dims if arr.ndim == echo.ndim else dims[1:])
    if dbz is not None:
        dbz = np.asarray(dbz)
        if dbz.shape != echo.shape:
            raise ValueError(f"dbz shape {dbz.shape} != echo_type shape {echo.shape}")
        fields["dbz"] = (dbz, dims)
        if convective_dbz:
            fields["convective_dbz"] = (products.convective_dbz(result, dbz), dims)
    elif convective_dbz:
        raise ValueError("convective_dbz=True needs dbz")
    if composites and module in ("eccopy3d", "eccopy2d_v"):
        if heights is None and dims[0] in coords:
            heights = coords[dims[0]]
        comp = products.composite(result, dbz=dbz, heights=heights)
        for out_name, comp_name in _COMPOSITE_FIELDS.items():
            arr = getattr(comp, comp_name)
            if arr is not None:
                fields[out_name] = (np.asarray(arr), dims[1:])

    # horizontal axes, for lat/lon: (y, x) for eccopy3d and eccopy2d_h, the
    # along-curtain axis for eccopy2d_v and the only axis for eccopy1d
    horiz = dims[1:] if module == "eccopy3d" else dims if module == "eccopy2d_h" else dims[-1:]

    coord_vars = []
    for d, values in coords.items():
        values = np.asarray(values)
        if values.dtype.kind == "M":       # datetime64 -> seconds since 1970
            values = (values - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")
            coord_units.setdefault(d, "seconds since 1970-01-01 00:00:00")
        if values.ndim != 1:
            raise ValueError(f"coordinate {d!r} must be 1-D")
        if values.dtype.kind not in "fiu":
            values = values.astype(float)
        attrs = {"units": coord_units.get(d, "km"),
                 "long_name": {"z": "height", "y": "y distance", "x": "x distance",
                               "time": "time", "range": "range"}.get(d, d)}
        if d == "z":
            attrs.update(axis="Z", positive="up")
        coord_vars.append(_Var(d, d, values, (d,), attrs))
    for name, arr, std in (("lat", lat, "latitude"), ("lon", lon, "longitude")):
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 1:
            vdims = (horiz[0],) if (name == "lat" and len(horiz) == 2) else (horiz[-1],)
        else:
            vdims = tuple(horiz)
        coord_vars.append(_Var(name, name, arr, vdims, {
            "standard_name": std,
            "units": "degrees_north" if name == "lat" else "degrees_east"}))

    flags = _flags(echo, module)
    data_vars = []
    for name, (arr, fdims) in fields.items():
        long_name, units = _META[name]
        attrs = {"long_name": long_name, "eccopy_name": name}
        is_echo = name in _ECHO_NAMES
        if is_echo:
            fv, fm = _BASIC_FLAGS if name == "echo_basic" else flags
            attrs.update(flag_values=np.array(fv, dtype=np.int8), flag_meanings=fm,
                         is_discrete="true")
        elif units is not None:
            attrs["units"] = units
        if lat is not None and lon is not None and set(horiz) <= set(fdims):
            attrs["coordinates"] = "lat lon"
        data_vars.append(_Var(rename.get(name, name), name, arr, fdims, attrs, is_echo))

    from . import __version__
    cfg = getattr(result, "config", None) or {}
    gattrs = {
        "Conventions": "CF-1.10",
        "title": "EccoPy echo classification",
        "source": f"EccoPy {__version__} ({module})",
        "history": (f"{_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} "
                    "written by EccoPy"),
        "references": PAPERS,
        "eccopy_version": __version__,
        "eccopy_module": module,
        "eccopy_names": names,
        "eccopy_config": json.dumps(cfg),
    }
    for k in ("n_clumps", "texture_radius"):
        val = getattr(result, k, None)
        if val is not None:
            gattrs[f"eccopy_{k}"] = val
    return module, data_vars, coord_vars, gattrs


def write_netcdf(result, path: Union[str, Path], *,
                 coords: Optional[Mapping[str, Any]] = None,
                 dims: Optional[Sequence[str]] = None,
                 coord_units: Optional[Mapping[str, str]] = None,
                 lat: Optional[np.ndarray] = None,
                 lon: Optional[np.ndarray] = None,
                 dbz: Optional[np.ndarray] = None,
                 heights: Optional[np.ndarray] = None,
                 composites: bool = True,
                 convective_dbz: bool = False,
                 names: str = "eccopy",
                 attrs: Optional[Mapping[str, Any]] = None,
                 complevel: int = 4) -> Path:
    """
    Write an EccoPy result (any module) to a NetCDF-4 file.

    Parameters
    ----------
    result : Result1D, Result2DV, Result2DH or Result3D
    path : file to create (overwritten if it exists).
    coords : {dim name: 1-D values}, optional
        Coordinate variables, e.g. {"z": z_km, "y": y_km, "x": x_km}.
        datetime64 values are written as seconds since 1970.
    dims : dimension names for the result's axes. Default: ("z", "y", "x")
        for eccopy3d, ("z", "x") for eccopy2d_v, ("y", "x") for
        eccopy2d_h and ("x",) for eccopy1d.
    coord_units : {dim name: units}, optional. Default "km" for every
        coordinate (pass e.g. {"x": "s"} for a time series).
    lat, lon : optional latitude/longitude (degrees) for the horizontal
        axes: 1-D (one per y / x) or 2-D (y, x).
    dbz : the reflectivity classified, optional; written as `dbz` (and its
        column maximum, with composites).
    heights : level heights for the convective/stratiform tops, km: (Z,)
        or the full field. Default: coords[dims[0]] when it is the
        vertical axis of an eccopy3d/eccopy2d_v result.
    composites : write eccopy.products.composite() fields (eccopy3d and
        eccopy2d_v results only).
    convective_dbz : also write reflectivity where convective (needs dbz).
    names : "eccopy" (default) or "lrose" (see the module docstring).
    attrs : extra global attributes.
    complevel : zlib level, 0-9 (0 = no compression).

    Returns
    -------
    Path of the file written.
    """
    netCDF4 = _netcdf4()
    module, data_vars, coord_vars, gattrs = _collect(
        result, coords=coords, dims=dims, coord_units=coord_units, lat=lat, lon=lon,
        dbz=dbz, heights=heights, composites=composites,
        convective_dbz=convective_dbz, names=names)

    path = Path(path)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        sizes: dict = {}
        for v in data_vars + coord_vars:
            for d, n in zip(v.dims, v.data.shape):
                if sizes.setdefault(d, n) != n:
                    raise ValueError(f"dimension {d!r} has length {sizes[d]} and {n}")
        for d, n in sizes.items():
            ds.createDimension(d, n)
        for v in coord_vars:
            var = ds.createVariable(v.name, v.data.dtype if v.name not in ("lat", "lon") else "f8",
                                    v.dims, zlib=complevel > 0 and v.data.ndim > 1,
                                    complevel=max(complevel, 1))
            var[:] = v.data
            var.setncatts(v.attrs)
        for v in data_vars:
            kw = dict(zlib=complevel > 0, complevel=max(complevel, 1), shuffle=True,
                      chunksizes=_chunks(v.data.shape))
            if v.is_echo:
                var = ds.createVariable(v.name, "i1", v.dims, fill_value=np.int8(0), **kw)
                var[:] = _as_codes(v.data)
            else:
                dt = v.data.dtype if v.data.dtype in (np.float32, np.float64) else np.dtype(np.float64)
                var = ds.createVariable(v.name, dt, v.dims, fill_value=dt.type(np.nan), **kw)
                var[:] = v.data
            var.setncatts(v.attrs)
        ds.setncatts(gattrs)
        if attrs:
            ds.setncatts(dict(attrs))
    return path


@dataclass
class NetCDFResult:
    """What read_netcdf() returns."""
    result: Any                      # Result1D / Result2DV / Result2DH / Result3D
    module: str
    config: dict
    coords: dict = field(default_factory=dict)
    composite: Optional[products.Composite] = None
    dbz: Optional[np.ndarray] = None
    convective_dbz: Optional[np.ndarray] = None
    lat: Optional[np.ndarray] = None
    lon: Optional[np.ndarray] = None
    attrs: dict = field(default_factory=dict)


def read_netcdf(path: Union[str, Path]) -> NetCDFResult:
    """
    Read a file written by write_netcdf() (with either naming scheme).

    The echo type comes back as the module returns it: int16 with 0 for
    missing for eccopy3d, floating point with NaN for the other modules;
    float fields keep the dtype they were written with.
    """
    netCDF4 = _netcdf4()
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        module = ds.getncattr("eccopy_module")
        config = json.loads(ds.getncattr("eccopy_config"))
        attrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
        data = {}
        for vname, var in ds.variables.items():
            if "eccopy_name" in var.ncattrs():
                data[var.getncattr("eccopy_name")] = var[:]
        coords = {d: ds.variables[d][:] for d in ds.dimensions if d in ds.variables}
        lat = ds.variables["lat"][:] if "lat" in ds.variables else None
        lon = ds.variables["lon"][:] if "lon" in ds.variables else None

    result, composite = _rebuild(module, config, data, attrs, coords)
    return NetCDFResult(result=result, module=module, config=config, coords=coords,
                        composite=composite, dbz=data.get("dbz"),
                        convective_dbz=data.get("convective_dbz"), lat=lat, lon=lon,
                        attrs=attrs)


def _rebuild(module: str, config: dict, data: dict, attrs: dict, coords: dict):
    """The module's result object (and the composite, if written) from the
    arrays of a file, keyed by EccoPy name, with echo types as int8 codes."""
    float_type = np.dtype(config.get("dtype", "float64"))
    result: Any

    def echo_back(codes):
        if codes is None:
            return None
        codes = np.asarray(codes)
        if codes.dtype.kind == "f":       # decoded by xarray: NaN for missing
            codes = np.where(np.isfinite(codes), codes, 0)
        if module == "eccopy3d":
            return codes.astype(np.int16)
        return np.where(codes == 0, np.nan, codes).astype(float_type)

    from .eccopy1d.classify import Result1D
    from .eccopy2d_v.classify import Result2DV
    from .eccopy2d_h.classify import Result2DH
    from .eccopy3d.classify import Result3D
    common = dict(echo_type=echo_back(data.get("echo_type")),
                  convectivity=data.get("convectivity"), texture=data.get("texture"),
                  fitted_dbz=data.get("fitted_dbz"), detrended_dbz=data.get("detrended_dbz"),
                  config=config)
    n_clumps = int(attrs.get("eccopy_n_clumps", 0))
    radius = attrs.get("eccopy_texture_radius")
    if module == "eccopy3d":
        result = Result3D(fraction_active=data.get("fraction_active"), n_clumps=n_clumps,
                          texture_radius=None if radius is None else float(radius),
                          echo_top_km=data.get("echo_top_km"),
                          intermediate_levels=coords.get("level_index"), **common)
    elif module == "eccopy2d_h":
        result = Result2DH(fraction_active=data.get("fraction_active"), n_clumps=n_clumps,
                           texture_radius=None if radius is None else float(radius), **common)
    elif module == "eccopy2d_v":
        result = Result2DV(echo_basic=echo_back(data.get("echo_basic")),
                           vel_texture=data.get("vel_texture"), **common)
    else:
        result = Result1D(**common)

    composite = None
    if "echo_type_comp" in data:
        composite = products.Composite(
            echo_type=echo_back(data["echo_type_comp"]),
            convectivity=data.get("convectivity_comp"),  # type: ignore[arg-type]
            texture=data.get("texture_comp"),
            dbz=data.get("dbz_comp"), conv_top_km=data.get("conv_top_km"),
            strat_top_km=data.get("strat_top_km"), echo_top_km=data.get("echo_top_km"),
            fraction_active=data.get("fraction_active"),
        )
    return result, composite
