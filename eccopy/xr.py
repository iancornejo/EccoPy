"""
eccopy.xr - run EccoPy on xarray objects and get an xarray Dataset back.

    import xarray as xr
    from eccopy import xr as exr

    da = xr.open_dataset("mrms3d.nc")["reflectivity"]     # dims (z, lat, lon)
    ds = exr.run(da, window=WindowSpec((7, "km")), dtype=np.float32)
    ds.echo_type, ds.convectivity, ds.echo_type_comp
    ds.to_netcdf("ecco.nc")        # the same file eccopy.io.write_netcdf writes

run() takes the coordinates from the DataArray itself:

- lengths in m or km (from each coordinate's `units`; km when there are
  none) become km;
- datetime64 coordinates (and units of s/min/h) become seconds from the
  first value, for time windows;
- latitude/longitude (units in degrees, or named lat/lon/latitude/
  longitude) become spacing with eccopy.latlon_grid_spacing(). eccopy2d_h
  takes that spacing at every point; eccopy3d takes one spacing per row
  (dy) and per column (dx, at the middle row's latitude), as it needs 1-D
  coordinates.

The module is inferred from the dimensions (1-D: eccopy1d, 3-D: eccopy3d,
2-D: eccopy2d_v when the first dimension is vertical - z, height,
altitude, level, range, gate - else eccopy2d_h) unless given. Extra
fields (height, temp, melt, topo, terrain_ht, and for eccopy2d_v vel,
elevation and surf_alt_lim) can be arrays, DataArrays (lined up by
dimension name) or the name of a coordinate of `da`. For
eccopy3d the vertical coordinate is used as `height` unless height=False.

to_dataset(result, ...) converts any result, and from_dataset(ds) reads a
Dataset (made here, or opened from any EccoPy NetCDF file) back into the
module's result object.

Needs xarray: pip install "eccopy[xarray]".
"""

from __future__ import annotations

import json
from typing import Any, Optional

import numpy as np

from . import io as _io

_VERTICAL = {"z", "height", "alt", "altitude", "level", "lev", "range", "gate", "bin", "hgt"}
_LAT = {"lat", "latitude", "y_lat"}
_LON = {"lon", "longitude", "x_lon"}
_LENGTH = {"m": 0.001, "meter": 0.001, "meters": 0.001, "metre": 0.001, "metres": 0.001,
           "km": 1.0, "kilometer": 1.0, "kilometers": 1.0, "kilometre": 1.0, "kilometres": 1.0}
_TIME = {"s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0,
         "min": 60.0, "minute": 60.0, "minutes": 60.0, "h": 3600.0, "hr": 3600.0,
         "hour": 3600.0, "hours": 3600.0}


def _xarray():
    try:
        import xarray
    except ImportError as exc:  # pragma: no cover
        raise ImportError('eccopy.xr needs xarray: pip install "eccopy[xarray]"') from exc
    return xarray


def _units(obj) -> str:
    return str(getattr(obj, "attrs", {}).get("units", "")).strip().lower()


def _is_degrees(name: str, coord) -> bool:
    u = _units(coord)
    return u.startswith("degree") or u in ("deg", "degn", "dege") or (
        u == "" and name.lower() in _LAT | _LON)


def _as_km_or_seconds(name: str, coord) -> np.ndarray:
    """A 1-D coordinate in km (lengths) or seconds from its start (time)."""
    values = np.asarray(coord.values)
    if values.dtype.kind == "M":
        return (values - values[0]) / np.timedelta64(1, "s")
    if values.dtype.kind == "m":
        return values / np.timedelta64(1, "s")
    u = _units(coord)
    if u in _LENGTH:
        return values.astype(float) * _LENGTH[u]
    if u in _TIME:
        return values.astype(float) * _TIME[u]
    if " since " in u:
        raise ValueError(f"coordinate {name!r} has CF time units {u!r}; decode it first "
                         "(xarray.decode_cf) so it is datetime64")
    return values.astype(float)


def _infer_module(da) -> str:
    if da.ndim == 1:
        return "eccopy1d"
    if da.ndim == 3:
        return "eccopy3d"
    if da.ndim == 2:
        return "eccopy2d_v" if da.dims[0].lower() in _VERTICAL else "eccopy2d_h"
    raise ValueError(f"EccoPy runs on 1-, 2- or 3-D data; got {da.ndim}-D")


def _field(value, da, km: bool = False):
    """An extra input as a plain array: a coordinate name of `da`, a
    DataArray (put in da's dimension order) or anything array-like."""
    if value is None or value is False:
        return None
    if isinstance(value, str):
        value = da.coords[value]
    if hasattr(value, "dims") and hasattr(value, "values"):
        order = [d for d in da.dims if d in value.dims]
        arr = value.transpose(*order).values if order else value.values
        if km and _units(value) in _LENGTH:
            arr = np.asarray(arr, dtype=float) * _LENGTH[_units(value)]
        return arr
    return np.asarray(value)


def _coord(da, dim):
    if dim in da.coords:
        return da.coords[dim]
    xr = _xarray()
    return xr.DataArray(np.arange(da.sizes[dim], dtype=float), dims=(dim,))


def run(da, module: Optional[str] = None, *, height=None, temp=None, melt=None,
        topo=None, terrain_ht=None, vel=None, elevation=None, surf_alt_lim=None,
        keep_dbz: bool = False, composites: bool = True,
        convective_dbz: bool = False, names: str = "eccopy", **run_kwargs: Any):
    """
    Run an EccoPy module on a DataArray of reflectivity (dBZ) and return
    an xarray Dataset with the result, its composites, the run's config
    and the DataArray's own coordinates. Remaining keyword arguments go to
    the module's run() (window, kernel_mode, dtype, parameter objects...).
    """
    from . import eccopy1d, eccopy2d_h, eccopy2d_v, eccopy3d
    from .core.coords import latlon_grid_spacing

    module = module or _infer_module(da)
    dims = da.dims
    result: Any
    if (vel is not None or elevation is not None or surf_alt_lim is not None) \
            and module != "eccopy2d_v":
        raise ValueError(f"vel, elevation and surf_alt_lim are used by eccopy2d_v only, "
                         f"not {module}")
    if module == "eccopy3d" and run_kwargs.get("tile") is not None:
        # Tiled: eccopy3d reads the DataArray a tile at a time, so a lazily
        # opened file is never loaded whole.
        dbz = da
    else:
        dbz = np.asarray(da.values)
        if dbz.dtype not in (np.float32, np.float64):
            dbz = dbz.astype(np.float64)

    if module == "eccopy1d":
        result = eccopy1d.run(dbz, _as_km_or_seconds(dims[0], _coord(da, dims[0])), **run_kwargs)
    elif module == "eccopy2d_v":
        z = _as_km_or_seconds(dims[0], _coord(da, dims[0]))
        x = _as_km_or_seconds(dims[1], _coord(da, dims[1]))
        h = _field(height, da, km=True)
        if h is not None and np.ndim(h) == 1:
            h = np.broadcast_to(np.asarray(h, dtype=float)[:, None], dbz.shape).copy()
        topo_arr = _field(topo, da, km=True)
        result = eccopy2d_v.run(dbz, z, x, height=h, melt=_field(melt, da),
                                temp=_field(temp, da), topo=topo_arr, vel=_field(vel, da),
                                elevation=_field(elevation, da),
                                surf_alt_lim=_field(surf_alt_lim, da), **run_kwargs)
    elif module == "eccopy2d_h":
        cy, cx = _coord(da, dims[0]), _coord(da, dims[1])
        if _is_degrees(dims[0], cy) and _is_degrees(dims[1], cx):
            sy, sx = latlon_grid_spacing(np.asarray(cy.values, float), np.asarray(cx.values, float))
            run_kwargs.setdefault("coord_mode", "spacing")
            result = eccopy2d_h.run(dbz, coords_y=sy, coords_x=sx, **run_kwargs)
        else:
            result = eccopy2d_h.run(dbz, coords_y=_as_km_or_seconds(dims[0], cy),
                                    coords_x=_as_km_or_seconds(dims[1], cx), **run_kwargs)
    elif module == "eccopy3d":
        z = _as_km_or_seconds(dims[0], _coord(da, dims[0]))
        cy, cx = _coord(da, dims[1]), _coord(da, dims[2])
        if _is_degrees(dims[1], cy) and _is_degrees(dims[2], cx):
            sy, sx = latlon_grid_spacing(np.asarray(cy.values, float), np.asarray(cx.values, float))
            y = np.ascontiguousarray(sy[:, 0])
            x = np.ascontiguousarray(sx[sx.shape[0] // 2, :])
            run_kwargs.setdefault("coord_mode", "spacing")
        else:
            y = _as_km_or_seconds(dims[1], cy)
            x = _as_km_or_seconds(dims[2], cx)
        h = z if height is None else _field(height, da, km=True)
        result = eccopy3d.run(dbz, z, y, x, height=h, temp=_field(temp, da),
                              terrain_ht=_field(terrain_ht, da, km=True), **run_kwargs)
    else:
        raise ValueError(f"Unknown module {module!r}")

    heights = None
    if module in ("eccopy3d", "eccopy2d_v"):
        heights = _as_km_or_seconds(dims[0], _coord(da, dims[0]))
    ds = to_dataset(result, dims=dims, dbz=dbz if keep_dbz else None, heights=heights,
                    composites=composites, convective_dbz=convective_dbz and keep_dbz,
                    names=names)
    keep = {k: v for k, v in da.coords.items() if set(v.dims) <= set(dims)}
    return ds.assign_coords(keep)


def to_dataset(result, *, coords=None, dims=None, coord_units=None, lat=None, lon=None,
               dbz=None, heights=None, composites: bool = True,
               convective_dbz: bool = False, names: str = "eccopy", complevel: int = 4):
    """
    Any EccoPy result as an xarray Dataset holding exactly what
    eccopy.io.write_netcdf() writes (same arguments), with encodings set
    so that Dataset.to_netcdf() writes the same file. Echo types stay as
    the result holds them in memory (int16 with 0 for eccopy3d, float with
    NaN otherwise) and are written as bytes with fill value 0.
    """
    xr = _xarray()
    module, data_vars, coord_vars, gattrs = _io._collect(
        result, coords=coords, dims=dims, coord_units=coord_units, lat=lat, lon=lon,
        dbz=dbz, heights=heights, composites=composites,
        convective_dbz=convective_dbz, names=names)
    variables = {}
    for v in data_vars:
        attrs = {k: val for k, val in v.attrs.items() if k != "coordinates"}
        da = xr.DataArray(v.data, dims=v.dims, attrs=attrs)
        enc = {"zlib": complevel > 0, "complevel": max(complevel, 1), "shuffle": True,
               "chunksizes": _io._chunks(v.data.shape)}
        if v.is_echo:
            enc.update(dtype="int8", _FillValue=np.int8(0))
        else:
            enc["_FillValue"] = v.data.dtype.type(np.nan) if v.data.dtype.kind == "f" else None
        da.encoding = enc
        variables[v.name] = da
    coord_map = {v.name: xr.DataArray(v.data, dims=v.dims, attrs=v.attrs) for v in coord_vars}
    return xr.Dataset(variables, coords=coord_map, attrs=gattrs)


def from_dataset(ds) -> _io.NetCDFResult:
    """
    A Dataset from to_dataset()/run(), or xarray.open_dataset() of any
    EccoPy NetCDF file, back into the module's result object (as
    eccopy.io.read_netcdf() returns it).
    """
    attrs = dict(ds.attrs)
    module = attrs["eccopy_module"]
    config = json.loads(attrs["eccopy_config"])
    data = {var.attrs["eccopy_name"]: np.asarray(var.values)
            for var in ds.data_vars.values() if "eccopy_name" in var.attrs}
    coords = {d: np.asarray(ds[d].values) for d in ds.dims if d in ds.coords}
    result, composite = _io._rebuild(module, config, data, attrs, coords)
    return _io.NetCDFResult(
        result=result, module=module, config=config, coords=coords, composite=composite,
        dbz=data.get("dbz"), convective_dbz=data.get("convective_dbz"),
        lat=np.asarray(ds["lat"].values) if "lat" in ds.coords else None,
        lon=np.asarray(ds["lon"].values) if "lon" in ds.coords else None, attrs=attrs)
