"""
The `eccopy` command.

    eccopy run INPUT.nc OUTPUT.nc --var DBZ [--module 3d] [--window "7 km"] ...
    eccopy info OUTPUT.nc
    eccopy --version

`run` opens INPUT with xarray, classifies one variable with eccopy.xr.run()
and writes the Dataset to OUTPUT (the file eccopy.io.write_netcdf writes).
Parameters come from options, from a JSON file of parameter dicts, or from
the `config` stored in an earlier EccoPy output (--config), which repeats
that run. `info` prints what an EccoPy file holds.

Needs xarray and netCDF4: pip install "eccopy[xarray]".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

_MODULES = {"1d": "eccopy1d", "2dv": "eccopy2d_v", "2dh": "eccopy2d_h", "3d": "eccopy3d",
            "eccopy1d": "eccopy1d", "eccopy2d_v": "eccopy2d_v",
            "eccopy2d_h": "eccopy2d_h", "eccopy3d": "eccopy3d"}


def _json_arg(text: str) -> dict:
    """A JSON object given inline or as @path/to/file.json."""
    if text.startswith("@"):
        text = Path(text[1:]).read_text()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value


def _load_config(path: str) -> dict:
    """result.config from an EccoPy NetCDF file, or a JSON file of one."""
    p = Path(path)
    if p.suffix.lower() in (".nc", ".nc4", ".cdf", ".netcdf"):
        import netCDF4
        with netCDF4.Dataset(p) as ds:
            return json.loads(ds.getncattr("eccopy_config"))
    return json.loads(p.read_text())


def _build_parser() -> argparse.ArgumentParser:
    from . import __version__
    ap = argparse.ArgumentParser(prog="eccopy", description="EccoPy radar echo classification.")
    ap.add_argument("--version", action="version", version=f"eccopy {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="classify a variable of a NetCDF file and write the result")
    r.add_argument("input", help="input NetCDF (anything xarray opens)")
    r.add_argument("output", help="output NetCDF to write")
    r.add_argument("--var", required=True, help="reflectivity variable (dBZ)")
    r.add_argument("--module", choices=sorted(_MODULES), help="default: inferred from dimensions")
    r.add_argument("--window", help="texture window, e.g. '7 km', '15 min' or '5' (pixels)")
    r.add_argument("--kernel-mode", choices=("uniform", "varying"))
    r.add_argument("--coord-mode", choices=("auto", "position", "spacing"))
    r.add_argument("--dtype", choices=("float64", "float32"))
    r.add_argument("--texture-params", type=_json_arg, metavar="JSON|@FILE")
    r.add_argument("--class-params", type=_json_arg, metavar="JSON|@FILE")
    r.add_argument("--vert-params", type=_json_arg, metavar="JSON|@FILE")
    how = r.add_mutually_exclusive_group()
    how.add_argument("--config", help="repeat the run recorded in an EccoPy output (.nc) or "
                                      "a JSON config; options given here override it")
    how.add_argument("--preset", help="start from an instrument preset (see `eccopy presets`); "
                                      "options given here override it")
    r.add_argument("--height", help="coordinate or variable with heights")
    r.add_argument("--temp", help="coordinate or variable with temperature (deg C)")
    r.add_argument("--melt", help="coordinate or variable with the melt field (eccopy2d_v)")
    r.add_argument("--topo", help="coordinate or variable with terrain height (eccopy2d_v)")
    r.add_argument("--elevation", help="eccopy2d_v: ray elevation angle, degrees - a variable "
                                       "with one value per column, or a number")
    r.add_argument("--first-gate", type=int, help="eccopy2d_v: row of the gate next to the "
                                                  "radar (0 = first); with --elevation")
    r.add_argument("--vel", help="variable with radial velocity, m/s (eccopy2d_v): combine "
                                 "reflectivity and velocity texture")
    r.add_argument("--surf-alt-lim", help="eccopy2d_v: near-surface limit, m - a variable with "
                                          "one value per column, or a number")
    r.add_argument("--terrain-ht", help="variable with terrain height (eccopy3d)")
    r.add_argument("--no-height", action="store_true",
                   help="eccopy3d: don't use the vertical coordinate as height")
    r.add_argument("--n-threads", type=int, help="threads for the texture stage (2-D-H, 3-D)")
    r.add_argument("--tile", type=int, help="eccopy3d: read and texture the volume in tiles of "
                                         "this many points a side (same result, less memory)")
    r.add_argument("--no-texture", action="store_true",
                   help="eccopy3d: don't keep texture (convert it to convectivity in place)")
    r.add_argument("--keep-dbz", action="store_true", help="write the input reflectivity too")
    r.add_argument("--convective-dbz", action="store_true",
                   help="write reflectivity where convective (implies --keep-dbz)")
    r.add_argument("--no-composites", action="store_true", help="skip the column composites")
    r.add_argument("--names", choices=("eccopy", "lrose"), default="eccopy",
                   help="variable names: EccoPy's or the original software's")

    i = sub.add_parser("info", help="describe an EccoPy NetCDF file")
    i.add_argument("file")
    sub.add_parser("presets", help="list the instrument presets")
    return ap


def _run(args) -> int:
    import xarray as xr
    from . import xr as exr
    from .params import (ClassificationParams, TextureParams, VerticalParams, WindowSpec,
                         run_kwargs_from_config)

    kwargs: dict = {}
    module = _MODULES[args.module] if args.module else None
    if args.preset:
        from . import presets
        try:
            preset = presets.get(args.preset)
        except KeyError as err:
            raise SystemExit(f"eccopy: {err.args[0]}")
        if module and module != preset.module:
            raise SystemExit(f"eccopy: preset {preset.name} is for {preset.module}, not {module}")
        module = preset.module
        kwargs.update(preset.kwargs())
    if args.config:
        cfg = _load_config(args.config)
        module = module or cfg.get("module")
        if cfg.get("velocity") and not args.vel:
            raise SystemExit("eccopy: that run used radial velocity; give it with --vel")
        if cfg.get("first_gate") is not None and not args.elevation:
            raise SystemExit("eccopy: that run used the near-radar check; give --elevation")
        if cfg.get("surf_alt_lim_per_column") and not args.surf_alt_lim:
            raise SystemExit("eccopy: that run used a near-surface limit per column; "
                             "give it with --surf-alt-lim")
        kwargs.update(run_kwargs_from_config(cfg))
    if args.window:
        kwargs["window"] = WindowSpec.from_string(args.window)
    if args.kernel_mode:
        kwargs["kernel_mode"] = args.kernel_mode
    if args.coord_mode:
        kwargs["coord_mode"] = args.coord_mode
    if args.dtype:
        kwargs["dtype"] = np.dtype(args.dtype).type
    for opt, key, cls in ((args.texture_params, "texture_params", TextureParams),
                          (args.class_params, "class_params", ClassificationParams),
                          (args.vert_params, "vert_params", VerticalParams)):
        if opt is not None:
            base = kwargs.get(key)
            merged = dict(base.to_dict() if base is not None else {}, **opt)
            kwargs[key] = cls.from_dict(merged)
    if args.first_gate is not None:
        kwargs["first_gate"] = args.first_gate
    if args.n_threads:
        kwargs["n_threads"] = args.n_threads
    if args.no_texture:
        kwargs["return_texture"] = False
    if args.tile:
        kwargs["tile"] = args.tile

    with xr.open_dataset(args.input) as ds_in:
        # Tiled 3-D runs read the variable a tile at a time from the file.
        da = ds_in[args.var] if args.tile else ds_in[args.var].load()
        fields = {}
        for opt, key in ((args.height, "height"), (args.temp, "temp"), (args.melt, "melt"),
                         (args.topo, "topo"), (args.terrain_ht, "terrain_ht"), (args.vel, "vel")):
            if opt:
                fields[key] = ds_in[opt].load() if opt in ds_in else opt
        if args.no_height:
            fields["height"] = False
        for opt, key in ((args.elevation, "elevation"), (args.surf_alt_lim, "surf_alt_lim")):
            if opt:
                try:
                    fields[key] = float(opt)
                except ValueError:
                    fields[key] = ds_in[opt].load() if opt in ds_in else opt
        module = module or exr._infer_module(da)
        for key in ("return_texture", "tile"):
            if module != "eccopy3d":
                kwargs.pop(key, None)
        ds = exr.run(da, module=module, keep_dbz=args.keep_dbz or args.convective_dbz,
                     composites=not args.no_composites, convective_dbz=args.convective_dbz,
                     names=args.names, **fields, **kwargs)
    ds.to_netcdf(args.output)
    print(f"{module}: wrote {args.output}")
    return 0


def _info(args) -> int:
    from .io import read_netcdf
    from .stats import echo_type_fractions
    back = read_netcdf(args.file)
    r = back.result
    print(f"{args.file}: {back.module}, EccoPy {back.attrs.get('eccopy_version')}, "
          f"names={back.attrs.get('eccopy_names')}")
    print(f"  echo_type shape {np.shape(r.echo_type)}, float dtype {back.config.get('dtype')}")
    if getattr(r, "n_clumps", None) is not None and back.module in ("eccopy3d", "eccopy2d_h"):
        print(f"  convective clumps: {r.n_clumps}")
    for k, v in echo_type_fractions(r.echo_type).items():
        print(f"  {k}: {100 * v:.2f} %")
    print("  config: " + json.dumps(back.config))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "presets":
        from . import presets
        for name in presets.available():
            pr = presets.get(name)
            print(f"{name:18s} {pr.module:11s} {pr.instrument}")
        return 0
    if args.command == "run":
        return _run(args)
    return _info(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
