"""Search around the density peaks of existing fixed-mass core pickles."""

import argparse
import csv
from glob import glob
from pathlib import Path

from corefinder.core_finder import nest_core_batch
from corefinder.pipeline import _read_toml, _snapshot_paths


_TABLE_OPTIONS = {
    "io-control": {"cores", "snapshots", "output"},
    "input-hdf5-array": {"axis_order", "density_dataset", "extra_datasets"},
    "finder-criteria": {"source_mass", "target_mass", "mass_tolerance", "density_floor",
                        "parent_connectivity", "fallback_density_floor"},
    "compute": {"max_box_voxels"},
}


def _core_paths(value, base_dir):
    """Resolve one or more pickle paths or globs in the given order."""
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values or not all(isinstance(item, str) and item for item in values):
        raise ValueError("Specify a core pickle path, glob, or list in [io-control] cores.")

    paths = {}
    for item in values:
        matches = [Path(path).resolve() for path in sorted(glob(str(base_dir / item)))]
        if not matches or any(not path.is_file() for path in matches):
            raise FileNotFoundError(f"No core pickle files match {item!r} in {base_dir}.")
        paths.update(dict.fromkeys(matches))
    if len(paths) != len({path.name for path in paths}):
        raise ValueError("Core pickle basenames must be unique within the batch.")
    return list(paths)


def _snapshot_files(value, base_dir):
    """Resolve optional numbered HDF5 files relative to the TOML file."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = {number: base_dir / path for number, path in value.items()}
    elif isinstance(value, list):
        value = [base_dir / path for path in value]
    elif isinstance(value, str):
        value = base_dir / value
    return dict(_snapshot_paths(value))


def run_nested_cores(config_path, *, output=None, target_mass=None):
    """Search the specified cores and record each result in an output directory.

    Parameters
    ----------
    config_path : str or pathlib.Path
        TOML configuration, with relative paths resolved from its directory.
    output : str or pathlib.Path, optional
        Override the output directory. A relative override uses the current
        working directory.
    target_mass : float, optional
        Override the requested mass in input density units times the cube of
        the input length unit.

    Returns
    -------
    pathlib.Path
        Directory holding successful CoreCube pickles with source and target
        masks, and the status CSV covering all inputs.
    """
    path = Path(config_path).resolve()
    tables = _read_toml(path)
    for name, table in tables.items():
        if name not in _TABLE_OPTIONS or not isinstance(table, dict):
            raise ValueError(f"Unknown configuration table or option {name!r}. See examples/nest_core.toml.")
        unknown = table.keys() - _TABLE_OPTIONS[name]
        if unknown:
            raise ValueError(f"Unknown options in [{name}]: {', '.join(sorted(unknown))}.")
    io_control = tables.get("io-control", {})
    cores = _core_paths(io_control.get("cores"), path.parent)
    snapshots = _snapshot_files(io_control.get("snapshots"), path.parent)
    if output is None:
        if "output" not in io_control:
            raise ValueError("Specify [io-control] output.")
        output = path.parent / io_control["output"]
    output = Path(output).resolve()

    options = {
        **tables.get("input-hdf5-array", {}),
        **tables.get("finder-criteria", {}),
        **tables.get("compute", {}),
    }
    if target_mass is not None:
        options["target_mass"] = target_mass
    if "target_mass" not in options:
        raise ValueError("Specify [finder-criteria] target_mass.")

    report_name = "nest_core_status.csv"
    marker = output / ".corefinder-running"
    if any(core.name in (report_name, marker.name) for core in cores):
        raise ValueError("An input core pickle uses a reserved output name.")
    output.mkdir(parents=True, exist_ok=True)
    marker.touch(exist_ok=False)
    try:
        if any(path != marker for path in output.iterdir()):
            raise FileExistsError(f"Use an empty output directory for this run: {output}")
        with (output / report_name).open("x", newline="", encoding="utf-8") as stream:
            report = csv.writer(stream)
            report.writerow(("input", "status", "used_snapshot", "mass", "peak_x", "peak_y", "peak_z",
                             "output", "search_domain"))
            stream.flush()
            for result in nest_core_batch(cores, snapshots, **options):
                saved = ""
                if result.core is not None:
                    saved = result.path.name
                    result.core.dump(output / saved)
                peak = (None, None, None) if result.peak is None else result.peak
                report.writerow((result.path, result.status, result.used_snapshot, result.mass, *peak,
                                 saved, result.search_domain))
                stream.flush()
    finally:
        marker.unlink()
    return output


def main(argv=None):
    """Run the nested core example with a TOML configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="path to nest_core.toml")
    parser.add_argument("--output", type=Path, help="override the output directory")
    parser.add_argument("--target-mass", type=float, help="override the requested mass in input units")
    args = parser.parse_args(argv)
    try:
        print(run_nested_cores(args.config, output=args.output, target_mass=args.target_mass))
    except (ValueError, TypeError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
