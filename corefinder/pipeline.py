"""Run core identification and tracking on a series of HDF5 snapshots."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, replace
from glob import glob
from itertools import islice
import logging
from multiprocessing import get_context
from pathlib import Path
import pickle
import re
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from skimage.measure import block_reduce

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.9 and 3.10
    import tomli as tomllib

from .components import build_components, label_components, write_components
from .core_finder import CoreCube, MaskCube, _read_h5_subcube, h5_axis_permutation
from .core_stats import uppixel
from .core_track import Footprint, TrackGraph, branches_heads, compute_overlap


ZEUS_VELOCITIES = ("i_velocity", "j_velocity", "k_velocity")
ZEUS_EXTRAS = {"Bx": "i_mag_field", "By": "j_mag_field", "Bz": "k_mag_field", "Gp": "grav_pot"}
_VELOCITY_FIELDS = ("Vx", "Vy", "Vz")
_MAGNETIC_FIELDS = ("Bx", "By", "Bz")
_OUTPUT_TYPES = ("core", "clump", "core_and_clump")
_MAX_ROOTED_PATHS = 1_000
_LOG = logging.getLogger(__name__)
DEFAULTS = {
    "seed": 0,
    "snapshot_range": None,
    "pixel_size": 0.005,
    "density_threshold": 530.48151,
    "target_mass": 2.0,
    "mass_tolerance": 0.05,
    "min_clump_voxels": 1_000,
    "index_clump_id_criteria": "volume",
    "top_k_clumps": 0,
    "multiple_cores_per_clump": False,
    "overlap_threshold": 0.1,
    "overlap_core_threshold": None,
    "overlap_clump_threshold": None,
    "overlap_kind": None,
    "output_kind": "core",
    "core_has_extra_datasets": True,
    "clump_has_extra_datasets": False,
    "component_storage": "indices",
    "connectivity": 6,
    "block_size": (1, 1, 1),
    "density_dataset": "gas_density",
    "velocity_datasets": ZEUS_VELOCITIES,
    "magnetic_datasets": None,
    "extra_datasets": None,
    "time_dataset": "time",
    "axis_order": "xyz",
    "time_step": None,
    "snapshot_interval": None,
    "length_unit": "pc",
    "time_unit": "Myr",
    "density_unit": "Msun/pc^3",
    "workers": 4,
    "backtrack_singletons": False,
    "backtrack_gaussian_sigma": 2.0,
    "backtrack_enlarge_region": 0,
    "backtrack_tracers_per_cell": 1,
    "backtrack_interpolate_velocity": False,
    "max_backtrack_voxels": 400**3,
    "debug": False,
}

_TOML_FIELDS = {
    "io-control": {"snapshots", "snapshot_range", "output", "seed"},
    "input-hdf5-array": {"axis_order", "density_dataset", "velocity_datasets", "magnetic_datasets",
                        "extra_datasets", "time_dataset"},
    "physics-info": {"pixel_size", "length_unit", "time_unit", "density_unit"},
    "finder-criteria": {"density_threshold", "target_mass", "mass_tolerance", "min_clump_voxels",
                        "index_clump_id_criteria", "top_k_clumps", "connectivity", "block_size", "snapshot_interval"},
    "cores-in-clump": {"multiple_cores_per_clump"},
    "forward-tracing": {"overlap_core_threshold", "overlap_clump_threshold", "overlap_core", "overlap_clump"},
    "backward-tracing": {"single_head", "gaussian_sigma", "max_voxels", "tracers_per_cell",
                         "interpolate_velocity"},
    "output": {"type", "core_has_extra_datasets", "clump_has_extra_datasets"},
    "compute": {"workers", "debug_level", "component_storage"},
}

_TOML_OPTION_NAMES = {
    "single_head": "backtrack_singletons",
    "gaussian_sigma": "backtrack_gaussian_sigma",
    "max_voxels": "max_backtrack_voxels",
    "tracers_per_cell": "backtrack_tracers_per_cell",
    "interpolate_velocity": "backtrack_interpolate_velocity",
    "type": "output_kind",
}


@dataclass(frozen=True)
class Snapshot:
    """Source file metadata with a grid shape and field mapping in XYZ order."""

    number: int
    path: Path
    time: float | None
    shape: tuple
    extras: dict


def _snapshot_paths(value, *, snapshot_range=None):
    """Resolve and select numbered snapshot paths without opening the files.

    Parameters
    ----------
    value : str, pathlib.Path, sequence, or dict
        A path, glob, sequence of paths or globs, or mapping from snapshot
        numbers to paths. Infer numbers from filename suffixes for paths
        and globs.
    snapshot_range : tuple of int, optional
        Inclusive first and last snapshot numbers. Keep the available files
        in this interval, even when some numbers are absent.

    Returns
    -------
    list of tuple
        Snapshot numbers and absolute paths in numerical order.
    """
    if isinstance(value, dict):
        paths = [(int(number), Path(path)) for number, path in value.items()]
    else:
        items = [value] if isinstance(value, (str, Path)) else value
        if not isinstance(items, (tuple, list)):
            raise ValueError("snapshots must specify a glob, list of paths, or number-to-path mapping.")
        paths = []
        for item in items:
            matches = sorted(glob(str(item)))
            if not matches:
                raise FileNotFoundError(f"No snapshots match {item!s}.")
            for match in matches:
                path = Path(match)
                suffix = re.search(r"(\d+)(?:\.(?:hdf5|h5))?$", path.name)
                if suffix is None:
                    raise ValueError(f"Specify an explicit snapshot number for {path}.")
                paths.append((int(suffix[1]), path))
    if not paths or any(number < 0 for number, _ in paths):
        raise ValueError("Provide at least one nonnegative snapshot number.")
    if snapshot_range is not None:
        first, last = snapshot_range
        paths = [(number, path) for number, path in paths if first <= number <= last]
        if not paths:
            raise FileNotFoundError(f"No snapshots match snapshot_range [{first}, {last}].")
    if len({number for number, _ in paths}) != len(paths):
        raise ValueError("Snapshot numbers must be unique within a series.")
    return [(number, path.resolve()) for number, path in sorted(paths)]


def _read_snapshot_metadata(config):
    """Validate the source fields and normalize grid shapes without reading the arrays."""
    axes = h5_axis_permutation(config["axis_order"])
    snapshots = []
    for number, path in _snapshot_paths(config["snapshots"], snapshot_range=config["snapshot_range"]):
        with h5py.File(path, "r") as source:
            density = source[config["density_dataset"]]
            if (not isinstance(density, h5py.Dataset) or density.ndim != 3
                    or not all(density.shape) or density.dtype.kind not in "buif"):
                raise ValueError(f"The density field in {path} must be a nonempty real 3D dataset.")
            shape = tuple(density.shape[axis] for axis in axes)
            extras = config["extra_datasets"]
            if extras is None:
                extras = {field: name for field, name in ZEUS_EXTRAS.items() if name in source}
            magnetic = config["magnetic_datasets"]
            if magnetic is not None:
                extras = {**extras, **dict(zip(_MAGNETIC_FIELDS, magnetic))}
            for name in (*config["velocity_datasets"], *extras.values()):
                if name not in source:
                    raise ValueError(f"Field {name!r} is missing from {path}.")
                field = source[name]
                if (not isinstance(field, h5py.Dataset) or field.shape != density.shape
                        or field.dtype.kind not in "buif"):
                    raise ValueError(f"Field {name!r} in {path} must be real and match the density shape.")
            time_name = config["time_dataset"]
            time = None
            if time_name is not None and time_name in source:
                value = np.asarray(source[time_name][()])
                if value.size != 1 or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                    raise ValueError(f"Snapshot time in {path} must be one finite real number.")
                time = float(value.item())
        snapshots.append(Snapshot(number, path, time, shape, extras))

    if any(snap.shape != snapshots[0].shape for snap in snapshots):
        raise ValueError("All snapshots in a series must use the same grid shape.")
    if any(length % block for length, block in zip(snapshots[0].shape, config["block_size"])):
        raise ValueError("block_size must divide the grid along every axis.")
    return snapshots


def _steps(snapshots, config):
    """Calculate the velocity-to-voxel displacement multiplier for each frame pair."""
    pixel_size = config["pixel_size"]
    multiplier = config["time_step"]
    if config["snapshot_interval"] is not None:
        multiplier = config["snapshot_interval"] / pixel_size

    steps = {}
    for left, right in zip(snapshots, snapshots[1:]):
        if multiplier is not None:
            step = multiplier * (right.number - left.number)
        else:
            if left.time is None or right.time is None:
                raise ValueError(
                    f"Snapshots {left.number} and {right.number} require HDF5 times from "
                    "[input-hdf5-array].time_dataset or an explicit [finder-criteria].snapshot_interval."
                )
            step = (right.time - left.time) / pixel_size
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Snapshot times must increase with snapshot number.")
        steps[left.number, right.number] = step
    return steps


@contextmanager
def _worker_pool(workers):
    if workers <= 1:
        yield None
        return
    # Spawn keeps the coordinator's open HDF5 handles out of the workers.
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
    try:
        yield executor
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _ordered_parallel(executor, function, jobs, limit):
    """Consume in input order while keeping a bounded number of jobs in flight."""
    if executor is None:
        for args in jobs:
            yield function(*args)
        return

    jobs = iter(jobs)
    pending = deque(executor.submit(function, *args) for args in islice(jobs, limit))
    try:
        while pending:
            result = pending.popleft().result()
            args = next(jobs, None)
            if args is not None:
                pending.append(executor.submit(function, *args))
            yield result
    finally:
        for future in pending:
            future.cancel()


def _component_mask(component):
    """Decode the component's flat XYZ indices within its periodic bounding box."""
    coords = np.column_stack(np.unravel_index(component.voxel_indices, component.grid_shape))
    local = (coords - component.refpoint) % component.grid_shape
    mask = np.zeros(component.shape, dtype=bool)
    mask[tuple(local.T)] = True
    return mask


def _object_name(kind, snap, component_id, head=None):
    if head is None:
        return f"{kind}_snap{snap:03d}id{component_id:03d}.pickle"
    return f"prev_{kind}_snap{snap:03d}_id{component_id:03d}_from_snap{head[0]:03d}id{head[1]:03d}.pickle"


def _crop_fields(source, datasets, refpoint, shape, axes, grid_shape):
    """Read a common periodic subregion from named HDF5 fields.

    Parameters
    ----------
    source : h5py.Group
        Open HDF5 file or group that provides the spatial datasets.
    datasets : dict of str to str
        Output field names mapped to HDF5 dataset names.
    refpoint, shape, grid_shape : tuple of int
        Box origin, box shape, and full grid shape, all in XYZ order.
    axes : tuple of int
        Storage-to-XYZ transpose axes from `h5_axis_permutation`.

    Returns
    -------
    dict of str to ndarray
        Box fields with axes in XYZ order.
    """
    return {
        key: _read_h5_subcube(source[name], refpoint, shape, axes, grid_shape)
        for key, name in datasets.items()
    }


def _velocity_mean(velocities, density, mask):
    """Return the density-weighted XYZ velocities for the mask's true voxels."""
    weights = density[mask]
    return tuple(np.average(velocities[field][mask], weights=weights) for field in ("Vx", "Vy", "Vz"))


def _physical_info(snapshot, config):
    return {
        "pixel_size": config["pixel_size"], "boundary": "periodic", "time": snapshot.time,
        "axis_order": config["axis_order"], "length_unit": config["length_unit"],
        "time_unit": config["time_unit"], "value_unit": config["density_unit"],
    }


def _write_snapshot_catalogue(catalogue, snapshot, config, components, grid_shape, grid_pixel_size):
    group = catalogue.create_group(str(snapshot.number))
    write_components(group, components, storage=config["component_storage"], metadata={
        "grid_shape": grid_shape, "original_shape": snapshot.shape,
        "axis_order": config["axis_order"], "source_file": str(snapshot.path),
        "density_dataset": config["density_dataset"], "density_threshold": config["density_threshold"],
        "connectivity": config["connectivity"], "periodic": True, "block_size": config["block_size"],
        "pixel_size": grid_pixel_size,
    })


def _series_layout(config, output):
    """Return object directories and overlap kinds for the requested tracks."""
    mode = config["output_kind"]
    if mode == "core_and_clump":
        return {"core": output / "cores", "clump": output / "clumps"}, {"core": "core", "clump": "clump"}
    object_kind = "clump" if mode == "clump" else "core"
    kinds = ("core", "clump") if mode == "both" else (object_kind,)
    return dict.fromkeys(kinds, output), {object_kind: config["overlap_kind"]}


def _rank_clumps(components, config):
    """Rank size-eligible components on the working grid and select their export IDs."""
    eligible = []
    for component in components:
        if component.voxel_count < config["min_clump_voxels"]:
            component.status = "below_minimum_size"
        else:
            eligible.append(component)
    field = "mass" if config["index_clump_id_criteria"] == "mass" else "voxel_count"
    eligible.sort(key=lambda component: (-getattr(component, field), component.component_id))
    ranked = dict(enumerate(eligible, start=1))
    limit = config["top_k_clumps"]
    if limit:
        for component in eligible[limit:]:
            component.status = "outside_top_k"
    return ranked


def _build_snapshot(snapshot, config, catalogue, output):
    """Read and segment a frame once for all requested object and graph kinds."""
    axes = h5_axis_permutation(config["axis_order"])
    blocks = config["block_size"]
    binned = blocks != (1, 1, 1)
    threshold = config["density_threshold"]
    target_mass = config["target_mass"]
    mass_key = -target_mass
    object_dirs, track_kinds = _series_layout(config, output)
    footprints = {kind: [] for kind in track_kinds.values()}
    keep_clump = "clump" in object_dirs
    keep_core = "core" in object_dirs
    save_clump_fields = keep_clump and config.get("clump_has_extra_datasets", False)
    save_core_fields = keep_core and config.get("core_has_extra_datasets", True)
    need_clump_overlap = "clump" in footprints
    need_core_overlap = "core" in footprints
    need_core = keep_core or need_core_overlap
    combined = config["output_kind"] == "core_and_clump"
    velocity_fields = dict(zip(_VELOCITY_FIELDS, config["velocity_datasets"]))
    common = {
        "snapshot": snapshot.number, "phyinfo": _physical_info(snapshot, config),
        "file_load_path": str(snapshot.path), "original_shape": snapshot.shape,
    }
    clump_ids, core_ids = set(), set()
    with h5py.File(snapshot.path, "r") as source:
        raw_density = source[config["density_dataset"]][...].transpose(axes)
        density = block_reduce(raw_density, blocks, np.mean) if binned else raw_density
        labels = label_components(density, threshold, connectivity=config["connectivity"], periodic=True)
        grid_pixel_size = tuple(config["pixel_size"] * block for block in blocks)
        components = build_components(labels, density, pixel_size=grid_pixel_size)
        grid_shape = density.shape
        if config["debug"]:
            (output / "debug").mkdir(exist_ok=True)
            np.save(output / "debug" / f"labels_snap{snapshot.number:03d}.npy", labels)
        del labels, density

        ranked = _rank_clumps(components, config)
        for clump_id, component in ranked.items():
            if component.status == "outside_top_k":
                continue
            could_form_core = need_core and (
                binned or component.mass >= target_mass * (1 - config["mass_tolerance"])
            )
            if not keep_clump and not need_clump_overlap and not could_form_core:
                component.status = "insufficient_mass"
                continue

            refpoint = tuple(int(lo * block) for lo, block in zip(component.refpoint, blocks))
            shape = tuple(int(length * block) for length, block in zip(component.shape, blocks))
            data = MaskCube.get_subcube_from_rawcube(refpoint, shape, raw_density)
            mask = _component_mask(component)
            if binned:
                mask = uppixel(mask, blocks) & (data > threshold)
            if not mask.any():
                component.status = "no_native_members"
                continue
            clump_ids.add(clump_id)
            component.status = "clump" if not need_core else "insufficient_mass"
            masks = {threshold: mask}
            locations = {threshold: refpoint}
            clump_velocities = None
            if need_clump_overlap or save_clump_fields:
                clump_velocities = _crop_fields(source, velocity_fields, refpoint, shape, axes, snapshot.shape)
            if need_clump_overlap:
                footprint = Footprint.from_mask(clump_id, mask, refpoint, snapshot.shape)
                footprints["clump"].append((footprint, _velocity_mean(clump_velocities, data, mask)))
            clump_fields = (
                _crop_fields(source, snapshot.extras, refpoint, shape, axes, snapshot.shape)
                if save_clump_fields else None
            )

            if could_form_core:
                core_mask = MaskCube.get_fixed_mass_core(
                    np.where(mask, data, 0), target_mass, pixel_length=config["pixel_size"],
                    tolerance=config["mass_tolerance"],
                    periodic_boundary=tuple(a == b for a, b in zip(shape, snapshot.shape)),
                )
                if isinstance(core_mask, np.ndarray):
                    core_mask &= mask
                if isinstance(core_mask, np.ndarray) and core_mask.any():
                    core_ids.add(clump_id)
                    component.status = "core_found"
                    if not combined:
                        masks[mass_key] = core_mask
                        locations[mass_key] = refpoint
                    points = np.argwhere(core_mask)
                    low, high = points.min(axis=0), points.max(axis=0) + 1
                    box = tuple(slice(lo, hi) for lo, hi in zip(low, high))
                    core_ref = tuple((np.asarray(refpoint) + low) % snapshot.shape)
                    core_data, local_mask = data[box], core_mask[box]
                    velocities = {}
                    if need_core_overlap or save_core_fields:
                        if clump_velocities is None:
                            velocities = _crop_fields(
                                source, velocity_fields, core_ref, core_data.shape, axes, snapshot.shape,
                            )
                        else:
                            velocities = {field: np.ascontiguousarray(values[box])
                                          for field, values in clump_velocities.items()}
                    if need_core_overlap:
                        footprint = Footprint.from_mask(clump_id, local_mask, core_ref, snapshot.shape)
                        footprints["core"].append((footprint, _velocity_mean(velocities, core_data, local_mask)))
                    if keep_core:
                        fields = {}
                        if save_core_fields:
                            if clump_fields is None:
                                fields = _crop_fields(source, snapshot.extras, core_ref, core_data.shape,
                                                      axes, snapshot.shape)
                            else:
                                fields = {field: np.ascontiguousarray(values[box])
                                          for field, values in clump_fields.items()}
                            fields.update(velocities)
                        core = CoreCube(core_data, fields, None,
                                        {mass_key: local_mask}, {mass_key: core_ref}, clump_id, **common)
                        core.dump(object_dirs["core"] / _object_name("core", snapshot.number, clump_id))
                else:
                    component.status = "core_not_found"
            if keep_clump:
                clump = MaskCube(data, None, masks, locations, clump_id, **common)
                if save_clump_fields:
                    clump._extra_data = {**clump_fields, **clump_velocities}
                clump.dump(object_dirs["clump"] / _object_name("clump", snapshot.number, clump_id))

    _write_snapshot_catalogue(catalogue, snapshot, config, components, grid_shape, grid_pixel_size)
    clump_ids_by_component = {component.component_id: label for label, component in ranked.items()}
    group = catalogue[str(snapshot.number)]
    group.create_dataset("clump_id", data=[clump_ids_by_component.get(component.component_id, 0)
                                           for component in components], dtype="u8")
    group.attrs["min_clump_voxels"] = config["min_clump_voxels"]
    group.attrs["index_clump_id_criteria"] = config["index_clump_id_criteria"]
    group.attrs["top_k_clumps"] = config["top_k_clumps"]
    return {"core": core_ids, "clump": clump_ids}, footprints


def _build_native_shard(snapshot, config, output, shard):
    with h5py.File(shard, "w") as catalogue:
        return _build_snapshot(snapshot, config, catalogue, output)


def _native_frames(snapshots, config, catalogue, output, executor, scratch, workers):
    if executor is None:
        for snapshot in snapshots:
            yield snapshot, _build_snapshot(snapshot, config, catalogue, output)
        return

    shards = [Path(scratch) / f"{snapshot.number}.h5" for snapshot in snapshots]
    jobs = ((snap, config, output, shard) for snap, shard in zip(snapshots, shards))
    results = _ordered_parallel(executor, _build_native_shard, jobs, workers)
    for snapshot, shard, result in zip(snapshots, shards, results):
        with h5py.File(shard, "r") as frame:
            frame.copy(str(snapshot.number), catalogue)
        shard.unlink()
        yield snapshot, result


def _match_frames(source, target, shape, step):
    """Shift the source footprints by their mean velocities and count overlaps."""
    predicted = [replace(footprint, displacement=tuple(round(value * step) for value in velocity))
                 for footprint, velocity in source]
    return compute_overlap(predicted, [footprint for footprint, _ in target], shape)


_OVERLAP_DTYPE = np.dtype([
    ("source_id", "u8"), ("target_id", "u8"), ("intersection", "u8"),
    ("source_size", "u8"), ("target_size", "u8"),
    ("source_ratio", "f8"), ("target_ratio", "f8"), ("linked", "?"),
])


def _write_overlap(file, left, right, overlap, cutoff, *, accepted=None):
    group = file.create_group(f"{left:03d}_to_{right:03d}")
    group.attrs["source_snapshot"] = left
    group.attrs["target_snapshot"] = right
    rows = np.empty(sum(len(row.target_ids) for row in overlap.values()), dtype=_OVERLAP_DTYPE)
    start = 0
    for source_id, row in overlap.items():
        end = start + len(row.target_ids)
        values = rows[start:end]
        values["source_id"] = source_id
        values["target_id"] = row.target_ids
        values["intersection"] = row.intersections
        values["source_size"] = row.source_size
        values["target_size"] = row.target_sizes
        values["source_ratio"] = row.source_ratios
        values["target_ratio"] = row.target_ratios
        if accepted is None:
            values["linked"] = (row.target_ids != 0) & ((row.source_ratios > cutoff) | (row.target_ratios > cutoff))
        else:
            values["linked"] = [(source_id, target) in accepted for target in row.target_ids]
        start = end
    group.create_dataset("ratios", data=rows, compression="gzip", shuffle=True)


def _backtrack_head(head, previous_snapshots, steps, object_kind, config, output):
    """Trace a head through the selected predecessors with worker-local state."""
    is_core = object_kind == "core"
    threshold = -config["target_mass"] if is_core else config["density_threshold"]
    save_fields = config.get(f"{object_kind}_has_extra_datasets", is_core)
    with (output / _object_name(object_kind, *head)).open("rb") as stream:
        obj = pickle.load(stream)
    tracers = None
    tracer_count = config.get("backtrack_tracers_per_cell", 1)
    if tracer_count > 1:
        seed = np.random.SeedSequence((config["seed"], *head))
        tracers = obj.seed_tracers(threshold, tracer_count, seed=seed)
    backward = []
    for previous in reversed(previous_snapshots):
        options = {
            "previous_file_load_path": str(previous.path), "axis_order": config["axis_order"],
            "density_dataset": config["density_dataset"], "velocity_datasets": config["velocity_datasets"],
            "time_dataset": config["time_dataset"], "max_box_voxels": config["max_backtrack_voxels"],
            "gaussian_sigma": config["backtrack_gaussian_sigma"],
            "enlarge_region": config["backtrack_enlarge_region"],
            "extra_datasets": previous.extras if save_fields else {},
        }
        if tracers is not None:
            options["tracers"] = tracers
            options["interpolate_velocity"] = config["backtrack_interpolate_velocity"]
        step = steps[previous.number, obj.snapshot]
        if is_core:
            traced = obj.get_previous_core_current_velocity(threshold, step, **options)
        else:
            traced = obj.get_previous_structure_current_velocity(threshold, step, **options)
        if traced is None or not traced.masks[threshold].any():
            break
        traced.snapshot = previous.number
        if save_fields:
            saved = traced
        else:
            # The next currentV step can reuse the velocities without storing them on disk.
            saved = copy(traced)
            if is_core:
                saved._extra_data = {}
            else:
                del saved._extra_data
        saved.dump(output / _object_name(object_kind, traced.snapshot, traced.internal_id, head))
        backward.append((traced.snapshot, traced.internal_id, head[0]))
        obj = traced
    return list(reversed(backward))


def _backtrack(heads, snapshots, steps, object_kind, config, output):
    positions = {snapshot.number: i for i, snapshot in enumerate(snapshots)}
    eligible = [head for head in sorted(set(heads)) if positions[head[0]] > 0]
    jobs = (
        (head, snapshots[:positions[head[0]]], steps, object_kind, config, output) for head in eligible
    )
    workers = min(config["workers"], len(eligible))
    _LOG.info("Tracing %d %s heads backward with %d workers", len(eligible), object_kind, workers)
    prefixes = {}
    with _worker_pool(workers) as executor:
        results = zip(eligible, _ordered_parallel(executor, _backtrack_head, jobs, workers))
        for done, (head, prefix) in enumerate(results, start=1):
            if prefix:
                prefixes[head] = prefix
            if done == 1 or done % 25 == 0 or done == len(eligible):
                _LOG.info("%s backward tracing: %d/%d heads processed", object_kind, done, len(eligible))
    return prefixes


def _run_series(config, output, snapshots, steps):
    """Extract snapshots, link adjacent frames and trace the resulting heads."""
    object_dirs, track_kinds = _series_layout(config, output)
    for directory in set(object_dirs.values()):
        directory.mkdir(exist_ok=True)
    graphs = {kind: TrackGraph() for kind in track_kinds}
    selected = {kind: set() for kind in track_kinds}
    cutoffs = {kind: _overlap_cutoff(config, overlap_kind) for kind, overlap_kind in track_kinds.items()}
    previous, previous_footprints = None, None
    workers = min(config["workers"], len(snapshots))
    _LOG.info("Extracting %d snapshots (%03d–%03d) and matching adjacent frames with %d workers",
              len(snapshots), snapshots[0].number, snapshots[-1].number, workers)
    scratch_dir = TemporaryDirectory(prefix=".frames-", dir=output) if workers > 1 else nullcontext()
    pending_pairs = deque()
    with (
        scratch_dir as scratch,
        _worker_pool(workers) as executor,
        h5py.File(output / "components.h5", "w") as catalogue,
        ExitStack() as files,
    ):
        catalogue.attrs["seed"] = config["seed"]
        ratios = {}
        for kind, overlap_kind in track_kinds.items():
            ratio_file = files.enter_context(h5py.File(object_dirs[kind] / "overlap_ratio.h5", "w"))
            ratio_file.attrs["seed"] = config["seed"]
            ratio_file.attrs["overlap_kind"] = overlap_kind
            ratio_file.attrs["overlap_threshold"] = cutoffs[kind]
            ratios[kind] = ratio_file

        def collect_pair(kind, left, right, overlap):
            _write_overlap(ratios[kind], left, right, overlap, cutoffs[kind])
            graphs[kind].add_overlaps(left, right, overlap, cutoffs[kind])

        frames = _native_frames(snapshots, config, catalogue, output, executor, scratch, workers)
        for done, (snapshot, (object_ids, footprints)) in enumerate(frames, start=1):
            for kind, overlap_kind in track_kinds.items():
                ids = object_ids[kind]
                selected[kind].update((snapshot.number, component_id) for component_id in ids)
                graph_ids = object_ids["clump"] if overlap_kind == "clump" else ids
                graphs[kind].add_snapshot(snapshot.number, graph_ids)
                if previous is None:
                    continue
                left, right = previous.number, snapshot.number
                args = (previous_footprints[overlap_kind], footprints[overlap_kind], snapshot.shape,
                        steps[left, right])
                if executor is None:
                    collect_pair(kind, left, right, _match_frames(*args))
                else:
                    pending_pairs.append((kind, left, right, executor.submit(_match_frames, *args)))
                    if len(pending_pairs) >= workers:
                        pending_kind, first, second, future = pending_pairs.popleft()
                        collect_pair(pending_kind, first, second, future.result())
            previous, previous_footprints = snapshot, footprints
            _LOG.info("Extracted snapshot %03d (%d/%d)", snapshot.number, done, len(snapshots))

        for kind, left, right, future in pending_pairs:
            collect_pair(kind, left, right, future.result())

    _LOG.info("Snapshot extraction and forward overlap tables complete")
    _finish_series(config, output, snapshots, steps, graphs, selected)


def _finish_series(config, output, snapshots, steps, graphs, selected):
    """Build the evolution histories and trace heads after closing the forward tables."""
    object_dirs, _ = _series_layout(config, output)
    branches = {}
    membership = {}
    for kind, graph in graphs.items():
        _LOG.info("Assembling %s evolution from %d states", kind, len(selected[kind]))
        _, paths_by_group = graph.get_clusters_branches(selected_nodes=selected[kind], max_paths=_MAX_ROOTED_PATHS)
        branches[kind] = paths_by_group
        _LOG.info("Assembled %d %s evolution groups", len(paths_by_group), kind)
        tracked = {node for paths in paths_by_group.values() for path in paths if len(path) > 1 for node in path}
        prefix = f"in_{kind}_" if len(graphs) > 1 else "in_"
        membership[prefix + "evolution_index"] = selected[kind]
        membership[prefix + "multi_frame_track"] = tracked
    with h5py.File(output / "components.h5", "r+") as catalogue:
        for snapshot in snapshots:
            group = catalogue[str(snapshot.number)]
            id_field = "clump_id" if "clump_id" in group else "component_id"
            nodes = [(snapshot.number, int(label)) for label in group[id_field][:]]
            for name, states in membership.items():
                values = np.array([node in states for node in nodes], dtype=bool)
                if name in group:
                    group[name][:] = values
                else:
                    group.create_dataset(name, data=values)

    min_frames = 1 if config["backtrack_singletons"] else 2
    seed = config["seed"]
    for kind, paths_by_group in branches.items():
        heads = branches_heads(paths_by_group, min_frames=min_frames)
        prefixes = _backtrack(heads, snapshots, steps, kind, config, object_dirs[kind])
        history = {(seed, name): [[(seed, *node) for node in prefixes.get(path[0], []) + path]
                                  for path in paths] for name, paths in paths_by_group.items()}
        _write_history(object_dirs[kind], history)
        _LOG.info("Wrote %s evolution history (%d heads with progenitors)", kind, len(prefixes))


def _write_history(output, history):
    with (output / "evolution_track_info.pickle").open("wb") as stream:
        pickle.dump(history, stream)


def _validate(config):
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a mapping.")
    required = {"snapshots", "output"}
    unknown = config.keys() - (DEFAULTS.keys() | required)
    if unknown:
        raise ValueError(f"Unknown configuration options: {', '.join(sorted(unknown))}.")
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing configuration options: {', '.join(sorted(missing))}.")
    options = {**DEFAULTS, **config}
    bounds = options["snapshot_range"]
    if bounds is not None:
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or any(type(number) is not int for number in bounds)
                or not 0 <= bounds[0] <= bounds[1]):
            raise ValueError("snapshot_range must contain two nonnegative integers [first, last] in order.")
        options["snapshot_range"] = tuple(bounds)
    for key, choices in {
        "output_kind": (*_OUTPUT_TYPES, "both"),
        "component_storage": ("indices", "less_data"),
        "index_clump_id_criteria": ("volume", "mass"),
    }.items():
        if options[key] not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}.")
    overlap_kind = options["overlap_kind"]
    if overlap_kind not in (None, "core", "clump"):
        raise ValueError("overlap_kind must be core or clump.")
    if options["output_kind"] == "core_and_clump":
        if overlap_kind is not None:
            raise ValueError("core_and_clump uses both overlap kinds. Set their thresholds separately.")
    elif overlap_kind is None:
        options["overlap_kind"] = "clump" if options["output_kind"] == "clump" else "core"
    h5_axis_permutation(options["axis_order"])
    for key in ("density_threshold", "pixel_size", "target_mass", "time_step", "snapshot_interval"):
        value = options[key]
        if key in {"time_step", "snapshot_interval"} and value is None:
            continue
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a finite positive number.")
    if options["snapshot_interval"] is not None and options["time_step"] is not None:
        raise ValueError("Specify snapshot_interval or the legacy time_step multiplier separately.")
    for key in ("mass_tolerance", "overlap_threshold", "overlap_core_threshold", "overlap_clump_threshold"):
        value = options[key]
        if key in ("overlap_core_threshold", "overlap_clump_threshold") and value is None:
            continue
        if type(value) not in (int, float) or not 0 <= value < 1:
            raise ValueError(f"{key} must be in [0, 1).")
    for key in ("min_clump_voxels", "max_backtrack_voxels", "backtrack_tracers_per_cell", "workers"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("seed", "backtrack_enlarge_region", "top_k_clumps"):
        if type(options[key]) is not int or options[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer.")
    sigma = options["backtrack_gaussian_sigma"]
    if type(sigma) not in (int, float) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("backtrack_gaussian_sigma must be a finite nonnegative number.")
    for key in ("debug", "backtrack_singletons", "backtrack_interpolate_velocity",
                "core_has_extra_datasets", "clump_has_extra_datasets", "multiple_cores_per_clump"):
        if type(options[key]) is not bool:
            raise ValueError(f"{key} must be a boolean.")
    if options["multiple_cores_per_clump"]:
        raise ValueError("multiple_cores_per_clump = true is not implemented.")
    blocks = options["block_size"]
    if not isinstance(blocks, (list, tuple)) or len(blocks) != 3 or any(type(x) is not int or x < 1 for x in blocks):
        raise ValueError("block_size must have three positive integer lengths.")
    options["block_size"] = tuple(blocks)
    for key, field in (("velocity_datasets", "velocity"), ("magnetic_datasets", "magnetic")):
        names = options[key]
        if key == "magnetic_datasets" and names is None:
            continue
        if (not isinstance(names, (list, tuple)) or len(names) != 3
                or not all(isinstance(name, str) and name for name in names)):
            raise ValueError(f"{key} must specify the three XYZ {field} fields.")
        options[key] = tuple(names)
    extras = options["extra_datasets"]
    if isinstance(extras, (list, tuple)) and all(isinstance(name, str) and name for name in extras):
        extras = {name: name for name in extras}
    if extras is not None:
        if not isinstance(extras, dict) or not all(
            isinstance(key, str) and key and isinstance(name, str) and name for key, name in extras.items()
        ):
            raise ValueError("extra_datasets must be a list of HDF5 names or a table mapping output names to HDF5 names.")
        primary = {"density": options["density_dataset"], **dict(zip(_VELOCITY_FIELDS, options["velocity_datasets"]))}
        magnetic = options["magnetic_datasets"]
        if magnetic is not None:
            primary.update(zip(_MAGNETIC_FIELDS, magnetic))
        for field, dataset in primary.items():
            if extras.get(field, dataset) != dataset:
                raise ValueError(f"extra_datasets assigns a conflicting dataset to {field!r}.")
    options["extra_datasets"] = extras
    for key in ("density_dataset", "length_unit", "time_unit", "density_unit"):
        if not isinstance(options[key], str) or not options[key]:
            raise ValueError(f"{key} must be a nonempty string.")
    if options["time_dataset"] is not None and not isinstance(options["time_dataset"], str):
        raise ValueError("time_dataset must specify an HDF5 dataset name or be empty.")
    options["time_dataset"] = options["time_dataset"] or None
    return options


def _overlap_cutoff(config, kind):
    """Return the threshold for one overlap graph."""
    threshold = config.get(f"overlap_{kind}_threshold")
    return config["overlap_threshold"] if threshold is None else threshold


@contextmanager
def _staged_output(output):
    """Publish the output directory once all its files have been written."""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use an empty output directory for this run: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".corefinder-", dir=output.parent) as temporary:
        work = Path(temporary) / "run"
        work.mkdir()
        yield work
        work.rename(output)


def run_pipeline(config):
    """Extract, catalogue and track objects from a snapshot series.

    Parameters
    ----------
    config : dict
        Flat Python options for a snapshot series. Supply ``snapshots`` and
        ``output``. ``output_kind='core_and_clump'`` extracts both objects
        together and traces each kind using its own overlap graph. The corresponding
        pickles and tracks are written to ``cores/`` and ``clumps/``. An optional
        ``snapshot_range`` selects snapshots from the inclusive range ``[first, last]``.
        ``axis_order`` is the order
        of the axes on disk, defaults to ``"xyz"``, and applies to every
        gridded HDF5 field. Specify ``"zyx"`` for ZEUS-MP storage in ZYX.
        Both tracing directions use the pair's HDF5 time difference divided
        by ``pixel_size`` to convert velocity into voxel displacement. An
        explicit ``snapshot_interval`` supplies a fixed time per snapshot
        number in ``time_unit``. Velocities use ``length_unit / time_unit``.
        Specify ``magnetic_datasets`` in X, Y, Z component order and list
        any further HDF5 fields in ``extra_datasets``. The booleans
        ``core_has_extra_datasets`` (default True) and ``clump_has_extra_datasets``
        (default False) control whether auxiliary fields are saved for each kind.
        Clump candidates must contain at least ``min_clump_voxels`` working-grid
        cells. Their output IDs rank candidates by ``index_clump_id_criteria``
        (``'volume'`` or ``'mass'``). ``top_k_clumps`` limits how many ranked
        candidates can be used per snapshot. Zero keeps every eligible clump.
        Use `load_config` to read these options from a TOML file.

    Returns
    -------
    pathlib.Path
        The directory containing the completed run.
    """
    options = _validate(config)
    output = Path(options["output"]).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use an empty output directory for this run: {output}")
    snapshots = _read_snapshot_metadata(options)
    steps = _steps(snapshots, options)
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive creation reserves the directory against a second coordinator.
    marker = output / ".corefinder-running"
    with marker.open("x"):
        pass
    try:
        if any(path != marker for path in output.iterdir()):
            raise FileExistsError(f"Use an empty output directory for this run: {output}")
        _LOG.info("Writing results to %s", output)
        _run_series(options, output, snapshots, steps)
    finally:
        marker.unlink()
    _LOG.info("Completed %s", output)
    return output


def _read_toml(path):
    """Load the TOML document from a path opened in binary mode."""
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _options_from_tables(tables, base_dir):
    """Translate grouped TOML options into the flat Python configuration."""
    def check_table(section, values, allowed):
        if not isinstance(values, dict):
            raise ValueError(f"Expected a TOML table for [{section}].")
        unknown = values.keys() - allowed
        if unknown:
            raise ValueError(f"Unknown options in [{section}]: {', '.join(sorted(unknown))}.")

    config = {}
    for section, values in tables.items():
        if section not in _TOML_FIELDS:
            raise ValueError(f"Unknown configuration table or option {section!r}. See examples/run.toml.")
        check_table(section, values, _TOML_FIELDS[section])
        for key, value in values.items():
            if key in ("overlap_core", "overlap_clump"):
                check_table(f"forward-tracing.{key}", value, {"threshold"})
                if "threshold" in value:
                    option = f"{key}_threshold"
                    if option in values:
                        raise ValueError(f"Specify [forward-tracing] {option} only once.")
                    config[option] = value["threshold"]
            elif key == "debug_level":
                if type(value) is not int or value not in (0, 1):
                    raise ValueError("[compute] debug_level must be 0 (standard) or 1 (save label arrays).")
                config["debug"] = bool(value)
            elif key == "type" and value not in _OUTPUT_TYPES:
                raise ValueError(f"[output] type must be one of {', '.join(_OUTPUT_TYPES)}.")
            else:
                config[_TOML_OPTION_NAMES.get(key, key)] = value

    def relative_path(value):
        return str(base_dir / value)

    if "output" in config:
        config["output"] = relative_path(config["output"])
    snapshots = config.get("snapshots")
    if isinstance(snapshots, dict):
        config["snapshots"] = {number: relative_path(value) for number, value in snapshots.items()}
    elif isinstance(snapshots, list):
        config["snapshots"] = [relative_path(value) for value in snapshots]
    elif isinstance(snapshots, str):
        config["snapshots"] = relative_path(snapshots)
    return config


def load_config(path):
    """Read grouped TOML options and resolve paths for `run_pipeline`.

    Parameters
    ----------
    path : str or pathlib.Path
        Configuration file using tables such as ``[io-control]`` and
        ``[input-hdf5-array]``. Relative snapshot and output paths are
        interpreted from the directory containing the TOML file.

    Returns
    -------
    dict
        Flat Python options to pass to `run_pipeline` after any overrides.
    """
    path = Path(path).resolve()
    return _options_from_tables(_read_toml(path), path.parent)


def main(argv=None):
    """Run the command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(prog="corefinder")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="extract and track objects in a snapshot series")
    run.add_argument("--config", type=Path, help="TOML configuration file")
    run.add_argument("--snapshots", nargs="+")
    run.add_argument("--output", type=Path)
    run.add_argument("--density-threshold", type=float)
    run.add_argument("--axis-order", help="HDF5 storage axes, e.g. zyx for ZEUS-MP (default: xyz)")
    run.add_argument("--output-type", "--output-kind", dest="output_kind", choices=_OUTPUT_TYPES)
    run.add_argument("--overlap-kind", choices=("core", "clump"))
    run.add_argument("--component-storage", choices=("indices", "less_data"))
    run.add_argument("--workers", type=int, help=f"maximum worker processes (default: {DEFAULTS['workers']})")
    debug = run.add_mutually_exclusive_group()
    debug.add_argument("--debug-level", type=int, choices=(0, 1), help="0 for standard output, 1 to save label arrays")
    debug.add_argument("--debug", dest="debug_level", action="store_const", const=1, help="alias for --debug-level 1")
    args = vars(parser.parse_args(argv))
    try:
        config_path = args.pop("config")
        args.pop("command")
        debug_level = args.pop("debug_level")
        config = load_config(config_path) if config_path else {}
        config.update({name: value for name, value in args.items() if value is not None})
        if debug_level is not None:
            config["debug"] = bool(debug_level)
        print(run_pipeline(config))
    except (ValueError, TypeError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
