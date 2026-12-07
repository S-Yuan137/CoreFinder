"""Rebuild the 1123/043test paper products from trusted archives or raw ZEUS snapshots.

Run this example with ``python -m examples.paper_replay --config examples/paper_replay.toml``.
Only supply pickle archives from a trusted source.
"""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import replace
from math import prod
from pathlib import Path
import pickle
import re
from shutil import copy2
from tempfile import TemporaryDirectory

import cc3d
import h5py
import numpy as np

from corefinder.components import (
    Component,
    _checksum,
    _index_dtype,
    build_components,
    label_components,
    write_components,
)
from corefinder.core_finder import CoreCube, MaskCube, SimCube, h5_axis_permutation
from corefinder.core_stats import convert_box_from_downpixel_to_real
from corefinder.core_track import (
    Footprint,
    OverLap,
    OverlapCounts,
    _translated_voxels,
    branches_heads,
    compute_overlap,
    get_clusters_branches,
    project_clump_branches,
)
from corefinder.pipeline import (
    _backtrack,
    _crop_fields,
    _object_name,
    _options_from_tables,
    _ordered_parallel,
    _overlap_cutoff,
    _physical_info,
    _read_snapshot_metadata,
    _read_toml,
    _staged_output,
    _steps,
    _validate,
    _velocity_mean,
    _worker_pool,
    _write_history,
    _write_overlap,
    _write_snapshot_catalogue,
)


_CORE_NAME = re.compile(r"core_snap(\d+)id(\d+)\.pickle")
_ANCESTOR_NAME = re.compile(r"prev_core_snap\d+_id-\d+_from_snap\d+id\d+\.pickle")
_CLUMP_NAME = re.compile(r"clump_(?:core_)?snap\d+_?id\d+\.pickle")
_OVERLAP_NAME = re.compile(r"core_overlap_(\d+)to(\d+)\.pickle")
_MISSING_COUNT = np.uint64(np.iinfo(np.uint64).max)
_PAPER_THRESHOLD = -2
_PAPER_OVERLAP_CUTOFF = 0.1
_VOXEL_CHUNK_SIZE = 2**18


def _archive_inputs(entries, base_dir):
    """Resolve and validate the archive paths for each seed."""
    if not isinstance(entries, list) or not entries:
        raise ValueError("paper_inputs must be a list of archived simulation inputs.")
    required = ("branches", "file_list", "overlaps")
    optional = ("core_dir", "ancestor_dir", "clump_dir")
    sources = {}
    for entry in entries:
        if not isinstance(entry, dict) or type(entry.get("seed")) is not int or entry["seed"] < 0:
            raise ValueError("Every paper_inputs entry must provide a nonnegative integer seed.")
        seed = entry["seed"]
        if seed in sources:
            raise ValueError(f"Duplicate paper input seed {seed}.")
        if any(key not in entry for key in required):
            raise ValueError(f"Paper input {seed} must provide branches, file_list, and overlaps.")
        sources[seed] = {
            key: (base_dir / entry[key]).resolve() for key in (*required, *optional) if key in entry
        }
        for key, path in sources[seed].items():
            expected = path.is_file if key in ("branches", "file_list") else path.is_dir
            if not expected():
                raise FileNotFoundError(f"Paper input {key} for seed {seed} was not found at {path}.")
    return sources


def _archive_files(directory, pattern):
    """Yield sorted archived files and the IDs matched in each filename."""
    if directory is not None:
        for entry in sorted(directory.iterdir()):
            match = pattern.fullmatch(entry.name)
            if match and entry.is_file():
                yield entry, match.groups()


def _archived_ratios(path):
    """Load archived ratios and mark unavailable voxel counts."""
    with path.open("rb") as stream:
        original = pickle.load(stream)
    result = {}
    for label, (targets, source_ratios, target_ratios) in original.items():
        missing = np.full(len(targets), _MISSING_COUNT, dtype=np.uint64)
        result[int(label)] = OverlapCounts(
            np.asarray(targets, dtype=np.uint64),
            np.asarray(source_ratios, dtype=np.float64),
            np.asarray(target_ratios, dtype=np.float64),
            missing,
            _MISSING_COUNT,
            missing,
        )
    return result


def _write_archived_overlaps(group, source, branches):
    """Write archived pair ratios and mark the links retained in 1123."""
    links = defaultdict(set)
    for paths in branches.values():
        for path in paths:
            for (left, label), (right, target) in zip(path, path[1:]):
                links[int(left), int(right)].add((int(label), int(target)))
    links_with_ratios = 0
    group.attrs["overlap_archive"] = str(source)
    pair_count = 0
    for path, endpoints in _archive_files(source, _OVERLAP_NAME):
        left, right = map(int, endpoints)
        ratios = _archived_ratios(path)
        accepted = links.get((left, right), set())
        _write_overlap(group, left, right, ratios, _PAPER_OVERLAP_CUTOFF, accepted=accepted)
        pair = group[f"{left:03d}_to_{right:03d}"]
        pair.attrs["source_file"] = str(path)
        pair.attrs["counts_available"] = False
        pair.attrs["missing_count_value"] = _MISSING_COUNT
        links_with_ratios += sum(
            (label, target) in accepted for label, row in ratios.items() for target in row.target_ids
        )
        pair_count += 1
    if pair_count == 0:
        raise ValueError(f"No archived core_overlap_<start>to<end>.pickle files found in {source}.")
    group.attrs["archived_pair_count"] = pair_count
    group.attrs["linked_edges_without_ratio_rows"] = sum(map(len, links.values())) - links_with_ratios


def _read_core(path, snapshot, label):
    """Read one archived fixed-mass mask as a component with periodic XYZ indices."""
    with path.open("rb") as stream:
        core = pickle.load(stream)
    if not isinstance(core, CoreCube) or core.snapshot != snapshot or core.internal_id != label:
        raise ValueError(f"Archived CoreCube does not match {path.name}.")
    data, _, mask = core.data(_PAPER_THRESHOLD, return_data_type="subcube_roi_mask")
    grid_shape = tuple(map(int, core.original_shape))
    refpoint = tuple(int(offset) % width for offset, width in zip(core.refpoints[_PAPER_THRESHOLD], grid_shape))
    coords = tuple((axis + offset) % width for axis, offset, width in zip(mask.nonzero(), refpoint, grid_shape))
    voxels = np.unique(np.ravel_multi_index(coords, grid_shape)).astype(_index_dtype(grid_shape), copy=False)
    if not voxels.size or voxels.size != np.count_nonzero(mask):
        raise ValueError(f"Archived core mask must have unique, nonempty periodic voxels: {path}.")
    pixel_size = (float(core.phyinfo["pixel_size"]),) * 3
    component = Component(
        component_id=label, source_label=label, voxel_indices=voxels,
        refpoint=refpoint, shape=mask.shape, seed=tuple(map(int, np.unravel_index(voxels[0], grid_shape))),
        voxel_count=voxels.size, mass=float(data[mask].sum(dtype=np.float64) * prod(pixel_size)),
        volume_rank=0, status="archived_core", grid_shape=grid_shape, pixel_size=pixel_size,
        checksum=_checksum(voxels),
    )
    return component, core.file_load_path


def _write_archived_components(group, files, history):
    """Catalogue the supplied positive masks and record archive coverage."""
    snapshots = defaultdict(list)
    for path, numbers in files:
        snapshot, label = map(int, numbers)
        snapshots[snapshot].append((label, path))
    tracked = set()
    multi_frame = set()
    for paths in history.values():
        for path in paths:
            positive = [(int(node[1]), int(node[2])) for node in path if len(node) == 3]
            tracked.update(positive)
            if len(positive) > 1:
                multi_frame.update(positive)
    seen = set()
    for snapshot, objects in sorted(snapshots.items()):
        records = []
        for label, path in sorted(objects):
            record, source_file = _read_core(path, snapshot, label)
            records.append(record)
            seen.add((snapshot, label))
        for rank, record in enumerate(sorted(records, key=lambda item: -item.voxel_count), 1):
            record.volume_rank = rank
        seed_group = group.create_group(str(snapshot))
        write_components(seed_group, records, storage="indices", metadata={
            "provenance": "archived_positive_core_masks", "catalogue_complete": False,
            "original_shape": records[0].grid_shape, "source_file": source_file,
            "mask_threshold": _PAPER_THRESHOLD,
        })
        seed_group.create_dataset("in_multi_frame_track", data=[
            (snapshot, record.component_id) in multi_frame for record in records
        ], dtype=bool)
    group.attrs["catalogued_positive_count"] = len(seen)
    group.attrs["tracked_positive_count"] = len(tracked)
    group.attrs["tracked_positive_without_catalogue"] = len(tracked - seen)


def _copy_archive_files(files, output):
    """Copy archived objects without modifying their serialized data."""
    for path, _ in files:
        output.mkdir(exist_ok=True)
        copy2(path, output / path.name)


def assemble_paper_tracks(seed, forward_branches, progenitor_filenames, *, first_snapshot=None):
    """Combine 1123 forward paths with saved currentV progenitors.

    Parameters
    ----------
    seed : int
        Simulation identifier to prefix each output node.
    forward_branches : dict
        Group names mapped to paths of (snapshot, core_id) pairs.
    progenitor_filenames : iterable of str or pathlib.Path
        Historical filenames with the previous snapshot and head encoded.
    first_snapshot : int, optional
        Earliest snapshot to include. Defaults to the earliest listed
        predecessor.

    Returns
    -------
    dict
        Branches keyed by (seed, group), including standalone progenitor
        branches whose heads are absent from the forward branch starts.
    """
    previous_cores = set()
    heads = set()
    for name in progenitor_filenames:
        name = Path(str(name).strip()).name
        if name.startswith("prev_core_snap") and "from" in name:
            numbers = re.findall(r"\d+", name)
            if len(numbers) == 4:
                snap, index, head_snap, head_id = map(int, numbers)
                previous_cores.add((snap, -index, head_snap, head_id))
                heads.add((head_snap, head_id))
    if first_snapshot is None:
        first_snapshot = min((node[0] for node in previous_cores), default=0)

    backward = {}
    for head_snap, head_id in heads:
        path = [
            (snap, -head_id, head_snap)
            for snap in range(first_snapshot, head_snap)
            if (snap, -head_id, head_snap, head_id) in previous_cores
        ]
        if path:
            backward[(head_snap, head_id)] = path

    output = {}
    attached = set()
    for group, paths in forward_branches.items():
        combined = []
        for path in paths:
            head = path[0]
            ancestors = backward.get(head, [])
            if ancestors:
                attached.add(head)
            combined.append([(seed, *node) for node in (*ancestors, *path)])
        output[(seed, group)] = combined
    for head, ancestors in backward.items():
        if head not in attached:
            output[(seed, head)] = [[(seed, *node) for node in (*ancestors, head)]]
    return output


def _run_archive(sources, output_kind, output):
    """Replay the saved edges, masks, and overlap ratios for archived seeds."""
    history = {}
    with h5py.File(output / "components.h5", "w") as catalogue, h5py.File(output / "overlap_ratio.h5", "w") as ratios:
        catalogue.attrs["profile"] = ratios.attrs["profile"] = "paper_1123"
        catalogue.attrs["provenance"] = "archived_positive_core_masks"
        catalogue.attrs["catalogue_complete"] = False
        ratios.attrs["provenance"] = "archived_1123_overlaps"
        ratios.attrs["overlap_kind"] = "core"
        ratios.attrs["overlap_threshold"] = _PAPER_OVERLAP_CUTOFF
        ratios.attrs["counts_available"] = False
        ratios.attrs["missing_count_value"] = _MISSING_COUNT
        for seed, paths in sorted(sources.items()):
            with paths["branches"].open("rb") as stream:
                branches = pickle.load(stream)
            with paths["file_list"].open() as stream:
                seed_history = assemble_paper_tracks(seed, branches, stream)
            history.update(seed_history)
            seed_ratios = ratios.create_group(str(seed))
            seed_ratios.attrs["forward_branches_file"] = str(paths["branches"])
            seed_ratios.attrs["progenitor_file_list"] = str(paths["file_list"])
            _write_archived_overlaps(seed_ratios, paths["overlaps"], branches)

            seed_components = catalogue.create_group(str(seed))
            seed_components.attrs["archive_provided"] = "core_dir" in paths
            core_files = list(_archive_files(paths.get("core_dir"), _CORE_NAME))
            _write_archived_components(seed_components, core_files, seed_history)
            if output_kind in ("core", "both"):
                core_output = output / f"{seed}-corecubes"
                _copy_archive_files(core_files, core_output)
                _copy_archive_files(_archive_files(paths.get("ancestor_dir"), _ANCESTOR_NAME), core_output)
            if output_kind in ("clump", "both"):
                _copy_archive_files(_archive_files(paths.get("clump_dir"), _CLUMP_NAME), output / f"{seed}-clumps")
    _write_history(output, history)


def _visible_voxels(indices, origin, extent, later_boxes, grid_shape):
    """Filter sorted flat XYZ indices overwritten by later periodic boxes."""
    later_boxes = [
        (other_origin, other_extent)
        for other_origin, other_extent in later_boxes
        if all(
            (other - current) % width < length or (current - other) % width < other_length
            for current, other, length, other_length, width in zip(
                origin, other_origin, extent, other_extent, grid_shape
            )
        )
    ]
    if not later_boxes or indices.size == 0:
        return indices

    retained = []
    for start in range(0, indices.size, _VOXEL_CHUNK_SIZE):
        chunk = indices[start : start + _VOXEL_CHUNK_SIZE]
        coords = np.unravel_index(chunk, grid_shape)
        covered = np.zeros(chunk.size, dtype=bool)
        for other_origin, other_extent in later_boxes:
            inside = np.ones(chunk.size, dtype=bool)
            for coord, offset, length, width in zip(coords, other_origin, other_extent, grid_shape):
                inside &= ((coord - offset) % width) < length
            covered |= inside
        retained.append(chunk[~covered])
    return np.concatenate(retained)



def _paint_paper_footprints(footprints, grid_shape):
    """Apply the historical last-box-wins rule on a sparse periodic grid."""
    index_dtype = _index_dtype(grid_shape)
    boxes = [
        (tuple((point + step) % width for point, step, width in zip(
            fp.refpoint, fp.displacement, grid_shape
        )), fp.shape)
        for fp in footprints
    ]
    painted = []
    for i, (footprint, (origin, extent)) in enumerate(zip(footprints, boxes)):
        indices = _translated_voxels(
            footprint.voxel_indices, footprint.displacement, grid_shape, index_dtype
        )
        visible = _visible_voxels(indices, origin, extent, boxes[i + 1:], grid_shape)
        painted.append(replace(footprint, voxel_indices=visible, refpoint=origin, displacement=(0, 0, 0)))
    return painted


def _paper_overlap(source, destination, grid_shape):
    """Measure 1123 overlap after later boxes erase earlier voxels, even with zeros."""
    return compute_overlap(
        _paint_paper_footprints(list(source), grid_shape),
        _paint_paper_footprints(list(destination), grid_shape),
        grid_shape,
    )


def _predict_core_footprints(objects, step):
    """Round predicted box origins with the historical 1123 tie convention."""
    return [
        replace(
            footprint,
            displacement=tuple(round(origin + value * step) - origin
                               for origin, value in zip(footprint.refpoint, velocity)),
        )
        for footprint, velocity in objects
    ]


def _legacy_labels(density, threshold):
    """Label a 3D XYZ density array with historical 6-connectivity and volume ranks."""
    labels = cc3d.connected_components(
        density > threshold, connectivity=6, periodic_boundary=True, out_dtype=np.uint64
    )
    counts = np.bincount(labels.ravel(order="K").view(np.int64))
    present = np.flatnonzero(counts)
    ordered = present[np.argsort(counts[present])[::-1]]
    kept = ordered[counts[ordered] >= 37]
    mapping = np.zeros(len(counts), dtype=np.uint32)
    mapping[kept] = np.arange(kept.size, dtype=np.uint32)
    return labels, mapping


def _load_frame(snapshot, config, catalogue, output):
    """Build objects and clipped coarse labels for one raw paper snapshot."""
    axes = h5_axis_permutation(config["axis_order"])
    blocks = config["block_size"]
    threshold = config["density_threshold"]
    velocity_fields = dict(zip(("Vx", "Vy", "Vz"), config["velocity_datasets"]))
    cube = SimCube.load_h5_snapshot(
        snapshot.path, density_dataset=config["density_dataset"],
        velocity_datasets=config["velocity_datasets"], time_dataset=config["time_dataset"],
        axis_order=config["axis_order"], block_size=blocks, snapshot=snapshot.number,
    )
    labels, ranking = _legacy_labels(cube._data, threshold)
    tags = ranking[labels]
    del labels
    pixel_size = tuple(config["pixel_size"] * block for block in blocks)
    # Archive the complete periodic components. Historical ranks are used only
    # for the paper objects and overlap graph.
    components = build_components(label_components(cube._data, threshold),
                                  cube._data, pixel_size=pixel_size)
    by_id = {}
    paper_ids = []
    for component in components:
        tagged_members = tags[np.unravel_index(component.voxel_indices, cube.shape)]
        paper_id = int(tagged_members[0]) if (tagged_members == tagged_members[0]).all() else 0
        paper_ids.append(paper_id)
        component.status = "paper_excluded" if paper_id == 0 or paper_id > 20 else "core_not_found"
        if 0 < paper_id <= 20:
            by_id[paper_id] = component

    boxes = convert_box_from_downpixel_to_real(cube.get_box_of_tags(tags), blocks)
    objects = []
    raw_density = None
    with h5py.File(snapshot.path, "r") as source:
        for tag in list(boxes)[1:21]:
            component_id = int(tag)
            lower, size = (tuple(x) for x in boxes[tag])
            data = _crop_fields(source, {"density": config["density_dataset"]}, lower, size,
                                axes, snapshot.shape)["density"]
            clump_mask = data > threshold
            core_mask = MaskCube.get_fixed_mass_core(
                np.where(clump_mask, data, 0), config["target_mass"],
                pixel_length=config["pixel_size"], tolerance=config["mass_tolerance"],
            )
            mask_key = -config["target_mass"]
            common = {
                "snapshot": snapshot.number, "file_load_path": str(snapshot.path),
                "original_shape": snapshot.shape, "phyinfo": _physical_info(snapshot, config),
            }
            if config["output_kind"] == "both":
                masks, refpoints = {threshold: clump_mask}, {threshold: lower}
                if isinstance(core_mask, np.ndarray) and core_mask.any():
                    masks[mask_key], refpoints[mask_key] = core_mask, lower
                clump = MaskCube(data, None, masks, refpoints, component_id, **common)
                # The reduced-threshold envelope is a historical clump output.
                if raw_density is None:
                    raw_density = source[config["density_dataset"]][...].transpose(axes)
                envelope = 20 * 17.682717
                if envelope < threshold and clump_mask.any():
                    clump.find_clump(envelope, raw_density)
                clump.dump(output / _object_name("clump", snapshot.number, component_id))
            if not isinstance(core_mask, np.ndarray) or not core_mask.any():
                continue
            fields = _crop_fields(source, {**snapshot.extras, **velocity_fields}, lower, size,
                                  axes, snapshot.shape)
            core = CoreCube(data, fields, None, {mask_key: core_mask}, {mask_key: lower},
                            component_id, **common)
            core.dump(output / _object_name("core", snapshot.number, component_id))
            velocities = {key: fields[key] for key in velocity_fields}
            objects.append((Footprint.from_mask(component_id, core_mask, lower, snapshot.shape),
                            _velocity_mean(velocities, data, core_mask)))
            if component_id in by_id:
                by_id[component_id].status = "core_found"

    _write_snapshot_catalogue(catalogue, snapshot, config, components, cube.shape, pixel_size)
    catalogue[str(snapshot.number)].create_dataset(
        "paper_id", data=np.array(paper_ids, dtype=np.uint32)
    )
    if config["debug"]:
        (output / "debug").mkdir(exist_ok=True)
        np.save(output / "debug" / f"labels_snap{snapshot.number:03d}.npy", tags)
    return cube, tags, objects


def _predict_clumps(cube, tags, blocks, step):
    """Translate a coarse XYZ label grid in units of coarse voxels."""
    if step is None:
        return None
    return cube.predict_next_position(tags, tuple(step / block for block in blocks))


def _stage_paper_frame(snapshot, config, output, scratch, step):
    """Prepare one frame in a worker and save its dense arrays as scratch files."""
    base = scratch / str(snapshot.number)
    with h5py.File(base.with_suffix(".h5"), "w") as shard:
        cube, tags, objects = _load_frame(snapshot, config, shard, output)
    np.save(base.with_suffix(".tags.npy"), tags)
    predicted = _predict_clumps(cube, tags, config["block_size"], step)
    if predicted is not None:
        np.save(base.with_suffix(".predicted.npy"), predicted)
    return objects


def _paper_frames(snapshots, steps, config, catalogue, output):
    """Yield prepared paper frames in ascending snapshot order."""
    workers = min(config["workers"], len(snapshots))
    outgoing = [steps[left.number, right.number] for left, right in zip(snapshots, snapshots[1:])]
    outgoing.append(None)
    if workers <= 1:
        for snapshot, step in zip(snapshots, outgoing):
            cube, tags, objects = _load_frame(snapshot, config, catalogue, output)
            yield snapshot, tags, _predict_clumps(cube, tags, config["block_size"], step), objects
            del cube, tags
        return

    # Each worker opens its own snapshot and writes a private catalogue shard.
    # Dense coarse labels stay on disk while sparse core footprints travel by IPC.
    with TemporaryDirectory(dir=output, prefix=".paper-frames-") as root, _worker_pool(workers) as executor:
        scratch = Path(root)
        jobs = (
            (snapshot, config, output, scratch, step)
            for snapshot, step in zip(snapshots, outgoing)
        )
        prepared = _ordered_parallel(executor, _stage_paper_frame, jobs, workers)
        for snapshot, step, objects in zip(snapshots, outgoing, prepared):
            base = scratch / str(snapshot.number)
            shard_path = base.with_suffix(".h5")
            with h5py.File(shard_path, "r") as shard:
                shard.copy(str(snapshot.number), catalogue)
            shard_path.unlink()
            tags = base.with_suffix(".tags.npy")
            predicted = base.with_suffix(".predicted.npy") if step is not None else None
            yield snapshot, tags, predicted, objects


def _coarse_overlap(predicted, tags):
    """Measure clump overlap from dense XYZ labels or their scratch paths."""
    if not isinstance(tags, Path):
        return SimCube.get_spatial_overlap(predicted, tags)
    result = SimCube.get_spatial_overlap(
        np.load(predicted, mmap_mode="r"), np.load(tags, mmap_mode="r"),
    )
    predicted.unlink()
    tags.unlink()
    return result


def _overlap_legacy(snap, data, cutoff):
    """Filter overlap ratios using the historical forward graph API."""
    overlap = OverLap(snap, overlap=data)
    overlap.filter_overlap(cutoff)
    return overlap


def _run_paper_raw(config, output):
    """Build the 1123 forward branches and trace the 043test heads with currentV."""
    if config["connectivity"] != 6 or config["overlap_kind"] != "core":
        raise ValueError("Raw paper replay uses 6-connected clumps and core overlaps.")
    if config["output_kind"] == "clump":
        raise ValueError("The raw paper profile requires core objects. Select core or both.")
    snapshots = _read_snapshot_metadata(config)
    if any(right.number != left.number + 1 for left, right in zip(snapshots, snapshots[1:])):
        raise ValueError("The historical graph uses consecutive snapshot numbers.")
    steps = _steps(snapshots, config)
    seed = config["seed"]
    cutoff = _overlap_cutoff(config, "core")
    clump_overlaps, core_overlaps, core_nodes = [], [], set()
    previous = None
    with h5py.File(output / "components.h5", "w") as catalogue, h5py.File(output / "overlap_ratio.h5", "w") as ratios:
        catalogue.attrs["seed"] = ratios.attrs["seed"] = seed
        ratios.attrs["overlap_kind"] = "core"
        ratios.attrs["overlap_threshold"] = cutoff
        with closing(_paper_frames(snapshots, steps, config, catalogue, output)) as frames:
            for snapshot, tags, predicted, objects in frames:
                core_nodes.update((snapshot.number, footprint.component_id) for footprint, _ in objects)
                if previous is not None:
                    left, predicted_clumps, prev_objects = previous
                    coarse = _coarse_overlap(predicted_clumps, tags)
                    del predicted_clumps
                    clump_overlaps.append(_overlap_legacy(left, coarse, cutoff))
                    overlap = _paper_overlap(
                        _predict_core_footprints(prev_objects, steps[left, snapshot.number]),
                        [footprint for footprint, _ in objects], snapshot.shape,
                    )
                    data = {tag: (row.target_ids.astype(float), row.source_ratios, row.target_ratios)
                            for tag, row in overlap.items()}
                    legacy = _overlap_legacy(left, data, cutoff)
                    core_overlaps.append(legacy)
                    accepted = {(src, dst) for src, targets in legacy.get_next_core().items()
                                for dst in targets if dst != 0}
                    _write_overlap(ratios, left, snapshot.number, overlap, cutoff, accepted=accepted)
                previous = snapshot.number, predicted, objects
                del tags

    _, forward = get_clusters_branches(core_overlaps)
    _, clumps = get_clusters_branches(clump_overlaps)
    heads = branches_heads(project_clump_branches(clumps, core_nodes), min_frames=1)
    _backtrack(heads, snapshots, steps, "core", config, output)
    ancestors = sorted(path.name for path in output.glob("prev_core_snap*.pickle"))
    history = assemble_paper_tracks(seed, forward, ancestors, first_snapshot=snapshots[0].number)
    _write_history(output, history)

def run_paper(config, *, base_dir=None):
    """Replay the paper archives or extract them again from raw snapshots.

    Parameters
    ----------
    config : dict
        An output directory and either ``paper_inputs`` (with one table
        per seed) or a native-style HDF5 configuration. Raw runs use the
        historical ZEUS defaults for ``axis_order``, ``block_size`` and
        ``density_threshold``. A fixed ``snapshot_interval`` in physical
        time units replaces the historic Python default multiplier of 4.
        Select ``output_kind`` ``"core"`` or ``"both"`` for a raw run.
    base_dir : str or pathlib.Path, optional
        Base directory for relative archived input paths. The CLI sets it
        to the directory that contains the TOML configuration.

    Returns
    -------
    pathlib.Path
        Directory containing the completed run.
    """
    config = dict(config)
    if config.get("output_kind") == "core_and_clump":
        # The historical recipe saves both object types with its paper graph.
        config["output_kind"] = "both"
    if "output" not in config:
        raise ValueError("Specify an output directory.")
    output = Path(config["output"]).resolve()
    archive = "paper_inputs" in config
    if archive:
        unknown = config.keys() - {"paper_inputs", "output", "output_kind"}
        if unknown:
            raise ValueError(f"Unknown archive replay options: {', '.join(sorted(unknown))}.")
        kind = config.get("output_kind", "core")
        if kind not in ("core", "clump", "both"):
            raise ValueError("output_kind must be core, clump, or both.")
        sources = _archive_inputs(config["paper_inputs"], Path.cwd() if base_dir is None else Path(base_dir))
    else:
        defaults = {
            "axis_order": "zyx", "block_size": (3, 3, 3),
            "density_threshold": 30 * 17.682717,
        }
        if "snapshot_interval" not in config:
            defaults["time_step"] = 4.0
        config = _validate({**defaults, **config})
    with _staged_output(output) as work:
        if archive:
            _run_archive(sources, kind, work)
        else:
            _run_paper_raw(config, work)
    return output


def main(argv=None):
    """Run the user-side paper example with a TOML configuration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="path to a TOML configuration")
    parser.add_argument("--output", type=Path, help="override the output directory")
    parser.add_argument("--workers", type=int, help="maximum workers when processing raw snapshots")
    args = parser.parse_args(argv)
    try:
        path = args.config.resolve()
        tables = _read_toml(path)
        io_control = tables.get("io-control")
        paper_inputs = io_control.pop("paper_inputs", None) if isinstance(io_control, dict) else None
        config = _options_from_tables(tables, path.parent)
        if paper_inputs is not None:
            config["paper_inputs"] = paper_inputs
        if args.output is not None:
            config["output"] = args.output
        if args.workers is not None:
            config["workers"] = args.workers
        print(run_paper(config, base_dir=path.parent))
    except (ValueError, TypeError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
