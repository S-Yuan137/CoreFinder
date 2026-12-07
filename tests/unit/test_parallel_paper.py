import pickle
import subprocess
import sys

import h5py
import numpy as np
import pytest

from corefinder.core_track import Footprint, compute_overlap
from examples import paper_replay
from examples.paper_replay import _paper_overlap, run_paper


def write_periodic_paper_series(tmp_path):
    shape = (24, 24, 24)
    paths = {}
    for frame in range(3):
        number = 45 + frame
        path = tmp_path / f"hdfaa.{number:03d}"
        density = np.zeros(shape, dtype=np.float32)
        x = (np.arange(8) + 20 + 2 * frame) % shape[0]
        density[np.ix_(x, np.arange(4, 12), np.arange(6, 14))] = 2
        density[np.ix_(x, np.arange(14, 24), np.arange(14, 22))] = 2
        if frame:
            density[x[2], 8, 9] = 8
            density[x[2], 18, 17] = 8
        with h5py.File(path, "w") as h5:
            h5["gas_density"] = density.T
            h5["i_velocity"] = np.full(shape, 2, dtype=np.float32)
            h5["j_velocity"] = np.zeros(shape, dtype=np.float32)
            h5["k_velocity"] = np.zeros(shape, dtype=np.float32)
            h5["i_mag_field"] = np.full(shape, frame + 1, dtype=np.float32)
            h5["time"] = [float(frame)]
        paths[number] = path
    return paths


def assert_equal_h5(left, right):
    assert set(left.attrs) == set(right.attrs)
    for attr in left.attrs:
        np.testing.assert_array_equal(left.attrs[attr], right.attrs[attr])
    if isinstance(left, h5py.Dataset):
        assert left.dtype == right.dtype
        np.testing.assert_array_equal(left[:], right[:])
        return
    assert list(left) == list(right)
    for key in left:
        assert_equal_h5(left[key], right[key])


@pytest.mark.parametrize("storage", ["indices", "less_data"])
def test_parallel_paper_preserves_raw_history_and_catalogue(tmp_path, storage):
    config = {
        "snapshots": write_periodic_paper_series(tmp_path),
        "seed": 1234,
        "density_threshold": 1,
        "pixel_size": 1,
        "target_mass": 8,
        "time_step": 1,
        "block_size": [2, 2, 2],
        "output_kind": "both",
        "component_storage": storage,
        "debug": True,
    }
    serial = run_paper({**config, "output": tmp_path / "serial", "workers": 1})
    config_path = tmp_path / "parallel.toml"
    config_path.write_text(f'''\
[io-control]
snapshots = "hdfaa.*"
output = "parallel"
seed = 1234

[input-hdf5-array]
axis_order = "zyx"

[physics-info]
pixel_size = 1

[finder-criteria]
density_threshold = 1
target_mass = 8
block_size = [2, 2, 2]
snapshot_interval = 1

[output]
type = "core_and_clump"

[compute]
component_storage = "{storage}"
debug_level = 1
workers = 1
''')
    result = subprocess.run(
        [sys.executable, "-m", "examples.paper_replay", "--config", str(config_path), "--workers", "2"],
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    parallel = tmp_path / "parallel"

    assert sorted(path.name for path in serial.iterdir()) == sorted(path.name for path in parallel.iterdir())
    assert not list(parallel.glob(".paper-frames-*"))
    first = serial / "evolution_track_info.pickle"
    history = pickle.loads(first.read_bytes())
    paths = [path for branches in history.values() for path in branches]
    assert sum(len(path[0]) == 4 for path in paths) == 2
    assert any(isinstance(path[-1][2], float) for path in paths)
    assert not list(serial.glob("core_snap045*.pickle"))
    assert len(list(serial.glob("prev_core_snap045*.pickle"))) == 2

    for path in serial.rglob("*"):
        if not path.is_file():
            continue
        counterpart = parallel / path.relative_to(serial)
        if path.suffix == ".h5":
            with h5py.File(path, "r") as left, h5py.File(counterpart, "r") as right:
                assert_equal_h5(left, right)
        else:
            assert path.read_bytes() == counterpart.read_bytes(), path.name


def _footprint(label, origin, mask, grid_shape, displacement=(0, 0, 0)):
    coords = (np.argwhere(mask) + origin) % grid_shape
    indices = np.ravel_multi_index(tuple(coords.T), grid_shape).astype(np.uint32)
    return Footprint(label, indices, tuple(origin), mask.shape, displacement)


def test_sparse_legacy_painter_erases_foreground_inside_later_boxes():
    shape = (6, 2, 2)
    first = _footprint(1, (5, 0, 0), np.ones((3, 1, 1), bool), shape)
    later = _footprint(2, (0, 0, 0), np.array([False, True]).reshape(2, 1, 1), shape)
    destination = [_footprint(3, (5, 0, 0), np.ones((3, 1, 1), bool), shape)]

    ordinary = compute_overlap([first, later], destination, shape)
    legacy = _paper_overlap([first, later], destination, shape)
    assert ordinary[1].source_size == 3
    assert legacy[1].source_size == 1
    np.testing.assert_array_equal(legacy[1].intersections, [1])
    np.testing.assert_array_equal(legacy[2].intersections, [1])
    np.testing.assert_array_equal(legacy[2].target_sizes, [3])
    np.testing.assert_array_equal(legacy[1].target_ratios, [1 / 3])


def test_legacy_sparse_overlap_matches_direct_periodic_paint(monkeypatch):
    monkeypatch.setattr(paper_replay, "_VOXEL_CHUNK_SIZE", 3)
    rng = np.random.default_rng(45)
    grid_shape = (7, 5, 3)

    def create_masks():
        old_painter = np.zeros(grid_shape, dtype=np.int64)
        footprints = []
        for label in [29, 6, 35, 15, 70]:
            origin = rng.integers(-5, 9, size=3)
            shape = tuple(rng.integers(1, grid_shape))
            shift = tuple(rng.integers(-17, 18, size=3))
            mask = rng.random(shape) < 0.5
            footprints.append(_footprint(label, origin, mask, grid_shape, shift))
            for cell in np.ndindex(shape):
                target = tuple((origin + cell + shift) % grid_shape)
                old_painter[target] = label if mask[cell] else 0
        return footprints, old_painter

    for _ in range(8):
        source, source_dense = create_masks()
        destination, destination_dense = create_masks()
        result = _paper_overlap(source, destination, grid_shape)
        assert list(result) == [label for label in np.unique(source_dense) if label]
        for label, row in result.items():
            target_ids, intersections = np.unique(destination_dense[source_dense == label], return_counts=True)
            target_sizes = np.array([(destination_dense == target).sum() for target in target_ids])
            np.testing.assert_array_equal(row.target_ids, target_ids)
            np.testing.assert_array_equal(row.intersections, intersections)
            np.testing.assert_array_equal(row.target_sizes, target_sizes)
            np.testing.assert_array_equal(row.source_ratios, intersections / (source_dense == label).sum())
            np.testing.assert_array_equal(row.target_ratios, intersections / target_sizes)


def test_paper_profile_can_run_from_raw_consecutive_snapshots(tmp_path):
    density = np.zeros((8, 8, 8), np.float32)
    density[1:6, 1:6, 1:6] = 2
    density[3, 3, 3] = 100
    for snap in (11, 12):
        with h5py.File(tmp_path / f"hdfaa.{snap:03d}", "w") as h5:
            h5["gas_density"] = density
            for key in ("i_velocity", "j_velocity", "k_velocity"):
                h5[key] = np.zeros_like(density)
    output = run_paper({
        "snapshots": str(tmp_path / "hdfaa.*"), "output": tmp_path / "out",
        "axis_order": "xyz", "seed": 1234, "pixel_size": 1,
        "density_threshold": 1, "target_mass": 100, "block_size": (1, 1, 1),
    })
    with (output / "evolution_track_info.pickle").open("rb") as stream:
        history = pickle.load(stream)
    assert history == {(1234, "branches_in_cluster0"): [[(1234, 11, 1), (1234, 12, 1.0)]]}
    with h5py.File(output / "overlap_ratio.h5", "r") as h5:
        (row,) = h5["011_to_012"]["ratios"][:]
        assert row["linked"] and row["intersection"] == row["source_size"] == row["target_size"] == 1
    with h5py.File(output / "components.h5", "r") as h5:
        assert h5["11"]["voxel_count"][:].tolist() == [125]
        assert h5["11"]["paper_id"][:].tolist() == [1]
