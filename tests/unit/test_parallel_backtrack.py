import pickle

import h5py
import numpy as np
import pytest

from corefinder import CoreCube, MaskCube
from corefinder.pipeline import Snapshot, _backtrack


@pytest.mark.parametrize("object_kind", ["core", "clump"])
@pytest.mark.parametrize("tracers_per_cell", [1, 4])
def test_parallel_current_velocity_matches_serial_by_head(tmp_path, object_kind, tracers_per_cell):
    grid_shape = (7, 5, 3)
    density = np.arange(1, 106, dtype=np.float32).reshape(grid_shape)
    vx = np.ones_like(density)
    zero = np.zeros_like(density)
    snapshots = []
    for number in (10, 13, 18):
        path = tmp_path / f"snapshot_{number}.h5"
        with h5py.File(path, "w") as source:
            source["density"] = density
            source["vx"] = vx
            source["vy"] = zero
            source["vz"] = zero
        snapshots.append(Snapshot(number, path, None, grid_shape, {}))

    heads = [(18, 5), (10, 5), (13, 5), (18, 7), (18, 5)]
    threshold = -2 if object_kind == "core" else 1
    steps = {(10, 13): 1, (13, 18): 1}
    settings = {
        "target_mass": 2,
        "density_threshold": 1,
        "axis_order": "xyz",
        "density_dataset": "density",
        "velocity_datasets": ("vx", "vy", "vz"),
        "time_dataset": None,
        "backtrack_gaussian_sigma": 2.0,
        "backtrack_enlarge_region": 0,
        "max_backtrack_voxels": 64,
        "backtrack_tracers_per_cell": tracers_per_cell,
        "backtrack_interpolate_velocity": True,
        "seed": 1234,
    }
    prefixes = []
    outputs = []
    local_density = np.ones((1, 1, 1), dtype=np.float32)
    local_zero = np.zeros_like(local_density)
    for workers in (1, 2):
        output = tmp_path / f"workers_{workers}"
        output.mkdir()
        for snapshot, label, x in ((snapshots[1], 5, 0), (snapshots[2], 5, 0), (snapshots[2], 7, 2)):
            masks, refpoints = {threshold: local_density > 0}, {threshold: (x, 2, 1)}
            metadata = {
                "internal_id": label, "snapshot": snapshot.number,
                "original_shape": grid_shape, "file_load_path": snapshot.path,
            }
            if object_kind == "core":
                fields = {"Vx": local_density, "Vy": local_zero, "Vz": local_zero}
                obj = CoreCube(local_density, fields, None, masks, refpoints, **metadata)
            else:
                obj = MaskCube(local_density, None, masks, refpoints, **metadata)
            obj.dump(output / f"{object_kind}_snap{snapshot.number:03d}id{label:03d}.pickle")
        prefixes.append(_backtrack(heads, snapshots, steps, object_kind, {**settings, "workers": workers}, output))
        outputs.append({path.name: path.read_bytes() for path in output.glob("prev_*.pickle")})

    expected = {
        (13, 5): [(10, -5, 13)],
        (18, 5): [(10, -5, 18), (13, -5, 18)],
        (18, 7): [(10, -7, 18), (13, -7, 18)],
    }
    assert prefixes == [expected, expected]
    assert list(prefixes[1]) == list(expected)
    assert len(outputs[1]) == 5
    assert outputs[0] == outputs[1]
    earlier = pickle.loads(outputs[1][f"prev_{object_kind}_snap010_id-05_from_snap018id005.pickle"])
    assert earlier.refpoints[threshold] == (5, 2, 1)
    assert earlier.phyinfo["head_node"] == (18, 5)
    assert earlier.snapshot == 10
