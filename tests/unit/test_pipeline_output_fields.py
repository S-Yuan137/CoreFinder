import pickle

import h5py
import numpy as np
import pytest

from corefinder import CoreCube, MaskCube
from corefinder.core_stats import magnetic_density
from corefinder.pipeline import load_config, run_pipeline


_MAGNETIC_DATASETS = ("field_x", "field_y", "field_z")
_TRACK_X = {42: 8, 43: 10, 44: 0, 45: 1}
_TRACK_VX = {42: 0, 43: 2, 44: 1, 45: 0}


def _write_series(directory):
    """Write two above-threshold states and two steps of earlier material."""
    x, y, z = np.indices((11, 6, 5))
    for snap, pos in _TRACK_X.items():
        density = np.full(x.shape, 0.5, dtype=np.float32)
        if snap >= 44:
            density[pos, 1, 2] = 3
        fields = {
            "gas_density": density,
            "i_velocity": np.full(x.shape, _TRACK_VX[snap], dtype=np.float32),
            "j_velocity": np.zeros_like(density),
            "k_velocity": np.zeros_like(density),
            "field_x": snap + x + 10 * y + 100 * z,
            "field_y": y + 2,
            "field_z": -z,
            "grav_pot": -100 * snap + x,
        }
        with h5py.File(directory / f"hdfaa.{snap:03d}", "w") as source:
            for name, field in fields.items():
                source[name] = field.T
            source["time"] = [float(snap - 42)]


def _run_toml(directory, kind, save_flags):
    path = directory / f"{kind}.toml"
    path.write_text(f"""
[io-control]
snapshots = "hdfaa.*"
snapshot_range = [42, 45]
output = "{kind}/"
seed = 1234

[output]
type = "{kind}"
{save_flags}

[input-hdf5-array]
axis_order = "zyx"
density_dataset = "gas_density"
velocity_datasets = ["i_velocity", "j_velocity", "k_velocity"]
magnetic_datasets = ["field_x", "field_y", "field_z"]
time_dataset = "time"
extra_datasets = ["grav_pot"]

[physics-info]
pixel_size = 1

[finder-criteria]
density_threshold = 1
target_mass = 3
min_clump_voxels = 1

[backward-tracing]
gaussian_sigma = 0

[compute]
workers = 1
""")
    return run_pipeline(load_config(path))


@pytest.mark.parametrize("save_clump_fields", [False, True], ids=["defaults", "override"])
def test_toml_output_fields_match_separate_runs(tmp_path, save_clump_fields):
    _write_series(tmp_path)
    save_flags = (
        "core_has_extra_datasets = false\nclump_has_extra_datasets = true"
        if save_clump_fields else ""
    )
    combined = _run_toml(tmp_path, "core_and_clump", save_flags)
    assert {path.name for path in combined.iterdir()} == {"components.h5", "cores", "clumps"}

    for kind, threshold, cls, save_fields in (
        ("core", -3, CoreCube, not save_clump_fields),
        ("clump", 1, MaskCube, save_clump_fields),
    ):
        independent = _run_toml(tmp_path, kind, save_flags)
        actual = combined / f"{kind}s"
        assert {path.name for path in actual.iterdir()} == {
            path.name for path in independent.iterdir() if path.name != "components.h5"
        }
        for path in actual.glob("*.pickle"):
            assert path.read_bytes() == (independent / path.name).read_bytes()
        history = pickle.loads((actual / "evolution_track_info.pickle").read_bytes())
        assert list(history.values()) == [[[
            (1234, 42, -1, 44), (1234, 43, -1, 44), (1234, 44, 1), (1234, 45, 1),
        ]]]

        object_paths = sorted(actual.glob(f"{kind}_snap*.pickle"))
        previous_paths = sorted(actual.glob(f"prev_{kind}_snap*.pickle"))
        assert len(object_paths) == len(previous_paths) == 2
        for path in previous_paths + object_paths:
            cube = pickle.loads(path.read_bytes())
            assert type(cube) is cls
            assert cube.original_shape == (11, 6, 5)
            snap = cube.snapshot
            x = _TRACK_X[snap]
            assert cube.refpoints[threshold] == (x, 1, 2)
            field_x = snap + x + 210
            fields = getattr(cube, "_extra_data", {})
            if save_fields:
                expected_fields = {
                    "Vx": _TRACK_VX[snap], "Vy": 0, "Vz": 0,
                    "Bx": field_x, "By": 3, "Bz": -2, "grav_pot": -100 * snap + x,
                }
                assert fields.keys() == expected_fields.keys()
                for field, value in expected_fields.items():
                    data = cube.data(threshold, dataset_name=field, return_data_type="subcube")
                    np.testing.assert_array_equal(data, [[[value]]])
            else:
                assert not fields

            density = 0.5 if snap < 44 else 3
            datasets = None if save_fields else _MAGNETIC_DATASETS
            assert magnetic_density(cube, threshold, magnetic_datasets=datasets) == pytest.approx((
                density, np.linalg.norm([field_x, 3, -2]),
            ))
