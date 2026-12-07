import h5py
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from corefinder import CoreCube, MaskCube


def write_snapshot(path, density, velocities, *, generic=False, time=1.25):
    axes = (1, 2, 0) if generic else (2, 1, 0)
    if generic:
        density_name, velocity_names, time_name = "rho", ("ux", "uy", "uz"), "epoch"
        extra = {"temp": density + 50}
    else:
        density_name, velocity_names, time_name = "gas_density", ("i_velocity", "j_velocity", "k_velocity"), "time"
        extra = {name: density + 50 for name in ("i_mag_field", "j_mag_field", "k_mag_field", "grav_pot")}
    with h5py.File(path, "w") as file:
        file[density_name] = density.transpose(axes)
        for name, array in zip(velocity_names, velocities):
            file[name] = array.transpose(axes)
        for name, array in extra.items():
            file[name] = array.transpose(axes)
        file[time_name] = time if generic else [time]


def test_core_uses_stored_nested_velocities_and_legacy_uses_previous(tmp_path):
    shape = (8, 5, 4)
    density = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    zeros = np.zeros_like(density)
    previous_path, current_path = tmp_path / "hdfaa.041", tmp_path / "hdfaa.042"
    write_snapshot(previous_path, density, (zeros - 1, zeros, zeros))

    data = np.ones((3, 1, 1), dtype=np.float32)
    core = CoreCube(
        data, {"Vx": data.copy(), "Vy": data * 0, "Vz": data * 0}, None,
        {1: data > 0, -2: data[1:] > 0}, {1: (7, 2, 1), -2: (0, 2, 1)}, 3,
        snapshot=42, original_shape=shape, file_load_path=current_path,
    )

    result = core.get_previous_core_current_velocity(
        time_step=1, gaussian_sigma=0, max_box_voxels=2
    )
    legacy = core.get_previous_core(time_step=1, gaussian_sigma=0)

    assert result.refpoints[-2] == (7, 2, 1)
    assert legacy.refpoints[-2] == (1, 2, 1)
    assert result.snapshot == 41 and result.internal_id == -3
    assert result.phyinfo["head_node"] == (42, 3)
    assert result.phyinfo["time"] == 1.25
    expected = density[np.ix_([7, 0], [2], [1])]
    np.testing.assert_array_equal(result.data(-2), expected)
    np.testing.assert_array_equal(result.data(-2, dataset_name="Vx"), -1)
    np.testing.assert_array_equal(result.data(-2, dataset_name="Gp"), expected + 50)
    assert not current_path.exists()


@pytest.mark.parametrize("core", [False, True])
def test_current_velocity_falls_back_to_crop_and_then_uses_stored_fields(tmp_path, core):
    shape = (6, 5, 4)
    current, previous, oldest = (tmp_path / f"state_{i}.h5" for i in (2, 1, 0))
    density = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    zeros = np.zeros_like(density)
    write_snapshot(current, density, (zeros + 1, zeros, zeros), generic=True)
    write_snapshot(previous, density + 10, (zeros, zeros - 1, zeros), generic=True, time=1.0)
    write_snapshot(oldest, density + 20, (zeros, zeros, zeros), generic=True, time=0.0)
    initial = np.ones((2, 1, 1))
    threshold = -2 if core else 1
    stored_args = (initial, {}, None) if core else (initial, None)
    cube_class = CoreCube if core else MaskCube
    current_cube = cube_class(
        *stored_args, {threshold: initial > 0}, {threshold: (0, 2, 1)}, 5,
        snapshot=2, file_load_path=current, original_shape=shape,
    )
    method_name = "get_previous_core_current_velocity" if core else "get_previous_structure_current_velocity"
    kwargs = {
        "time_step": 1,
        "axis_order": "yzx",
        "density_dataset": "rho",
        "velocity_datasets": ("ux", "uy", "uz"),
        "time_dataset": "epoch",
        "extra_datasets": {"temperature": "temp"},
        "gaussian_sigma": 0,
    }

    result = getattr(current_cube, method_name)(threshold, previous_file_load_path=previous, **kwargs)
    assert result.refpoints[threshold] == (5, 2, 1)
    if core:
        expected = density[np.ix_([5, 0], [2], [1])] + 60
        np.testing.assert_array_equal(result.data(threshold, dataset_name="temperature"), expected)
    previous.unlink()
    earlier = getattr(result, method_name)(threshold, previous_file_load_path=oldest, **kwargs)
    assert earlier.snapshot == 0
    assert earlier.refpoints[threshold] == (5, 3, 1)
    assert earlier.phyinfo["time"] == 0.0
    assert earlier.phyinfo["head_node"] == (2, 5)


def test_current_velocity_box_guard_precedes_previous_snapshot_read(tmp_path):
    data = np.ones((2, 1, 1))
    core = CoreCube(
        data, {"Vx": np.array([0, -100]).reshape(data.shape), "Vy": data * 0, "Vz": data * 0}, None,
        {-2: data > 0}, {-2: (0, 0, 0)}, 1, snapshot=2,
        file_load_path=tmp_path / "current.h5", original_shape=(7, 4, 5),
    )
    missing_path = tmp_path / "previous.h5"

    assert core.get_previous_core_current_velocity(
        previous_file_load_path=missing_path, max_box_voxels=20
    ) is None
    with pytest.raises(ValueError, match="max_box_voxels"):
        core.get_previous_core_current_velocity(
            previous_file_load_path=missing_path, max_box_voxels=0
        )


def test_current_velocity_uses_historical_rounding_smoothing_and_cutoff(tmp_path):
    shape = (7, 5, 4)
    current, previous = tmp_path / "hdfaa.002", tmp_path / "hdfaa.001"
    zeros = np.zeros(shape, dtype=np.float32)
    write_snapshot(previous, zeros + 1, (zeros, zeros, zeros))
    data = np.ones((3, 2, 2), dtype=np.float32)
    local_velocity = {"Vx": data / 8, "Vy": data * 0, "Vz": data * 0}
    core = CoreCube(
        data, local_velocity, None, {-2: data > 0}, {-2: (1, 2, 1)}, 1,
        snapshot=2, file_load_path=current, original_shape=shape,
    )

    result = core.get_previous_core_current_velocity(extra_datasets={}, enlarge_region=1)

    stars = np.zeros((5, 4, 4), dtype=np.float32)
    stars[[1, 3], 1:3, 1:3] = 1
    assert result.refpoints[-2] == (6, 1, 0)
    np.testing.assert_array_equal(result.masks[-2], gaussian_filter(stars, sigma=2) > 0.1)
