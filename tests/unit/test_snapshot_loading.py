import h5py
import numpy as np
import pytest

from corefinder import SimCube
from corefinder.core_finder import h5_axis_permutation


def write_snapshot(path, density, velocities, *, zeus=False, time=None):
    with h5py.File(path, "w") as file:
        if zeus:
            file["gas_density"] = density.T
            for name, array in zip(("i_velocity", "j_velocity", "k_velocity"), velocities):
                file[name] = array.T
        else:
            file["density"] = density
            for name, array in zip(("vx", "vy", "vz"), velocities):
                file[name] = array
        if time is not None:
            file["time"] = time


@pytest.mark.parametrize(("axis_order", "storage_axes"), [
    ("xyz", (0, 1, 2)), ("xzy", (0, 2, 1)), ("yxz", (1, 0, 2)),
    ("yzx", (1, 2, 0)), ("zxy", (2, 0, 1)), ("zyx", (2, 1, 0)),
])
def test_load_h5_snapshot_configurable_datasets_and_axes(tmp_path, axis_order, storage_axes):
    path = tmp_path / "snapshot.h5"
    density = np.arange(24, dtype=np.float32).reshape(4, 3, 2)
    velocities = tuple(density + i for i in (10, 20, 30))
    mask = density % 2 == 0
    phyinfo = {"pixel_size": 0.25, "simulation": "synthetic"}
    with h5py.File(path, "w") as file:
        for name, array in zip(("rho", "ux", "uy", "uz"), (density, *velocities)):
            file[f"fields/{name}"] = array.transpose(storage_axes)
        file["metadata/t"] = 1.25

    cube = SimCube.load_h5_snapshot(
        path,
        density_dataset="fields/rho",
        velocity_datasets=("fields/ux", "fields/uy", "fields/uz"),
        time_dataset="metadata/t",
        axis_order=axis_order,
        mask=mask,
        phyinfo=phyinfo,
        snapshot=17,
    )

    assert cube.shape == cube.original_shape == density.shape
    assert cube.block_size == (1, 1, 1)
    assert not cube.compute_speedup
    assert cube.snapshot == 17
    assert cube.file_load_path == path
    assert cube.phyinfo["time"] == 1.25
    assert cube.phyinfo["axis_order"] == axis_order
    assert cube.phyinfo["pixel_size"] == 0.25
    assert cube.phyinfo["simulation"] == "synthetic"
    assert phyinfo == {"pixel_size": 0.25, "simulation": "synthetic"}
    np.testing.assert_array_equal(cube._data, density)
    np.testing.assert_array_equal(cube._mask, mask)
    for loaded, expected in zip((cube.vx, cube.vy, cube.vz), velocities):
        np.testing.assert_array_equal(loaded, expected)


@pytest.mark.parametrize("axis_order", [None, (0, 1, 2), "XYZ", "xy", "xyy", "xyza"])
def test_h5_axis_permutation_rejects_ambiguous_orders(axis_order):
    with pytest.raises(ValueError, match="axis_order"):
        h5_axis_permutation(axis_order)


def test_load_h5_snapshot_bin_density_velocity_and_mask(tmp_path):
    path = tmp_path / "snapshot.h5"
    density = np.zeros((4, 3, 2), dtype=np.float32)
    density[0] = 1
    density[1] = 3
    velocity = np.full(density.shape, 8, dtype=np.float32)
    velocity[0] = 4
    mask = np.zeros_like(density, dtype=bool)
    mask[3, 2, 1] = True
    write_snapshot(path, density, (velocity, velocity * 2, velocity * 3))

    with np.errstate(divide="raise", invalid="raise"):
        cube = SimCube.load_h5_snapshot(path, block_size=(2, 3, 1), mask=mask)

    assert cube.shape == (2, 1, 2)
    assert cube.original_shape == (4, 3, 2)
    assert cube.block_size == (2, 3, 1)
    assert cube.compute_speedup
    assert cube.phyinfo["time"] is None
    assert cube.phyinfo["axis_order"] == "xyz"
    np.testing.assert_array_equal(cube._data[:, 0, :], [[2, 2], [0, 0]])
    np.testing.assert_array_equal(cube._mask[:, 0, :], [[False, False], [False, True]])
    for i, loaded in enumerate((cube.vx, cube.vy, cube.vz), start=1):
        np.testing.assert_array_equal(loaded[:, 0, :], [[7 * i, 7 * i], [0, 0]])
        assert loaded.dtype == np.float32


def test_load_h5_snapshot_time_override(tmp_path):
    path = tmp_path / "snapshot.h5"
    density = np.ones((2, 2, 2))
    write_snapshot(path, density, (density,) * 3, time=[1.25])

    assert SimCube.load_h5_snapshot(path, phyinfo={"time": 2.5}).phyinfo["time"] == 2.5
    cube = SimCube.load_h5_snapshot(path, time=3.75, phyinfo={"time": 2.5})
    assert cube.phyinfo["time"] == 3.75


def test_load_h5_snapshot_bins_integer_fields_without_overflow(tmp_path):
    path = tmp_path / "snapshot.h5"
    density = np.array([200, 100], dtype=np.uint8).reshape(2, 1, 1)
    velocity = np.array([200, 100], dtype=np.uint8).reshape(2, 1, 1)
    write_snapshot(path, density, (velocity,) * 3)

    cube = SimCube.load_h5_snapshot(path, block_size=(2, 1, 1))

    assert cube._data.item() == 150
    assert cube.vx.item() == pytest.approx((200**2 + 100**2) / 300)


def test_load_zeus_snapshot_legacy_defaults(tmp_path):
    path = tmp_path / "hdfaa.040"
    density = np.ones((4, 3, 3), dtype=np.float32)
    velocities = tuple(density * i for i in (3, 6, 9))
    mask = density > 0
    write_snapshot(path, density, velocities, zeus=True, time=np.array([0.8], dtype=np.float32))

    cube = SimCube.load_zeus_snapshot(path, snapshot=40, mask=mask)

    assert cube.shape == (2, 1, 1)
    assert cube.original_shape == density.shape
    assert cube.block_size == (3, 3, 3)
    assert cube.compute_speedup
    assert cube.snapshot == 40
    assert cube.phyinfo["time"] == np.float32(0.8)
    assert cube.phyinfo["axis_order"] == "zyx"
    assert cube.phyinfo["pixel_size"] == 0.005
    assert cube.phyinfo["boundary"] == "perodic"
    assert cube.phyinfo["length_unit"] == "pc"
    np.testing.assert_allclose(cube._data.ravel(), [1, 1 / 3])
    np.testing.assert_array_equal(cube._mask, True)
    for i, loaded in enumerate((cube.vx, cube.vy, cube.vz), start=1):
        np.testing.assert_array_equal(loaded, 3 * i)


def test_load_zeus_snapshot_full_resolution(tmp_path):
    path = tmp_path / "hdfaa.041"
    density = np.arange(24, dtype=np.float32).reshape(4, 3, 2)
    velocities = tuple(density * i for i in (3, 6, 9))
    write_snapshot(path, density, velocities, zeus=True, time=[0.82])

    cube = SimCube.load_zeus_snapshot(
        path, compute_speedup=False, phyinfo={"pixel_size": 0.1}, time=5
    )

    assert cube.shape == cube.original_shape == density.shape
    assert cube.block_size == (1, 1, 1)
    assert not cube.compute_speedup
    assert cube.phyinfo["pixel_size"] == 0.1
    assert cube.phyinfo["time"] == 5
    np.testing.assert_array_equal(cube._data, density)
    for loaded, expected in zip((cube.vx, cube.vy, cube.vz), velocities):
        np.testing.assert_array_equal(loaded, expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"axis_order": "xyx"}, "axis_order"),
        ({"velocity_datasets": ("vx", "vy")}, "velocity_datasets"),
        ({"block_size": (1, True, 1)}, "positive integers"),
        ({"block_size": (1, 0, 1)}, "positive integers"),
        ({"block_size": (1, 2, 1)}, "divide the original grid"),
        ({"mask": np.ones((4, 3, 2))}, "Mask must be boolean"),
        ({"mask": np.ones((2, 2, 2), dtype=bool)}, "Mask shape"),
    ],
)
def test_load_h5_snapshot_invalid_options(tmp_path, kwargs, message):
    path = tmp_path / "snapshot.h5"
    density = np.ones((4, 3, 2))
    write_snapshot(path, density, (density,) * 3)

    with pytest.raises(ValueError, match=message):
        SimCube.load_h5_snapshot(path, **kwargs)


def test_load_h5_snapshot_shape_validation(tmp_path):
    path = tmp_path / "snapshot.h5"
    density = np.ones((4, 3, 2))
    write_snapshot(path, density, (density, density[0], density))
    with pytest.raises(ValueError, match="Velocity datasets"):
        SimCube.load_h5_snapshot(path)

    write_snapshot(path, density[0], (density[0],) * 3)
    with pytest.raises(ValueError, match="nonempty real 3D array"):
        SimCube.load_h5_snapshot(path)


def test_simcube_array_constructor_preserves_original_grid():
    array = np.ones((3, 4, 5))

    cube = SimCube(array, None, (array,) * 3)

    assert cube.original_shape == cube.shape == array.shape
    assert cube.block_size == (1, 1, 1)
