import h5py
import numpy as np
import pytest

from corefinder import CoreCube, MaskCube
from corefinder import core_finder
from corefinder.core_finder import TracerParticles


def _snapshot(path, density, velocities):
    with h5py.File(path, "w") as source:
        source["rho"] = density.transpose(1, 2, 0)
        for name, field in zip(("ux", "uy", "uz"), velocities):
            source[name] = field.transpose(1, 2, 0)


def test_seed_tracers_apportions_density_and_samples_inside_cells(tmp_path):
    density = np.array([1.0, 2.0, 4.0]).reshape(3, 1, 1)
    cube = MaskCube(
        density, None, {1: density > 0}, {1: (5, 1, 1)}, 1,
        file_load_path=tmp_path / "head.h5", original_shape=(6, 4, 3),
    )

    tracers = cube.seed_tracers(1, 2, seed=np.random.SeedSequence([1234, 13, 1]))
    repeat = cube.seed_tracers(1, 2, seed=np.random.SeedSequence([1234, 13, 1]))
    cells = np.floor(tracers.positions + 0.5).astype(int)
    np.testing.assert_array_equal(tracers.positions, repeat.positions)
    np.testing.assert_array_equal(cells[:, 0], [5, 6, 6, 7, 7, 7])
    np.testing.assert_array_equal(cells[:, 1:], np.ones((6, 2), dtype=int))
    assert np.all(np.abs(tracers.positions - cells) < 0.5)
    assert np.any(tracers.positions != cells)
    with pytest.raises(ValueError, match="positive integer"):
        cube.seed_tracers(1, 0, seed=0)


@pytest.mark.parametrize("cube_class", [MaskCube, CoreCube])
def test_particles_interpolate_periodic_halo_and_keep_positions(tmp_path, monkeypatch, cube_class):
    old, previous, current = (tmp_path / f"snap{number}.h5" for number in range(3))
    shape = (6, 4, 3)
    density = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
    zero = np.zeros_like(density)
    vx = np.broadcast_to(np.array([0, 4, 0, 0, 0, 2], dtype=np.float16)[:, None, None], shape)
    _snapshot(current, density, (vx, zero, zero))
    _snapshot(previous, density + 10, (zero, zero - 0.5, zero))
    _snapshot(old, density + 20, (zero, zero, zero))

    initial = np.ones((1, 1, 1), dtype=np.float32)
    args = (initial, {}, None) if cube_class is CoreCube else (initial, None)
    cube = cube_class(
        *args, {-2: initial > 0}, {-2: (0, 1, 1)}, 3,
        snapshot=2, file_load_path=current, original_shape=shape,
    )
    tracers = TracerParticles([[-0.375, 1.25, 1.125], [0.25, 1.25, 1.125]])
    step = ("get_previous_core_current_velocity" if cube_class is CoreCube
            else "get_previous_structure_current_velocity")
    options = {
        "axis_order": "yzx", "density_dataset": "rho", "velocity_datasets": ("ux", "uy", "uz"),
        "extra_datasets": {}, "gaussian_sigma": 0, "tracers": tracers, "interpolate_velocity": True,
    }
    reads = []
    read_subcube = core_finder._read_h5_subcube

    def record_read(dataset, refpoint, box_shape, axes, grid_shape):
        reads.append((dataset.file.filename, box_shape))
        return read_subcube(dataset, refpoint, box_shape, axes, grid_shape)

    monkeypatch.setattr(core_finder, "_read_h5_subcube", record_read)
    first = getattr(cube, step)(-2, time_step=0.5, previous_file_load_path=previous, **options)

    np.testing.assert_array_equal(tracers.positions, [[-0.75, 1.25, 1.125], [-0.25, 1.25, 1.125]])
    assert first.refpoints[-2] == (5, 1, 1)
    np.testing.assert_array_equal(first.data(-2), density[np.ix_([5, 0], [1], [1])] + 10)
    assert [box for path, box in reads if path == str(current)] == [(3, 2, 2)] * 3

    second = getattr(first, step)(-2, time_step=0.75, previous_file_load_path=old, **options)
    np.testing.assert_array_equal(tracers.positions, [[-0.75, 1.625, 1.125], [-0.25, 1.625, 1.125]])
    assert second.refpoints[-2] == (5, 2, 1)
    assert second.snapshot == 0 and second.phyinfo["head_node"] == (2, 3)
    assert "tracers" not in vars(second)


def test_nearest_particle_step_checks_predecessor_limit_before_opening(tmp_path):
    density = np.ones((2, 1, 1))
    cube = CoreCube(
        density, {"Vx": np.array([0, 4]).reshape(density.shape), "Vy": density * 0, "Vz": density * 0},
        None, {-2: density > 0}, {-2: (0, 0, 0)}, 3, snapshot=2,
        file_load_path=tmp_path / "missing-current.h5", original_shape=(6, 4, 3),
    )
    start = [[0.25, 0, 0], [0.75, 0, 0]]
    tracers = TracerParticles(start)
    previous = cube.get_previous_core_current_velocity(
        -2, time_step=1, tracers=tracers, max_box_voxels=2,
        previous_file_load_path=tmp_path / "missing-previous.h5",
    )

    assert previous is None
    np.testing.assert_array_equal(tracers.positions, start)


def test_sparse_particle_hits_survive_gaussian_smoothing(tmp_path):
    density = np.ones((7, 7, 7), dtype=np.float32)
    zero = np.zeros_like(density)
    mask = np.zeros_like(density, dtype=bool)
    mask[0, 0, 0] = mask[-1, -1, -1] = True
    previous = tmp_path / "previous.h5"
    _snapshot(previous, density, (zero, zero, zero))
    cube = CoreCube(
        density, {"Vx": zero, "Vy": zero, "Vz": zero}, None, {-2: mask}, {-2: (0, 0, 0)}, 1,
        snapshot=2, file_load_path=tmp_path / "current.h5", original_shape=density.shape,
    )
    tracers = cube.seed_tracers(-2, 2, seed=5)
    result = cube.get_previous_core_current_velocity(
        -2, tracers=tracers, previous_file_load_path=previous, axis_order="yzx",
        density_dataset="rho", velocity_datasets=("ux", "uy", "uz"), extra_datasets={},
    )

    np.testing.assert_array_equal(result.masks[-2], mask)
