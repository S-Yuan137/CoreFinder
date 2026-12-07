import pickle

import h5py
import numpy as np
import pytest

from corefinder import CoreCube, MaskCube


def test_periodic_crop_handles_arbitrary_offsets_and_avoids_full_copy():
    raw = np.arange(5 * 6 * 7).reshape((5, 6, 7))
    direct = MaskCube.get_subcube_from_rawcube((1, 1, 1), (2, 2, 2), raw)
    assert np.shares_memory(raw, direct)
    start, shape = (-21, 17, 20), (7, 3, 4)
    cropped = MaskCube.get_subcube_from_rawcube(start, shape, raw)
    expected = raw[np.ix_([4, 0, 1, 2, 3, 4, 0], [5, 0, 1], [6, 0, 1, 2])]
    assert np.array_equal(cropped, expected)
    with pytest.raises(ValueError, match="bounding box"):
        MaskCube.get_subcube_from_rawcube((4, 0, 0), (2, 2, 2), raw, False)
    with pytest.raises(ValueError, match="integers"):
        MaskCube.get_subcube_from_rawcube((4.0, 0, 0), (2, 2, 2), raw)


def test_mask_cube_hdf5_reads_use_the_recorded_or_explicit_axis_order(tmp_path):
    raw = np.arange(5 * 6 * 7).reshape(5, 6, 7)
    path = tmp_path / "snapshot.h5"
    with h5py.File(path, "w") as file:
        file["rho"] = raw.transpose(1, 2, 0)
        file["rho_xyz"] = raw
        file["time"] = 4.0

    refpoint = (4, 5, 6)
    shape = (7, 3, 4)
    expected = raw[np.ix_([4, 0, 1, 2, 3, 4, 0], [5, 0, 1], [6, 0, 1, 2])]
    mask = np.ones(shape, dtype=bool)
    cube = MaskCube(
        expected, None, {1: mask}, {1: refpoint}, 1, snapshot=12,
        phyinfo={"axis_order": "yzx"}, file_load_path=path, original_shape=raw.shape,
    )

    np.testing.assert_array_equal(cube.get_specific_subcube(1, dataset_name="rho"), expected)
    np.testing.assert_array_equal(
        cube.get_specific_subcube(1, dataset_name="rho_xyz", axis_order="xyz"), expected
    )
    np.testing.assert_array_equal(cube.load_one_h5_data("rho"), raw)
    assert cube.load_one_h5_data("time").item() == 4.0
    np.testing.assert_array_equal(MaskCube.load_snap_h5_data({1: cube}, "rho")[12], raw)
    np.testing.assert_array_equal(
        MaskCube.load_snap_h5_data({1: cube}, "rho_xyz", axis_order="xyz")[12], raw
    )


def test_find_clump_and_fixed_mass_core_roundtrip(tmp_path):
    density = np.zeros((6, 5, 8), dtype=np.float32)
    density[5, 2, 7] = 7
    density[5, 2, 0] = 3
    density[2, 2, 3] = 4
    source = tmp_path / "snapshot.h5"
    clump = MaskCube(
        density[5:6, 2:3, 7:8], None, {6: np.ones((1, 1, 1), bool)},
        {6: (5, 2, 7)}, 1, phyinfo={"pixel_size": 1.0},
        file_load_path=source, original_shape=density.shape,
    )
    clump.find_clump(2, density)
    assert clump.refpoints[2] == (5, 2, 7)
    assert clump.geometry_info(2) == (1, 1, 2)
    assert clump.data(2).sum() == 10
    assert clump.find_core(-7, clump_threshold=2)["status"] == "found"
    assert clump.data(-7).sum() == 7
    with pytest.raises(ValueError, match="seed"):
        clump.compute_new_mask(8, density)
    with pytest.raises(ValueError, match="positive"):
        clump.find_clump(-1, density)

    path = tmp_path / "clump.pickle"
    clump.dump(path)
    with path.open("rb") as file:
        assert pickle.load(file) == clump


def test_core_find_core_accepts_numpy_integer_threshold():
    data = np.array([[[7.0, 3.0, 1.0]]])
    core = CoreCube(
        data, {}, None, {-11: np.ones(data.shape, bool)}, {-11: (0, 0, 0)},
        1, phyinfo={"pixel_size": 1.0}, file_load_path="unused.h5",
        original_shape=data.shape,
    )
    assert core.find_core(-7)["status"] == "found"
    assert core.data(-7).sum() == 7
    assert isinstance(MaskCube.get_fixed_mass_core(data, 100), str)


@pytest.mark.parametrize("legacy", [True, False])
def test_reverse_trace_reads_periodic_hdf5_crops(tmp_path, legacy):
    shape = (6, 4, 5)
    density = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    velocity = (np.full(shape, 12.0, np.float32), np.zeros_like(density), np.ones_like(density))
    if legacy:
        previous, current = tmp_path / "hdfaa.041", tmp_path / "hdfaa.042"
        axes = (2, 1, 0)
        density_name, velocity_names, time_name = (
            "gas_density", ("i_velocity", "j_velocity", "k_velocity"), "time"
        )
        extra = {"Bx": "i_mag_field", "By": "j_mag_field", "Bz": "k_mag_field", "Gp": "grav_pot"}
        options = {}
    else:
        previous, current = tmp_path / "previous.h5", tmp_path / "current.h5"
        axes = (1, 2, 0)
        density_name, velocity_names, time_name = "rho", ("vx", "vy", "vz"), "epoch"
        extra = {"temperature": "temp"}
        options = {
            "previous_file_load_path": previous,
            "axis_order": "yzx",
            "density_dataset": density_name,
            "velocity_datasets": velocity_names,
            "time_dataset": time_name,
        }

    with h5py.File(previous, "w") as file:
        file[density_name] = density.transpose(axes)
        file[time_name] = [1.25] if legacy else 1.25
        for name, value in zip(velocity_names, velocity):
            file[name] = value.transpose(axes)
        for name in extra.values():
            file[name] = (density + 50).transpose(axes)

    data = np.ones((2, 1, 1))
    mask = np.ones_like(data, dtype=bool)
    refpoint = (5, 2, 0)
    settings = {"snapshot": 42, "file_load_path": current, "original_shape": shape}
    clump = MaskCube(data, None, {1: mask}, {1: refpoint}, 3, **settings)
    prev_clump = clump.get_previous_structure(1, time_step=1, gaussian_sigma=0, **options)

    core = CoreCube(data, {}, None, {-2: mask}, {-2: refpoint}, 3, **settings)
    core_options = options if legacy else {**options, "extra_datasets": extra}
    prev_core = core.get_previous_core(time_step=1, gaussian_sigma=0, **core_options)

    expected = density[np.ix_([5, 0], [2], [4])]
    for result, threshold in [(prev_clump, 1), (prev_core, -2)]:
        assert result.refpoints[threshold] == (5, 2, 4)
        assert np.array_equal(result.data(threshold), expected)
        assert result.snapshot == 41 and result.internal_id == -3
        assert result.phyinfo["time"] == 1.25
    assert prev_core.phyinfo["head_node"] == (42, 3)
    assert np.all(prev_core.data(-2, dataset_name="Vx") == 12)
    for key in extra:
        assert np.array_equal(prev_core.data(-2, dataset_name=key), expected + 50)
    assert prev_core.phyinfo["axis_order"] == options.get("axis_order", "zyx")
    direct = prev_core.get_specific_subcube(-2, dataset_name=density_name)
    assert np.array_equal(direct, expected)


def test_previous_structure_retry_uses_new_result(monkeypatch):
    def make_clump(amount):
        return MaskCube(
            np.full((1, 1, 1), amount), None, {1: np.ones((1, 1, 1), bool)},
            {1: (0, 0, 0)}, 1, phyinfo={"pixel_size": 1.0},
            file_load_path="unused.h5", original_shape=(3, 3, 3),
        )

    current = make_clump(1)
    core = CoreCube(
        np.ones((1, 1, 1)), {}, None, {-2: np.ones((1, 1, 1), bool)},
        {-2: (0, 0, 0)}, 1, file_load_path="unused.h5",
    )
    requests = []

    def trace(**options):
        requests.append(options)
        return make_clump(2 if options.get("enlarge_region") else 1)

    monkeypatch.setattr(current, "get_previous_structure", trace)
    previous = core.get_previous_structure(current, clump_threshold=1, enlarge_region=1)
    assert isinstance(previous, CoreCube)
    assert previous.data(-2).sum() == 2
    assert len(requests) == 2 and requests[1]["threshold"] == 1
