import h5py
import numpy as np
import pytest

from corefinder import CoreCube, MaskCube


@pytest.mark.parametrize("core", [False, True])
def test_contour_uses_explicit_parent_or_snapshot(tmp_path, core):
    raw_shape = (5, 4, 3)
    refpoint = (4, 1, 1)
    data = np.array([8, 6, 20], dtype=np.float32).reshape(3, 1, 1)
    roi = np.array([True, True, False]).reshape(data.shape)
    members = np.ones_like(roi)
    parent = -2 if core else 5
    source = tmp_path / "original.h5"
    snapshot = np.zeros(raw_shape, dtype=np.float32)
    snapshot[[4, 0, 1], 1, 1] = data.ravel()
    with h5py.File(source, "w") as file:
        file["rho"] = snapshot.transpose((1, 2, 0))

    cls = CoreCube if core else MaskCube
    args = (data, {}, roi) if core else (data, roi)
    cube = cls(
        *args, {parent: members}, {parent: refpoint}, 5,
        original_shape=raw_shape, file_load_path=tmp_path / "missing.h5",
    )

    local_mask, local_refpoint = cube.find_contour(6, parent, source="stored")
    np.testing.assert_array_equal(local_mask.ravel(), [True, True, False])
    assert local_refpoint == refpoint
    snapshot_mask, snapshot_refpoint = cube.find_contour(
        6, parent, source="snapshot", file_load_path=source, density_dataset="rho", axis_order="yzx"
    )
    np.testing.assert_array_equal(snapshot_mask.ravel(), [True, True, True])
    assert snapshot_refpoint == refpoint
    in_memory_mask, in_memory_refpoint = cube.find_contour(
        6, parent, source="snapshot", density_cube=snapshot
    )
    np.testing.assert_array_equal(snapshot_mask, in_memory_mask)
    assert snapshot_refpoint == in_memory_refpoint
    assert set(cube.masks) == {parent}
    np.testing.assert_array_equal(cube._data, data)
    np.testing.assert_array_equal(cube.masks[parent], members)


def test_stored_contour_wraps_only_full_extent_axes():
    density = np.zeros((5, 3, 2))
    density[0, 0, 0] = 9
    density[4, 0, 0] = 8
    density[0, 2, 0] = 7
    density[1, 1, 1] = 12
    mask = density > 0
    mask[1, 1, 1] = False
    cube = MaskCube(
        density, None, {1: mask}, {1: (0, 4, 1)}, 3,
        original_shape=(5, 5, 4), file_load_path="missing.h5",
    )

    contour, refpoint = cube.find_contour(5, 1, source="stored")

    assert refpoint == (0, 4, 1)
    np.testing.assert_array_equal(np.argwhere(contour), [[0, 0, 0], [4, 0, 0]])


def test_result_core_supports_smaller_mass_without_snapshot():
    density = np.array([[[7.0, 3.0, 20.0]]])
    parent_mask = np.array([[[True, True, False]]])
    core = CoreCube(
        density, {}, None, {-10: parent_mask}, {-10: (0, 0, 0)}, 1,
        phyinfo={"pixel_size": 1.0}, original_shape=(4, 4, 4), file_load_path="missing.h5",
    )

    assert core.find_core(-7, parental_threshold=-10)["status"] == "found"
    assert core.data(-7).sum() == 7
    np.testing.assert_array_equal(core.masks[-10], parent_mask)


def test_contour_checks_inputs_before_reading_snapshot():
    data = np.ones((2, 2, 2))
    clump = MaskCube(
        data, None, {1: data > 0}, {1: (0, 0, 0)}, 3,
        original_shape=data.shape, file_load_path="missing.h5",
    )
    with pytest.raises(ValueError, match="positive finite"):
        clump.find_contour(np.nan, 1, source="stored")
    with pytest.raises(ValueError, match="parental threshold"):
        clump.find_contour(1, 2, source="stored")
    with pytest.raises(ValueError, match="seed"):
        clump.find_contour(2, 1, source="stored")
    with pytest.raises(ValueError, match="Provide one"):
        clump.find_contour(1, 1, source="snapshot")
    with pytest.raises(ValueError, match="require source='snapshot'"):
        clump.find_contour(1, 1, source="stored", density_cube=data)
