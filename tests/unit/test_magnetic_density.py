from math import hypot

import h5py
import numpy as np
import pytest

from corefinder import CoreCube, MaskCube
from corefinder.core_stats import magnetic_density


@pytest.mark.parametrize("cube_type", [CoreCube, MaskCube])
def test_magnetic_density_uses_roi_mask_and_stored_components(tmp_path, cube_type):
    density = np.array([1, 3, np.nan, np.nan], dtype=np.float32).reshape(4, 1, 1)
    roi = np.array([True, True, False, True]).reshape(density.shape)
    mask = np.array([True, True, True, False]).reshape(density.shape)
    stored = {
        "X": np.array([2, -2, np.nan, np.nan]).reshape(density.shape),
        "Y": np.array([1, 3, np.nan, np.nan]).reshape(density.shape),
        "Z": np.array([-3, 1, np.nan, np.nan]).reshape(density.shape),
    }
    metadata = {"file_load_path": tmp_path / "unavailable.h5", "original_shape": density.shape}
    if cube_type is CoreCube:
        cube = CoreCube(density, stored, roi, {-2: mask}, {-2: (0, 0, 0)}, 1, **metadata)
    else:
        cube = MaskCube(density, roi, {-2: mask}, {-2: (0, 0, 0)}, 1, **metadata)
        cube._extra_data = stored

    rho, field = magnetic_density(
        cube, -2,
        magnetic_fields=("X", "Y", "Z"), magnetic_datasets=("bx", "by", "bz"),
    )

    assert rho == 2.0
    assert field == pytest.approx(hypot(-1, 2.5, 0))


@pytest.mark.parametrize("has_stored_component", [False, True])
def test_magnetic_density_reads_periodic_box_in_xyz(tmp_path, has_stored_component):
    source = tmp_path / "original.h5"
    original_shape = (5, 4, 3)
    axes = (1, 2, 0)
    x, y, z = np.indices(original_shape, dtype=np.float32)
    full_fields = {"bx": x - y, "by": x * y, "bz": y + z}
    with h5py.File(source, "w") as h5:
        for key, values in full_fields.items():
            h5[key] = values.transpose(axes)

    refpoint = (4, 3, 1)
    density = np.array([[1, 3], [4, 6]], dtype=np.float32).reshape(2, 2, 1)
    roi = np.array([[True, True], [False, True]]).reshape(density.shape)
    mask = np.ones(density.shape, dtype=bool)
    metadata = {"original_shape": original_shape, "file_load_path": source, "phyinfo": {"axis_order": "yzx"}}
    crop = np.ix_([4, 0], [3, 0], [1])
    fields = [field[crop] for field in full_fields.values()]
    if has_stored_component:
        fields[0] = np.full(density.shape, 7)
        cube = CoreCube(density, {"Bx": fields[0]}, roi, {1: mask}, {1: refpoint}, 1, **metadata)
    else:
        cube = MaskCube(density, roi, {1: mask}, {1: refpoint}, 1, **metadata)
    weights = density[roi]

    rho, field = magnetic_density(cube, 1, magnetic_datasets=("bx", "by", "bz"))

    assert rho == pytest.approx(weights.mean())
    assert field == pytest.approx(hypot(*(np.average(values[roi], weights=weights) for values in fields)))


def test_magnetic_density_reports_missing_fields_and_invalid_selection(tmp_path):
    source = tmp_path / "source.h5"
    with h5py.File(source, "w") as h5:
        h5["bx"] = np.ones((2, 2, 2))
    density = np.ones((2, 2, 2))
    cube = MaskCube(density, None, {1: density > 0, 2: density > 2}, {1: (0, 0, 0), 2: (0, 0, 0)}, 1,
                    original_shape=density.shape, file_load_path=source)

    with pytest.raises(ValueError, match="no voxels"):
        magnetic_density(cube, 2)
    with pytest.raises(ValueError, match="magnetic_datasets"):
        magnetic_density(cube, 1)
    with pytest.raises(ValueError, match="Missing magnetic dataset 'by'"):
        magnetic_density(cube, 1, magnetic_datasets=("bx", "by", "bz"))
