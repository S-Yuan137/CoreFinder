from os import PathLike, fsdecode
from pathlib import Path

import h5py
import numpy as np
import pytest

from corefinder import core_finder
from corefinder.core_finder import CoreCube, MaskCube, nest_core_batch


def _save_core(
    directory, density, source, origin, shape, *, snapshot=11, core_id=3, raw_path=None, name=None,
    pixel_size=1.0,
):
    local_density = MaskCube.get_subcube_from_rawcube(origin, shape, density).copy()
    source_mask = np.zeros(shape, dtype=bool)
    for voxel in source:
        local_voxel = tuple((np.asarray(voxel) - origin) % density.shape)
        source_mask[local_voxel] = True
    core = CoreCube(
        local_density, {}, np.ones(shape, dtype=bool), {-2.0: source_mask},
        {-2.0: origin}, internal_id=core_id, snapshot=snapshot,
        phyinfo={"pixel_size": pixel_size, "axis_order": "zyx", "boundary": "periodic"},
        original_shape=density.shape, file_load_path=str(raw_path or directory / "missing.h5"),
    )
    path = directory / (name or f"core_snap{snapshot:03d}id{core_id:03d}.pickle")
    core.dump(path)
    return path


def _save_snapshot(path, density, *, chunks=None):
    with h5py.File(path, "w") as h5:
        h5.create_dataset("gas_density", data=density.transpose(2, 1, 0), chunks=chunks)


def _members(cube, mass):
    coords = (np.argwhere(cube.masks[-mass]) + cube.refpoints[-mass]) % cube.original_shape
    return {tuple(coord) for coord in coords}


def _forbid_h5_open(*args, **kwargs):
    pytest.fail("A complete search in the stored subcube must not open HDF5.")


def test_local_nested_core_uses_the_peak_of_the_source_mask(tmp_path, monkeypatch):
    density = np.zeros((13, 10, 8), dtype=np.float32)
    peak, shoulder = (4, 4, 3), (5, 4, 3)
    source = {peak, shoulder}
    target = source | {(3, 4, 3), (4, 5, 3), (4, 4, 4), (4, 4, 2), (4, 3, 3)}
    for voxel in target - source:
        density[voxel] = 0.4
    density[peak] = 1.5
    density[shoulder] = 0.5
    density[9, 6, 5] = 12.0
    path = _save_core(tmp_path, 8 * density, source, (1, 1, 1), (10, 8, 6), pixel_size=0.5)
    monkeypatch.setattr(h5py.File, "__init__", _forbid_h5_open)

    result, = nest_core_batch([path], target_mass=4.0)

    assert result.status == "found"
    assert not result.used_snapshot
    assert result.path == path
    assert tuple(result.peak) == peak
    assert result.mass == pytest.approx(4.0)
    assert result.core.internal_id == 3
    assert result.core.snapshot == 11
    assert tuple(result.core.refpoints[-2.0]) == tuple(result.core.refpoints[-4.0])
    assert result.core.masks[-2.0].shape == result.core.masks[-4.0].shape
    assert _members(result.core, 2.0) == source
    assert _members(result.core, 4.0) == target


def test_local_contour_wraps_only_an_axis_covering_a_full_period(tmp_path, monkeypatch):
    density = np.zeros((6, 9, 8), dtype=np.float32)
    peak = (0, 4, 3)
    target = {peak, (5, 5, 3), (5, 4, 4), (5, 3, 3), (5, 4, 2)}
    for voxel in target - {peak}:
        density[voxel] = 0.5
    density[peak] = 2.0
    path = _save_core(tmp_path, density, {peak}, (0, 1, 0), (6, 7, 7))
    monkeypatch.setattr(h5py.File, "__init__", _forbid_h5_open)

    result, = nest_core_batch([path], target_mass=4.0)

    assert result.status == "found"
    assert not result.used_snapshot
    assert _members(result.core, 4.0) == target


def test_source_mask_can_cross_the_seam_of_a_full_period_saved_box(tmp_path, monkeypatch):
    grid = (6, 9, 8)
    density = np.zeros(grid, dtype=np.float32)
    peak, shoulder = (0, 4, 3), (5, 4, 3)
    source = {peak, shoulder}
    target = source | {(1, 4, 3), (4, 4, 3), (0, 5, 3), (0, 3, 3), (0, 4, 2)}
    for voxel in target - source:
        density[voxel] = 0.4
    density[peak], density[shoulder] = 1.5, 0.5
    saved_origin = (0, 1, 0)
    saved_density = MaskCube.get_subcube_from_rawcube(saved_origin, (6, 7, 7), density)
    cube = CoreCube(
        saved_density, {}, None, {-2.0: np.ones((2, 1, 1), dtype=bool), 0.2: saved_density > 0.2},
        {-2.0: shoulder, 0.2: saved_origin}, internal_id=3, snapshot=11,
        phyinfo={"pixel_size": 1.0}, original_shape=grid, file_load_path=str(tmp_path / "missing.h5"),
    )
    path = tmp_path / "core_snap011id003.pickle"
    cube.dump(path)
    monkeypatch.setattr(h5py.File, "__init__", _forbid_h5_open)

    result, = nest_core_batch([path], target_mass=4.0)

    assert result.status == "found"
    assert not result.used_snapshot
    assert result.peak == peak
    assert _members(result.core, 2.0) == source
    assert _members(result.core, 4.0) == target


def test_same_snapshot_expansion_wraps_xyz_and_matches_complete_pickle(tmp_path, monkeypatch):
    density = np.zeros((33, 27, 21), dtype=np.float32)
    peak = (0, 4, 3)
    target = {peak, (32, 5, 3), (32, 4, 4), (32, 3, 3), (32, 4, 2)}
    second_peak = (5, 4, 3)
    second_target = {second_peak, (4, 4, 3), (5, 4, 2), (5, 5, 3), (6, 4, 3)}
    for voxel in target | second_target:
        density[voxel] = 0.5
    density[peak] = density[second_peak] = 2.0
    raw_path = tmp_path / "frame.011.h5"
    _save_snapshot(raw_path, density, chunks=(3, 4, 5))
    thin = _save_core(tmp_path, density, {peak}, (0, 3, 2), (2, 3, 3), name="thin.pickle")
    local = _save_core(tmp_path, density, {peak}, (30, 2, 1), (6, 5, 5), core_id=4)
    another = _save_core(tmp_path, density, {second_peak}, (5, 3, 2), (1, 3, 3), core_id=5)
    opened, reads = [], []
    open_file = h5py.File.__init__
    read_dataset = h5py.Dataset.__getitem__

    def count_open(self, name, *args, **kwargs):
        if isinstance(name, (str, bytes, PathLike)):
            opened.append(Path(fsdecode(name)))
        return open_file(self, name, *args, **kwargs)

    def count_read(self, key):
        if self.name == "/gas_density":
            reads.append(repr(key))
        return read_dataset(self, key)

    monkeypatch.setattr(h5py.File, "__init__", count_open)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", count_read)

    expanded, complete, second = nest_core_batch(
        {11: [thin, local, another]}, {11: raw_path}, target_mass=4.0, axis_order="zyx",
    )

    assert [item.path for item in (expanded, complete, second)] == [thin, local, another]
    assert opened == [raw_path]
    assert reads and len(reads) == len(set(reads))
    assert [item.used_snapshot for item in (expanded, complete, second)] == [True, False, True]
    for result, expected_source, expected_target in (
        (expanded, {peak}, target), (complete, {peak}, target), (second, {second_peak}, second_target),
    ):
        assert result.status == "found"
        assert result.mass == pytest.approx(4.0)
        assert _members(result.core, 2.0) == expected_source
        assert _members(result.core, 4.0) == expected_target


def test_clipped_contour_that_appears_to_fit_is_checked_in_source_h5(tmp_path):
    density = np.zeros((33, 27, 21), dtype=np.float32)
    peak = (0, 4, 3)
    for voxel in [(0, 3, 3), (0, 5, 3), (0, 4, 2), (0, 4, 4), (32, 4, 3)]:
        density[voxel] = 0.5
    density[peak] = 2.0
    raw_path = tmp_path / "source.h5"
    _save_snapshot(raw_path, density)
    path = _save_core(tmp_path, density, {peak}, (0, 2, 1), (3, 5, 5), raw_path=raw_path)

    result, = nest_core_batch([path], target_mass=4.0)

    assert result.status == "no_contour"
    assert result.used_snapshot
    assert result.core is None
    assert tuple(result.peak) == peak


def test_closed_discrete_mass_jump_reports_no_contour_without_h5(tmp_path, monkeypatch):
    density = np.zeros((11, 10, 9), dtype=np.float32)
    peak = (4, 4, 4)
    density[peak] = 2.0
    density[3, 4, 4] = density[4, 3, 4] = density[4, 4, 3] = 1.0
    path = _save_core(tmp_path, density, {peak}, (1, 1, 1), (7, 7, 7))
    monkeypatch.setattr(h5py.File, "__init__", _forbid_h5_open)

    result, = nest_core_batch([path], target_mass=4.0)

    assert result.status == "no_contour"
    assert not result.used_snapshot
    assert result.core is None


def test_closed_contour_at_higher_density_avoids_a_clipped_window_read(tmp_path, monkeypatch):
    density = np.zeros((12, 12, 12), dtype=np.float32)
    peak = (3, 4, 4)
    shoulders = {(2, 4, 4), (4, 4, 4), (3, 3, 4), (3, 5, 4)}
    for coord in shoulders:
        density[coord] = 0.8
    density[peak] = 2
    density[1, 4, 4] = 0.55
    path = _save_core(tmp_path, density, {peak}, (1, 1, 1), (7, 7, 7))
    monkeypatch.setattr(h5py.File, "__init__", _forbid_h5_open)

    result, = nest_core_batch([path], target_mass=5.4, mass_tolerance=0.10)

    assert result.status == "found"
    assert not result.used_snapshot
    assert _members(result.core, 5.4) == {peak, *shoulders}


def test_parent_clump_is_preferred_and_raw_fallback_can_join_a_diagonal(tmp_path, monkeypatch):
    density = np.zeros((9, 9, 9), dtype=np.float32)
    peak, shoulder, diagonal = (3, 3, 3), (4, 3, 3), (2, 4, 3)
    density[peak], density[shoulder], density[diagonal] = 2.5, 1.5, 1.0
    path = _save_core(tmp_path, density, {peak}, (1, 1, 1), (6, 6, 6))
    monkeypatch.setattr(h5py.File, "__init__", _forbid_h5_open)

    preferred, = nest_core_batch([path], target_mass=4, parent_connectivity=6)
    fallback, = nest_core_batch([path], target_mass=5, parent_connectivity=6)

    assert preferred.status == fallback.status == "found"
    assert not preferred.used_snapshot and not fallback.used_snapshot
    assert preferred.search_domain == "parent_clump"
    assert fallback.search_domain == "raw_density"
    assert _members(preferred.core, 4) == {peak, shoulder}
    assert _members(fallback.core, 5) == {peak, shoulder, diagonal}
    for result in (preferred, fallback):
        assert result.core.shape == (6, 6, 6)
        assert tuple(result.core.refpoints[-2]) == (1, 1, 1)


def test_raw_fallback_can_use_lower_density_and_can_still_find_no_contour(tmp_path, monkeypatch):
    density = np.zeros((11, 10, 9), dtype=np.float32)
    peak = (4, 4, 4)
    shoulder, first, second = (3, 4, 4), (5, 4, 4), (4, 5, 4)
    density[peak], density[shoulder] = 2.0, 0.75
    density[first] = density[second] = 0.625
    path = _save_core(tmp_path, density, {peak}, (1, 1, 1), (7, 7, 7))
    monkeypatch.setattr(h5py.File, "__init__", _forbid_h5_open)

    config = {"density_floor": 1.0, "parent_connectivity": 6}
    found, = nest_core_batch([path], target_mass=4, **config)
    bounded, = nest_core_batch([path], target_mass=4, fallback_density_floor=0.7, **config)
    absent, = nest_core_batch([path], target_mass=5, **config)

    assert found.status == "found"
    assert found.search_domain == "raw_density"
    assert not found.used_snapshot
    assert found.peak == peak
    assert found.mass == pytest.approx(4.0)
    assert _members(found.core, 2) == {peak}
    assert _members(found.core, 4) == {peak, shoulder, first, second}
    for result in (bounded, absent):
        assert result.status == "no_contour"
        assert result.search_domain == "raw_density"
        assert not result.used_snapshot
        assert result.core is None


def test_raw_fallback_expands_the_core_cube_across_a_periodic_face(tmp_path, monkeypatch):
    density = np.zeros((33, 30, 27), dtype=np.float32)
    peak = (1, 4, 3)
    target = {peak, (0, 4, 3), (32, 4, 3), (32, 5, 3), (31, 4, 3)}
    density[peak], density[0, 4, 3] = 2.0, 0.75
    density[32, 4, 3] = density[32, 5, 3] = 0.5
    density[31, 4, 3] = 0.25
    density[2, 6, 5] = 3.0
    raw_path = tmp_path / "frame.011.h5"
    _save_snapshot(raw_path, density, chunks=(3, 4, 5))
    paths = [
        _save_core(tmp_path, density, {peak}, (0, 2, 1), (3, 5, 5), core_id=core_id)
        for core_id in (3, 4)
    ]
    opened, reads = [], []
    open_file = h5py.File.__init__
    read_dataset = h5py.Dataset.__getitem__

    def count_open(self, name, *args, **kwargs):
        if isinstance(name, (str, bytes, PathLike)):
            opened.append(Path(fsdecode(name)))
        return open_file(self, name, *args, **kwargs)

    def count_read(self, key):
        if self.name == "/gas_density":
            reads.append(repr(key))
        return read_dataset(self, key)

    monkeypatch.setattr(h5py.File, "__init__", count_open)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", count_read)

    results = list(nest_core_batch(
        paths, {11: raw_path}, target_mass=4, density_floor=1.0, parent_connectivity=6,
    ))

    assert opened == [raw_path]
    assert reads and len(reads) == len(set(reads))
    assert [result.path for result in results] == paths
    for result in results:
        assert result.status == "found"
        assert result.search_domain == "raw_density"
        assert result.used_snapshot
        assert result.peak == peak
        assert result.mass == pytest.approx(4.0)
        assert _members(result.core, 2) == {peak}
        assert _members(result.core, 4) == target
        base_density = result.core.data(None, return_data_type="subcube")
        assert base_density.shape == (5, 5, 5)
        assert result.core.masks[-2].shape == result.core.masks[-4].shape == base_density.shape
        assert tuple(result.core.refpoints[-2]) == tuple(result.core.refpoints[-4]) == (31, 2, 1)
        np.testing.assert_array_equal(
            base_density, MaskCube.get_subcube_from_rawcube((31, 2, 1), base_density.shape, density),
        )


def test_raw_fallback_expansion_stops_at_one_third_of_each_grid_axis(tmp_path, monkeypatch):
    grid = (76, 65, 58)
    density = np.zeros(grid, dtype=np.float32)
    peak = (38, 32, 29)
    density[10:67, 32, 29] = 0.01
    density[peak] = 2.0
    raw_path = tmp_path / "frame.011.h5"
    _save_snapshot(raw_path, density)
    path = _save_core(tmp_path, density, {peak}, (37, 31, 28), (3, 3, 3), raw_path=raw_path)
    windows = []
    read_window = core_finder._NestedSnapshot.read

    def record_window(self, origin, shape):
        windows.append(shape)
        return read_window(self, origin, shape)

    monkeypatch.setattr(core_finder._NestedSnapshot, "read", record_window)

    result, = nest_core_batch([path], target_mass=4, density_floor=1.0, parent_connectivity=6)

    assert result.status == "window_limit"
    assert result.search_domain == "raw_density"
    assert result.used_snapshot
    assert result.core is None
    maximum = tuple(size // 3 for size in grid)
    assert 1 < len(windows)
    assert windows[-1][0] == maximum[0]
    assert all(all(n <= bound for n, bound in zip(shape, maximum)) for shape in windows)
    assert all(before[0] < after[0] for before, after in zip(windows, windows[1:]))


def test_smaller_nested_core_preserves_the_source_contour(tmp_path, monkeypatch):
    density = np.zeros((11, 10, 9), dtype=np.float32)
    peak, first, second = (4, 4, 4), (4, 4, 3), (4, 3, 4)
    density[peak] = 1.0
    density[first] = density[second] = 0.5
    source = {peak, first, second}
    path = _save_core(tmp_path, density, source, (1, 1, 1), (7, 7, 7))
    monkeypatch.setattr(h5py.File, "__init__", _forbid_h5_open)

    result, = nest_core_batch([path], target_mass=1.0)

    assert result.status == "found"
    assert not result.used_snapshot
    assert result.mass == pytest.approx(1.0)
    assert _members(result.core, 2.0) == source
    assert _members(result.core, 1.0) == {peak}


def test_unavailable_snapshot_and_window_limit_are_distinct_from_no_contour(tmp_path):
    density = np.zeros((11, 10, 9), dtype=np.float32)
    peak = (4, 4, 4)
    density[peak] = 2.0
    for voxel in [(3, 4, 4), (5, 4, 4), (4, 3, 4), (4, 5, 4)]:
        density[voxel] = 0.5
    path = _save_core(tmp_path, density, {peak}, peak, (1, 1, 1))
    raw_path = tmp_path / "source.h5"
    _save_snapshot(raw_path, density)

    missing, = nest_core_batch([path], target_mass=4.0)
    capped, = nest_core_batch([path], {11: raw_path}, target_mass=4.0, max_box_voxels=1)

    assert missing.status == "missing_snapshot"
    assert capped.status == "window_limit"
    assert missing.core is None and capped.core is None
