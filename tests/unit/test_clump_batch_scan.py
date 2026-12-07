from collections import Counter
from os import PathLike, fsdecode, link
from pathlib import Path
from threading import Event

import h5py
import numpy as np
import pytest

from corefinder import MaskCube
from corefinder.core_stats import clump_batch_scan, magnetic_density, magnetic_density_velocity


def test_batch_scans_each_source_once_for_custom_statistics(tmp_path, monkeypatch):
    first = tmp_path / "first.h5"
    second = tmp_path / "second.h5"
    alias = tmp_path / "alias.h5"
    xyz = np.arange(24, dtype=np.float32).reshape(4, 3, 2)
    for path, offset in [(first, 0), (second, 10)]:
        with h5py.File(path, "w") as h5:
            h5["fields/bx"] = (xyz + offset).transpose(1, 2, 0)
            h5["hard_bx"] = h5["fields/bx"]
            h5["vy"] = (2 * xyz).transpose(1, 2, 0)
            h5["unrequested"] = xyz
    link(first, alias)

    opens = Counter()
    reads = Counter()
    open_file = h5py.File.__init__
    read_dataset = h5py.Dataset.__getitem__
    read_direct = h5py.Dataset.read_direct

    def file_identity(path):
        source = Path(fsdecode(path)).stat()
        return source.st_dev, source.st_ino

    def count_open(self, name, *args, **kwargs):
        if isinstance(name, (str, bytes, PathLike)):
            opens[file_identity(name)] += 1
        return open_file(self, name, *args, **kwargs)

    def count_read(self, key):
        reads[(file_identity(self.file.filename), self.name)] += 1
        return read_dataset(self, key)

    def count_direct_read(self, *args, **kwargs):
        reads[(file_identity(self.file.filename), self.name)] += 1
        return read_direct(self, *args, **kwargs)

    monkeypatch.setattr(h5py.File, "__init__", count_open)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", count_read)
    monkeypatch.setattr(h5py.Dataset, "read_direct", count_direct_read)
    progress = []

    def measure(index, fields, *, scale):
        assert not fields["bx"].flags.writeable
        assert fields["bx"] is fields["root_bx"] is fields["hard_bx"]
        with pytest.raises(TypeError):
            fields["another"] = xyz
        return scale * (fields["bx"][index] + fields["same_bx"][index] + fields["vy"][index])

    a = (3, 2, 1)
    b = (1, 2, 0)
    results = clump_batch_scan(
        measure, {11: [a, b], 12: [a], 13: [b]}, {11: first, 12: second, 13: str(alias)},
        datasets={"bx": "fields/bx", "same_bx": "fields/bx", "root_bx": "/fields/bx",
                  "hard_bx": "hard_bx", "vy": "vy"},
        axis_order="yzx", workers=2, stats_kwargs={"scale": 2},
        progress=lambda snap, count: progress.append((snap, count)),
    )

    assert results == {11: [8 * xyz[a], 8 * xyz[b]], 12: [8 * xyz[a] + 40], 13: [8 * xyz[b]]}
    assert sorted(progress) == [(11, 2), (12, 1), (13, 1)]
    assert opens == {file_identity(first): 1, file_identity(second): 1}
    assert reads == {(file_identity(path), name): 1 for path in (first, second) for name in ("/fields/bx", "/vy")}


def test_batch_prefetches_next_snapshot_while_measuring_current(tmp_path, monkeypatch):
    paths = {snap: tmp_path / f"snap.{snap:03d}.h5" for snap in (11, 12)}
    for snap, path in paths.items():
        with h5py.File(path, "w") as h5:
            h5["bx"] = np.full((2, 3, 4), snap)

    measuring = Event()
    next_read = Event()
    read_dataset = h5py.Dataset.__getitem__
    read_direct = h5py.Dataset.read_direct

    def mark_read(dataset):
        if Path(dataset.file.filename) == paths[12]:
            assert measuring.wait(5), "The first snapshot's statistics were not started."
            next_read.set()

    def wait_for_measurement(self, key):
        mark_read(self)
        return read_dataset(self, key)

    def wait_for_direct_measurement(self, *args, **kwargs):
        mark_read(self)
        return read_direct(self, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", wait_for_measurement)
    monkeypatch.setattr(h5py.Dataset, "read_direct", wait_for_direct_measurement)

    def measure(snap, fields):
        if snap == 11:
            measuring.set()
            assert next_read.wait(5), "The second snapshot was not prefetched."
        return fields["bx"].mean()

    assert clump_batch_scan(measure, {11: [11], 12: [12]}, paths, datasets=["bx"]) == {11: [11], 12: [12]}


def test_batch_runs_statistics_from_pickles_without_opening_hdf(tmp_path, monkeypatch):
    loaded = []

    def unexpected_open(*args, **kwargs):
        pytest.fail("Statistics from stored fields must not open HDF5.")

    def load_target(target):
        loaded.append(target)
        return np.asarray(target)

    def measure(data, fields):
        assert not fields
        return data.sum()

    monkeypatch.setattr(h5py.File, "__init__", unexpected_open)
    results = clump_batch_scan(
        measure, {9: [(1, 2), (3, 4)]}, {9: tmp_path / "missing.h5"}, load_target=load_target,
    )
    assert results == {9: [3, 7]}
    assert loaded == [(1, 2), (3, 4)]


def test_batch_prefetches_next_target_before_finishing_current_statistics():
    measuring = Event()
    next_load = Event()

    def load_target(target):
        if target == 1:
            assert measuring.wait(5), "The current target's statistics were not started."
            next_load.set()
        return target + 2

    def measure(target, fields):
        if target == 2:
            measuring.set()
            assert next_load.wait(5), "The next target was not prefetched."
        return target ** 2

    assert clump_batch_scan(measure, {11: [0, 1]}, {}, load_target=load_target) == {11: [4, 9]}


def test_batch_magnetic_and_velocity_stats_match_a_periodic_roi(tmp_path):
    source = tmp_path / "snap.011.h5"
    xyz_shape = (5, 4, 3)
    x, y, z = np.indices(xyz_shape, dtype=np.float32)
    magnetic = ("bx", "by", "bz")
    velocity = ("vx", "vy", "vz")
    arrays = dict(zip(magnetic + velocity, (x - y, x * y, y + z, x + z, y - z, x + y)))
    with h5py.File(source, "w") as h5:
        for name, values in arrays.items():
            h5[name] = values.transpose(2, 1, 0)

    rho = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
    roi = rho != 4
    mask = rho != 6
    selection = roi & mask
    refpoint = (4, 3, 2)
    cube = MaskCube(rho, roi, {1: mask}, {1: refpoint}, 1,
                    file_load_path=source, original_shape=xyz_shape, phyinfo={"axis_order": "zyx"})
    crop = np.ix_([4, 0], [3, 0], [2, 0])
    weights = rho[selection]
    mean_density, B = magnetic_density(cube, 1, magnetic_datasets=magnetic)
    velocity_values = np.stack([arrays[key][crop][selection] for key in velocity])
    mean_velocity = np.average(velocity_values, weights=weights, axis=1)
    expected_dispersion = np.sqrt(np.average((velocity_values - mean_velocity[:, None]) ** 2,
                                             weights=weights, axis=1).sum())

    # The batch callback must use the XYZ arrays it receives even if the
    # path embedded in this pickle is unavailable.
    cube.file_load_path = tmp_path / "missing.h5"

    def measure(target, fields):
        return magnetic_density_velocity(
            target, 1, magnetic_datasets=magnetic, velocity_datasets=velocity, snapshot_fields=fields,
        )

    result = clump_batch_scan(measure, {11: [cube]}, {11: source}, datasets=magnetic + velocity, axis_order="zyx")
    assert result[11][0] == pytest.approx((mean_density, B, expected_dispersion))


def test_magnetic_stats_do_not_read_hdf_when_batch_field_was_not_declared(tmp_path, monkeypatch):
    shape = (2, 2, 2)
    rho = np.ones(shape)
    cube = MaskCube(rho, None, {1: rho > 0}, {1: (0, 0, 0)}, 1,
                    file_load_path=tmp_path / "source.h5", original_shape=shape)

    def unexpected_open(*args, **kwargs):
        pytest.fail("A batch callback must not retry an undeclared field using direct reads.")

    monkeypatch.setattr(h5py.File, "__init__", unexpected_open)
    with pytest.raises(ValueError, match="Missing magnetic dataset 'bx' in snapshot_fields"):
        magnetic_density(cube, 1, magnetic_datasets=("bx", "by", "bz"), snapshot_fields={})
