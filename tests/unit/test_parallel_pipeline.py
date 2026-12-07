import pickle
import subprocess
import sys

import h5py
import numpy as np
import pytest

from corefinder.pipeline import _validate, run_pipeline


def _write_series(directory, numbers, *, broken_snapshot=None):
    directory.mkdir()
    for index, number in enumerate(numbers):
        density = np.zeros((9, 8, 7), dtype=np.float32)
        density[(8 + index) % 9, 1, 1] = 1.5 if index == 0 else 3
        density[5, 2, 4] = 1.25
        if index > 0:
            density[5, 5, 1] = 3
        vx = np.ones_like(density)
        vx[:, 5, :] = 0
        zero = np.zeros_like(density)

        with h5py.File(directory / f"hdfaa.{number:03d}", "w") as source:
            if number == broken_snapshot:
                # The HDF5 metadata can be read successfully. Loading density
                # inside the worker fails because its external data is absent.
                source.create_dataset(
                    "gas_density", shape=density.shape, dtype=density.dtype,
                    external=[(str(directory / "missing-density.raw"), 0, density.nbytes)],
                )
            else:
                source["gas_density"] = density
            source["i_velocity"] = vx
            source["j_velocity"] = zero
            source["k_velocity"] = zero
            source["time"] = [float(index)]


def _config(sources, output, **changes):
    return {
        "snapshots": str(sources / "hdfaa.*"),
        "output": str(output),
        "axis_order": "xyz",
        "pixel_size": 1,
        "density_threshold": 1,
        "min_clump_voxels": 1,
        "target_mass": 3,
        "seed": 1234,
        **changes,
    }


def _assert_h5_equal(first, second):
    def compare(left, right):
        assert type(left) is type(right)
        assert set(left.attrs) == set(right.attrs)
        for attribute in left.attrs:
            np.testing.assert_array_equal(left.attrs[attribute], right.attrs[attribute])
        if isinstance(left, h5py.Dataset):
            assert left.dtype == right.dtype
            assert left.shape == right.shape
            np.testing.assert_array_equal(left[()], right[()])
        else:
            assert set(left) == set(right)
            for key in left:
                compare(left[key], right[key])

    with h5py.File(first, "r") as serial, h5py.File(second, "r") as parallel:
        compare(serial, parallel)


@pytest.mark.parametrize(("entrypoint", "worker_flags"), [
    (("corefinder.pipeline", "run"), ()),
    (("corefinder.pipeline", "run"), ("--workers", "2")),
    (("examples.run_corefinder",), ("--workers", "2")),
], ids=["package-default", "package-override", "example-override"])
def test_spawn_cli_workers_match_serial_pipeline_outputs(tmp_path, entrypoint, worker_flags):
    sources = tmp_path / "sources"
    _write_series(sources, (0, 2, 3, 6, 10))
    serial = run_pipeline(_config(sources, tmp_path / "serial", workers=1))
    parallel = tmp_path / "parallel"
    config_path = tmp_path / "run.toml"
    assert _validate(_config(sources, parallel))["workers"] == 4
    config = '''
[io-control]
snapshots = "sources/hdfaa.*"
output = "parallel"
seed = 1234

[input-hdf5-array]
axis_order = "xyz"

[physics-info]
pixel_size = 1

[finder-criteria]
density_threshold = 1
min_clump_voxels = 1
target_mass = 3

[output]
type = "core"

[compute]
'''
    if worker_flags:
        config += 'workers = 1\n'
    config_path.write_text(config)

    result = subprocess.run(
        [sys.executable, "-B", "-m", *entrypoint,
         "--config", str(config_path), *worker_flags],
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    serial_files = {path.name for path in serial.iterdir()}
    parallel_files = {path.name for path in parallel.iterdir()}
    assert parallel_files == serial_files
    assert {"components.h5", "overlap_ratio.h5", "evolution_track_info.pickle"} <= parallel_files
    assert any(name.startswith("prev_core_") for name in parallel_files)
    assert all(path.is_file() for path in parallel.iterdir())
    assert not list(tmp_path.glob(".corefinder-*"))

    for name in ("components.h5", "overlap_ratio.h5"):
        _assert_h5_equal(serial / name, parallel / name)
    for name in parallel_files - {"components.h5", "overlap_ratio.h5"}:
        assert (parallel / name).read_bytes() == (serial / name).read_bytes()
    with h5py.File(parallel / "overlap_ratio.h5", "r") as ratios:
        assert set(ratios) == {"000_to_002", "002_to_003", "003_to_006", "006_to_010"}
        assert all(ratios[pair]["ratios"][:]["linked"].any()
                   for pair in ("002_to_003", "003_to_006", "006_to_010"))


def test_worker_failure_keeps_extracted_objects_without_evolution_history(tmp_path):
    sources = tmp_path / "sources"
    _write_series(sources, (0, 1, 2, 3), broken_snapshot=3)
    old = tmp_path / "existing"
    old.mkdir()
    sentinel = old / "complete.txt"
    sentinel.write_bytes(b"unchanged output")
    output = tmp_path / "failed"

    with pytest.raises((OSError, RuntimeError), match="external raw data file|[Ss]napshot"):
        run_pipeline(_config(sources, output, workers=2, output_kind="both"))

    assert list(output.glob("core_snap*.pickle"))
    assert not (output / "evolution_track_info.pickle").exists()
    assert not (output / ".corefinder-running").exists()
    assert not list(output.glob(".frames-*"))
    assert not list(tmp_path.glob(".corefinder-*"))
    assert sentinel.read_bytes() == b"unchanged output"


def test_more_workers_than_empty_frames_keeps_only_published_outputs(tmp_path):
    sources = tmp_path / "sources"
    _write_series(sources, (0, 4))
    output = run_pipeline(_config(sources, tmp_path / "empty", workers=4, density_threshold=10, debug=True))

    assert {path.name for path in output.iterdir()} == {
        "components.h5", "overlap_ratio.h5", "evolution_track_info.pickle", "debug",
    }
    debug_files = sorted((output / "debug").iterdir())
    assert [path.name for path in debug_files] == ["labels_snap000.npy", "labels_snap004.npy"]
    for path in debug_files:
        assert not np.load(path, allow_pickle=False).any()
    with h5py.File(output / "components.h5", "r") as catalogue:
        assert set(catalogue) == {"0", "4"}
        assert all(frame["component_id"].size == 0 for frame in catalogue.values())
    with h5py.File(output / "overlap_ratio.h5", "r") as ratios:
        assert set(ratios) == {"000_to_004"}
        assert ratios["000_to_004"]["ratios"].size == 0
    with (output / "evolution_track_info.pickle").open("rb") as stream:
        assert pickle.load(stream) == {}
    assert not list(tmp_path.glob(".corefinder-*"))
