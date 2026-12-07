import pickle
import subprocess
import sys

import h5py
import numpy as np
import pytest

from corefinder import CoreCube, MaskCube, pipeline
from corefinder.components import read_components
from corefinder.pipeline import Snapshot, _steps, _validate, load_config, run_pipeline


def _write_series(directory, storage_axes=(0, 1, 2)):
    positives = [
        [(7, 1, 1, 1.5)],
        [(0, 1, 1, 3), (4, 5, 1, 3)],
        [(2, 1, 1, 3), (5, 5, 1, 1.5)],
    ]
    for snap, cells in enumerate(positives):
        density = np.zeros((9, 8, 7), np.float32)
        velocity = np.zeros_like(density)
        for x, y, z, value in cells:
            density[x, y, z] = value
        if snap == 1:
            velocity[0, 1, 1] = 2
        if snap == 0:
            velocity[0, 1, 1] = 4
        with h5py.File(directory / f"hdfaa.{snap:03d}", "w") as h5:
            h5["gas_density"] = density.transpose(storage_axes)
            h5["i_velocity"] = velocity.transpose(storage_axes)
            zero = np.zeros_like(density).transpose(storage_axes)
            h5["j_velocity"] = zero
            h5["k_velocity"] = zero
            h5["time"] = [float(snap)]


def _config(root, **changes):
    return {
        "snapshots": str(root / "hdfaa.*"), "output": root / "result",
        "seed": 1234, "pixel_size": 1, "density_threshold": 1, "target_mass": 3, "min_clump_voxels": 1,
        **changes,
    }


@pytest.mark.parametrize("output_kind", ["core", "clump", "both"])
@pytest.mark.parametrize("overlap_kind", ["core", "clump"])
def test_series_outputs_catalogue_exact_overlaps_and_current_velocity(tmp_path, output_kind, overlap_kind):
    _write_series(tmp_path)
    output = run_pipeline(_config(tmp_path, output_kind=output_kind, overlap_kind=overlap_kind))
    object_kind = "clump" if output_kind == "clump" else "core"
    object_class = MaskCube if object_kind == "clump" else CoreCube
    with (output / "evolution_track_info.pickle").open("rb") as stream:
        history = pickle.load(stream)
    branches = [branch for group in history.values() for branch in group]
    assert [(1234, 0, -1, 1), (1234, 1, 1), (1234, 2, 1)] in branches
    assert [(1234, 1, 2)] in branches
    assert not list(output.glob(f"prev_{object_kind}_*id-02*"))
    with (output / f"prev_{object_kind}_snap000_id-01_from_snap001id001.pickle").open("rb") as stream:
        previous = pickle.load(stream)
    threshold = 1 if object_kind == "clump" else -3
    assert type(previous) is object_class
    assert previous.refpoints[threshold] == (7, 1, 1)
    assert previous.data(threshold).sum() == 1.5
    assert previous.phyinfo["head_node"] == (1, 1)

    assert bool(list(output.glob("core_snap*.pickle"))) == (output_kind != "clump")
    assert bool(list(output.glob("clump_snap*.pickle"))) == (output_kind != "core")
    assert not (output / "debug").exists()
    with h5py.File(output / "components.h5", "r") as h5:
        assert sorted(h5) == ["0", "1", "2"]
        assert [len(read_components(h5[str(snap)])) for snap in range(3)] == [1, 2, 2]
        assert h5["0"]["in_multi_frame_track"][:].tolist() == [False]
        if object_kind == "core":
            assert h5["2"]["status"].asstr()[:].tolist() == ["core_found", "insufficient_mass"]
    with h5py.File(output / "overlap_ratio.h5", "r") as h5:
        assert h5.attrs["overlap_kind"] == overlap_kind
        ratios = h5["001_to_002"]["ratios"][:]
        row = ratios[ratios["linked"]][0]
        assert (row["source_id"], row["target_id"], row["intersection"]) == (1, 1, 1)
        assert (row["source_ratio"], row["target_ratio"]) == (1, 1)


@pytest.mark.parametrize("debug_flags", [(), ("--debug-level", "0")], ids=["toml-debug", "cli-disable-debug"])
def test_cli_grouped_config_relative_paths_and_overrides(tmp_path, debug_flags):
    _write_series(tmp_path, storage_axes=(2, 1, 0))
    path = tmp_path / "run.toml"
    path.write_text('''
[io-control]
snapshots = { 0 = "hdfaa.000", 1 = "hdfaa.001", 2 = "hdfaa.002" }
output = "result"
seed = 1234

[input-hdf5-array]
axis_order = "xyz"
time_dataset = ""

[physics-info]
pixel_size = 1
length_unit = "AU"
time_unit = "yr"
density_unit = "g/cm^3"

[finder-criteria]
density_threshold = 1
target_mass = 3
min_clump_voxels = 1
snapshot_interval = 1

[backward-tracing]
single_head = true
gaussian_sigma = 0
tracers_per_cell = 1
interpolate_velocity = false

[forward-tracing]
overlap_core_threshold = 0.25

[compute]
workers = 1
debug_level = 1
''')
    result = subprocess.run([sys.executable, "-m", "corefinder.pipeline", "run", "--config", str(path),
                             "--axis-order", "zyx", "--component-storage", "less_data", *debug_flags],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with h5py.File(tmp_path / "result" / "components.h5", "r") as h5:
        group = h5["0"]
        assert "voxel_indices" not in group
        with h5py.File(tmp_path / "hdfaa.000", "r") as source:
            (component,) = read_components(group, density=source["gas_density"])
        assert component.voxel_indices.tolist() == [np.ravel_multi_index((7, 1, 1), (9, 8, 7))]
    previous = tmp_path / "result" / "prev_core_snap000_id-01_from_snap001id001.pickle"
    with previous.open("rb") as stream:
        core = pickle.load(stream)
    assert core.original_shape == (9, 8, 7)
    assert core.phyinfo["axis_order"] == "zyx"
    assert core.phyinfo["time"] is None
    assert core.phyinfo["length_unit"] == "AU"
    assert core.phyinfo["time_unit"] == "yr"
    assert core.phyinfo["value_unit"] == "g/cm^3"
    assert core.masks[-3].shape == (1, 1, 1)
    assert core.masks[-3].sum() == 1
    assert core.refpoints[-3] == (7, 1, 1)
    assert (tmp_path / "result" / "prev_core_snap000_id-02_from_snap001id002.pickle").is_file()
    with h5py.File(tmp_path / "result" / "overlap_ratio.h5", "r") as h5:
        assert h5.attrs["overlap_kind"] == "core"
        assert h5.attrs["overlap_threshold"] == 0.25
    debug = tmp_path / "result" / "debug"
    if debug_flags:
        assert not debug.exists()
    else:
        labels = np.load(debug / "labels_snap000.npy", allow_pickle=False)
        assert labels.shape == (9, 8, 7)
        assert labels[7, 1, 1] > 0


@pytest.mark.parametrize("contents, invalid", [
    ('[compute]\naxis_order = "xyz"\n', "axis_order"),
    ("[runtime]\nworkers = 1\n", "runtime"),
    ("[compute]\ndebug_level = true\n", "debug_level"),
    ("[compute]\ndebug_level = 2\n", "debug_level"),
    ("[forward-tracing]\ntime_step = 4.0\n", "time_step"),
    ("[backward-tracing]\nenlarge_region = 0\n", "enlarge_region"),
    ("[overlap-ratio]\nthreshold = 0.25\n", "overlap-ratio"),
    ("[forward-tracing.overlap_core]\nmode = 0.25\n", r"forward-tracing\.overlap_core.*mode"),
    ("[forward-tracing]\noverlap_core_threshold = 0.25\n[forward-tracing.overlap_core]\nthreshold = 0.2\n", "only once"),
    ('[compute]\noutput_kind = "core"\n', "output_kind"),
    ('[output]\ntype = "both"\n', r"\[output\] type"),
])
def test_grouped_config_rejects_misplaced_or_invalid_options(tmp_path, contents, invalid):
    path = tmp_path / "run.toml"
    path.write_text(contents)
    with pytest.raises(ValueError, match=invalid):
        load_config(path)


@pytest.mark.parametrize("contents", [
    "[forward-tracing]\noverlap_core_threshold = 0.25\noverlap_clump_threshold = 0.35\n",
    "[forward-tracing.overlap_core]\nthreshold = 0.25\n[forward-tracing.overlap_clump]\nthreshold = 0.35\n",
])
def test_forward_overlap_thresholds_load_from_either_config_syntax(tmp_path, contents):
    path = tmp_path / "run.toml"
    path.write_text(contents)
    assert load_config(path) == {"overlap_core_threshold": 0.25, "overlap_clump_threshold": 0.35}


@pytest.mark.parametrize("kind, overlap_kind", [("core", "core"), ("clump", "clump"), ("core_and_clump", None)])
def test_output_type_uses_default_finder_criteria(tmp_path, kind, overlap_kind):
    path = tmp_path / "run.toml"
    path.write_text(f'[io-control]\nsnapshots = "hdfaa.*"\noutput = "result"\n[output]\ntype = "{kind}"\n')
    options = _validate(load_config(path))
    assert options["output_kind"] == kind
    assert options["overlap_kind"] == overlap_kind
    assert options["density_threshold"] == 530.48151
    assert options["target_mass"] == 2.0
    assert options["mass_tolerance"] == 0.05
    assert options["overlap_threshold"] == 0.1


@pytest.mark.parametrize(("option", "value"), [
    ("magnetic_datasets", ["bx", "by"]),
    ("magnetic_datasets", ["bx", "by", ""]),
    ("extra_datasets", ["grav_pot", 1]),
    ("extra_datasets", {"Vx": "different_velocity"}),
    ("extra_datasets", ["density"]),
    ("core_has_extra_datasets", 1),
    ("clump_has_extra_datasets", "false"),
])
def test_invalid_field_storage_options(tmp_path, option, value):
    with pytest.raises(ValueError, match=option):
        _validate(_config(tmp_path, **{option: value}))


def test_toml_snapshot_range_is_inclusive_and_skips_unselected_files(tmp_path):
    _write_series(tmp_path)
    (tmp_path / "hdfaa.002").rename(tmp_path / "hdfaa.003")
    # Both files match the glob. The pipeline must exclude them before opening HDF5.
    (tmp_path / "hdfaa.000").write_bytes(b"excluded snapshot")
    (tmp_path / "hdfaa.004").write_bytes(b"excluded snapshot")
    path = tmp_path / "run.toml"
    path.write_text('''
[io-control]
snapshots = "hdfaa.*"
snapshot_range = [1, 3]
output = "result"

[physics-info]
pixel_size = 1

[finder-criteria]
density_threshold = 1
target_mass = 3

[compute]
workers = 1
''')
    output = run_pipeline(load_config(path))
    with h5py.File(output / "components.h5", "r") as catalogue:
        assert set(catalogue) == {"1", "3"}
    with h5py.File(output / "overlap_ratio.h5", "r") as ratios:
        assert set(ratios) == {"001_to_003"}


@pytest.mark.parametrize("snapshot_range", [[2, 1], [-1, 2], [1], [True, 2]])
def test_invalid_snapshot_range_is_rejected(tmp_path, snapshot_range):
    with pytest.raises(ValueError, match="snapshot_range"):
        _validate(_config(tmp_path, snapshot_range=snapshot_range))


def test_snapshot_range_without_matches_keeps_output_clear(tmp_path):
    _write_series(tmp_path)
    with pytest.raises(FileNotFoundError, match="snapshot_range"):
        run_pipeline(_config(tmp_path, snapshot_range=[4, 6]))
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize(("pattern", "snapshot_range"), [
    ("hdfaa.002", None), ("hdfaa.*", [2, 2]),
], ids=["single-path", "single-frame-range"])
def test_single_snapshot_without_time_produces_standalone_track(tmp_path, pattern, snapshot_range):
    _write_series(tmp_path)
    with h5py.File(tmp_path / "hdfaa.002", "a") as source:
        del source["time"]

    output = run_pipeline(_config(tmp_path, snapshots=tmp_path / pattern, snapshot_range=snapshot_range))
    with h5py.File(output / "components.h5", "r") as catalogue:
        assert set(catalogue) == {"2"}
        assert not catalogue["2"]["in_multi_frame_track"][:].any()
    with h5py.File(output / "overlap_ratio.h5", "r") as ratios:
        assert len(ratios) == 0
    with (output / "evolution_track_info.pickle").open("rb") as stream:
        assert list(pickle.load(stream).values()) == [[[(1234, 2, 1)]]]
    assert (output / "core_snap002id001.pickle").is_file()
    assert not list(output.glob("prev_*"))


def test_failed_run_keeps_output_clear_and_old_name_is_rejected(tmp_path):
    _write_series(tmp_path)
    invalid = _config(tmp_path, component_storage="recompute")
    with pytest.raises(ValueError, match="less_data"):
        run_pipeline(invalid)
    with pytest.raises(ValueError, match="snapshot_interval"):
        run_pipeline(_config(tmp_path, time_dataset=None))
    with pytest.raises(ValueError, match="axis_order"):
        run_pipeline(_config(tmp_path, axis_order="xyx"))
    assert not (tmp_path / "result").exists()


def test_forward_files_visible_before_backward_tracing(tmp_path, monkeypatch, caplog):
    _write_series(tmp_path)
    finish = pipeline._finish_series

    def inspect_forward(config, output, snapshots, steps, graphs, selected):
        assert output == tmp_path / "result"
        assert (output / ".corefinder-running").is_file()
        assert (output / "cores" / "core_snap001id001.pickle").is_file()
        assert (output / "clumps" / "clump_snap001id001.pickle").is_file()
        assert not (output / "cores" / "evolution_track_info.pickle").exists()
        with h5py.File(output / "components.h5", "r") as catalogue:
            assert set(catalogue) == {"0", "1", "2"}
        for directory in ("cores", "clumps"):
            with h5py.File(output / directory / "overlap_ratio.h5", "r") as ratios:
                assert set(ratios) == {"000_to_001", "001_to_002"}
        finish(config, output, snapshots, steps, graphs, selected)

    monkeypatch.setattr(pipeline, "_finish_series", inspect_forward)
    with caplog.at_level("INFO", logger=pipeline.__name__):
        result = run_pipeline(_config(tmp_path, output_kind="core_and_clump", workers=1))
    assert "Extracted snapshot 002 (3/3)" in caplog.text
    assert "Assembling clump evolution" in caplog.text
    assert not (result / ".corefinder-running").exists()
    assert (result / "cores" / "evolution_track_info.pickle").is_file()
    assert (result / "clumps" / "evolution_track_info.pickle").is_file()


def test_forward_and_backward_tracing_use_unequal_hdf5_times(tmp_path):
    shape = (9, 5, 4)
    vx = np.full(shape, 4, dtype=np.float32)
    zeros = np.zeros(shape, dtype=np.float32)
    for snap, time, x, value in ((4, 10.0, 7, 1.5), (6, 10.5, 0, 3), (9, 10.75, 1, 3)):
        density = zeros.copy()
        density[x, 2, 2] = value
        with h5py.File(tmp_path / f"hdfaa.{snap:03d}", "w") as source:
            source["gas_density"] = density
            source["i_velocity"] = vx
            source["j_velocity"] = zeros
            source["k_velocity"] = zeros
            source["simulation_time"] = time

    output = run_pipeline(_config(tmp_path, time_dataset="simulation_time", workers=1))
    with (output / "evolution_track_info.pickle").open("rb") as stream:
        assert list(pickle.load(stream).values()) == [[[(1234, 4, -1, 6), (1234, 6, 1), (1234, 9, 1)]]]
    with (output / "prev_core_snap004_id-01_from_snap006id001.pickle").open("rb") as stream:
        previous = pickle.load(stream)
    assert previous.refpoints[-3] == (7, 2, 2)
    assert previous.phyinfo["time"] == 10.0


@pytest.mark.parametrize("override", [{"snapshot_interval": 0.125}, {"time_step": 0.5}])
def test_fixed_interval_and_python_multiplier_scale_by_snapshot_number(tmp_path, override):
    snapshots = [Snapshot(number, tmp_path, time, (9, 5, 4), {})
                 for number, time in ((4, 10.0), (6, 10.5), (9, 10.75))]
    config = _validate(_config(tmp_path, pixel_size=0.25, **override))
    assert _steps(snapshots, config) == {(4, 6): 1.0, (6, 9): 1.5}


@pytest.mark.parametrize("overrides,invalid", [
    ({"snapshot_interval": 0}, "snapshot_interval"),
    ({"snapshot_interval": 1, "time_step": 1}, "snapshot_interval.*time_step"),
    ({"backtrack_tracers_per_cell": 0}, "tracers_per_cell"),
    ({"backtrack_tracers_per_cell": True}, "tracers_per_cell"),
    ({"backtrack_interpolate_velocity": 1}, "interpolate_velocity"),
])
def test_trace_options_reject_ambiguous_or_invalid_values(tmp_path, overrides, invalid):
    with pytest.raises(ValueError, match=invalid):
        _validate(_config(tmp_path, **overrides))


def test_empty_segmentation_has_complete_outputs(tmp_path):
    _write_series(tmp_path)
    output = run_pipeline(_config(tmp_path, density_threshold=10))
    with h5py.File(output / "components.h5", "r") as h5:
        assert all(len(read_components(frame)) == 0 for frame in h5.values())
    with h5py.File(output / "overlap_ratio.h5", "r") as h5:
        assert all(pair["ratios"].size == 0 for pair in h5.values())
    with (output / "evolution_track_info.pickle").open("rb") as stream:
        assert pickle.load(stream) == {}


def test_native_graph_keeps_ids_above_twenty(tmp_path):
    density = np.zeros((9, 9, 9), np.float32)
    density[::3, ::3, ::3] = 3
    for snap in (0, 1):
        with h5py.File(tmp_path / f"hdfaa.{snap:03d}", "w") as h5:
            h5["gas_density"] = density
            for key in ("i_velocity", "j_velocity", "k_velocity"):
                h5[key] = np.zeros_like(density)
            h5["time"] = [float(snap)]
    output = run_pipeline(_config(tmp_path, mass_tolerance=0))
    with h5py.File(output / "overlap_ratio.h5", "r") as h5:
        linked = h5["000_to_001"]["ratios"][:]
        assert linked[linked["linked"]]["source_id"].tolist() == list(range(1, 28))
    with (output / "evolution_track_info.pickle").open("rb") as stream:
        assert len(pickle.load(stream)) == 27
