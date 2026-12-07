import pickle
import subprocess
import sys

import h5py
import numpy as np
import pytest

from corefinder import CoreCube, MaskCube
from corefinder.components import read_components
from examples.paper_replay import assemble_paper_tracks, run_paper


def _write_archive(root, *, seed=1234):
    root.mkdir()
    branch_path = root / "branches.pickle"
    with branch_path.open("wb") as stream:
        pickle.dump({"branches_in_cluster0": [[(5, 2), (6, 3.0)]]}, stream)
    list_path = root / "filenames.txt"
    list_path.write_text("prev_core_snap004_id-02_from_snap005id002.pickle\n")
    overlaps = root / "overlaps"
    overlaps.mkdir()
    overlap_path = overlaps / "core_overlap_005to006.pickle"
    with overlap_path.open("wb") as stream:
        pickle.dump({
            2.0: (np.array([0.0, 3.0, 4.0]), np.array([0.25, 0.03, 0.72]), np.array([0.01, 0.02, 1.0]))
        }, stream)
    return {"seed": seed, "branches": branch_path, "file_list": list_path, "overlaps": overlaps}


def _core(label, snapshot, refpoint):
    shape = (2, 1, 1)
    return CoreCube(
        np.ones(shape), {}, None, {-2: np.ones(shape, dtype=bool)}, {-2: refpoint},
        internal_id=label, snapshot=snapshot, phyinfo={"pixel_size": 1},
        file_load_path=f"snapshot_{snapshot}.h5", original_shape=(6, 3, 2),
    )


def test_paper_pipeline_replays_archived_ratios_and_components(tmp_path):
    archive = tmp_path / "archive"
    inputs = _write_archive(archive)
    cores, ancestors, clumps = (archive / name for name in ("cores", "ancestors", "clumps"))
    for path in (cores, ancestors, clumps):
        path.mkdir()
    first = cores / "core_snap005id002.pickle"
    second = cores / "core_snap006id003.pickle"
    ancestor = ancestors / "prev_core_snap004_id-02_from_snap005id002.pickle"
    clump = clumps / "clump_core_snap005_id002.pickle"
    _core(2, 5, (5, 0, 0)).dump(first)
    _core(3, 6, (0, 0, 0)).dump(second)
    _core(-2, 4, (4, 0, 0)).dump(ancestor)
    MaskCube(
        np.ones((1, 1, 1)), None, {1: np.ones((1, 1, 1), dtype=bool)}, {1: (0, 0, 0)},
        internal_id=2, snapshot=5, file_load_path="snapshot_5.h5", original_shape=(6, 3, 2),
    ).dump(clump)
    inputs.update(core_dir=cores, ancestor_dir=ancestors, clump_dir=clumps)
    config_path = tmp_path / "config.toml"
    archive_paths = "\n".join(
        f'{name} = "{path.relative_to(tmp_path).as_posix()}"'
        for name, path in inputs.items()
        if name != "seed"
    )
    config_path.write_text(
        '[io-control]\noutput = "run"\n[output]\ntype = "core_and_clump"\n'
        '[[io-control.paper_inputs]]\nseed = 1234\n'
        + archive_paths + "\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "examples.paper_replay", "--config", str(config_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    output = tmp_path / "run"

    expected = {(1234, "branches_in_cluster0"): [[(1234, 4, -2, 5), (1234, 5, 2), (1234, 6, 3.0)]]}
    assert (output / "evolution_track_info.pickle").read_bytes() == pickle.dumps(expected)
    for source in (first, second, ancestor):
        assert (output / "1234-corecubes" / source.name).read_bytes() == source.read_bytes()
    assert (output / "1234-clumps" / clump.name).read_bytes() == clump.read_bytes()

    with h5py.File(output / "overlap_ratio.h5") as file:
        pair = file["1234/005_to_006"]
        rows = pair["ratios"][:]
        assert file.attrs["provenance"] == "archived_1123_overlaps"
        assert not pair.attrs["counts_available"]
        assert file["1234"].attrs["linked_edges_without_ratio_rows"] == 0
        np.testing.assert_array_equal(rows["source_id"], [2, 2, 2])
        np.testing.assert_array_equal(rows["target_id"], [0, 3, 4])
        np.testing.assert_array_equal(rows["source_ratio"], [0.25, 0.03, 0.72])
        np.testing.assert_array_equal(rows["target_ratio"], [0.01, 0.02, 1.0])
        np.testing.assert_array_equal(rows["linked"], [False, True, False])
        for field in ("intersection", "source_size", "target_size"):
            assert np.all(rows[field] == pair.attrs["missing_count_value"])

    with h5py.File(output / "components.h5") as file:
        assert not file.attrs["catalogue_complete"]
        assert file["1234"].attrs["tracked_positive_count"] == 2
        assert file["1234"].attrs["tracked_positive_without_catalogue"] == 0
        group = file["1234/5"]
        (component,) = read_components(group)
        np.testing.assert_array_equal(component.voxel_indices, [0, 30])
        assert (component.refpoint, component.voxel_count, component.mass) == ((5, 0, 0), 2, 2.0)
        assert component.status == "archived_core"
        assert group["in_multi_frame_track"][0]


def test_paper_metadata_replay_needs_no_object_archives(tmp_path):
    inputs = [_write_archive(tmp_path / str(seed), seed=seed) for seed in (7028, 1234)]
    output = run_paper({"output": tmp_path / "run", "paper_inputs": inputs})

    assert sorted(path.name for path in output.iterdir()) == [
        "components.h5", "evolution_track_info.pickle", "overlap_ratio.h5",
    ]
    with h5py.File(output / "components.h5") as file:
        assert sorted(file) == ["1234", "7028"]
        for group in file.values():
            assert not group.attrs["archive_provided"]
            assert group.attrs["tracked_positive_without_catalogue"] == 2
            assert not list(group)


def test_paper_replay_requires_an_overlap_archive(tmp_path):
    inputs = _write_archive(tmp_path / "archive")
    inputs["overlaps"] = tmp_path / "missing"
    output = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="overlaps"):
        run_paper({"output": output, "paper_inputs": [inputs]})
    assert not output.exists()


def test_paper_replay_combines_exact_heads_and_keeps_unmatched_progenitors(tmp_path):
    branch_file = tmp_path / "branch.pickle"
    with branch_file.open("wb") as file:
        pickle.dump({"branches_in_cluster0": [[(5, 2), (6, 6.0)], [(5, 2), (7, 9.0)]]}, file)
    filename_list = tmp_path / "files.txt"
    filename_list.write_text(
        "core_snap005id002.pickle\n"
        "prev_core_snap001_id-02_from_snap005id002.pickle\n"
        "prev_core_snap003_id-02_from_snap005id002.pickle\n"
        "prev_core_snap002_id-04_from_snap004id004.pickle\n"
        "prev_core_snap002_id-05_from_snap004id005_0727.pickle\n"
    )

    with branch_file.open("rb") as branches, filename_list.open() as filenames:
        result = assemble_paper_tracks(1234, pickle.load(branches), filenames, first_snapshot=2)
    assert result == {
        (1234, "branches_in_cluster0"): [
            [(1234, 3, -2, 5), (1234, 5, 2), (1234, 6, 6.0)],
            [(1234, 3, -2, 5), (1234, 5, 2), (1234, 7, 9.0)],
        ],
        (1234, (4, 4)): [[(1234, 2, -4, 4), (1234, 4, 4)]],
    }
    assert type(result[(1234, "branches_in_cluster0")][0][-1][-1]) is float
