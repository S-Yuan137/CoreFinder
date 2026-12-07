import pickle
from pathlib import Path

import numpy as np
import pytest

from corefinder import (
    CoreCube,
    CoreTrack,
    OverLap,
    SimCube,
    get_clusters_branches,
    overlaps2tracks,
    tracks_branch,
)
from corefinder.core_track import is_collapse, is_disappearing, is_expand, is_moving


FIXTURES = Path(__file__).resolve().parents[1]
CORE_FILENAME = "core_snap{snap:03d}id{coreID:03d}.pickle"


def test_committed_core_pickle_density_and_velocity():
    track = CoreTrack([(42, 1.0)])
    assert track.get_file_list(FIXTURES, CORE_FILENAME) == [
        str(FIXTURES / "core_snap042id001.pickle")
    ]
    (core,) = track.get_cores(FIXTURES, CORE_FILENAME)

    assert isinstance(core, CoreCube)
    assert (core.snapshot, core.internal_id) == (42, 1)
    assert core.original_shape == (960, 960, 960)
    density = core.data(-2, dataset_name="density", return_data_type="masked")
    vx, roi, mask = core.data(-2, dataset_name="Vx", return_data_type="subcube_roi_mask")
    assert density.shape == vx.shape == roi.shape == mask.shape == (135, 189, 90)
    assert mask.dtype == bool
    assert mask.sum() == 12_099
    assert np.all(roi[mask])
    assert np.count_nonzero(density[~mask]) == 0
    assert density.sum(dtype=np.float64) * core.phyinfo["pixel_size"] ** 3 == pytest.approx(2.0738516)
    assert np.mean(vx[mask]) == pytest.approx(0.11392813)
    assert np.std(vx[mask]) == pytest.approx(0.17487487)


def test_committed_evolution_history_pickle_schema():
    with (FIXTURES / "evolution_history_tracks.pickle").open("rb") as file:
        histories = pickle.load(file)

    assert len(histories) == 105
    sample = histories[(1234, "branches_in_cluster0")][0]
    assert sample[0] == (1234, 11, -3, 46)
    assert sample[-1] == (1234, 70, 3)
    assert histories[(7028, (41, 5))][0][-1] == (7028, 41, 5)
    for (seed, group), branches in histories.items():
        assert isinstance(group, (str, tuple))
        assert branches
        for branch in branches:
            snapshot_ids = [node[1] for node in branch]
            assert snapshot_ids == sorted(set(snapshot_ids))
            for node in branch:
                assert isinstance(node, tuple)
                assert len(node) in (3, 4)
                node_seed, snapshot, core_id = node[:3]
                assert node_seed == seed
                assert int(core_id) == core_id
                if len(node) == 4:
                    head_snapshot = node[3]
                    assert core_id < 0 and head_snapshot > snapshot
                    assert (seed, head_snapshot, -core_id) in branch
                else:
                    assert core_id > 0


def test_coretrack_dump_file_lookup_and_iteration(tmp_path):
    track = CoreTrack([(43, 0), (42, np.int64(1))])
    track.add_core((44, 2))
    file_path = tmp_path / "track.pickle"
    track.dump(file_path)
    with file_path.open("rb") as file:
        restored = pickle.load(file)

    assert isinstance(restored, CoreTrack)
    assert list(restored) == [(42, 1), (43, 0), (44, 2)]
    assert (42, 1) in restored
    assert restored.get_file_list(FIXTURES, CORE_FILENAME) == [
        str(FIXTURES / "core_snap042id001.pickle")
    ]
    with pytest.raises(FileNotFoundError, match="core_snap042id001.pickle"):
        restored.get_cores(tmp_path, CORE_FILENAME)


def test_track_canvases_follow_periodic_rectangular_grid(tmp_path):
    cores = [
        CoreCube(
            np.full((1, 1, 1), density),
            {},
            None,
            {-2: np.ones((1, 1, 1), dtype=bool)},
            {-2: (x, 1, 1)},
            internal_id=1,
            snapshot=snapshot,
            file_load_path=str(tmp_path / f"snapshot_{snapshot}.h5"),
            original_shape=(12, 10, 8),
        )
        for snapshot, x, density in [(42, 11, 2), (43, 0, 3)]
    ]
    track = CoreTrack([(42, 1), (43, 1)])

    moving, refs = track.get_filled_canvas3d_list_float_position(cores, threshold=-2)
    assert refs == [(11, 1, 1), (0, 1, 1)]
    np.testing.assert_array_equal(moving[0], [[[2]]])
    np.testing.assert_array_equal(moving[1], [[[3]]])

    aligned, ref = track.get_filled_canvas3d_list(cores, threshold=-2)
    assert ref == (11, 1, 1)
    np.testing.assert_array_equal(aligned[0], [[[2]], [[0]]])
    np.testing.assert_array_equal(aligned[1], [[[0]], [[3]]])


def test_overlap_graph_merge_and_split():
    first = np.array([1, 1, 2, 2, 6, 6, 0, 0]).reshape(2, 2, 2)
    merged = np.array([3, 3, 3, 3, 7, 7, 0, 0]).reshape(2, 2, 2)
    split = np.array([4, 4, 5, 5, 8, 8, 0, 0]).reshape(2, 2, 2)
    overlaps = [
        OverLap(10, overlap=SimCube.get_spatial_overlap(first, merged)),
        OverLap(11, overlap=SimCube.get_spatial_overlap(merged, split)),
    ]

    merged_cluster = ((10, 1), (10, 2), (11, 3), (12, 4), (12, 5))
    isolated_branch = ((10, 6), (11, 7), (12, 8))
    merged_branches = {
        ((10, start), (11, 3), (12, end)) for start in (1, 2) for end in (4, 5)
    }
    clusters, branches = get_clusters_branches(overlaps)
    assert {tuple(cluster) for cluster in clusters.values()} == {merged_cluster, isolated_branch}
    assert {tuple(path) for cluster in branches.values() for path in cluster} == (
        merged_branches | {isolated_branch}
    )

    assert {tuple(track) for track in overlaps2tracks(overlaps)} == {merged_cluster, isolated_branch}
    assert [tuple(track) for track in overlaps2tracks(overlaps, passing_node=(11, 3))] == [
        merged_cluster
    ]
    selected = tracks_branch(overlaps, passing_node=(11, 3))
    assert {tuple(path) for cluster in selected.values() for path in cluster} == merged_branches


@pytest.mark.parametrize(
    ("classify", "ids", "ratios_1", "ratios_2", "expected"),
    [
        (is_moving, [0, 2], [0.3, 0.7], [0.1, 0.8], 2),
        (is_moving, [0, 2], [0.3, 0.7], [0.1, 0.3], None),
        (is_disappearing, [0, 2], [0.9, 0.1], [0.05, 0.1], 0),
        (is_disappearing, [2], [1], [0.1], None),
        (is_expand, [0, 2], [0.3, 0.7], [0.05, 0.3], 2),
        (is_expand, [0, 2], [0.3, 0.7], [0.05, 0.8], None),
        (is_collapse, [0, 2, 3], [0.3, 0.4, 0.3], [0.05, 0.8, 0.1], 2),
        (is_collapse, [0, 2], [0.3, 0.7], [0.05, 0.8], None),
    ],
)
def test_overlap_event_classifiers(classify, ids, ratios_1, ratios_2, expected):
    overlap = (np.array(ids), np.array(ratios_1), np.array(ratios_2))
    assert classify(overlap) == expected
