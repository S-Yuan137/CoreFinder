import pickle

import numpy as np
import pytest

from corefinder import OverLap, SimCube, get_clusters_branches


def test_tracks_from_in_memory_or_pickled_overlap(tmp_path):
    first = np.zeros((2, 2, 2), dtype=np.uint16)
    second = np.zeros_like(first)
    first.flat[:3] = 1
    second.flat[:3] = [2, 2, 3]
    overlap = SimCube.get_spatial_overlap(first, second)
    path = tmp_path / "overlap.pickle"
    with path.open("wb") as file:
        pickle.dump(overlap, file)

    expected = (
        {"cluster0": [(10, 1), (11, 2), (11, 3)]},
        {"branches_in_cluster0": [[(10, 1), (11, 2)], [(10, 1), (11, 3)]]},
    )
    assert get_clusters_branches([OverLap(10, path)]) == expected
    assert get_clusters_branches([OverLap(10, overlap=overlap)]) == expected


def test_filter_overlap_preserves_the_original_ratios():
    overlaps = {
        1: (
            np.array([0, 2, 3, 4]),
            np.array([0.95, 0.005, 0.04, 0.005]),
            np.array([0.1, 0.02, 0.005, 0.005]),
        ),
    }
    overlap = OverLap(10, overlap=overlaps)
    overlap.filter_overlap()

    next_ids, ratio_1, ratio_2 = overlap.overlap[1]
    np.testing.assert_array_equal(next_ids, [0, 2, 3])
    np.testing.assert_array_equal(ratio_1, [0.95, 0, 0.04])
    np.testing.assert_array_equal(ratio_2, [0.1, 0.02, 0])
    np.testing.assert_array_equal(overlap.load_overlap()[1][1], [0.95, 0.005, 0.04, 0.005])
    np.testing.assert_array_equal(overlaps[1][2], [0.1, 0.02, 0.005, 0.005])
    assert overlap.get_next_core() == {1: (0,)}


def test_overlap_accepts_exactly_one_source(tmp_path):
    assert OverLap(10, overlap={}).overlap == {}
    with pytest.raises(ValueError, match="either files_path or overlap"):
        OverLap(10)
    with pytest.raises(ValueError, match="either files_path or overlap"):
        OverLap(10, tmp_path / "unused.pickle", overlap={})
