import numpy as np
import pytest

from corefinder.core_track import (
    Footprint,
    TrackGraph,
    branches_heads,
    compute_overlap,
    project_clump_branches,
)


def _footprint(label, origin, mask, grid_shape, displacement=(0, 0, 0)):
    coords = (np.argwhere(mask) + origin) % grid_shape
    indices = np.ravel_multi_index(tuple(coords.T), grid_shape).astype(np.uint32)
    return Footprint(label, indices, tuple(origin), mask.shape, displacement)


def test_footprint_from_mask_wraps_without_reordering_indices():
    mask = np.array([[True, False], [True, True]])[:, :, None]
    footprint = Footprint.from_mask(17, mask, (-1, 2, 1), (4, 3, 2))
    assert footprint.component_id == 17
    assert footprint.refpoint == (-1, 2, 1)
    assert footprint.shape == mask.shape
    assert footprint.voxel_indices.dtype == np.uint32
    np.testing.assert_array_equal(footprint.voxel_indices, [23, 5, 1])
    with pytest.raises(ValueError, match="three-dimensional boolean array"):
        Footprint.from_mask(17, mask.astype(int), (-1, 2, 1), (4, 3, 2))


def test_sparse_overlaps_preserve_multiple_memberships_and_background_union():
    shape = (6, 2, 2)
    source = [
        _footprint(21, (5, 0, 0), np.ones((3, 1, 1), bool), shape, (1, 0, 0)),
        Footprint(32, np.array([4, 0, 4]), (0, 0, 0), (2, 1, 1)),
    ]
    destination = [
        _footprint(44, (5, 0, 0), np.ones((3, 1, 1), bool), shape),
        _footprint(30, (1, 0, 0), np.ones((1, 1, 1), bool), shape),
    ]

    rows = compute_overlap(source, destination, shape)
    assert list(rows) == [21, 32]
    np.testing.assert_array_equal(rows[21].target_ids, [0, 30, 44])
    np.testing.assert_array_equal(rows[21].intersections, [1, 1, 2])
    np.testing.assert_array_equal(rows[21].target_sizes, [21, 1, 3])
    assert rows[21].source_size == 3
    np.testing.assert_array_equal(rows[21].source_ratios, [1 / 3, 1 / 3, 2 / 3])
    np.testing.assert_array_equal(rows[21].target_ratios, [1 / 21, 1, 2 / 3])
    np.testing.assert_array_equal(rows[32].target_ids, [30, 44])
    np.testing.assert_array_equal(rows[32].intersections, [1, 2])
    assert rows[32].source_size == 2


def test_large_shape_uses_sparse_indices_and_uint64_wrap():
    shape = (65536, 65536, 2)
    source = Footprint(1, np.array([2**33 - 1], dtype=np.uint64), (65535, 65535, 1), (1, 1, 1), (1, 1, 1))
    destination = Footprint(2, np.array([0], dtype=np.uint64), (0, 0, 0), (1, 1, 1))
    np.testing.assert_array_equal(compute_overlap([source], [destination], shape)[1].target_ids, [2])
    row = compute_overlap([source], [], shape)[1]
    np.testing.assert_array_equal(row.target_ids, [0])
    np.testing.assert_array_equal(row.target_sizes, [2**33])
    np.testing.assert_array_equal(row.intersections, [1])


def test_graph_accepts_large_ids_and_projects_paths_through_clump_only_nodes():
    graph = TrackGraph()
    graph.add_snapshot(9, [21, 52, 89])
    graph.add_snapshot(10, [4])
    graph.add_snapshot(11, [7, 13])
    graph.add_overlaps(
        9, 10,
        {21: (np.array([0, 4]), np.array([0.9, 0.1]), np.array([0.1, 0.4])),
         52: (np.array([4]), np.array([0.1]), np.array([0.1])),
         89: (np.array([4]), np.array([1.0]), np.array([1.0]))},
        0.1, allowed_source={21, 52},
    )
    graph.add_overlaps(
        10, 11,
        {4: (np.array([7, 13]), np.array([0.5, 0.5]), np.array([1.0, 1.0]))},
        0.1, allowed_target={7},
    )

    clusters, branches = graph.get_clusters_branches()
    assert clusters["cluster0"] == [(9, 21), (10, 4), (11, 7)]
    assert branches["branches_in_cluster0"] == [[(9, 21), (10, 4), (11, 7)]]
    assert branches["branches_in_cluster1"] == [[(9, 52)]]
    assert branches["branches_in_cluster2"] == [[(9, 89)]]
    assert branches["branches_in_cluster3"] == [[(11, 13)]]
    selected = {(9, 21), (9, 52), (11, 7)}
    _, projected = graph.get_clusters_branches(selected)
    assert projected == {
        "branches_in_cluster0": [[(9, 21), (11, 7)]],
        "branches_in_cluster1": [[(9, 52)]],
    }
    assert graph.get_heads(selected_nodes=selected) == [(9, 21)]
    assert graph.get_heads(min_frames=1, selected_nodes=selected) == [(9, 21), (9, 52)]


def test_branch_projection_retains_legacy_duplicates_and_filters_interior_heads():
    branches = {"group": [[(1, 2), (2, 3), (3, 4)], [(2, 3), (3, 5)], [(3, 4)]]}
    assert branches_heads(branches) == [(1, 2)]
    chosen = {(2, 3), (3, 4)}
    projected = project_clump_branches(branches, chosen)
    assert projected == {"group": [[(2, 3), (3, 4)], [(2, 3)], [(3, 4)]]}
    assert branches_heads(projected, min_frames=2) == [(2, 3)]
    assert project_clump_branches({"group": [[(1, 2), (2, 3)], [(2, 3)]]}, chosen) == {
        "group": [[(2, 3)], [(2, 3)]]
    }

@pytest.mark.parametrize(
    "grid_shape, displacement, indices, message",
    [
        ((4, 2), (0, 0, 0), [0], "grid_shape"),
        ((4, 0, 2), (0, 0, 0), [0], "grid_shape"),
        ((4, 3, 2), (0, 0.5, 0), [0], "displacement"),
        ((4, 3, 2), (0, 0, 0), [24], "Footprint indices"),
        ((4, 3, 2), (0, 0, 0), [[1, 2]], "Footprint indices"),
    ],
)
def test_overlap_rejects_malformed_grid_or_footprint(grid_shape, displacement, indices, message):
    source = Footprint(1, np.array(indices), (0, 0, 0), (1, 1, 1), displacement)
    with pytest.raises(ValueError, match=message):
        compute_overlap([source], [], grid_shape)


def test_graph_rejects_malformed_arrays_without_committing_partial_edges():
    graph = TrackGraph()
    with pytest.raises(ValueError, match="aligned"):
        graph.add_overlaps(1, 2, {2: ([1, 4], [0.8, 0.2], [1.0, 0.5]), 3: ([2], [], [1.0])}, 0.1)
    assert graph.get_clusters_branches() == ({}, {})
