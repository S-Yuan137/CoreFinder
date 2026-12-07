from collections import Counter

import pytest

from corefinder.core_track import TrackGraph, branches_heads, plot_colorful_tracks


def _diamond_series(diamonds):
    """Build a DAG whose number of complete paths grows as 2**diamonds."""
    graph = TrackGraph()
    edges = set()
    for step in range(diamonds):
        start, fork, end = 2 * step, 2 * step + 1, 2 * step + 2
        graph.add_overlaps(start, fork, {1: ([1, 2], [1, 1], [1, 1])}, 0.1)
        graph.add_overlaps(fork, end, {1: ([1], [1], [1]), 2: ([1], [1], [1])}, 0.1)
        edges.update(((start, 1), (fork, branch)) for branch in (1, 2))
        edges.update(((fork, branch), (end, 1)) for branch in (1, 2))
    return graph, edges


def _edges(branches):
    return Counter(link for paths in branches.values() for path in paths for link in zip(path, path[1:]))


def test_large_graph_exports_exact_links_and_heads(caplog):
    graph, expected = _diamond_series(60)
    graph.add_snapshot(5, [20])
    clusters, branches = graph.get_clusters_branches(max_paths=1000)
    assert "Writing chains of causal links" in caplog.text
    assert _edges(branches) == Counter(expected)
    assert all(len(chain) == 3 for chain in branches["branches_in_cluster0"])
    assert clusters["cluster1"] == [(5, 20)]
    assert branches["branches_in_cluster1"] == [[(5, 20)]]
    assert branches_heads(branches, min_frames=2) == [(0, 1)]
    assert branches_heads(branches, min_frames=1) == [(0, 1), (5, 20)]


def test_chain_projection_preserves_the_same_consecutive_selected_states():
    graph, _ = _diamond_series(5)
    selected = {(0, 1), (2, 1), (3, 2), (7, 1), (7, 2), (10, 1)}
    clusters, complete = graph.get_clusters_branches(selected)
    assert graph.get_clusters_branches(selected, max_paths=32) == (clusters, complete)
    reduced_clusters, chains = graph.get_clusters_branches(selected, max_paths=15)
    assert reduced_clusters == clusters
    assert _edges(chains) == Counter(_edges(complete).keys())
    assert ((2, 1), (7, 1)) in _edges(chains)
    assert ((3, 2), (7, 1)) in _edges(chains)
    assert branches_heads(chains) == branches_heads(complete)


def test_segments_plot_all_links_and_progenitor_transition():
    figure = pytest.importorskip("matplotlib.figure")
    graph, forward = _diamond_series(4)
    _, branches = graph.get_clusters_branches(max_paths=3)
    seed = 7
    head = (seed, 0, 1)
    progenitor = (seed, -1, -1, 0)
    tracks = {
        group: [([progenitor] if (seed, *path[0]) == head else []) + [(seed, *node) for node in path]
                for path in paths]
        for group, paths in branches.items()
    }
    nodes = {node for paths in tracks.values() for path in paths for node in path}
    x = {node: node[1] for node in nodes}
    y = {node: node[2] for node in nodes}
    artists = plot_colorful_tracks(figure.Figure().subplots(), tracks, x, y)
    assert len(artists.lines.get_segments()) == len(forward)
    assert len(artists.transitions.get_segments()) == 1
    assert len(artists.points.get_offsets()) == len(nodes)


def test_invalid_path_limit_is_rejected():
    with pytest.raises(ValueError, match="max_paths"):
        TrackGraph().get_clusters_branches(max_paths=0)
