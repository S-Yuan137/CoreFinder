import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure

from corefinder.core_track import plot_colorful_tracks


def test_plot_deduplicates_shared_links_and_keeps_split_merge_and_singletons():
    progenitor, head = (1234, 41, -1, 42), (1234, 42, 1)
    branch1, branch2 = (1234, 43, 1), (1234, 43, 2)
    merged, last = (1234, 44, 3), (1234, 45, 3)
    isolated = (1234, 44, 4)
    path1 = [progenitor, head, branch1, merged, last]
    path2 = [progenitor, head, branch2, merged, last]
    tracks = {"first": [path1, path2, [isolated]], "second": [path1]}
    nodes = [progenitor, head, branch1, branch2, merged, last, isolated]
    x = {node: i + 1 for i, node in enumerate(nodes)}
    y = {node: 2 * i + 1 for i, node in enumerate(nodes)}
    color = {node: node[1] for node in nodes}
    norm = Normalize(40, 46)
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.set_xscale("log")

    artists = plot_colorful_tracks(ax, tracks, x, y, color, norm=norm)

    def segment(a, b):
        return ((x[a], y[a]), (x[b], y[b]))

    halves = np.asarray(artists.lines.get_segments())
    links = np.stack((halves[::2, 0], halves[1::2, 1]), axis=1)
    assert {tuple(map(tuple, edge)) for edge in links} == {
        segment(head, branch1), segment(head, branch2),
        segment(branch1, merged), segment(branch2, merged), segment(merged, last),
    }
    assert len(halves) == 10
    np.testing.assert_equal(halves[::2, 1], links.mean(axis=1))
    np.testing.assert_equal(halves[1::2, 0], links.mean(axis=1))
    np.testing.assert_equal(artists.transitions.get_segments(), [[(1, 1), (1.5, 2)], [(1.5, 2), (2, 3)]])
    np.testing.assert_equal(artists.transitions.get_array(), [41, 42])
    assert len(artists.points.get_offsets()) == len(nodes)
    assert all(artist.norm is norm for artist in artists)
    assert ax.get_xscale() == "log"
    figure.colorbar(artists.mappable, ax=ax)
    canvas.draw()


def test_plot_filter_removes_incident_links_without_bridging_a_gap():
    tracks = {"group": [["a", "b", "c", "d", "e", "f"]]}
    x = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6}
    y = {"a": 2, "b": 3, "c": 4, "e": 6, "f": 7}
    ax = Figure().subplots()

    artists = plot_colorful_tracks(ax, tracks, x, y, excluded={"b": True})

    np.testing.assert_equal(artists.lines.get_segments(), [[(5, 6), (6, 7)]])
    assert artists.transitions is None
    assert artists.mappable is None
    np.testing.assert_equal(artists.points.get_offsets(), [(1, 2), (3, 4), (5, 6), (6, 7)])


def test_plot_log_colors_and_custom_transition_style_without_markers():
    tracks = {"group": [["a", "b", "c"]]}
    x = {"a": 1, "b": 2, "c": 3}
    y = {"a": 2, "b": 1, "c": 4}
    colors = {"a": 1, "b": 4, "c": 0}
    ax = Figure().subplots()

    artists = plot_colorful_tracks(
        ax, tracks, x, y, colors, clims=(1, 16), color_scale="log2",
        show_points=False, is_transition=lambda a, b: a == "a",
        transition_kwargs={"linewidths": 4},
    )

    assert isinstance(artists.mappable.norm, LogNorm)
    assert artists.mappable.get_clim() == (1, 16)
    assert artists.mappable.norm(4) == pytest.approx(0.5)
    assert artists.lines is None
    assert artists.points is None
    np.testing.assert_equal(artists.transitions.get_segments(), [[(1, 2), (1.5, 1.5)], [(1.5, 1.5), (2, 1)]])
    np.testing.assert_equal(artists.transitions.get_array(), [1, 4])
    np.testing.assert_equal(artists.transitions.get_linewidths(), [4])
    with pytest.raises(ValueError, match="Specify either norm or clims"):
        plot_colorful_tracks(ax, tracks, x, y, colors, clims=(1, 16), norm=Normalize())
