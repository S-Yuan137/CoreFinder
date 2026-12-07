import numpy as np
import pytest

from corefinder import SimCube
from corefinder import core_finder


def reference_overlap(source, destination):
    result = {}
    for label in np.unique(source):
        if label == 0:
            continue
        source_mask = source == label
        selected = destination[source_mask]
        destinations = np.unique(selected)
        counts = np.array([(selected == other).sum() for other in destinations])
        destination_sizes = np.array([(destination == other).sum() for other in destinations])
        result[label] = (destinations, counts / source_mask.sum(), counts / destination_sizes)
    return result


def assert_overlap_matches_reference(source, destination):
    with np.errstate(invalid="ignore"):
        expected = reference_overlap(source, destination)
    result = SimCube.get_spatial_overlap(source, destination)
    np.testing.assert_array_equal(list(result), list(expected))
    for (actual_tag, overlap), (expected_tag, reference) in zip(result.items(), expected.items()):
        assert type(actual_tag) is type(expected_tag)
        for actual, expected_array in zip(overlap, reference):
            assert actual.dtype == expected_array.dtype
            np.testing.assert_array_equal(actual, expected_array)


@pytest.mark.parametrize("layout", ["c", "fortran", "strided"])
def test_spatial_overlap_matches_reference_for_chunked_views(monkeypatch, layout):
    monkeypatch.setattr(core_finder, "_LABEL_CHUNK_SIZE", 7)
    rng = np.random.default_rng(12)
    source = rng.choice(np.array([-7, 0, 5, 23], dtype=np.int16), size=(5, 7, 9))
    destination = rng.choice(np.array([-2.25, 0, 2.5, 4], dtype=np.float32), size=source.shape)
    if layout == "fortran":
        source = np.asfortranarray(source)
    elif layout == "strided":
        source = source[::-2, 1:7:2, ::-2]
        destination = destination[::2, 1:7:2, ::2]

    assert_overlap_matches_reference(source, destination)


def test_labels_keep_uint64_range_and_float_values(monkeypatch):
    monkeypatch.setattr(core_finder, "_LABEL_CHUNK_SIZE", 2)
    large = 2**64 - 1
    source = np.array([large - 1, large, 0, large, large - 1, 0], dtype=np.uint64).reshape(1, 2, 3)
    destination = np.array([0, 1.5, 1.5, -5, -5, np.inf], dtype=np.float64).reshape(1, 2, 3)
    assert_overlap_matches_reference(source, destination)
    assert_overlap_matches_reference(destination, source)


def test_overlap_counts_full_destination_sizes_and_background():
    source = np.array([3, 3, 3, 0, 0, 0, 0, 0]).reshape(2, 2, 2)
    destination = np.array([0, 4, 4, 4, 0, 0, 5, 4]).reshape(2, 2, 2)
    (labels, ratio1, ratio2) = SimCube.get_spatial_overlap(source, destination)[3]
    np.testing.assert_array_equal(labels, [0, 4])
    np.testing.assert_array_equal(ratio1, [1 / 3, 2 / 3])
    np.testing.assert_array_equal(ratio2, [1 / 3, 1 / 2])


def test_legacy_nan_labels_match_numpy_equality(monkeypatch):
    monkeypatch.setattr(core_finder, "_LABEL_CHUNK_SIZE", 2)
    source = np.array([4, 4, 4, np.nan, np.nan, 0]).reshape(1, 2, 3)
    destination = np.array([np.nan, 2, np.nan, 0, np.nan, 2]).reshape(1, 2, 3)
    assert_overlap_matches_reference(source, destination)


def test_empty_or_background_only_source_has_no_overlaps():
    empty = np.empty((2, 0, 1), dtype=np.uint16)
    background = np.zeros((2, 3, 4), dtype=np.uint16)
    assert SimCube.get_spatial_overlap(empty, empty) == {}
    assert SimCube.get_spatial_overlap(background, background + 1) == {}


def test_spatial_overlap_requires_matching_3d_shapes():
    volume = np.zeros((1, 2, 3))
    with pytest.raises(AssertionError, match="3D"):
        SimCube.get_spatial_overlap(volume[0], volume[0])
    with pytest.raises(AssertionError, match="same shape"):
        SimCube.get_spatial_overlap(volume, volume[:, :, :1])
