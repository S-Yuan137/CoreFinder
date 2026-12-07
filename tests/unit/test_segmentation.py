from itertools import product

import numpy as np
import pytest

from corefinder import SimCube, convert_box_from_downpixel_to_real, uppixel


def simcube(data):
    velocity = np.broadcast_to(np.float32(0), data.shape)
    return SimCube(data, None, (velocity,) * 3)


def components_by_traversal(foreground, periodic):
    remaining = set(map(tuple, np.argwhere(foreground)))
    sizes = foreground.shape
    components = set()
    while remaining:
        first = remaining.pop()
        component = {first}
        pending = [first]
        while pending:
            point = pending.pop()
            for axis, step in product(range(3), (-1, 1)):
                neighbor = list(point)
                neighbor[axis] += step
                if periodic:
                    neighbor[axis] %= sizes[axis]
                neighbor = tuple(neighbor)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    pending.append(neighbor)
        components.add(frozenset(component))
    return components


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("order", ["C", "F"])
def test_periodic_connectivity_on_each_face(axis, order):
    data = np.zeros((5, 6, 7), order=order)
    first, last = [2, 2, 2], [2, 2, 2]
    first[axis], last[axis] = 0, -1
    data[tuple(first)] = data[tuple(last)] = 1
    cube = simcube(data)
    periodic = cube.tag_connected_volume(0, sort_volume=False)
    open_grid = cube.tag_connected_volume(0, periodic=False, sort_volume=False)
    assert periodic[tuple(first)] == periodic[tuple(last)] == 1
    assert set(open_grid[data > 0]) == {1, 2}


@pytest.mark.parametrize("shape", [(1, 5, 6), (4, 3, 7), (5, 5, 5)])
@pytest.mark.parametrize("periodic", [True, False])
def test_segmentation_agrees_with_independent_traversal(shape, periodic):
    rng = np.random.default_rng(883)
    for fraction in (0.1, 0.25, 0.45, 0.95):
        data = (rng.random(shape) < fraction).swapaxes(0, 1)[..., ::-1]
        expected = components_by_traversal(data, periodic)
        for out_dtype in (None, np.uint64):
            labels = simcube(data).tag_connected_volume(
                0, periodic=periodic, sort_volume=False, out_dtype=out_dtype
            )
            assert np.array_equal(labels > 0, data)
            observed = {
                frozenset(map(tuple, np.argwhere(labels == tag)))
                for tag in np.unique(labels[data])
            }
            assert observed == expected


@pytest.mark.parametrize("out_dtype", [None, np.uint32, np.uint64])
def test_sorted_labels_reserve_zero_even_when_background_is_small(out_dtype):
    data = np.ones((6, 3, 3))
    data[3:5] = 0
    data[3, 2, 2] = 0.5
    data[5, 0, 0] = 0
    labels = simcube(data).tag_connected_volume(
        0.5, periodic=False, count_pixel_no_less_than=8, out_dtype=out_dtype
    )
    assert np.all(labels[:3] == 1)
    assert np.all(labels[3:5] == 0)
    assert np.count_nonzero(labels[5] == 2) == 8
    assert labels[5, 0, 0] == 0
    if out_dtype is not None:
        assert labels.dtype == out_dtype


def test_filter_and_degenerate_volumes():
    full = simcube(np.ones((2, 3, 4)))
    assert np.all(full.tag_connected_volume(0.5, count_pixel_no_less_than=24) == 1)
    assert not np.any(full.tag_connected_volume(0.5, count_pixel_no_less_than=25))
    assert not np.any(full.tag_connected_volume(1, count_pixel_no_less_than=1))
    assert simcube(np.empty((3, 0, 2))).tag_connected_volume(1).shape == (3, 0, 2)
    with pytest.raises(ValueError, match="3D"):
        simcube(np.ones((3, 2))).tag_connected_volume(0)


def test_boxes_and_masks_can_still_be_scaled_by_block_size():
    labels = np.zeros((4, 3, 2), dtype=np.uint64)
    labels[[0, 3], 1, 1] = 4
    block_size = (2, 3, 4)
    boxes = SimCube.get_box_of_tags(labels)
    expected = convert_box_from_downpixel_to_real(boxes, block_size)
    native = SimCube.get_box_of_tags(uppixel(labels, block_size))
    assert expected[4] == ([6, 3, 4], [4, 3, 4])
    assert tuple(map(tuple, expected[4])) == native[4]
