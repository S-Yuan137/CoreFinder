import numpy as np
import pytest

from corefinder import SimCube


def original_prediction(cube, tagged, time_step, method):
    prediction = np.zeros_like(tagged)
    for tag in np.unique(tagged):
        if tag == 0:
            continue
        indices = np.where(tagged == tag)
        weights = cube._data[indices]
        shifts = []
        for velocity in (cube.vx, cube.vy, cube.vz):
            if method == "center of mass":
                representative = np.average(velocity[indices], weights=weights)
            else:
                representative = velocity[indices][np.argmax(weights)]
            shifts.append(round(representative * time_step))
        destination = tuple(
            (coord + shift) % length
            for coord, shift, length in zip(indices, shifts, tagged.shape)
        )
        prediction[destination] = tag
    return prediction


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("method", ["center of mass", "peak density"])
@pytest.mark.parametrize(
    ("dtype", "tag_ids"),
    [(np.uint32, (1, 3, 9)), (np.int64, (-3, 1, 9)), (float, (1.0, 11.0, 2e8))],
)
def test_prediction_matches_full_volume_algebra(order, method, dtype, tag_ids):
    rng = np.random.default_rng(500)
    shape = (15, 8, 11)
    density = np.array(rng.uniform(1, 10, shape), dtype=np.float32, order=order)
    velocities = tuple(
        np.array(rng.uniform(-3, 6, shape), dtype=np.float32, order=order)
        for _ in range(3)
    )
    cube = SimCube(density, None, velocities)
    tagged = np.zeros(shape, dtype=dtype, order=order)
    for tag, box in zip(
        tag_ids,
        [(slice(12, 15), slice(2, 4)), (slice(0, 5), slice(5, 8)), (slice(5, 10), slice(0, 4))],
    ):
        tagged[box] = tag

    expected = original_prediction(cube, tagged, 4 / 3, method)
    actual = cube.predict_next_position(tagged, 4 / 3, method=method)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == tagged.dtype


def test_prediction_peak_tie_and_overwrite_follow_original_order():
    shape = (3, 3, 4)
    density = np.ones(shape, order="F")
    vx = np.zeros(shape, order="F")
    vz = np.zeros(shape, order="F")
    cube = SimCube(density, None, (vx, vx, vz))
    tagged = np.zeros(shape, dtype=np.uint64, order="F")
    tagged[0, 2, 0] = tagged[2, 0, 0] = 1
    tagged[0, 2, 2] = 2
    vz[0, 2, 0] = 1
    vz[2, 0, 0] = 2
    vz[0, 2, 2] = -1

    expected = np.zeros_like(tagged)
    expected[2, 0, 1] = 1
    expected[0, 2, 1] = 2

    np.testing.assert_array_equal(
        cube.predict_next_position(tagged, 1, method="peak density"), expected
    )


def test_prediction_with_xyz_multiplier_wraps_each_axis():
    shape = (4, 3, 5)
    density = np.ones(shape)
    tagged = np.zeros(shape, dtype=np.uint64)
    tagged[3, 2, 4] = 1
    tagged[0, 1, 1] = 1
    cube = SimCube(density, None, (density, density * 2, density * -3))
    expected = np.zeros_like(tagged)
    expected[0, 0, 3] = 1
    expected[1, 2, 0] = 1

    np.testing.assert_array_equal(cube.predict_next_position(tagged, (1, 0.5, 2)), expected)


def test_prediction_validates_xyz_multiplier():
    density = np.ones((2, 2, 2))
    cube = SimCube(density, None, (density,) * 3)
    tagged = np.ones((2, 2, 2), dtype=np.uint64)

    for step in [(1, 2), ("x", 2, 3)]:
        with pytest.raises(ValueError, match="time_step must contain three real numbers"):
            cube.predict_next_position(tagged, step)
