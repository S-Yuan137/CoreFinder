import numpy as np
import pytest

from corefinder import MaskCube


@pytest.mark.parametrize("method", ["peak density", "most dense"])
def test_fixed_mass_core_can_connect_shifted_opposite_faces(method):
    density = np.zeros((6, 7, 8))
    peak, across_face = (0, 1, 1), (5, 2, 2)
    density[peak] = 7
    density[across_face] = 6
    density[3, 4, 5] = 3
    expected = density > 5

    for periodic in (True, (True, False, False)):
        core = MaskCube.get_fixed_mass_core(
            density, 13, pixel_length=1, locate_method=method, periodic_boundary=periodic
        )
        np.testing.assert_array_equal(core, expected)

    for periodic in (False, (False, True, True)):
        core = MaskCube.get_fixed_mass_core(
            density, 13, pixel_length=1, locate_method=method, periodic_boundary=periodic
        )
        assert isinstance(core, str)


def test_fixed_mass_core_wraps_only_enabled_axes():
    density = np.zeros((6, 7, 8))
    density[0, 0, 1] = 7
    density[5, 6, 2] = 6
    density[3, 4, 5] = 3

    core = MaskCube.get_fixed_mass_core(
        density, 13, pixel_length=1, periodic_boundary=(True, True, False)
    )
    np.testing.assert_array_equal(core, density > 5)
    x_only = MaskCube.get_fixed_mass_core(
        density, 13, pixel_length=1, periodic_boundary=(True, False, False)
    )
    assert isinstance(x_only, str)


def test_fixed_mass_core_keeps_open_26_neighbor_behavior_by_default():
    density = np.zeros((6, 7, 8))
    density[0, 1, 1] = 7
    density[1, 2, 2] = 6
    density[3, 4, 5] = 3

    default = MaskCube.get_fixed_mass_core(density, 13, pixel_length=1)
    explicit = MaskCube.get_fixed_mass_core(
        density, 13, pixel_length=1, periodic_boundary=(False, False, False)
    )
    np.testing.assert_array_equal(default, density > 5)
    np.testing.assert_array_equal(explicit, default)
