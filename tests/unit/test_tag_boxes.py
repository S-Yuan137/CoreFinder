import unittest

import numpy as np

from corefinder import MaskCube, SimCube


class TagBoxesTests(unittest.TestCase):
    def test_wraps_across_two_axes_in_both_memory_orders(self):
        for order in "CF":
            with self.subTest(order=order):
                tagged = np.zeros((5, 4, 7), dtype=np.uint64, order=order)
                tagged[np.ix_([4, 0], [2], [6, 0])] = 1
                tagged[2, 1:3, 3] = 2
                boxes = SimCube.get_box_of_tags(tagged)

                self.assertEqual(boxes[0], ((0, 0, 0), tagged.shape))
                self.assertEqual(boxes[1], ((4, 2, 6), (2, 1, 2)))
                self.assertEqual(boxes[2], ((2, 1, 3), (1, 2, 1)))
                origin, shape = boxes[1]
                selected = MaskCube.get_subcube_from_rawcube(origin, shape, tagged)
                np.testing.assert_array_equal(selected, 1)

    def test_nonperiodic_includes_the_full_extent(self):
        tagged = np.zeros((3, 7, 5), dtype=np.int16)
        tagged[1, [0, 6], 2] = 4
        boxes = SimCube.get_box_of_tags(tagged, periodic_boundary=False)

        self.assertEqual(list(boxes), [0, 4])
        self.assertEqual(boxes[4], ((1, 0, 2), (1, 7, 1)))

    def test_largest_gap_keeps_disconnected_voxels_in_the_box(self):
        tagged = np.zeros((9, 2, 2), dtype=np.uint32)
        tagged[[0, 2, 8], 1, 0] = 1
        origin, shape = SimCube.get_box_of_tags(tagged)[1]

        self.assertEqual((origin, shape), ((8, 1, 0), (4, 1, 1)))
        selected = MaskCube.get_subcube_from_rawcube(origin, shape, tagged)
        self.assertEqual(np.count_nonzero(selected == 1), 3)

    def test_widely_spaced_and_negative_tags(self):
        tagged = np.zeros((5, 3, 5), dtype=np.uint64)
        large_tag = 2**63 + 9
        tagged[[0, 4], 1, 2] = large_tag
        self.assertEqual(SimCube.get_box_of_tags(tagged)[large_tag], ((4, 1, 2), (2, 1, 1)))

        signed = np.zeros((2, 5, 3), dtype=np.int8)
        signed[0, [0, 4], 1] = -1
        boxes = SimCube.get_box_of_tags(signed)
        self.assertEqual(list(boxes), [-1, 0])
        self.assertEqual(boxes[-1], ((0, 4, 1), (1, 2, 1)))

    def test_boolean_singleton_axis_and_absent_background(self):
        tagged = np.ones((1, 4, 2), dtype=bool)
        self.assertEqual(SimCube.get_box_of_tags(tagged), {True: ((0, 0, 0), tagged.shape)})
        self.assertEqual(SimCube.get_box_of_tags(tagged[:, :0, :]), {})


if __name__ == "__main__":
    unittest.main()
