import itertools
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from skimage.measure import block_reduce

from corefinder.components import build_components, label_components, read_components, write_components


def partition(labels):
    return {tuple(np.flatnonzero(labels == label)) for label in np.unique(labels) if label != 0}


def reference_partition(foreground, offsets, periodic):
    remaining = set(zip(*np.nonzero(foreground)))
    components = set()
    while remaining:
        seed = remaining.pop()
        group = [seed]
        for coordinate in group:
            for offset in offsets:
                relative = tuple(value + step for value, step in zip(coordinate, offset))
                neighbor = tuple(
                    value % length if wraps else value
                    for value, length, wraps in zip(relative, foreground.shape, periodic)
                )
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    group.append(neighbor)
        components.add(tuple(sorted(np.ravel_multi_index(np.asarray(group).T, foreground.shape))))
    return components


class ComponentTests(unittest.TestCase):
    def test_standard_connectivity_across_edges_and_corners(self):
        density = np.zeros((5, 4, 6))
        density[(0, 0, 0)] = 2
        density[(4, 3, 5)] = 2
        self.assertEqual(len(partition(label_components(density, 1, connectivity=6))), 2)
        self.assertEqual(len(partition(label_components(density, 1, connectivity=18))), 2)
        self.assertEqual(len(partition(label_components(density, 1, connectivity=26))), 1)
        self.assertEqual(len(partition(label_components(density, 1, connectivity=26, periodic=False))), 2)

        density[4, 3, 5] = 0
        density[4, 3, 0] = 2
        self.assertEqual(len(partition(label_components(density, 1, connectivity=18))), 1)
        self.assertEqual(len(partition(label_components(density, 1, connectivity=6))), 2)

    def test_partitions_match_reference_for_strided_periodic_stencils(self):
        rng = np.random.default_rng(42)
        all_offsets = list(itertools.product((-1, 0, 1), repeat=3))
        stencil = np.zeros((3, 3, 3), dtype=bool)
        custom_offsets = [(1, 0, 1), (-1, 0, -1), (0, 1, -1), (0, -1, 1)]
        for offset in custom_offsets + [(0, 0, 0)]:
            stencil[tuple(value + 1 for value in offset)] = True

        for connectivity, offsets in (
            (6, [offset for offset in all_offsets if sum(map(abs, offset)) == 1]),
            (18, [offset for offset in all_offsets if 1 <= sum(map(abs, offset)) <= 2]),
            (26, [offset for offset in all_offsets if any(offset)]),
            (stencil, custom_offsets),
        ):
            for shape in ((2, 3, 4), (1, 3, 4), (5, 4, 3)):
                for periodic in ((True, True, True), (True, False, True), (False, False, False)):
                    for _ in range(4):
                        data = rng.random(tuple(axis * 2 for axis in shape))[::2, ::-2, ::2]
                        labels = label_components(data, 0.7, connectivity=connectivity, periodic=periodic)
                        expected = reference_partition(data > 0.7, offsets, periodic)
                        self.assertEqual(partition(labels), expected)

    def test_invalid_neighbor_configuration(self):
        data = np.zeros((1, 2, 3))
        for connectivity in (12, np.ones((5, 5, 5)), np.zeros((3, 3, 3))):
            with self.assertRaises(ValueError):
                label_components(data, 0, connectivity=connectivity)
        with self.assertRaises(ValueError):
            label_components(data, 0, periodic=(True, False, 1))

    def test_stable_ids_sorted_indices_and_physical_mass(self):
        density = np.zeros((5, 4, 6))
        density[[0, 4], 1, 2] = (3, 6)
        density[2, 3, 4] = 8
        density[0, 3, 4] = 1
        for order in "CF":
            data = density.copy(order=order)
            records = build_components(label_components(data, 1), data, pixel_size=(2, 3, 4))
            self.assertEqual([record.component_id for record in records], [1, 2])
            self.assertEqual([record.volume_rank for record in records], [1, 2])
            self.assertEqual([record.voxel_count for record in records], [2, 1])
            self.assertEqual(records[0].mass, 9 * 2 * 3 * 4)
            self.assertEqual(records[0].refpoint, (4, 1, 2))
            self.assertEqual(records[0].shape, (2, 1, 1))
            self.assertEqual(records[0].seed, (0, 1, 2))
            self.assertEqual(records[0].grid_shape, density.shape)
            self.assertEqual(records[0].voxel_indices.dtype, np.uint32)
            np.testing.assert_array_equal(records[0].voxel_indices, [8, 104])

    def test_index_and_less_data_round_trip_and_tamper_detection(self):
        density = np.zeros((5, 4, 6))
        density[[0, 4], 1, 2] = 3
        density[2, 3, 4] = 5
        records = build_components(label_components(density, 1), density)
        records[0].status = "diffuse"
        records[1].status = "fragment"
        metadata = {"density_threshold": 1, "axis_order": "zyx"}
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory) / "components.h5", "w") as file:
                original = file.create_dataset("source", data=density.T)
                for mode in ("indices", "less_data"):
                    with self.subTest(mode=mode):
                        group = file.create_group(mode)
                        write_components(group, records, storage=mode, metadata=metadata)
                        self.assertEqual("voxel_indices" in group, mode == "indices")
                        self.assertEqual("offsets" in group, mode == "indices")
                        restored = read_components(group, density=original if mode == "less_data" else None)
                        for before, after in zip(records, restored):
                            np.testing.assert_array_equal(before.voxel_indices, after.voxel_indices)
                            self.assertEqual(before.status, after.status)
                            self.assertEqual(before.source_label, after.source_label)
                            self.assertEqual(before.checksum, after.checksum)
                        if mode == "less_data":
                            with self.assertRaisesRegex(ValueError, "density source"):
                                read_components(group)
                            modified = density.copy()
                            modified[4, 1, 2] = 0
                            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                                read_components(group, density=modified)
                        else:
                            group["voxel_indices"][0] = 0
                            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                                read_components(group)

    def test_less_data_reconstructs_custom_periodicity_from_original_binned_grid(self):
        density = np.zeros((6, 8, 10), dtype=np.float32)
        density[0:2, 0:2, 0:2] = 4
        density[-2:, 0:2, -2:] = 5
        binned = block_reduce(density, (2, 2, 2), np.mean)
        stencil = np.zeros((3, 3, 3), dtype=bool)
        stencil[0, 1, 0] = stencil[1, 1, 1] = stencil[2, 1, 2] = True
        periodic = (True, False, True)
        labels = label_components(binned, 1, connectivity=stencil, periodic=periodic)
        components = build_components(labels, binned)
        self.assertEqual(len(components), 1)
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory) / "components.h5", "w") as file:
                group = file.create_group("catalogue")
                write_components(group, components, storage="less_data", metadata={
                    "original_shape": density.shape, "block_size": (2, 2, 2),
                    "axis_order": "zyx", "density_threshold": 1,
                    "connectivity": stencil, "periodic": periodic,
                })
                source = file.create_dataset("source", data=density.T)
                for original in (source, density, binned):
                    restored = read_components(group, density=original)
                    np.testing.assert_array_equal(restored[0].voxel_indices, components[0].voxel_indices)

    def test_empty_catalogue(self):
        density = np.zeros((4, 5, 6))
        records = build_components(label_components(density, 1), density)
        self.assertEqual(records, [])
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory) / "components.h5", "w") as file:
                for mode in ("indices", "less_data"):
                    group = file.create_group(mode)
                    write_components(group, records, storage=mode, metadata={
                        "grid_shape": density.shape, "density_threshold": 1,
                    })
                    self.assertEqual(read_components(group), [])


if __name__ == "__main__":
    unittest.main()
