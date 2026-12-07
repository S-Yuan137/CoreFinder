import numpy as np
import cc3d
import h5py
import pickle
import re
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import product
from math import isfinite, prod
from numbers import Real
from os import fspath
from pathlib import Path
from skimage.measure import block_reduce
from scipy.ndimage import find_objects, gaussian_filter, map_coordinates
from typing import Callable
from . import core_stats


_LABEL_CHUNK_SIZE = 2**22


def h5_axis_permutation(axis_order: str) -> tuple[int, int, int]:
    """Return the transpose axes that convert a stored 3D field to XYZ order.

    Parameters
    ----------
    axis_order : str
        Names of the three stored dimensions, in order from axis 0 to axis 2.
        Use a lowercase permutation of ``"xyz"``. For example, ``"zyx"``
        specifies Z on axis 0 and X on axis 2, as in ZEUS-MP output.

    Returns
    -------
    tuple of int
        Three indices to pass to `numpy.transpose`. ``"xyz"`` returns
        ``(0, 1, 2)`` and leaves the axis order unchanged.

    Notes
    -----
    The order is supplied by the caller. Neither the array shape nor its
    memory layout identifies which physical coordinate each axis represents.
    """
    if not isinstance(axis_order, str) or sorted(axis_order) != list("xyz"):
        raise ValueError("axis_order must be a permutation of 'xyz'.")
    return tuple(axis_order.index(axis) for axis in "xyz")


def _read_snapshot_field(path, dataset_name, axis_order):
    """Load a named field, applying the declared axis order to a spatial array.

    Parameters
    ----------
    path : str or path-like
        HDF5 snapshot path.
    dataset_name : str
        Dataset path within the snapshot.
    axis_order : str or None
        Stored spatial order. ``None`` requests the historical reversal of
        all array axes. Scalar and one-dimensional fields keep their order.

    Returns
    -------
    numpy.ndarray
        Loaded field, with a three-dimensional spatial field in XYZ order.
    """
    axes = None if axis_order is None else h5_axis_permutation(axis_order)
    with h5py.File(path, "r") as file:
        field = file[dataset_name][...]
    if axes is None:
        return field.transpose()
    if field.ndim < 2:
        return field
    if field.ndim != 3:
        raise ValueError("axis_order applies to three-dimensional spatial fields.")
    return field.transpose(axes)


def _periodic_slices(refpoint, shape, original_shape):
    """Split a periodic XYZ box into contiguous intervals on each axis.

    Parameters
    ----------
    refpoint, shape : sequence of int
        Start coordinates and nonnegative extents in XYZ order. Coordinates
        and extents can cross a boundary more than once.
    original_shape : sequence of int
        Three positive periods of the original grid, in XYZ order.

    Returns
    -------
    list of list of tuple
        For each axis, pairs of slices into the output box and original grid.
    """
    intervals = []
    for origin, length, period in zip(refpoint, shape, original_shape):
        offset = origin % period
        start = 0
        splits = []
        while start < length:
            count = min(length - start, period - offset)
            splits.append((slice(start, start + count), slice(offset, offset + count)))
            start += count
            offset = 0
        intervals.append(splits)
    return intervals


def _read_h5_subcube(dataset, refpoint, shape, axes, original_shape):
    """Read a periodic XYZ box from a stored HDF5 field by contiguous slices.

    Parameters
    ----------
    dataset : h5py.Dataset
        Open nonempty three-dimensional dataset in its file's storage order.
    refpoint, shape : sequence of int
        Start coordinates and nonnegative lengths of the requested XYZ box.
    axes : tuple of int
        Storage-to-XYZ transpose axes from `h5_axis_permutation`.
    original_shape : sequence of int
        Full XYZ grid shape, used to check the dataset and wrap coordinates.

    Returns
    -------
    numpy.ndarray
        The requested XYZ subcube with the dataset's dtype.
    """
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError("A subcube requires an HDF5 dataset.")
    if any(not isinstance(axis, (int, np.integer)) for axis in axes) or tuple(sorted(axes)) != (0, 1, 2):
        raise ValueError("axes must permute 0, 1, and 2 from storage order to XYZ.")
    if (
        dataset.ndim != 3
        or not all(dataset.shape)
        or tuple(dataset.shape[axis] for axis in axes) != tuple(original_shape)
    ):
        raise ValueError(f"Dataset {dataset.name!r} must have the nonempty original cube shape in XYZ order.")
    if (
        len(refpoint) != 3 or len(shape) != 3
        or any(not isinstance(n, (int, np.integer)) for n in (*refpoint, *shape))
        or any(n < 0 for n in shape)
    ):
        raise ValueError("An XYZ subcube requires three integer coordinates and three nonnegative lengths.")

    # Read the wrapped box as HDF5 slices so memory scales with the box.
    data = np.empty(shape, dtype=dataset.dtype)
    from_xyz = np.argsort(axes)
    for slab in product(*_periodic_slices(refpoint, shape, original_shape)):
        target, source = zip(*slab)
        storage_slices = tuple(source[axis] for axis in from_xyz)
        data[target] = dataset[storage_slices].transpose(axes)
    return data


def _iter_tag_boxes(tagged_volume):
    """Yield candidate search boxes for the nonzero labels of an XYZ volume.

    Parameters
    ----------
    tagged_volume : numpy.ndarray
        Three-dimensional label array. Zero is background.

    Yields
    ------
    label : scalar
        Label represented by the box.
    box : tuple of slice
        XYZ bounds containing the label. Sparse or noninteger labels fall
        back to the full cube to avoid a lookup table indexed by label.
    """
    if tagged_volume.dtype.kind in "bui":
        max_tag = tagged_volume.max(initial=0)
        if max_tag <= min(tagged_volume.size, 1_000_000) and (
            tagged_volume.dtype.kind != "i" or tagged_volume.min(initial=0) >= 0
        ):
            if max_tag == 0:
                return
            # Let SciPy scan a contiguous view of a ZEUS volume in memory order.
            reverse_axes = tagged_volume.flags.f_contiguous and not tagged_volume.flags.c_contiguous
            ordered = tagged_volume.T if reverse_axes else tagged_volume
            for tag, box in enumerate(find_objects(ordered, max_label=int(max_tag)), start=1):
                if box is not None:
                    yield tag, box[::-1] if reverse_axes else box
            return

    # Accept external tags with sparse, large IDs without sizing a table by max_tag.
    full_box = tuple(slice(0, length) for length in tagged_volume.shape)
    for tag in np.unique(tagged_volume):
        if tag != 0:
            yield tag, full_box


def _remap_labels(labels, foreground, mapping):
    """Replace foreground labels in place using their integer indices.

    Parameters
    ----------
    labels : numpy.ndarray
        Integer label array matching the shape and memory order of foreground.
    foreground : numpy.ndarray of bool
        Contiguous mask of the cells to replace.
    mapping : numpy.ndarray
        One-dimensional mapping from old to new labels.
    """
    flat = labels.ravel(order="K")
    foreground = foreground.ravel(order="K")
    for start in range(0, flat.size, _LABEL_CHUNK_SIZE):
        chunk = flat[start : start + _LABEL_CHUNK_SIZE]
        selected = np.flatnonzero(foreground[start : start + _LABEL_CHUNK_SIZE])
        chunk[selected] = mapping[chunk[selected]]


def _tag_binary_cube(binary_cube, periodic, out_dtype=None, *, connectivity=6):
    """Label connected foreground voxels on a possibly periodic XYZ grid.

    Parameters
    ----------
    binary_cube : numpy.ndarray of bool
        Three-dimensional foreground mask in XYZ order.
    periodic : bool or sequence of bool
        Whether opposite faces touch along each XYZ axis.
    out_dtype : numpy.dtype or None, optional
        Unsigned integer label dtype. The labeling backend selects it when
        omitted.
    connectivity : {6, 18, 26} or numpy.ndarray of bool, optional
        Neighbor count or centered, symmetric 3-by-3-by-3 stencil.

    Returns
    -------
    labels : numpy.ndarray
        Integer label array with zero for background.
    num_labels : int
        Number of foreground components.
    """
    if not (binary_cube.flags.c_contiguous or binary_cube.flags.f_contiguous):
        # Match cc3d's scan order when its input needs a contiguous copy.
        binary_cube = np.ascontiguousarray(binary_cube)
    if isinstance(connectivity, (int, np.integer)):
        labels, num_labels = cc3d.connected_components(
            binary_cube,
            connectivity=connectivity,
            out_dtype=out_dtype,
            return_N=True,
        )
        labels = labels.reshape(binary_cube.shape, order="A")
        stencil_radius = {6: 1, 18: 2, 26: 3}[connectivity]
        offsets = (
            offset for offset in product((-1, 0, 1), repeat=3)
            if offset > (0, 0, 0) and sum(map(abs, offset)) <= stencil_radius
        )
    else:
        from scipy.ndimage import label

        if out_dtype is None:
            out_dtype = np.min_scalar_type(max(2**16 - 1, binary_cube.size))
        labels = np.empty_like(binary_cube, dtype=out_dtype, order="K")
        num_labels = label(binary_cube, structure=connectivity, output=labels)
        offsets = (
            tuple(offset) for offset in np.argwhere(connectivity) - 1
            if tuple(offset) > (0, 0, 0)
        )

    if np.ndim(periodic) == 0:
        periodic = (bool(periodic),) * 3
    if not any(periodic) or num_labels <= 1:
        return labels, num_labels

    # The open labels already connect the interior. Add only edges that
    # wrap on at least one axis, including shifted edges for diagonal stencils.
    parents = {}

    def find(label):
        while label in parents:
            parent = parents[label]
            if parent in parents:
                parents[label] = parents[parent]
            label = parents[label]
        return label

    for offset in offsets:
        intervals = []
        for step, wraps in zip(offset, periodic):
            if step == 0:
                intervals.append([(slice(None), slice(None), False)])
                continue
            interior = (slice(None, -1), slice(1, None))
            boundary = (slice(-1, None), slice(0, 1))
            if step < 0:
                interior = interior[::-1]
                boundary = boundary[::-1]
            axis = [(*interior, False)]
            if wraps:
                axis.append((*boundary, True))
            intervals.append(axis)

        for slab in product(*intervals):
            source, destination, crossed_boundary = zip(*slab)
            if not any(crossed_boundary):
                continue
            first, last = labels[source], labels[destination]
            touch = (first != 0) & (last != 0) & (first != last)
            pairs = np.unique(np.stack((first[touch], last[touch]), axis=1), axis=0)
            for first_label, last_label in pairs.tolist():
                left, right = find(first_label), find(last_label)
                if left != right:
                    parents[max(left, right)] = min(left, right)

    if parents:
        merged = np.fromiter(parents, dtype=np.intp, count=len(parents))
        roots = np.fromiter(map(find, parents), dtype=np.intp, count=len(parents))
        mapping = np.ones(num_labels + 1, dtype=labels.dtype)
        mapping[0] = 0
        mapping[merged] = 0
        np.cumsum(mapping, dtype=labels.dtype, out=mapping)
        mapping[merged] = mapping[roots]
        _remap_labels(labels, binary_cube, mapping)
        num_labels -= len(parents)
    return labels, num_labels


class DataCube:
    def __init__(self, data, mask=None, phyinfo=None):
        self._data = data
        self._mask = mask
        self.phyinfo = self._get_phyinfo(phyinfo)
        self.shape = data.shape
        self.ndim = data.ndim
        self.size = data.size
        self.dtype = data.dtype
        self._check_mask()

    def _check_mask(self):
        if self._mask is None:
            self._mask = np.ones(self.shape, dtype=bool)
        else:
            if self._mask.shape != self.shape:
                raise ValueError("Mask shape does not match data shape")
            if self._mask.dtype != bool:
                raise ValueError("Mask must be boolean")

    def _get_phyinfo(self, phyinfo):
        if phyinfo is None:
            return {
                "pixel_size": None,
                "boundary": None,
                "time": None,
                "length_unit": None,
                "time_unit": None,
                "value_unit": None,
            }
        else:
            if not isinstance(phyinfo, dict):
                raise ValueError("Physical information must be a dictionary")
            # check if the keys are in the phyinfo dictionary
            required_keys = [
                "pixel_size",
                "boundary",
                "time",
                "length_unit",
                "time_unit",
                "value_unit",
            ]
            for key in required_keys:
                if key not in phyinfo:
                    # create the key with None value
                    phyinfo[key] = None
            # other keys are kept as is
            return phyinfo


    def __repr__(self):
        return (
            f"datacube in shape of {self.shape} in pixels, with pixel size "
            f"of {self.phyinfo['pixel_size']} {self.phyinfo['length_unit']}. "
            f"Details see {self.__class__.__name__}.info()"
        )

    def __str__(self):
        return (
            f"datacube in shape of {self.shape} in pixels, with pixel size "
            f"of {self.phyinfo['pixel_size']} {self.phyinfo['length_unit']}. "
            f"Details see {self.__class__.__name__}.info()"
        )

    def info(self, *args):
        if len(args) == 0:
            # print out the information of the datacube
            print(f"Data shape: {self.shape}")
            print(f"Data size: {self.size}")
            print(f"Data type: {self.dtype}")
            print(f"Data ratio in ROI: {np.sum(self._mask)/self.size:.2f}")
            print(f"Physical information: {self.phyinfo}")
        else:
            for arg in args:
                if arg in self.phyinfo:
                    print(f"{arg}: {self.phyinfo[arg]}")
                elif arg in ["shape", "dimension", "size", "type"]:
                    print(f"Data {arg}: {getattr(self, arg)}")
                else:
                    pass  # other keywords are not valid until in derived class


@dataclass(eq=False)
class TracerParticles:
    """Transient positions for current-velocity backward tracing.

    Parameters
    ----------
    positions : array_like
        Nonempty array with shape ``(n_particles, 3)``. Coordinates are in
        original-grid pixels in XYZ order, with integer cell centers.

    Notes
    -----
    Coordinates are unwrapped, so a particle can cross the periodic boundary
    without splitting the cloud across the domain. Keep the same state for
    successive calls on the returned predecessor cubes.
    """

    positions: np.ndarray

    def __post_init__(self):
        positions = np.asarray(self.positions)
        if (
            positions.ndim != 2 or positions.shape[1] != 3 or not positions.size
            or positions.dtype.kind not in "iuf" or not np.isfinite(positions).all()
        ):
            raise ValueError("Tracer positions must be a nonempty, finite (n_particles, 3) XYZ array.")
        self.positions = positions.astype(np.float64, copy=False)


def _tracer_cell_indices(rounded):
    """Convert rounded XYZ tracer coordinates to integer cell indices."""
    if not np.isfinite(rounded).all():
        raise ValueError("The tracer coordinates must be finite.")
    int_bound = np.iinfo(np.intp).max + 1
    if (rounded < -int_bound).any() or (rounded >= int_bound).any():
        raise ValueError("The tracer coordinates are out of range.")
    return rounded.astype(np.intp)


class MaskCube(DataCube):
    def __init__(
        self,
        data: np.ndarray,
        ROI: np.ndarray,
        masks: dict[float, np.ndarray],
        refpoints: dict[float, tuple],
        internal_id: int,
        snapshot: int = None,
        phyinfo: dict = None,
        **kwargs,
    ):
        """
        The MaskCube class is used to store the clump and core data.

        Parameters
        ----------
        data: numpy.ndarray
            The data cube.
        ROI: numpy.ndarray
            The region of interest (ROI) mask.
        masks: dict
            The masks for different thresholds.
        refpoints: dict
            The reference points for different thresholds.
        internal_id: int
            The internal ID of the mask cube.
        snapshot: int, optional
            The snapshot number. Default is None.
        phyinfo: dict, optional
            The physical information. Default is None.
        **kwargs:
            - file_load_path: str
                The file path to load the data.
            - original_shape: tuple
                The original shape of the raw data cube. Default is
                (960,960,960).

        Notes
        -----
        - The mask cube is used to store the clump and core data.
        - The masks and refpoints are stored in a dictionary with the
        thresholds as the keys.
            - thresholds: float, positive number defining the threshold for
            the clump mask. The negative number defining the threshold for the
            core mask. For example, -2.0 is used for the core mask meaning the
            mass of the core is 2.0 Msun. 20.0 is used for the clump mask
            meaning the density threshold is 20.0 Msun/pc^3. The units are
            defined in the phyinfo.
        - The internal ID is used to identify different cores within the same
        snapshot.
            - when the internal ID is positive, it is from positive evolution tracking
            by the predicted-spatial-overlap method.
            - when the internal ID is negative, it is from the reverse tracking by
            the particle tracing to the previous snapshot, due to the amorphous core
            ancestor.

        """
        if data is None:
            raise ValueError("Data must be provided")
        if masks is None:
            raise ValueError("masks must be provided")
        if not isinstance(masks, dict):
            raise ValueError("masks must be a dictionary")
        if not isinstance(refpoints, dict):
            raise ValueError("refpoints must be provided as a dictionary")
        self.masks = masks
        self.thresholds = np.array(list(masks.keys()))
        self.refpoints = refpoints
        self.internal_id = internal_id
        self.snapshot = snapshot
        self.file_load_path = kwargs.get("file_load_path", None)
        self.original_shape = kwargs.get("original_shape", (960, 960, 960))
        if self.file_load_path is None:
            raise ValueError("file_load_path must be provided")
        if not all(key in self.refpoints for key in self.masks):
            raise ValueError(
                "masks and refpoints must have the same keys as thresholds"
            )
        super().__init__(data, ROI, phyinfo)
        self._check_data()

    def info(self, *args):
        super().info(*args)
        if len(args) == 0:
            print(f"Snapshot: {self.snapshot}")
            print(f"Keys of masks: {self.masks.keys()}")
            print(f"Sizes of masks: {[mask.shape for mask in self.masks.values()]}")
            print(f"Refpoints: {self.refpoints}")
            print(f"Internal ID: {self.internal_id}")
            print(f"Original shape: {self.original_shape}")
            print(f"File load path: {self.file_load_path}")
        else:
            for arg in args:
                if arg == "snapshot":
                    print(f"{arg}: {self.snapshot}")
                elif arg == "masks":
                    print(f"{arg} keys: {self.masks.keys()}")
                    print(
                        f"{arg} sizes: {[mask.shape for mask in self.masks.values()]}"
                    )
                elif arg == "refpoints":
                    print(f"{arg}: {self.refpoints}")
                elif arg == "internal_id":
                    print(f"{arg}: {self.internal_id}")
                elif arg == "original_shape":
                    print(f"{arg}: {self.original_shape}")
                elif arg == "file_load_path":
                    print(f"{arg}: {self.file_load_path}")
                else:
                    print(f"{arg} is not a valid keyword")

    def __repr__(self):
        return (
            f"maskcube in shape of {self.shape} in pixels, with pixel size "
            f"of {self.phyinfo['pixel_size']} {self.phyinfo['length_unit']}. "
            f"Details see {self.__class__.__name__}.info()"
        )

    def __str__(self):
        return (
            f"maskcube in shape of {self.shape} in pixels, with pixel size "
            f"of {self.phyinfo['pixel_size']} {self.phyinfo['length_unit']}. "
            f"Details see {self.__class__.__name__}.info()"
        )
        
    def __eq__(self, other):
        if not isinstance(other, MaskCube):
            return False
        if not np.allclose(self._data, other._data):
            return False
        if not np.allclose(self._mask, other._mask):
            return False
        if not np.allclose(self.thresholds, other.thresholds):
            return False
        if not all(
            np.allclose(self.masks[key], other.masks[key])
            for key in self.masks.keys()
        ):
            return False
        if not all(
            np.allclose(self.refpoints[key], other.refpoints[key])
            for key in self.refpoints.keys()
        ):
            return False
        if self.internal_id != other.internal_id:
            return False
        if self.snapshot != other.snapshot:
            return False
        if self.file_load_path != other.file_load_path:
            return False
        if self.original_shape != other.original_shape:
            return False
        return True

    def _check_ROI(self):
        if self._mask is None:
            self._mask = np.ones(self.shape, dtype=bool)
        else:
            if self._mask.shape != self.shape:
                raise ValueError("Mask shape does not match instance shape")
            if self._mask.dtype != bool:
                raise ValueError("Mask must be boolean")

    def _check_data(self):
        # this is assumption of Nested Cube for masks, that is,
        # (A, B, C) > (a, b, c) when A > a, B > b, C > c
        largest_mask_shape = max([mask.shape for mask in self.masks.values()])
        if self._data.shape != largest_mask_shape:
            raise ValueError("Data shape does not match the largest mask shape")
        if self.shape != self._data.shape:
            raise ValueError("Instance shape does not match data shape")

    def _get_threshold_of_largest_subcube(self) -> float:
        """
        Get the threshold of the largest subcube (mask), i.e., the self._data.
        """
        return max(self.masks, key=lambda x: self.masks[x].shape)

    def _in_largest_subcube(self, coord: tuple) -> bool:
        """
        Check if the pixel coordinate is in the largest subcube.

        Note: using numpy array indexing rules, like
              a[1:2] does not include a[2].
        """
        if len(coord) != 3:
            raise ValueError("The coordinate must be a tuple of 3 elements.")
        if not all(isinstance(i, (int, np.int64)) for i in coord):
            raise ValueError("The coordinate must be integers.")
        if not isinstance(coord, tuple):
            raise ValueError("The coordinate must be a tuple to avoid indexing error.")
        subcube_lower = self.refpoints[self._get_threshold_of_largest_subcube()]
        shape = self.masks[self._get_threshold_of_largest_subcube()].shape
        return MaskCube._in_subcube(coord, subcube_lower, shape, self.original_shape)

    @staticmethod
    def _in_subcube(
        coord: tuple, refpoint: tuple, shape: tuple, original_cube_shape: tuple
    ) -> bool:
        """
        Check if the pixel coordinate is in the subcube defined by refpoint
        and size. The subcube is in the original cube with periodic boundary.

        Note
        ----
        - using numpy array indexing rules, like a[1:2] does not include a[2].
        - the refpoint is the lower corner of the subcube, and should be between
        0 and original_cube_shape - 1.
            
        """
        if len(coord) != 3:
            raise ValueError("The coordinate must be a tuple of 3 elements.")
        if not all(isinstance(i, (int, np.int64)) for i in coord):
            raise ValueError("The coordinate must be integers.")
        if not isinstance(coord, tuple):
            raise ValueError("The coordinate must be a tuple to avoid indexing error.")
        subcube_lower = np.array(refpoint)
        subcube_upper = subcube_lower + np.array(shape)
        subcube_over_bound = [
            subcube_upper[i] > original_cube_shape[i] for i in range(3)
        ]
        in_subcube = [False, False, False]
        for i in range(3):
            if subcube_over_bound[i]:
                if (0 <= coord[i] < subcube_upper[i] - original_cube_shape[i]) or (
                    subcube_lower[i] <= coord[i] < original_cube_shape[i]
                ):
                    in_subcube[i] = True
            else:
                if subcube_lower[i] <= coord[i] < subcube_upper[i]:
                    in_subcube[i] = True
        return all(in_subcube)

    def _covered_by_new_subcube(self, new_refpoint: tuple, new_shape: tuple) -> bool:
        """
        Check if the new subcube covers the current largest one, including
        the same region.
        """
        original_cube_shape = self.original_shape
        current_refpoint = self.refpoints[self._get_threshold_of_largest_subcube()]
        if not MaskCube._in_subcube(
            current_refpoint, new_refpoint, new_shape, original_cube_shape
        ):
            return False
        current_size = self.masks[self._get_threshold_of_largest_subcube()].shape
        current_upper = current_refpoint + np.array(current_size)
        new_upper = np.array(new_refpoint) + np.array(new_shape)
        cover = [False, False, False]
        for i in range(3):
            if (
                new_refpoint[i] <= current_refpoint[i]
                and new_upper[i] >= current_upper[i]
            ):

                cover[i] = True
            elif (
                new_refpoint[i] <= current_refpoint[i] + original_cube_shape[i]
                and new_upper[i] >= current_upper[i] + original_cube_shape[i]
            ):
                cover[i] = True
        return all(cover)

    def _cover_new_subcube(self, new_refpoint: tuple, new_shape: tuple) -> bool:
        """
        Check if the new subcube is covered by the current largest one.
        """
        original_cube_shape = self.original_shape
        current_refpoint = self.refpoints[self._get_threshold_of_largest_subcube()]
        if not self._in_largest_subcube(new_refpoint):
            return False
        current_shape = self.masks[self._get_threshold_of_largest_subcube()].shape
        current_upper = current_refpoint + np.array(current_shape)
        new_upper = np.array(new_refpoint) + np.array(new_shape)
        cover = [False, False, False]
        for i in range(3):
            if (
                new_refpoint[i] >= current_refpoint[i]
                and new_upper[i] <= current_upper[i]
            ):
                cover[i] = True
            elif (
                new_refpoint[i] >= current_refpoint[i] - original_cube_shape[i]
                and new_upper[i] <= current_upper[i] - original_cube_shape[i]
            ):
                cover[i] = True
        return all(cover)

    def _pixel_coordinate_in_subcube(self, coord: tuple) -> tuple:
        """
        Convert the pixel coordinate in the original cube to relative
        one in the self._data (largest subcube).
        """
        if self._in_largest_subcube(coord):
            relative_coord = MaskCube._compute_relative_coord(
                self.refpoints[self._get_threshold_of_largest_subcube()],
                coord,
                self.original_shape,
            )
        else:
            raise ValueError("The coordinate is not in the largest subcube.")
        return relative_coord

    @staticmethod
    def _compute_relative_coord(
        coord1: tuple, coord2: tuple, original_cube_shape: tuple
    ) -> tuple:
        """
        Compute the relative coordinate of coord2 to coord1 (coord1 as new
        origin).
        """
        # ! avoid using this directly, it should be in core_stats.py infuture.
        if len(coord1) != 3 or len(coord2) != 3:
            raise ValueError("The coordinate must be a tuple of 3 elements.")
        if not all(isinstance(i, (int, np.int64)) for i in coord1 + coord2):
            raise ValueError("The coordinate must be integers.")
        if not all(0 <= i < original_cube_shape[j] for j, i in enumerate(coord1)):
            raise ValueError("The coordinate is not in the original cube.")
        if not all(0 <= i < original_cube_shape[j] for j, i in enumerate(coord2)):
            raise ValueError("The coordinate is not in the original cube.")
        new_coord = np.array(coord2) - np.array(coord1)
        for i in range(3):
            if new_coord[i] < 0:
                new_coord[i] += original_cube_shape[i]
        return tuple(new_coord)

    def load_one_h5_data(self, dataset_name, file_load_path=None, *, axis_order=None):
        """Load one HDF5 dataset from the snapshot associated with this cube.

        Parameters
        ----------
        dataset_name : str
            Dataset path within the HDF5 file.
        file_load_path : str or path-like, optional
            Snapshot path. Defaults to this cube's source file.
        axis_order : str, optional
            Spatial order in the file. Defaults to the order recorded in
            ``phyinfo``. Older cubes without this metadata use historical
            axis reversal (ZYX for 3D fields).

        Returns
        -------
        numpy.ndarray
            Complete dataset. Three-dimensional spatial fields use XYZ order.
        """
        if file_load_path is None:
            file_load_path = self.file_load_path
        if axis_order is None:
            axis_order = self.phyinfo.get("axis_order")
        return _read_snapshot_field(file_load_path, dataset_name, axis_order)

    def _update_data(self, new_data: np.ndarray, new_ROI: np.ndarray):
        if new_data.shape != new_ROI.shape:
            raise ValueError("Data shape does not match ROI shape")
        else:
            self._data = new_data
            self._mask = new_ROI
            self.shape = new_data.shape
            self.ndim = new_data.ndim
            self.size = new_data.size

    def _update_mask(
        self, new_threshold: float, new_mask: np.ndarray, new_refpoint: tuple
    ):
        # check ref point
        if new_threshold in self.thresholds:
            print(
                f"Warning: Threshold {new_threshold} already exists. "
                "The old values will be replaced"
            )
        else:
            self.thresholds = np.append(self.thresholds, new_threshold)
        self.masks[new_threshold] = new_mask
        self.refpoints[new_threshold] = new_refpoint

    def update_data_mask(
        self,
        new_data: np.ndarray,
        new_ROI: np.ndarray,
        new_threshold: float,
        new_mask: np.ndarray,
        new_refpoint: tuple,
    ) -> None:
        if self._cover_new_subcube(new_refpoint, new_mask.shape):
            self._update_mask(new_threshold, new_mask, new_refpoint)
            self._check_ROI()
            self._check_data()
        elif self._covered_by_new_subcube(new_refpoint, new_mask.shape):
            self._update_data(new_data, new_ROI)
            self._update_mask(new_threshold, new_mask, new_refpoint)
            self._check_ROI()
            self._check_data()
        else:
            # raise ValueError(
            #     "The new input subcube does not cover or "
            #     "is covered by the current largest one."
            # )
            print(
                "Warning: The new input subcube does not cover or "
                "is covered by the current largest one."
            )
            print("Warning: Not updating the MaskCube.")
            # self._update_mask(new_threshold, new_mask, new_refpoint)

    def compute_new_mask(
        self, new_threshold: float, density_cube: np.ndarray, **kargs
    ) -> np.ndarray[bool]:
        """
        Compute the new mask based on the existed data

        Parameters
        ----------
        new_threshold : float
            the new value of density threshold to extract the isolated strucure
        density_cube : np.ndarray
            the original data cube

        Returns
        -------
        new_mask: np.ndarray[bool]
            the new mask corresponding to the new threhsold
        """

        locate_method = kargs.get("locate_method", "peak density")
        if locate_method != "peak density":
            raise ValueError(f"Unsupported locate method: {locate_method!r}")
        if density_cube.shape != tuple(self.original_shape):
            raise ValueError("The density cube must have the original shape.")

        peak = np.unravel_index(np.argmax(self._data), self._data.shape)
        refpoint = self.refpoints[self._get_threshold_of_largest_subcube()]
        seed = tuple((np.asarray(peak) + refpoint) % self.original_shape)
        binary_cube = density_cube >= new_threshold
        if not binary_cube[seed]:
            raise ValueError("The seed is below the new density threshold.")
        tag_cube, _ = _tag_binary_cube(binary_cube, periodic=True)
        return tag_cube == tag_cube[seed]

    def dump(self, file_path: str):
        """
        Dump the MaskCube instance to a pickle file.
        """
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def get_subcube_from_rawcube(
        refpoint: tuple[int, int, int] | np.ndarray,
        shape: tuple[int, int, int] | np.ndarray,
        original_cube: np.ndarray,
        periodic_boundary: bool = True,
    ) -> np.ndarray:
        """Extract an XYZ box from a three-dimensional NumPy array.

        Parameters
        ----------
        refpoint : sequence of int
            Three start coordinates in XYZ order. With periodic boundaries,
            the start may lie outside the original grid.
        shape : sequence of int
            Three nonnegative extents in XYZ order.
        original_cube : numpy.ndarray
            The original three-dimensional array in XYZ order.
        periodic_boundary : bool, optional
            Wrap coordinates along each axis when True (the default).

        Returns
        -------
        numpy.ndarray
            The requested box in XYZ order. A nonwrapping crop is a view.
        """
        if original_cube.ndim != 3 or len(shape) != 3 or len(refpoint) != 3:
            raise ValueError("The cube, shape, and reference point must be 3D.")
        if not all(isinstance(i, (int, np.integer)) for i in (*refpoint, *shape)):
            raise ValueError("The shape and reference point must contain integers.")
        if any(n < 0 for n in shape):
            raise ValueError("The subcube shape cannot be negative.")
        lower = tuple(map(int, refpoint))
        bounds = original_cube.shape
        if periodic_boundary:
            if not all(bounds):
                raise ValueError("A periodic cube cannot have an empty axis.")
            lower = tuple(lo % bound for lo, bound in zip(lower, bounds))
        elif any(not 0 <= lo < bound for lo, bound in zip(lower, bounds)):
            raise ValueError("The start point is out of the raw cube.")

        upper = tuple(lo + int(length) for lo, length in zip(lower, shape))
        if all(hi <= bound for hi, bound in zip(upper, bounds)):
            return original_cube[tuple(slice(lo, hi) for lo, hi in zip(lower, upper))]
        if not periodic_boundary:
            raise ValueError("The bounding box is out of the raw cube.")
        indices = [np.arange(lo, hi) % bound for lo, hi, bound in zip(lower, upper, bounds)]
        return original_cube[np.ix_(*indices)]

    def get_specific_subcube(
        self,
        threshold: float,
        original_cube: np.ndarray = None,
        dataset_name: str = None,
        *,
        axis_order: str | None = None,
    ) -> np.ndarray:
        """Read the periodic box of the mask identified by a threshold.

        Parameters
        ----------
        threshold : float
            Key of the stored mask defining the box.
        original_cube : numpy.ndarray, optional
            Original 3D field in XYZ order. Takes precedence over `dataset_name`.
        dataset_name : str, optional
            HDF5 dataset in this cube's source file.
        axis_order : str, optional
            HDF5 storage order. Defaults to the order in ``phyinfo`` or
            historical ZEUS ZYX. NumPy inputs already use XYZ.

        Returns
        -------
        numpy.ndarray
            The unmasked data in the requested box in XYZ order.

        Notes
        -----
        Supply `original_cube` or `dataset_name`. For HDF5 inputs, only the
        subcube slices are read from the file.
        """
        if threshold not in self.thresholds:
            raise ValueError("The threshold is not in the thresholds.")
        refpoint = self.refpoints[threshold]
        shape = self.masks[threshold].shape
        if original_cube is None and dataset_name is None:
            raise ValueError("Either original_cube or dataset_name must be provided.")
        if original_cube is None:
            if axis_order is None:
                axis_order = self.phyinfo.get("axis_order", "zyx")
            axes = h5_axis_permutation(axis_order)
            with h5py.File(self.file_load_path, "r") as snapshot:
                dataset = snapshot[dataset_name]
                if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 3 or not all(dataset.shape):
                    raise ValueError(f"Dataset {dataset.name!r} must be a nonempty 3D cube.")
                original_shape = tuple(dataset.shape[axis] for axis in axes)
                return _read_h5_subcube(dataset, refpoint, shape, axes, original_shape)
        if dataset_name is not None:
            print(
                "Warning: Both original_cube and dataset_name are provided. "
                "The original_cube will be used."
            )
        return MaskCube.get_subcube_from_rawcube(
            refpoint, shape, original_cube, periodic_boundary=True
        )

    def seed_tracers(self, threshold, tracers_per_cell, *, seed=0):
        """Initialize density-weighted passive particles inside a stored mask.

        Parameters
        ----------
        threshold : float
            Key of the stored core or clump mask.
        tracers_per_cell : int
            Mean number of particles per occupied mask cell. The total is
            this value times the number of occupied cells. Individual cell
            counts are apportioned in proportion to nonnegative densities.
        seed : int or numpy.random.SeedSequence, optional
            Seed for reproducible, uniform random positions within each cell.

        Returns
        -------
        TracerParticles
            Positions in original-grid XYZ pixels. Keep this object and pass
            it to each current-velocity step in the backward sequence.
        """
        if (
            isinstance(tracers_per_cell, (bool, np.bool_))
            or not isinstance(tracers_per_cell, (int, np.integer))
            or tracers_per_cell < 1
        ):
            raise ValueError("tracers_per_cell must be a positive integer.")
        if threshold not in self.masks:
            raise ValueError("The threshold is not in the thresholds.")
        local = np.argwhere(self.masks[threshold])
        if not local.size:
            raise ValueError("The mask must contain at least one voxel.")
        density = self.data(threshold, return_data_type="subcube")[tuple(local.T)]
        if density.dtype.kind not in "buif":
            raise ValueError("Tracer seeding requires real density values.")
        density = density.astype(np.float64, copy=False)
        peak = density.max()
        if not np.isfinite(density).all() or (density < 0).any() or peak == 0:
            raise ValueError("Tracer seeding requires finite, nonnegative density and positive total mass.")

        budget = len(local) * int(tracers_per_cell)
        if budget > np.iinfo(np.intp).max // (3 * np.dtype(np.float64).itemsize):
            raise ValueError("The requested number of tracers exceeds the addressable array size.")
        weights = density / peak
        shares = weights * (budget / weights.sum())
        counts = shares.astype(np.intp)
        extra = budget - int(counts.sum())
        if extra:
            order = np.argsort(counts - shares, kind="stable")
            counts[order[:extra]] += 1

        centers = local + np.asarray(self.refpoints[threshold])
        positions = np.repeat(centers.astype(np.float64), counts, axis=0)
        positions += np.random.default_rng(seed).random(positions.shape) - 0.5
        return TracerParticles(positions)

    def get_previous_structure(
        self,
        threshold: float = 530.48151,
        time_step: float = 4,
        **kwargs
    ):
        """
        Get the previous structure of the subcube by the threshold, using passive tracer.
        
        Parameters
        ----------
        threshold : float, optional
            The threshold of the structure to get the previous one, by default 530.48151 Msun/pc^3.
        time_step : float, optional
            The time step to get the previous structure, by default 4.
        **kwargs : dict
            Additional keyword arguments, including:
            - enlarge_region: int, optional
                The enlarge region of the previous structure, by default 0.
            - gaussian_sigma: float, optional
                The sigma of the Gaussian filter to smooth the mask, by default 2.
            - previous_file_load_path: str or path-like, optional
                Previous snapshot file. The default derives a ZEUS filename.
            - axis_order, density_dataset, velocity_datasets, time_dataset:
                HDF5 settings as in SimCube.load_h5_snapshot. Defaults select
                ZEUS field names and the axis order recorded in ``phyinfo``.
                Cubes without a recorded order use historical ZEUS ZYX.


        Notes
        -----
        - The passive tracer is used, i.e., the tracer is not affected by the each other.
        And tracers do not change the velocity field.
        - The time_step is in the unit of pixel_size. It is 4 in default resolution of
        original data (960^3). More details see the `predict_next_position` method in
        `SimCube` class.
        """
        data, _, mask, refpoint, phyinfo, path, _ = self._trace_previous_region(
            threshold, time_step, kwargs
        )
        return MaskCube(
            data,
            None,
            {threshold: mask},
            {threshold: refpoint},
            internal_id=-abs(int(self.internal_id)),
            snapshot=None if self.snapshot is None else self.snapshot - 1,
            phyinfo=phyinfo,
            file_load_path=path,
            original_shape=self.original_shape,
        )

    def get_previous_structure_current_velocity(
        self, threshold: float = 530.48151, time_step: float = 4, **kwargs
    ) -> "MaskCube | None":
        """Trace a stored structure backward using the current snapshot's velocity.

        Parameters
        ----------
        threshold : float, optional
            Threshold identifying the stored mask to trace.
        time_step : float, optional
            Multiplier that converts velocity to displacement in pixels.
        **kwargs : dict
            Snapshot format options as in `get_previous_structure`.
            `extra_datasets` maps additional fields to previous snapshot HDF5
            datasets. `max_box_voxels` limits the size of the output box.
            Pass ``tracers`` from `seed_tracers` to carry continuous particle
            positions through successive calls. They sample the containing
            cell by default. Set ``interpolate_velocity=True`` to use
            trilinear interpolation of velocity fields sampled at cell centers.

        Returns
        -------
        MaskCube or None
            The traced structure with previous-snapshot velocities for the
            next step, or None when its box exceeds `max_box_voxels`.
        """
        traced = self._trace_previous_region(
            threshold, time_step, kwargs, kwargs.get("extra_datasets"), current_velocity=True
        )
        if traced is None:
            return None
        data, extras, mask, refpoint, phyinfo, path, positions = traced
        phyinfo.setdefault("head_node", (self.snapshot, self.internal_id))
        previous = MaskCube(
            data,
            None,
            {threshold: mask},
            {threshold: refpoint},
            internal_id=-abs(int(self.internal_id)),
            snapshot=None if self.snapshot is None else self.snapshot - 1,
            phyinfo=phyinfo,
            file_load_path=path,
            original_shape=self.original_shape,
        )
        previous._extra_data = extras
        if positions is not None:
            kwargs["tracers"].positions = positions
        return previous

    def _particle_velocities(self, positions, interpolate, velocity_fields, velocity_datasets, axes):
        """Sample current velocity from the periodic box of the particle stencil."""
        grid_shape = tuple(map(int, self.original_shape))
        if interpolate:
            cells = _tracer_cell_indices(np.floor(positions))
        else:
            cells = _tracer_cell_indices(np.floor(positions + 0.5))
        lower = tuple(map(int, cells.min(axis=0)))
        step_width = 2 if interpolate else 1
        shape = tuple(
            min(int(high) - lo + step_width, period)
            for high, lo, period in zip(cells.max(axis=0), lower, grid_shape)
        )

        stored = getattr(self, "_extra_data", {})
        refpoint = self.refpoints[self._get_threshold_of_largest_subcube()]
        origin = tuple((lo - start) % period for lo, start, period in zip(lower, refpoint, grid_shape))
        if interpolate:
            coordinates = ((positions - lower) % grid_shape).T
        else:
            indices = tuple(((cells - lower) % grid_shape).T)

        def sample(field):
            if interpolate:
                if field.dtype.kind == "f" and field.dtype.itemsize not in (4, 8):
                    field = field.astype(np.float64)
                return map_coordinates(field, coordinates, output=np.float64, order=1, mode="grid-wrap")
            return field[indices]

        if all(field in stored and stored[field].shape == self.shape for field in velocity_fields) and all(
            start + size <= extent for start, size, extent in zip(origin, shape, self.shape)
        ):
            region = tuple(slice(start, start + size) for start, size in zip(origin, shape))
            return np.column_stack([sample(stored[field][region]) for field in velocity_fields])

        with h5py.File(self.file_load_path, "r") as snapshot:
            return np.column_stack([
                sample(_read_h5_subcube(snapshot[name], lower, shape, axes, grid_shape))
                for name in velocity_datasets
            ])

    def _trace_previous_region(
        self, threshold, time_step, options, extra_datasets=None, *, current_velocity=False
    ):
        """Sample a predecessor box and propagate its mask on a periodic grid.

        Parameters
        ----------
        threshold : float
            Key of the current mask in XYZ order.
        time_step : float
            Multiplier converting velocity to pixel displacement.
        options : dict
            Snapshot layout and tracing settings from `get_previous_structure`.
        extra_datasets : dict of str to str, optional
            Additional field names mapped to HDF5 dataset paths.
        current_velocity : bool, optional
            Evaluate velocity in the current frame when True. Otherwise use
            previous-frame velocities, as in the legacy tracer.

        Returns
        -------
        tuple or None
            Data, additional fields, mask, XYZ reference point, metadata,
            file path, and continuous particle positions or None. Return
            None if the currentV box exceeds its limit.
        """
        if threshold not in self.masks:
            raise ValueError("The threshold is not in the thresholds.")
        tracers = options.get("tracers")
        if tracers is None:
            local = np.argwhere(self.masks[threshold])
            if not local.size:
                raise ValueError("The mask must contain at least one voxel.")
            indices = tuple(local.T)
        elif not current_velocity or not isinstance(tracers, TracerParticles):
            raise ValueError("Only current-velocity tracing supports a TracerParticles state.")
        interpolate = options.get("interpolate_velocity", False)
        if tracers is not None and not isinstance(interpolate, (bool, np.bool_)):
            raise ValueError("interpolate_velocity must be boolean.")

        path = options.get("previous_file_load_path")
        if path is None:
            prefix, separator, suffix = fspath(self.file_load_path).rpartition(".")
            if not separator or not suffix.isdigit():
                raise ValueError("Provide previous_file_load_path for a non-ZEUS filename.")
            path = f"{prefix}.{int(suffix) - 1:03d}"

        axis_order = options.get("axis_order", self.phyinfo.get("axis_order", "zyx"))
        axes = h5_axis_permutation(axis_order)
        density_dataset = options.get("density_dataset", "gas_density")
        velocity_datasets = options.get(
            "velocity_datasets", ("i_velocity", "j_velocity", "k_velocity")
        )
        if (
            not isinstance(velocity_datasets, (tuple, list))
            or len(velocity_datasets) != 3
            or not all(isinstance(name, str) for name in velocity_datasets)
        ):
            raise ValueError("velocity_datasets must specify three dataset names.")
        time_dataset = options.get("time_dataset", "time")
        enlarge = options.get("enlarge_region", 0)
        if not isinstance(enlarge, (int, np.integer)) or enlarge < 0:
            raise ValueError("enlarge_region must be a nonnegative integer.")
        enlarge = int(enlarge)
        sigma = options.get("gaussian_sigma", 2)
        max_box_voxels = options.get("max_box_voxels") if current_velocity else None
        if max_box_voxels is not None and (
            isinstance(max_box_voxels, (bool, np.bool_))
            or not isinstance(max_box_voxels, (int, np.integer))
            or max_box_voxels <= 0
        ):
            raise ValueError("max_box_voxels must be a positive integer.")

        refpoint = self.refpoints[threshold]
        shape = self.masks[threshold].shape
        original_shape = tuple(int(length) for length in self.original_shape)
        velocity_fields = ("Vx", "Vy", "Vz")
        previous_positions = None
        with ExitStack() as files:
            snapshot = None
            stored = getattr(self, "_extra_data", {})
            if tracers is not None:
                velocities = self._particle_velocities(
                    tracers.positions, interpolate, velocity_fields, velocity_datasets, axes
                )
            elif current_velocity and all(
                field in stored and stored[field].shape == self.shape for field in velocity_fields
            ):
                origin = self._pixel_coordinate_in_subcube(refpoint)
                region = tuple(slice(start, start + length) for start, length in zip(origin, shape))
                velocities = np.column_stack([stored[field][region][indices] for field in velocity_fields])
            else:
                velocity_path = self.file_load_path if current_velocity else path
                velocity_snapshot = files.enter_context(h5py.File(velocity_path, "r"))
                velocities = np.column_stack([
                    _read_h5_subcube(velocity_snapshot[name], refpoint, shape, axes, original_shape)[indices]
                    for name in velocity_datasets
                ])
                if not current_velocity:
                    snapshot = velocity_snapshot

            if tracers is not None:
                previous_positions = tracers.positions - np.multiply(velocities, time_step, dtype=np.float64)
                previous = np.floor(previous_positions + 0.5)
            elif current_velocity:
                previous = local - time_step * velocities
                previous += np.asarray(refpoint)
                previous = np.rint(previous)
            else:
                previous = np.rint(local + np.asarray(refpoint) - time_step * velocities)
            previous = _tracer_cell_indices(previous)
            lower = tuple(int(value) - enlarge for value in previous.min(axis=0))
            prev_shape = tuple(
                int(value) - start + enlarge + 1 for value, start in zip(previous.max(axis=0), lower)
            )
            if max_box_voxels is not None and prod(prev_shape) > int(max_box_voxels):
                return None
            prev_refpoint = tuple(start % length for start, length in zip(lower, original_shape))

            if snapshot is None:
                snapshot = files.enter_context(h5py.File(path, "r"))
            data = _read_h5_subcube(
                snapshot[density_dataset], prev_refpoint, prev_shape, axes, original_shape
            )
            extra_data = {}
            if current_velocity or extra_datasets is not None:
                fields = dict(zip(velocity_fields, velocity_datasets))
                if extra_datasets is not None:
                    fields.update(extra_datasets)
                extra_data = {
                    key: _read_h5_subcube(snapshot[name], prev_refpoint, prev_shape, axes, original_shape)
                    for key, name in fields.items()
                }
            time = None
            if time_dataset is not None and time_dataset in snapshot:
                stored_time = np.asarray(snapshot[time_dataset][()])
                if stored_time.size != 1 or stored_time.dtype.kind not in "fiu":
                    raise ValueError("The time dataset must contain a single real number.")
                time = stored_time.reshape(())[()]

        mask = np.zeros(prev_shape, dtype=np.float32)
        occupied = tuple((previous - lower).T)
        mask[occupied] = 1.0
        mask = gaussian_filter(mask, sigma=sigma) > 0.1
        if previous_positions is not None:
            # Retain cells reached by a particle even for very sparse clouds.
            mask[occupied] = True
        phyinfo = self.phyinfo.copy()
        phyinfo["time"] = time
        phyinfo["axis_order"] = axis_order
        return data, extra_data, mask, prev_refpoint, phyinfo, path, previous_positions

    def find_clump(self, threshold, density_cube: np.ndarray, **kargs):
        """
        Find the clump by the threshold in the density cube. The clump will be stored in
        the mask cube automatically.

        Parameters
        ----------
        threshold : float
            The threshold of the clump
        density_cube : np.ndarray
            The density cube to find the clump, original cube from the hdf5 file.

        Raises
        ------
        ValueError
            The threshold must be positive for clump, different from the core.
        """
        if threshold < 0:
            raise ValueError("Threshold must be positive for clump")
        new_mask = self.compute_new_mask(threshold, density_cube, **kargs)
        new_boxes = SimCube.get_box_of_tags(new_mask, periodic_boundary=True)
        new_refpoint, new_size = new_boxes[np.True_]
        new_data = MaskCube.get_subcube_from_rawcube(
            new_refpoint, new_size, density_cube, periodic_boundary=True
        )
        new_mask = MaskCube.get_subcube_from_rawcube(
            new_refpoint, new_size, new_mask, periodic_boundary=True
        )
        new_ROI = np.ones_like(new_data, dtype=bool)  # ! Future work: add ROI
        self.update_data_mask(new_data, new_ROI, threshold, new_mask, new_refpoint)

    def find_contour(
        self,
        threshold: float,
        parental_threshold: float,
        *,
        source: str,
        density_cube: np.ndarray = None,
        file_load_path=None,
        density_dataset: str = "gas_density",
        axis_order: str | None = None,
    ) -> tuple[np.ndarray, tuple]:
        """Find the density contour containing the peak of a stored structure.

        Parameters
        ----------
        threshold : float
            Positive density cutoff, including voxels at that density.
        parental_threshold : float
            Key of the stored parent mask used to choose the peak.
        source : {'stored', 'snapshot'}
            Use the stored parent density, ROI and membership, or search the
            full periodic snapshot starting at the same peak coordinate.
        density_cube : numpy.ndarray, optional
            Full snapshot density in XYZ order, for `source='snapshot'`.
        file_load_path : str or path-like, optional
            Full snapshot HDF5 path, for `source='snapshot'`. Supply either
            this or `density_cube` when using the snapshot.
        density_dataset : str, optional
            HDF5 density field. Defaults to the ZEUS dataset.
        axis_order : str, optional
            HDF5 storage order. Defaults to the order in ``phyinfo`` or
            historical ZEUS ZYX.

        Returns
        -------
        mask : numpy.ndarray of bool
            The connected contour on the stored parent's box or on the
            bounding box of the snapshot contour.
        refpoint : tuple of int
            Reference point of the returned mask in original XYZ pixels.

        Notes
        -----
        The source cube is unchanged. Contours use face connectivity. In a
        stored box, a candidate voxel must be inside both the ROI and the
        parent membership mask.
        """
        if not isinstance(threshold, Real) or not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("The contour threshold must be a positive finite number.")
        if parental_threshold not in self.masks:
            raise ValueError("The parental threshold is not in the thresholds.")
        if source == "stored" and (density_cube is not None or file_load_path is not None):
            raise ValueError("Snapshot inputs require source='snapshot'.")
        if source == "snapshot" and (density_cube is None) == (file_load_path is None):
            raise ValueError("Provide one of density_cube and file_load_path for the snapshot.")
        if source not in ("stored", "snapshot"):
            raise ValueError("source must be 'stored' or 'snapshot'.")

        density, roi, parent_mask = MaskCube.data(self, parental_threshold, return_data_type="subcube_roi_mask")
        inside = roi & parent_mask & np.isfinite(density)
        if not inside.any():
            raise ValueError("The parent must contain at least one voxel with finite density.")
        peak = np.unravel_index(np.argmax(np.where(inside, density, -np.inf)), density.shape)
        refpoint = self.refpoints[parental_threshold]
        original_shape = tuple(self.original_shape)
        if source == "stored":
            foreground = inside & (density >= threshold)
            # Raw seams inside the crop are already adjacent locally. Only
            # endpoints of boxes spanning a full period can also be adjacent.
            periodic = tuple(length == period for length, period in zip(density.shape, original_shape))
            return self._contour_mask(foreground, peak, periodic), refpoint

        if density_cube is None:
            if axis_order is None:
                axis_order = self.phyinfo.get("axis_order", "zyx")
            axes = h5_axis_permutation(axis_order)
            with h5py.File(file_load_path, "r") as snapshot:
                density_cube = snapshot[density_dataset][...].transpose(axes)
        if density_cube.shape != original_shape:
            raise ValueError("The density cube must have the original shape in XYZ order.")
        seed = tuple((np.asarray(peak) + refpoint) % original_shape)
        mask = self._contour_mask(density_cube >= threshold, seed, True)
        refpoint, shape = SimCube.get_box_of_tags(mask)[True]
        return self.get_subcube_from_rawcube(refpoint, shape, mask), refpoint

    @staticmethod
    def _contour_mask(foreground, seed, periodic):
        if not foreground[seed]:
            raise ValueError("The seed is below the contour threshold.")
        labels, _ = _tag_binary_cube(foreground, periodic)
        return labels == labels[seed]

    def find_core(
        self,
        target_mass: float,
        clump_threshold: float = None,
        **kargs,
    ):
        """
        Find the core by the target mass in the clump. The core will be stored in the
        mask cube automatically.

        Parameters
        ----------
        target_mass : float
            The target mass of the core. It must be negative. For example, -2.0 is used
            for 2.0 Msun, where `-` is used to distinguish from the clump threshold.
        clump_threshold : float, optional
            the threshold of the clump where to find the core, by default the most
            compact clump will be used (the largest positive threshold).

        Notes
        -----
        For details of the core finding, see the `MaskCube.get_fixed_mass_core` method
        as below:
        ```
        Parameters in get_fixed_mass_core
        ----------------------------------
        masked_data: numpy.ndarray
            The masked data. Note it also can be unmasked data.
        target_mass: float
            The target mass of the core.
        kwargs: dict
            The keyword arguments for the function, including:
            tolerance: float, optional
                The relative tolerance of the mass. Default is 0.05.
            max_iteration: int, optional
                The maximum iteration. Default is 50.
            num_sequence: int, optional
                The number of the search sequence. Default is 50.
            refine: bool, optional
                Whether to refine the core mass. Default is True.
        ```
        """

        if target_mass >= 0:
            raise ValueError(
                "Threshold (target_mass) must be negative for core, like -2"
                " for 2 Msun"
            )
        if clump_threshold is None:
            # will use the largest positive threshold (smallest clump) as the
            # density cube
            clump_threshold = max(self.thresholds[self.thresholds > 0])
        else:
            if clump_threshold <= 0:
                raise ValueError("Clump threshold must be positive.")
            elif clump_threshold not in self.thresholds:
                raise ValueError(
                    "Clump threshold is not in the thresholds. If it has to "
                    "be a new threshold, please use find_clump() method first."
                )
        clump_mask = self.masks[clump_threshold]
        clump_refpoint = self.refpoints[clump_threshold]
        # data_refpoint = self.refpoints[self._get_threshold_of_largest_subcube()]
        # relative_coord = MaskCube._compute_relative_coord(
        #     data_refpoint, clump_refpoint, original_shape
        # )
        relative_coord = self._pixel_coordinate_in_subcube(clump_refpoint)
        clump = self._data[
            relative_coord[0] : relative_coord[0] + clump_mask.shape[0],
            relative_coord[1] : relative_coord[1] + clump_mask.shape[1],
            relative_coord[2] : relative_coord[2] + clump_mask.shape[2],
        ]
        clump = clump * clump_mask
        # core will has the same shape as clump which is used to find the core
        if "pixel_length" not in kargs:
            pixel_length = self.phyinfo["pixel_size"]
        else:
            pixel_length = kargs["pixel_length"]
            kargs.pop("pixel_length")  # avoid the repeated keyword
        core_mask = MaskCube.get_fixed_mass_core(
            clump, -target_mass, pixel_length=pixel_length, **kargs
        )
        if isinstance(core_mask, str):
            print("Warning: The core mask is not found. Reason:")
            print(core_mask)
            return {"status": "not found", "message": core_mask}
        elif isinstance(core_mask, np.ndarray):
            self._update_mask(target_mass, core_mask, clump_refpoint)
            return {"status": "found", "message": f"Core with mass {-target_mass} Msun is found."}
        else:
            raise ValueError("How is it possible?")

    def data(self, threshold: float = None, **kwargs) -> np.ndarray | tuple:
        """Return a stored density or auxiliary field for the selected mask.

        Parameters
        ----------
        threshold : float, optional
            Mask key. The default of None selects the largest stored box.
        **kwargs : dict
            ``dataset_name`` selects ``"density"`` by default or an auxiliary
            field stored in the pickle. Use `get_specific_subcube` to read a
            field from the source HDF5. ``return_data_type`` selects the raw
            box (``"subcube"``), the box with the ROI and mask applied
            (``"masked"``, the default), or the box, ROI and mask as a tuple
            (``"subcube_roi_mask"``).

        Returns
        -------
        numpy.ndarray or tuple
            Selected field or the tuple of the field, ROI, and mask.
        """
        valid_args = {"dataset_name", "return_data_type"}
        for arg in kwargs:
            if arg not in valid_args:
                print("Warning:")
                print(f"{arg} is not a valid keyword in MaskCube")
                print("Be careful, it may be ignored.")

        dataset_name = kwargs.get("dataset_name", "density")
        if dataset_name == "density":
            data = self._data
        else:
            stored = getattr(self, "_extra_data", {})
            if dataset_name not in stored:
                raise ValueError(f"The dataset name {dataset_name} is not in the extra data.")
            data = stored[dataset_name]
        return_data_type = kwargs.get("return_data_type", "masked")
        if (threshold is not None) and (threshold not in self.thresholds):
            raise ValueError("The threshold is not in the thresholds.")
        if threshold is None:
            if return_data_type == "subcube":
                return data
            elif return_data_type == "masked":
                return data * self._mask * self.masks[self._get_threshold_of_largest_subcube()]
            elif return_data_type == "subcube_roi_mask":
                return data, self._mask, self.masks[self._get_threshold_of_largest_subcube()]
        else:
            refpoint = self._pixel_coordinate_in_subcube(self.refpoints[threshold])
            shape = self.masks[threshold].shape
            box = tuple(slice(start, start + length) for start, length in zip(refpoint, shape))
            data, roi = data[box], self._mask[box]
            if return_data_type == "subcube":
                return data
            elif return_data_type == "masked":
                return data * roi * self.masks[threshold]
            elif return_data_type == "subcube_roi_mask":
                return data, roi, self.masks[threshold]
            else:
                raise ValueError("The return_data_type is not valid.")

    def geometry_info(self, threshold: float = None) -> tuple:
        density = self.data(threshold=threshold, return_data_type="masked")
        return core_stats.geometry_info(density)

    @staticmethod
    def get_fixed_mass_core(
        masked_data: np.ndarray, target_mass: float, *, periodic_boundary=False, **kwargs
    ) -> np.ndarray | str:
        """
        Get the fixed mass core from the masked data.

        Parameters
        ----------
        masked_data: numpy.ndarray
            The masked data. Note it also can be unmasked data.
        target_mass: float
            The target mass of the core.
        periodic_boundary : bool or sequence of bool, optional
            Periodic axes for isolated 26-neighbor contours, in XYZ order.
            Enable an axis when the supplied box spans its entire period.
            Defaults to open boundaries.
        kwargs: dict
            The keyword arguments for the function, including:
            tolerance: float, optional
                The relative tolerance of the mass. Default is 0.05.
            max_iteration: int, optional
                The maximum iteration. Default is 50.
            num_sequence: int, optional
                The number of the search sequence. Default is 50.
            refine: bool, optional
                Whether to refine the core mass. Default is True.
            locate_method: str, optional
                The method to locate the core. Default is "peak density".
            isolated: bool, optional
                Whether to find the isolated core. Default is True.

        Returns
        -------
        core_mask: numpy.ndarray or string message
            The fixed mass core mask ndarray if any. Otherwise, the string
            message will be returned.

        """
        from .components import _periodic_axes

        periodic = _periodic_axes(periodic_boundary)
        wrap_contours = any(periodic)
        tolerance = kwargs.get("tolerance", 0.05)
        max_iteration = kwargs.get("max_iteration", 20)
        num_sequence = kwargs.get("num_sequence", 50)
        pixel_length = kwargs.get("pixel_length", 0.005)  # in pc
        refine = kwargs.get("refine", True)
        locate_method = kwargs.get("locate_method", "peak density")
        isolated = kwargs.get("isolated", True)
        total_mass = np.sum(masked_data * pixel_length**3)
        # mass in the unit of Msun, 1 pixel = 0.005 pc
        if total_mass < target_mass * (1 - tolerance):
            return "The target mass should be less than the parental mass."

        if total_mass == target_mass or target_mass * (1 - tolerance) < total_mass < target_mass * (1 + tolerance):
            return masked_data > 0  # no negative density

        def _label_contour(masked_data, contour):
            foreground = masked_data >= contour
            if wrap_contours:
                labels, _ = _tag_binary_cube(
                    foreground, periodic, out_dtype=np.uint64, connectivity=26
                )
                return labels
            return cc3d.connected_components(
                foreground, out_dtype=np.uint64, connectivity=26
            )

        def _single_mask(masked_data, contour, seed_point):
            """based on the peak density, find the core."""
            temp_mask2 = _label_contour(masked_data, contour)
            # select the highest density point as the seed point
            # ! Future work: add the option to select the seed point
            seed_label = temp_mask2[seed_point]
            return temp_mask2 == seed_label
        
        # ! this method is not good according to the test
        def _single_mask2(masked_data, contour, seed_point):
            """based on the most dense structure, find the core."""
            if seed_point is not None:
                raise ValueError(
                    "The seed point is not used in the most dense method."
                )
            # choose the most dense isolated structure
            # as the core, which is not necessarily the highest density point
            temp_mask2 = _label_contour(masked_data, contour)
            # select the most dense isolated structure
            densitys = {}
            for label in np.unique(temp_mask2):
                mass_in_contour = np.sum(
                    masked_data[temp_mask2 == label]
                )
                volume = np.sum(temp_mask2 == label)
                densitys[label] = mass_in_contour / volume
            max_label = max(densitys, key=densitys.get)
            return temp_mask2 == max_label
        
        def _multiple_mask(masked_data, contour, seed_point):
            """
            This relaxed the requirement of isolation condition, which means
            no need for cc3d.connected_components.
            """
            temp_mask1 = masked_data >= contour
            # make sure the mask contains the seed point
            if seed_point is not None:
                if not temp_mask1[seed_point]:
                    raise ValueError(
                        "The seed point is not in the mask. "
                        "Please check the seed point."
                    )
            return temp_mask1

        initial_contour_sequence = np.linspace(
            masked_data.max(), masked_data.min(), num_sequence
        )
        rough_contour = np.zeros(2)
        
        if isolated:
            if locate_method == "peak density":
                seed_point = np.unravel_index(np.argmax(masked_data), masked_data.shape)
                mask_method: Callable[[np.ndarray, np.float64, tuple|None],np.ndarray] = _single_mask
            elif locate_method == "most dense":
                seed_point = None
                mask_method = _single_mask2
            else:
                raise ValueError(
                    "This locate method is not supported yet. "
                )
        else:
            seed_point = None
            mask_method = _multiple_mask
        
        for i_contour, contour in enumerate(initial_contour_sequence):
            core_mask = mask_method(masked_data, contour, seed_point)
            mass_in_contour = np.sum(masked_data[core_mask] * pixel_length**3)
            if mass_in_contour >= target_mass:
                rough_contour[1] = contour
                rough_contour[0] = initial_contour_sequence[i_contour - 1]
                break
        else:
            return "The target mass is not reached."
        if mass_in_contour == target_mass or abs(mass_in_contour - target_mass) < target_mass * tolerance:
            return core_mask
        elif refine:
            for _ in range(max_iteration):
                contour = np.mean(rough_contour)
                core_mask = mask_method(masked_data, contour, seed_point)
                mass_in_contour = np.sum(masked_data[core_mask] * pixel_length**3)
                if mass_in_contour == target_mass or abs(mass_in_contour - target_mass) < target_mass * tolerance:
                    break
                elif mass_in_contour > target_mass:
                    rough_contour[1] = contour
                else:
                    rough_contour[0] = contour
            else:
                return "The target mass is not reached with refinement."
            return core_mask
        else:
            return "The target mass is not reached without refinement."

    @staticmethod
    def load_snap_h5_data(
        maskcubes: dict[int, "MaskCube"],
        dataset_name: str,
        file_load_paths: dict[int, str] = None,
        *,
        axis_order: str | None = None,
    ):
        """Load one dataset per snapshot for a group of structures.

        Parameters
        ----------
        maskcubes : dict of MaskCube
            Structures carrying snapshot numbers, paths, and optional stored
            axis orders. Multiple structures in a snapshot share a read.
        dataset_name : str
            Dataset path within each HDF5 snapshot.
        file_load_paths : dict of int to path-like, optional
            Snapshot numbers mapped to input paths. Defaults to the paths
            associated with `maskcubes`.
        axis_order : str, optional
            Override the stored spatial order of all snapshot fields. By
            default each snapshot uses its recorded order when available,
            otherwise historical axis reversal (ZYX for 3D fields).

        Returns
        -------
        dict of int to numpy.ndarray
            Dataset by snapshot number, with spatial fields in XYZ order.
        """
        by_snapshot = {cube.snapshot: cube for cube in (maskcubes or {}).values()}
        if file_load_paths is None:
            file_load_paths = {
                number: cube.file_load_path for number, cube in by_snapshot.items()
            }
        datasets = {}
        for snapshot, file_load_path in file_load_paths.items():
            order = axis_order
            if order is None and snapshot in by_snapshot:
                order = by_snapshot[snapshot].phyinfo.get("axis_order")
            datasets[snapshot] = _read_snapshot_field(file_load_path, dataset_name, order)
        return datasets


class SimCube(DataCube):
    def __init__(self, data, mask, velocity_tuple, phyinfo=None, **kwargs):
        if data is None:
            raise ValueError("Data must be provided")
        if velocity_tuple is None:
            raise ValueError("Velocity tuple must be provided")
        elif not isinstance(velocity_tuple, tuple):
            raise ValueError("Velocity tuple must be a tuple")
        elif len(velocity_tuple) != 3:
            raise ValueError("Velocity tuple must have 3 elements")
        super().__init__(data, mask, phyinfo)
        self.snapshot = kwargs.get("snapshot", None)
        self.vx = velocity_tuple[0]
        self.vy = velocity_tuple[1]
        self.vz = velocity_tuple[2]
        self.compute_speedup = kwargs.get("compute_speedup", True)
        self.file_load_path = kwargs.get("file_load_path", None)
        self.original_shape = kwargs.get("original_shape", self.shape)
        self.block_size = kwargs.get("block_size", (1, 1, 1))

    def info(self, *args):
        super().info(*args)
        if len(args) == 0:
            print(f"Snapshot: {self.snapshot}")
        else:
            for arg in args:
                if arg == "snapshot":
                    print(f"{arg}: {self.snapshot}")
                else:
                    print(f"{arg} is not a valid keyword")

    def __repr__(self):
        return (
            f"simcube in shape of {self.shape} in pixels, with pixel size"
            f"of {self.phyinfo['pixel_size']} {self.phyinfo['length_unit']}. "
            f"Details see {self.__class__.__name__}.info()"
        )

    def __str__(self):
        return (
            f"simcube in shape of {self.shape} in pixels, with pixel size"
            f"of {self.phyinfo['pixel_size']} {self.phyinfo['length_unit']}. "
            f"Details see {self.__class__.__name__}.info()"
        )

    def tag_connected_volume(
        self,
        threshold: float,
        periodic: bool = True,
        sort_volume: bool = True,
        count_pixel_no_less_than: int = 37,
        *,
        out_dtype=np.uint64,
    ) -> np.ndarray:
        """
        Tags connected volume in a binary cube.

        Parameters
        ----------
        threshold: float
            The threshold to binarize the data cube.
        periodic: bool, optional
            Whether to consider the periodic boundary. Default is True.
        sort_volume: bool, optional
            Whether to sort the volume of the tagged volumes. Default is True.
        count_pixel_no_less_than: int, optional
            The count of pixels no less than this value will be tagged.
            Default is 37.
        out_dtype: numpy.dtype or None, optional
            Label dtype. Default is np.uint64. Pass None to let cc3d select
            a suitable unsigned integer dtype.

        Returns
        -------
        tagged_volume: numpy.ndarray
            The labeled volume, using face (6-neighbor) connectivity.

        Notes
        -----
        - Tag 0 is reserved for background and discarded components. The
        remaining tags are sorted by descending volume if `sort_volume` is True.
        - The `count_pixel_no_less_than` is only used when `sort_volume` is
        True.

        """
        if self._data.ndim != 3:
            raise ValueError("Only 3D data cubes are supported.")
        binary_cube = self._data > threshold
        if not (binary_cube.flags.c_contiguous or binary_cube.flags.f_contiguous):
            binary_cube = np.ascontiguousarray(binary_cube)
        labels, num_labels = _tag_binary_cube(binary_cube, periodic, out_dtype)
        if not sort_volume or num_labels == 0:
            return labels

        flat = labels.ravel(order="K")
        foreground = binary_cube.ravel(order="K")
        counts = np.zeros(num_labels + 1, dtype=np.intp)
        for start in range(0, flat.size, _LABEL_CHUNK_SIZE):
            chunk = slice(start, start + _LABEL_CHUNK_SIZE)
            foreground_labels = flat[chunk][foreground[chunk]].astype(np.intp, copy=False)
            chunk_counts = np.bincount(foreground_labels)
            counts[:chunk_counts.size] += chunk_counts
        counts[0] = flat.size - counts.sum()

        sorted_indices = np.argsort(counts)[::-1]
        kept = sorted_indices[
            (sorted_indices != 0) & (counts[sorted_indices] >= count_pixel_no_less_than)
        ]
        label_mapping = np.zeros(num_labels + 1, dtype=labels.dtype)
        label_mapping[kept] = np.arange(1, kept.size + 1, dtype=labels.dtype)

        _remap_labels(labels, binary_cube, label_mapping)
        return labels

    def predict_next_position(
        self,
        tagged_volume: np.ndarray,
        time_step: float | tuple[float, float, float],
        periodic_boundary: bool = True,
        **kwargs,
    ):
        """
        predict the spatial positions of the tagged volumes in the next time
        step.

        Parameters
        ----------
        tagged_volume: numpy.ndarray
            The tagged volume to be predicted.
        time_step: float or tuple of float
            Multiplier converting velocities to displacements in working-grid
            pixels. Use a tuple in XYZ order when the axes have different
            block sizes or pixel lengths.
        periodic_boundary: bool, optional
            Whether to consider the periodic boundary. Default is True.
        method: str, optional
            The method to compute the next position. Default is
            `center of mass`. Available methods are `center of mass`,
            `peak density`. `peak density` method refers to [Offner et al.
            (2022).](https://doi.org/10.1093/mnras/stac2734)

        Returns
        -------
        tagged_volume_new: numpy.ndarray
            The predicted tagged volume.

        Notes
        -----
        This function is dimensional dependent, that is, involving units.
        Default velocity unit is pc/Myr.
        Raw time snap is 0.02 Myr. 1 pixel = 0.005 pc. So the default time
        step is 4 in this function. If downsampled/upsampled in pixels (I call
        them downpixel/uppixel), the time step should be adjusted accordingly,
        e.g., if downsampled by 3 (960^3 --> 320^3), the time step should be
        4/3.
        The `periodic_boundary` is forced to be `True` in this function so far.

        """
        assert len(tagged_volume.shape) == 3, "Only 3D data cube is supported."
        assert (
            tagged_volume.shape
            == self._data.shape
            == self.vx.shape
            == self.vy.shape
            == self.vz.shape
        ), "The shapes of the input data should be the same."
        assert periodic_boundary, "The periodic boundary is forced to be True."
        method = kwargs.get("method", "center of mass")
        if isinstance(time_step, tuple):
            if len(time_step) != 3 or not all(isinstance(step, Real) for step in time_step):
                raise ValueError("time_step must contain three real numbers in XYZ order.")
        else:
            time_step = (time_step,) * 3
        predicted_volume = np.zeros_like(tagged_volume)
        velocities = (self.vx, self.vy, self.vz)
        for tag, box in _iter_tag_boxes(tagged_volume):
            selected = tagged_volume[box] == tag
            # Boolean indexing visits selected cells in the same C order as np.where.
            density = self._data[box][selected]
            if method == "center of mass":
                displacement = tuple(
                    round(np.average(velocity[box][selected], weights=density) * step)
                    for velocity, step in zip(velocities, time_step)
                )
            elif method == "peak density":
                peak = np.argmax(density)
                displacement = tuple(
                    round(velocity[box][selected][peak] * step)
                    for velocity, step in zip(velocities, time_step)
                )
            else:
                raise ValueError("The method is not supported yet.")

            refpoint = tuple(interval.start + shift for interval, shift in zip(box, displacement))
            for slab in product(*_periodic_slices(refpoint, selected.shape, tagged_volume.shape)):
                source, target = zip(*slab)
                predicted_volume[target][selected[source]] = tag
        return predicted_volume

    @staticmethod
    def get_box_of_tags(
        tagged_volume: np.ndarray, periodic_boundary: bool = True
    ) -> dict:
        """
        Compute the axis-aligned bounding box (AABB) of each tag
        in a tagged volume.

        Parameters
        ----------
        tagged_volume: np.ndarray
            The tagged volume.
        periodic_boundary: bool, optional
            Whether to consider periodic boundary conditions. Defaults to True.

        Returns
        -------
        box_of_tags: dict
            A dictionary containing the lower indices and size of the bounding
            box for each tag. The dictionary is structured as follows:
            {
                tag1: ((lower_x, lower_y, lower_z), (size_x, size_y, size_z)),
                tag2: ((lower_x, lower_y, lower_z), (size_x, size_y, size_z)),
                ...
            }

        The lower indices represent the starting indices of the bounding box in
        the original data cube. The size represents the size of the bounding
        box in each dimension. For an axis where a tag occupies both boundary
        planes, the box wraps around the largest gap in its occupied indices.

        Example
        -------
        >>> tagged_volume = np.array(
        [
            [[0, 0, 0, 0], [0, 0, 1, 0], [0, 2, 0, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 2, 0, 0], [2, 2, 0, 2], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        ],
        dtype=np.uint64,
        )
        >>> bounding_boxes = get_box_of_tags(tagged_volume)
        >>> print(bounding_boxes)
        {0: ([0, 0, 0], [5, 4, 4]), 1: ([4, 1, 2], [2, 1, 1]),
        2: ([0, 1, 3], [2, 2, 3]), 3: ([3, 2, 2], [1, 1, 1])}

        """
        if tagged_volume.ndim != 3:
            raise ValueError("The tagged volume must be a 3D array.")
        if not tagged_volume.size:
            return {}

        statistics = None
        if tagged_volume.dtype.kind in "bui" and tagged_volume.dtype.isnative:
            labels = tagged_volume
            if labels.dtype.kind == "i":
                labels = labels.view(np.dtype(f"u{labels.dtype.itemsize}"))
            # Statistics allocate by the largest label, so use the direct
            # calculation for negative and widely spaced integer labels.
            max_label = int(labels.max())
            has_negative_labels = (
                tagged_volume.dtype.kind == "i"
                and max_label > np.iinfo(tagged_volume.dtype).max
            )
            if not has_negative_labels and max_label <= max(1024, labels.size // 32):
                statistics = cc3d.statistics(labels, no_slice_conversion=True)

        if statistics is None:
            tags = np.unique(tagged_volume)
        else:
            counts = statistics["voxel_counts"]
            tags = np.flatnonzero(counts).astype(tagged_volume.dtype, copy=False)

        projection_axes = ((1, 2), (0, 2), (0, 1))
        bounding_boxes = {}
        for tag in tags:
            if statistics is None:
                matches = tagged_volume == tag
                occupied = {
                    axis: np.flatnonzero(matches.any(axis=axes))
                    for axis, axes in enumerate(projection_axes)
                }
                lower_indices = [int(indices.min()) for indices in occupied.values()]
                upper_indices = [int(indices.max()) for indices in occupied.values()]
            else:
                tag_index = int(tag)
                bounds = statistics["bounding_boxes"][tag_index]
                lower_indices = bounds[::2].tolist()
                upper_indices = bounds[1::2].tolist()
                occupied = {}

            if periodic_boundary:
                axes_to_wrap = [
                    axis
                    for axis, length in enumerate(tagged_volume.shape)
                    if length > 2
                    and lower_indices[axis] == 0
                    and upper_indices[axis] == length - 1
                ]
                if axes_to_wrap and statistics is not None:
                    box = tuple(
                        slice(lower, upper + 1)
                        for lower, upper in zip(lower_indices, upper_indices)
                    )
                    subvolume = tagged_volume[box]
                    # If the whole box has fewer other voxels than a plane,
                    # this tag necessarily occupies every plane on that axis.
                    other_voxels = subvolume.size - int(counts[tag_index])
                    axes_to_wrap = [
                        axis
                        for axis in axes_to_wrap
                        if other_voxels >= subvolume.size // subvolume.shape[axis]
                    ]
                    if axes_to_wrap:
                        matches = subvolume == tag
                        occupied = {
                            axis: np.flatnonzero(matches.any(axis=projection_axes[axis]))
                            for axis in axes_to_wrap
                        }

                for axis in axes_to_wrap:
                    indices = occupied[axis]
                    gaps = np.diff(indices)
                    largest_gap = int(np.argmax(gaps))
                    if gaps[largest_gap] > 1:
                        lower_indices[axis] = int(indices[largest_gap + 1])
                        upper_indices[axis] = tagged_volume.shape[axis] + int(
                            indices[largest_gap]
                        )
            size = [upper_indices[i] - lower_indices[i] + 1 for i in range(3)]
            bounding_boxes[tag] = (tuple(lower_indices), tuple(size))

        return bounding_boxes

    @staticmethod
    def get_spatial_overlap(
        tagged_volume1: np.ndarray, tagged_volume2: np.ndarray
    ) -> dict:
        """
        Compute the spatial overlap between two volumes.

        Parameters
        ----------
        tagged_volume1: ndarray
            The first volume. Tagged volumes as 0, 1, 2, ...
        tagged_volume2: ndarray
            The second volume. Tagged volumes as 0, 1, 2, ...

        Returns
        -------
        spatial_overlap: dict
            Each nonzero label in the first volume maps to the sorted labels it
            overlaps in the second volume (including background, if present),
            followed by fractions of the first and second label volumes.

        Notes
        -----
        Only 3D data cubes are supported.

        """
        dimensions = len(tagged_volume1.shape)
        assert dimensions == 3, "Only 3D data cube is supported."
        assert (
            tagged_volume1.shape == tagged_volume2.shape
        ), "The two volumes should have the same shape."

        def equal_neighbors(labels):
            equal = labels[1:] == labels[:-1]
            if labels.dtype.kind == "f":
                missing = np.isnan(labels)
                equal |= missing[1:] & missing[:-1]
            return equal

        # Count the full volume of each destination label. Only voxels that
        # have a source label contribute to the joint counts.
        destination_sizes = {0: 0, np.nan: np.nan}
        joint_sizes = {}
        has_nan_source = False
        with np.nditer(
            (tagged_volume1, tagged_volume2),
            flags=["external_loop", "buffered", "zerosize_ok"],
            buffersize=_LABEL_CHUNK_SIZE,
        ) as chunks:
            for source, destination in chunks:
                nonzero = destination[destination != 0]
                destination_sizes[0] += destination.size - nonzero.size
                labels, counts = np.unique(nonzero, return_counts=True)
                for label, count in zip(labels.tolist(), counts.tolist()):
                    if label == label:
                        destination_sizes[label] = destination_sizes.get(label, 0) + count

                occupied = source != 0
                source = source[occupied]
                if source.size == 0:
                    continue
                destination = destination[occupied]
                # Sort pairs without converting the labels to a common dtype.
                order = np.lexsort((destination, source))
                source = source[order]
                destination = destination[order]
                same_pair = equal_neighbors(source) & equal_neighbors(destination)
                starts = np.r_[0, np.flatnonzero(~same_pair) + 1]
                counts = np.diff(starts, append=source.size)
                for source_label, destination_label, count in zip(
                    source[starts].tolist(), destination[starts].tolist(), counts.tolist()
                ):
                    if source_label != source_label:
                        has_nan_source = True
                        continue
                    if destination_label != destination_label:
                        destination_label = np.nan
                    row = joint_sizes.setdefault(source_label, {})
                    row[destination_label] = row.get(destination_label, 0) + count

        result = {}
        for source_label, row in sorted(joint_sizes.items()):
            labels = sorted(row, key=lambda label: (label is np.nan, label))
            counts = np.array([row[label] for label in labels], dtype=np.float64)
            destination_totals = np.array([destination_sizes[label] for label in labels])
            ratio_over_source = counts / counts.sum()
            # A NaN is returned by np.unique but never matches in an equality
            # comparison, which is what defined the original overlap fractions.
            if labels[-1] is np.nan:
                ratio_over_source[-1] = 0
            result[tagged_volume1.dtype.type(source_label)] = (
                np.array(labels, dtype=tagged_volume2.dtype),
                ratio_over_source,
                counts / destination_totals,
            )
        if has_nan_source:
            result[tagged_volume1.dtype.type(np.nan)] = (
                np.empty(0, dtype=tagged_volume2.dtype),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        return result

    @staticmethod
    def load_h5_snapshot(
        file_load_path,
        *,
        density_dataset="density",
        velocity_datasets=("vx", "vy", "vz"),
        time_dataset="time",
        axis_order="xyz",
        block_size=(1, 1, 1),
        mask=None,
        phyinfo=None,
        snapshot=None,
        time=None,
    ) -> "SimCube":
        """Load a simulation snapshot from HDF5.

        Parameters
        ----------
        file_load_path : str or path-like
            Path to the snapshot file.
        density_dataset : str, optional
            HDF5 dataset for a real, nonempty 3D density field.
        velocity_datasets : sequence of str, optional
            HDF5 datasets for the X, Y and Z velocity components, in that
            order. Each must match the density dataset's shape and axis order.
        time_dataset : str or None, optional
            HDF5 dataset containing a scalar time, if present. The time can
            also be supplied explicitly or through `phyinfo`.
        axis_order : str, optional
            Storage order of every spatial dataset. Defaults to ``"xyz"``,
            which keeps the axis order unchanged. Specify ``"zyx"`` for a
            ZEUS-MP file exposed by HDF5 in ZYX order, or another permutation
            for other layouts. The loaded arrays always use XYZ order.
        block_size : tuple of int, optional
            Block lengths in XYZ order. Each must divide its original axis
            length. By default, the full-resolution grid is loaded.
        mask : numpy.ndarray of bool, optional
            Mask on the original grid in XYZ order. A reduced cell is masked
            in if any original cell in its block is masked in.
        phyinfo : dict, optional
            Physical information. The pixel size, if supplied, refers to the
            original grid. The loader records the source layout in
            ``phyinfo['axis_order']``.
        snapshot : int, optional
            Snapshot number.
        time : float, optional
            Snapshot time, overriding the time from `phyinfo` or the dataset.

        Returns
        -------
        simcube : SimCube
            Simulation cube with `original_shape` and `block_size` in XYZ order.

        Notes
        -----
        Reduction averages density and computes density-weighted velocity in
        each block. Velocity is set to zero in blocks with zero total density.
        """
        return SimCube._load_h5_snapshot(
            file_load_path,
            density_dataset,
            velocity_datasets,
            time_dataset,
            axis_order,
            block_size,
            mask,
            phyinfo,
            snapshot,
            time,
        )

    @staticmethod
    def load_zeus_snapshot(file_load_path=None, **kwargs) -> "SimCube":
        """Load a ZEUS snapshot from HDF5.

        Parameters
        ----------
        file_load_path : str or path-like
            Path to the snapshot file.
        **kwargs : dict
            Optional `compute_speedup` (default True) selects 3-by-3-by-3
            blocks. `snapshot`, `time`, `mask` and `phyinfo` are accepted as
            in `load_h5_snapshot`. `phyinfo` can override the ZEUS defaults.

        Returns
        -------
        simcube : SimCube
            The simulation cube object.

        Notes
        -----
        This loader reads the historical ZEUS field names in ZYX storage
        order, and preserves zero padding of incomplete blocks. Use
        `load_h5_snapshot` to declare a different layout or field mapping.
        """
        phyinfo = {
            "pixel_size": 0.005,
            "boundary": "perodic",
            "length_unit": "pc",
            "time_unit": "Myr",
            "value_unit": "Msun/pc^3",
        }
        overrides = kwargs.get("phyinfo")
        if overrides is not None:
            phyinfo.update(overrides)
        snapshot = kwargs.get("snapshot")
        block_size = (3, 3, 3) if kwargs.get("compute_speedup", True) else (1, 1, 1)
        simcube = SimCube._load_h5_snapshot(
            file_load_path,
            "gas_density",
            ("i_velocity", "j_velocity", "k_velocity"),
            "time",
            "zyx",
            block_size,
            kwargs.get("mask"),
            phyinfo,
            snapshot,
            kwargs.get("time"),
            allow_partial_blocks=True,
        )
        print(f"Snapshot {snapshot} loaded from {file_load_path}")
        return simcube

    @staticmethod
    def _load_h5_snapshot(
        file_load_path,
        density_dataset,
        velocity_datasets,
        time_dataset,
        axis_order,
        block_size,
        mask,
        phyinfo,
        snapshot,
        time,
        *,
        allow_partial_blocks=False,
    ) -> "SimCube":
        if file_load_path is None:
            raise ValueError("The file path must be provided.")
        axes = h5_axis_permutation(axis_order)
        if (
            not isinstance(velocity_datasets, (tuple, list))
            or len(velocity_datasets) != 3
            or not all(isinstance(name, str) for name in velocity_datasets)
        ):
            raise ValueError("velocity_datasets must specify three dataset names.")
        if (
            not isinstance(block_size, (tuple, list))
            or len(block_size) != 3
            or any(
                isinstance(length, (bool, np.bool_))
                or not isinstance(length, (int, np.integer))
                or length < 1
                for length in block_size
            )
        ):
            raise ValueError("block_size must contain three positive integers.")
        if phyinfo is not None and not isinstance(phyinfo, dict):
            raise ValueError("Physical information must be a dictionary")

        metadata = {} if phyinfo is None else phyinfo.copy()
        metadata["axis_order"] = axis_order
        block_size = tuple(int(length) for length in block_size)
        reduce_grid = block_size != (1, 1, 1)
        with h5py.File(file_load_path, "r") as f:
            density_source = f[density_dataset]
            if (
                not isinstance(density_source, h5py.Dataset)
                or density_source.ndim != 3
                or any(length == 0 for length in density_source.shape)
                or density_source.dtype.kind not in "buif"
            ):
                raise ValueError("The density dataset must be a nonempty real 3D array.")
            original_shape = tuple(density_source.shape[axis] for axis in axes)
            if not allow_partial_blocks and any(
                length % block for length, block in zip(original_shape, block_size)
            ):
                raise ValueError("block_size must divide the original grid along each axis.")
            if mask is not None:
                if not isinstance(mask, np.ndarray) or mask.dtype != bool:
                    raise ValueError("Mask must be boolean")
                if mask.shape != original_shape:
                    raise ValueError("Mask shape does not match data shape")
            velocity_sources = tuple(f[name] for name in velocity_datasets)
            if any(
                not isinstance(source, h5py.Dataset)
                or source.shape != density_source.shape
                or source.dtype.kind not in "buif"
                for source in velocity_sources
            ):
                raise ValueError("Velocity datasets must be real arrays matching the density shape.")
            if time is not None:
                metadata["time"] = time
            elif "time" not in metadata and time_dataset is not None and time_dataset in f:
                stored_time = np.asarray(f[time_dataset][()])
                if stored_time.size != 1 or stored_time.dtype.kind not in "fiu":
                    raise ValueError("The time dataset must contain a single real number.")
                metadata["time"] = stored_time.reshape(())[()]

            density = density_source[...].transpose(axes)
            if reduce_grid:
                sum_dtype = np.float64 if density.dtype.kind in "bui" else density.dtype
                density_sum = block_reduce(density, block_size, np.sum, func_kwargs={"dtype": sum_dtype})
                zero_density = density_sum == 0
            velocities = []
            for source in velocity_sources:
                velocity = source[...].transpose(axes)
                if reduce_grid:
                    weight_dtype = np.result_type(velocity, density)
                    if weight_dtype.kind in "bui":
                        velocity = np.multiply(velocity, density, dtype=np.float64)
                    elif weight_dtype == velocity.dtype:
                        np.multiply(velocity, density, out=velocity)
                    else:
                        velocity = velocity * density
                    weighted_sum = block_reduce(velocity, block_size, np.sum)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        velocity = weighted_sum / density_sum
                    velocity[zero_density] = 0
                velocities.append(velocity)

        if reduce_grid:
            density = block_reduce(density, block_size, np.mean)
            if mask is not None:
                mask = block_reduce(mask, block_size, np.any)
        return SimCube(
            density,
            mask,
            tuple(velocities),
            phyinfo=metadata,
            snapshot=snapshot,
            compute_speedup=reduce_grid,
            file_load_path=file_load_path,
            original_shape=original_shape,
            block_size=block_size,
        )


class CoreCube(MaskCube):
    """
    The CoreCube class is used to store the clump and core data, with velocity and B-field
    information compared to the MaskCube class.

    Parameters
    ----------
    data: numpy.ndarray
        The data cube of density.
    extra_data: dict[str, numpy.ndarray]
        The extra data for the core cube.
    ROI: numpy.ndarray
        The region of interest (ROI) mask.
    masks: dict
        The masks for different thresholds.
    refpoints: dict
        The reference points for different thresholds.
    internal_id: int
        The internal ID of the mask cube.
    snapshot: int, optional
        The snapshot number. Default is None.
    phyinfo: dict, optional
        The physical information. Default is None.
    **kwargs:
        - file_load_path: str
            The file path to load the data.
        - original_shape: tuple
            The original shape of the raw data cube. Default is
            (960,960,960).

    Notes
    -----
    - The mask cube is used to store the clump and core data.
    - The masks and refpoints are stored in a dictionary with the
    thresholds as the keys.
        - thresholds: float, positive number defining the threshold for
        the clump mask. The negative number defining the threshold for the
        core mask. For example, -2.0 is used for the core mask meaning the
        mass of the core is 2.0 Msun. 20.0 is used for the clump mask
        meaning the density threshold is 20.0 Msun/pc^3. The units are
        defined in the phyinfo.
    - The internal ID is used to identify different cores within the same
    snapshot.
        - when the internal ID is positive, it is from positive evolution tracking
        by the predicted-spatial-overlap method.
        - when the internal ID is negative, it is from the reverse tracking by
        the particle tracing to the previous snapshot, due to the amorphous core
        ancestor.

    """

    def __init__(
        self,
        data: np.ndarray,
        extra_data: dict[str, np.ndarray],
        ROI: np.ndarray,
        masks: dict,
        refpoints: dict,
        internal_id: int,
        snapshot: int = None,
        phyinfo: dict = None,
        **kwargs,
    ):  
        for key in extra_data.keys():
            if extra_data[key].shape != data.shape:
                raise ValueError(
                    f"Shape of new data and new extra data should be the same. {key} is not the same."
                )
        super().__init__(
            data, ROI, masks, refpoints, internal_id, snapshot, phyinfo, **kwargs
        )
        self._extra_data = extra_data

    def info(self, *args):
        super().info(*args)
        if len(args) == 0:
            print(f"Extra data: {list(self._extra_data.keys())}")
        else:
            for arg in args:
                if arg == "_":
                    print(f"{arg}: {list(self._extra_data.keys())}")
                else:
                    print(f"{arg} is not a valid keyword")

    def __repr__(self):
        return (
            f"corecube in shape of {self.shape} in pixels, with pixel size"
            f"of {self.phyinfo['pixel_size']} {self.phyinfo['length_unit']}. "
            f"Details see {self.__class__.__name__}.info()"
        )

    def __str__(self):
        return (
            f"corecube in shape of {self.shape} in pixels, with pixel size"
            f"of {self.phyinfo['pixel_size']} {self.phyinfo['length_unit']}. "
            f"Details see {self.__class__.__name__}.info()"
        )
        
    def __eq__(self, value):
        if not isinstance(value, CoreCube):
            return False
        if not super().__eq__(value):
            return False
        # extra data is a dictionary, so we need to compare the keys and values
        if self._extra_data.keys() != value._extra_data.keys():
            return False
        for key in self._extra_data.keys():
            if not np.allclose(self._extra_data[key], value._extra_data[key]):
                return False
        return True

    def data(self, threshold: float = -2, dataset_name="density", return_data_type="masked") -> np.ndarray | tuple:
        """Return a stored density or auxiliary field for the selected mask.

        Parameters
        ----------
        threshold : float, optional
            Mask key, defaulting to -2. Pass None for the largest box.
        dataset_name : str, optional
            ``"density"`` or the name of a stored auxiliary field.
        return_data_type : str, optional
            ``"subcube"``, ``"masked"`` (the default), or
            ``"subcube_roi_mask"`` as in `MaskCube.data`.

        Returns
        -------
        numpy.ndarray or tuple
            Selected field or the tuple of the field, ROI, and mask.
        """
        return super().data(threshold=threshold, dataset_name=dataset_name, return_data_type=return_data_type)
    
    def find_core(
        self,
        target_mass: float,
        parental_threshold: float = None,
        **kargs,
    ):
        """
        Find the core by the target mass in the parental structure. The core will be stored in the
        mask cube automatically. Enhance the MaskCube.find_core() method.

        Parameters
        ----------
        target_mass : float
            The target mass of the core. It must be negative. For example, -2.0 is used
            for 2.0 Msun, where `-` is used to distinguish from the clump threshold.
        parental_threshold : float, optional
            the threshold of the parental structure. The default is None, which means
            the largest volume core (mast massive) will be used. The threshold can be
            negative.
        Notes
        -----
        For details of the core finding, see the `MaskCube.get_fixed_mass_core` method
        as below:
        ```
        Parameters in get_fixed_mass_core
        ----------------------------------
        masked_data: numpy.ndarray
            The masked data. Note it also can be unmasked data.
        target_mass: float
            The target mass of the core.
        kwargs: dict
            The keyword arguments for the function, including:
            tolerance: float, optional
                The relative tolerance of the mass. Default is 0.05.
            max_iteration: int, optional
                The maximum iteration. Default is 50.
            num_sequence: int, optional
                The number of the search sequence. Default is 50.
            refine: bool, optional
                Whether to refine the core mass. Default is True.
        ```
        """

        if target_mass >= 0:
            raise ValueError(
                "Threshold (target_mass) must be negative for core, like -2"
                " for 2 Msun"
            )
        if parental_threshold is None:
            # will use the most massive core as the parental structure
            parental_threshold = min(self.thresholds[self.thresholds < 0])
        if isinstance(parental_threshold, Real):
            if parental_threshold not in self.masks:
                raise ValueError("The parental threshold is not in the thresholds.")
            clump_mask = self.masks[parental_threshold]
            clump_refpoint = self.refpoints[parental_threshold]
        elif parental_threshold == "top10":
            # specificaly for the previous structure finding
            # |target_mass| > 2
            clump_mask = np.ones_like(self.masks[-2])
            clump_refpoint = self.refpoints[-2]
        else:
            raise ValueError("The parental threshold must be a number or 'top10'.")
            
        # data_refpoint = self.refpoints[self._get_threshold_of_largest_subcube()]
        # relative_coord = MaskCube._compute_relative_coord(
        #     data_refpoint, clump_refpoint, original_shape
        # )
        relative_coord = self._pixel_coordinate_in_subcube(clump_refpoint)
        clump = self._data[
            relative_coord[0] : relative_coord[0] + clump_mask.shape[0],
            relative_coord[1] : relative_coord[1] + clump_mask.shape[1],
            relative_coord[2] : relative_coord[2] + clump_mask.shape[2],
        ]
        clump = clump * clump_mask
        # core will has the same shape as clump which is used to find the core
        if "pixel_length" not in kargs:
            pixel_length = self.phyinfo["pixel_size"]
        else:
            pixel_length = kargs["pixel_length"]
            kargs.pop("pixel_length")  # avoid the repeated keyword
        core_mask = MaskCube.get_fixed_mass_core(
            clump, -target_mass, pixel_length=pixel_length, **kargs
        )
        if isinstance(core_mask, str):
            print("Warning: The core mask is not found. Reason:")
            print(core_mask)
            return {"status": "not found", "message": core_mask}
        elif isinstance(core_mask, np.ndarray):
            self._update_mask(target_mass, core_mask, clump_refpoint)
            return {
                "status": "found",
                "message": f"Core with mass {-target_mass} Msun is found.",
            }
        else:
            raise ValueError("How is it possible?")
    
    # ! unfinished TODO
    def get_previous_structure(self, current_clump:MaskCube, threshold = -2, time_step = 4, **kwargs):
        """get previous fixed mass core structure using the clump information.

        Parameters
        ----------
        current_clump : MaskCube
            The current clump to find the previous clump (same as the core instance currently used).
        threshold : int, optional
            The mass of the core, by default -2
        time_step : int, optional
            the time step bewteen snapshots, by default 4
        **kwargs : dict
            The keyword arguments for the function, including:
            enlarge_region: int, optional
                The enlarge region of the mask cube. Default is 0.
                It is used to enlarge the subcube of the previous clump.
            gaussian_sigma: float, optional
                The sigma of the Gaussian filter to smooth the data. Default is 2.
                It is used to smooth the clump mask before finding the core.
            - clump_threshold: float, optional
                Density threshold of the current clump. The default is 530.48151.
            - previous_file_load_path, axis_order, density_dataset,
              velocity_datasets, time_dataset:
                Snapshot settings as in MaskCube.get_previous_structure.

        Returns
        -------
        corecube : CoreCube or dict
            The previous core if found, or the result of the failed search.
        """
        # still locate at the peak density
        # invserse corecube + enlarged box == clump in the previous snapshot
        # find 2 solar mass core within the clump, relaxing the isolation condition
        
        snapshot_options = {
            name: kwargs[name] for name in (
                "previous_file_load_path", "axis_order", "density_dataset",
                "velocity_datasets", "time_dataset"
            ) if name in kwargs
        }
        if "clump_threshold" in kwargs:
            snapshot_options["threshold"] = kwargs["clump_threshold"]
        maskcube = current_clump.get_previous_structure(time_step=time_step, **snapshot_options)
        # find previous core in the maskcube without the isolation condition
        res_dict = maskcube.find_core(
            target_mass=threshold,  # 2 solar mass core
            isolated = False
        )
        if res_dict["status"] != "found":
            print(
                f"Warning: Quick finding fails. Trying to enlarge the region and find core."
            )
            enlarge_region = kwargs.get("enlarge_region", 20)
            gaussian_sigma = kwargs.get("gaussian_sigma", 2)
            trial_times = kwargs.get("trial_times", 3)
            for _ in range(trial_times): # 3 times to try
                maskcube = current_clump.get_previous_structure(
                    time_step=time_step, enlarge_region=enlarge_region,
                    gaussian_sigma=gaussian_sigma, **snapshot_options
                )
                res_dict = maskcube.find_core(
                    target_mass=threshold,  # 2 solar mass core
                    isolated = False
                )
                if res_dict["status"] == "found":
                    print(
                        f"Core with mass {-threshold} Msun is found in the previous snapshot."
                    )
                    break
            
        if res_dict["status"] != "found":
            print(
                f"Warning: Core with mass {-threshold} Msun is not found even after enlarging the region."
            )
            return res_dict
        
        data, ROI, mask = maskcube.data(threshold=threshold, return_data_type="subcube_roi_mask")
        extra_data = {}
        corecube = CoreCube(data, extra_data,ROI, 
                            {threshold: mask}, 
                            {threshold: maskcube.refpoints[threshold]},
                            internal_id=maskcube.internal_id,
                            snapshot=maskcube.snapshot,
                            phyinfo=maskcube.phyinfo,
                            file_load_path=maskcube.file_load_path,
                            original_shape=maskcube.original_shape)
        return corecube

    def get_previous_core(self, threshold=-2, time_step=4, **kwargs):
        """
        Get the previous core, using passive tracer method.
        
        Parameters
        ----------
        threshold : float, optional
            The mass threshold of the core, by default -2.
        time_step : float, optional
            The time step to get the previous structure, by default 4.
        **kwargs : dict
            Additional keyword arguments, including:
            - enlarge_region: int, optional
                The enlarge region of the previous structure, by default 0.
            - gaussian_sigma: float, optional
                The sigma of the Gaussian filter to smooth the mask, by default 2.
            - previous_file_load_path, axis_order, density_dataset,
              velocity_datasets, time_dataset:
                Snapshot settings as in MaskCube.get_previous_structure.
            - extra_datasets: dict, optional
                Output fields mapped to HDF5 datasets. The default reads
                ZEUS magnetic fields and gravitational potential.


        Notes
        -----
        - The passive tracer is used, i.e., the tracer is not affected by the each other.
        And tracers do not change the velocity field.
        - The time_step is in the unit of pixel_size. It is 4 in default resolution of
        original data (960^3). More details see the `predict_next_position` method in
        `SimCube` class.
        """
        return self._get_previous_core(threshold, time_step, kwargs)

    def get_previous_core_current_velocity(self, threshold=-2, time_step=4, **kwargs) -> "CoreCube | None":
        """Trace a stored core backward using the current snapshot's velocity.

        Parameters
        ----------
        threshold : float, optional
            Threshold identifying the stored mask to trace.
        time_step : float, optional
            Multiplier that converts velocity to displacement in pixels.
        **kwargs : dict
            Snapshot format and tracing options as in `get_previous_core`.
            ``max_box_voxels`` limits the size of the output box. Pass
            ``tracers`` from `seed_tracers` to carry continuous positions.
            They use velocities from the containing cell by default.
            ``interpolate_velocity=True`` uses trilinear interpolation of
            velocity fields sampled at cell centers.

        Returns
        -------
        CoreCube or None
            The traced core with fields sampled from the previous snapshot,
            or None when its box exceeds `max_box_voxels`.

        Notes
        -----
        The tracer uses stored Vx, Vy and Vz where they cover its sampling
        region. Otherwise the velocity components are read from the current
        snapshot. The separate particle state is advanced only when a
        predecessor is returned.
        """
        return self._get_previous_core(threshold, time_step, kwargs, current_velocity=True)

    def _get_previous_core(self, threshold, time_step, options, *, current_velocity=False):
        extra_datasets = options.get(
            "extra_datasets",
            {"Bx": "i_mag_field", "By": "j_mag_field", "Bz": "k_mag_field", "Gp": "grav_pot"},
        )
        traced = self._trace_previous_region(
            threshold, time_step, options, extra_datasets, current_velocity=current_velocity
        )
        if traced is None:
            return None
        data, extras, mask, refpoint, phyinfo, path, positions = traced
        phyinfo.setdefault("head_node", (self.snapshot, self.internal_id))
        previous = CoreCube(
            data,
            extras,
            None,
            {threshold: mask},
            {threshold: refpoint},
            internal_id=-abs(int(self.internal_id)),
            snapshot=None if self.snapshot is None else self.snapshot - 1,
            phyinfo=phyinfo,
            file_load_path=path,
            original_shape=self.original_shape,
        )
        if positions is not None:
            options["tracers"].positions = positions
        return previous

    def update_data_mask(
        self, new_data, new_extra_data, new_ROI, new_threshold, new_mask, new_refpoint
    ):
        for key in new_extra_data.keys():
            if new_extra_data[key].shape != new_data.shape:
                raise ValueError(
                    f"Shape of new data and new extra data should be the same. {key} is not the same."
                )
        self._extra_data = new_extra_data

        super().update_data_mask(
            new_data, new_ROI, new_threshold, new_mask, new_refpoint
        )
        
    def get_extra_data_from_h5(self, threshold, *, axis_order=None):
        """Add the ZEUS velocity, magnetic field, and potential to this core.

        Parameters
        ----------
        threshold : float
            Key of the stored mask defining the periodic XYZ crop.
        axis_order : str, optional
            Storage order of the snapshot fields. Defaults to the order
            recorded in ``phyinfo`` or historical ZEUS ZYX.
        """
        if threshold not in self.thresholds:
            raise ValueError(
                f"The threshold {threshold} is not in the thresholds: {self.thresholds}"
            )
        fields = {
            "Vx": "i_velocity", "Vy": "j_velocity", "Vz": "k_velocity",
            "Bx": "i_mag_field", "By": "j_mag_field", "Bz": "k_mag_field",
            "Gp": "grav_pot",
        }
        extra_data = {
            name: self.get_specific_subcube(threshold, dataset_name=dataset, axis_order=axis_order)
            for name, dataset in fields.items()
        }
        self._extra_data.update(extra_data)

    def dump(self, file_path):
        """
        Dump the CoreCube instance to a pickle file.
        """
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

@dataclass(frozen=True)
class NestedCoreResult:
    """One peak-anchored fixed-mass search outcome.

    Attributes
    ----------
    path : pathlib.Path
        Input pickle path.
    core : CoreCube or None
        New object with both mass masks when a contour was found.
    status : str
        Outcome described by `nest_core_batch`.
    used_snapshot : bool
        Whether HDF5 data were used.
    mass : float or None
        Measured target mass in the input mass units.
    peak : tuple of int
        Original peak position in global XYZ cells.
    search_domain : {'parent_clump', 'raw_density'}
        Domain where the contour was found or the search ended.
    """

    path: Path
    core: CoreCube | None
    status: str
    used_snapshot: bool
    mass: float | None
    peak: tuple[int, int, int]
    search_domain: str = "raw_density"


def _nested_peak_contour(data, seed, periodic, target, tolerance, floor, voxel_volume, source, grow, domain=None):
    """Search representable density levels with a fixed peak and open crop faces."""
    peak = data[seed]
    if not np.isfinite(peak) or peak <= floor:
        return "no_contour", None, None
    # A larger contour must include every source voxel.
    if grow:
        source_density = data[source]
        if not np.isfinite(source_density).all() or np.any(source_density <= floor):
            return "no_contour", None, None
        peak = min(peak, source_density.min())
    valid = np.isfinite(data) & (data > floor)
    if domain is not None:
        valid &= domain
    mass_min, mass_max = target * (1 - tolerance), target * (1 + tolerance)
    source_count = len(source[0])
    dtype = data.dtype.type
    floating = data.dtype.kind == "f"
    if floating:
        low = dtype(floor)
        if float(low) <= floor:
            low = np.nextafter(low, dtype(np.inf))
        high = peak
    else:
        low, high = int(floor) + 1, int(peak)

    def evaluate(level):
        foreground = valid & (data >= level)
        if any(periodic):
            labels, _ = _tag_binary_cube(foreground, periodic, connectivity=26)
        else:
            labels = cc3d.connected_components(foreground, connectivity=26)
        mask = labels == labels[seed]
        del labels
        mass = float(data[mask].sum(dtype=np.float64) * voxel_volume)
        shared = np.count_nonzero(mask[source])
        if mass > mass_max or (not grow and shared != np.count_nonzero(mask)):
            return "large", None, None
        if _touches_open_face(mask, periodic):
            return "clipped", None, None
        if mass < mass_min or (grow and shared != source_count):
            return "small", None, None
        return "found", mask, mass

    first = evaluate(low)
    if first[0] == "found":
        return first
    if first[0] == "small":
        return "no_contour", None, None
    if low == high:
        return first if first[0] == "clipped" else ("no_contour", None, None)
    last = evaluate(high)
    if last[0] in ("found", "clipped"):
        return last
    if last[0] == "large":
        return "no_contour", None, None

    # A clipped contour can only gain voxels outside the window. Search
    # above it for a closed solution before requesting a larger window.
    low_status, high_status = first[0], last[0]
    while low < high:
        middle = dtype(float(low) + (float(high) - float(low)) / 2) if floating else (low + high) // 2
        if not low < middle < high:
            break
        trial = evaluate(middle)
        if trial[0] == "found":
            return trial
        if trial[0] in ("large", "clipped"):
            low = middle
            low_status = trial[0]
        else:
            high = middle
            high_status = trial[0]
    return ("clipped" if "clipped" in (low_status, high_status) else "no_contour"), None, None


def _touches_open_face(mask, periodic):
    """Check only the faces whose opposite face is outside the known window."""
    return any(mask.take(0, axis=axis).any() or mask.take(-1, axis=axis).any()
               for axis, wraps in enumerate(periodic) if not wraps)


def _nested_contour_in_window(data, seed, periodic, target, tolerance, floor, voxel_volume, source, grow,
                              parent_connectivity):
    """Certify the target contour within an optional lower-density parent."""
    args = (data, seed, periodic, target, tolerance, floor, voxel_volume, source, grow)
    if parent_connectivity is None:
        return _nested_peak_contour(*args)
    foreground = np.isfinite(data) & (data > floor)
    if not foreground[seed]:
        return "no_contour", None, None
    if any(periodic):
        parents, _ = _tag_binary_cube(foreground, periodic, connectivity=parent_connectivity)
    else:
        parents = cc3d.connected_components(foreground, connectivity=parent_connectivity)
    parent = parents == parents[seed]
    del foreground, parents
    if _touches_open_face(parent, periodic):
        status, mask, mass = _nested_peak_contour(*args)
        if status == "found" and np.all(parent[mask]):
            return status, mask, mass
        return "clipped", None, None
    return _nested_peak_contour(*args, domain=parent)


class _NestedSnapshot:
    """Share lazily loaded density tiles across nested searches in one frame."""

    def __init__(self, dataset, axes, grid):
        if (not isinstance(dataset, h5py.Dataset) or dataset.ndim != 3
                or tuple(dataset.shape[axis] for axis in axes) != grid
                or dataset.dtype.kind not in "iuf"):
            raise ValueError("The density dataset must be real and match the original XYZ grid.")
        self.dataset, self.axes, self.grid = dataset, axes, grid
        backing = dataset.chunks or (8, 32, min(256, dataset.shape[2]))
        self.tile_shape = tuple(min(length, backing[axis]) for length, axis in zip(grid, axes))
        self.tiles = {}

    def read_field(self, name, origin, shape):
        """Read an output field using the same wrapped grid as its density."""
        field = self.dataset.file[name]
        if field.id == self.dataset.id:
            return self.read(origin, shape)
        return _read_h5_subcube(field, origin, shape, self.axes, self.grid)

    def read(self, origin, shape):
        """Assemble an XYZ window using the shared periodic slice geometry."""
        data = np.empty(shape, dtype=self.dataset.dtype)
        for slab in product(*_periodic_slices(origin, shape, self.grid)):
            destination, source = zip(*slab)
            ranges = (range(part.start // step, (part.stop - 1) // step + 1)
                      for part, step in zip(source, self.tile_shape))
            for key in product(*ranges):
                lower = tuple(i * n for i, n in zip(key, self.tile_shape))
                if key not in self.tiles:
                    size = tuple(min(n, limit - lo) for n, limit, lo in zip(self.tile_shape, self.grid, lower))
                    self.tiles[key] = _read_h5_subcube(self.dataset, lower, size, self.axes, self.grid)
                tile = self.tiles[key]
                starts = tuple(max(lo, part.start) for lo, part in zip(lower, source))
                stops = tuple(min(lo + n, part.stop) for lo, n, part in zip(lower, tile.shape, source))
                take = tuple(slice(a - lo, b - lo) for a, b, lo in zip(starts, stops, lower))
                put = tuple(slice(a - part.start + out.start, b - part.start + out.start)
                            for a, b, part, out in zip(starts, stops, source, destination))
                data[put] = tile[take]
        return data


def _nest_saved_core(cube, path, get_snapshot, options):
    """Test the stored box, then expand around the original mask as needed."""
    target, source_mass, tolerance, floor, parent_connectivity, fallback_floor, limit, extras = options
    source_key = -source_mass
    grid = tuple(map(int, cube.original_shape))
    source_origin = cube.refpoints[source_key]
    saved_key = cube._get_threshold_of_largest_subcube()
    saved_origin = tuple(map(int, cube.refpoints[saved_key]))
    data, saved_roi, _ = cube.data(None, return_data_type="subcube_roi_mask")
    saved_shape = data.shape
    if any(length > period for length, period in zip(saved_shape, grid)):
        raise ValueError(f"The saved box in {path} spans more than one period.")
    source_points = tuple((local + int(start) - lo) % period for local, start, lo, period in
                          zip(np.nonzero(cube.masks[source_key]), source_origin, saved_origin, grid))
    if any(np.any(points >= n) for points, n in zip(source_points, saved_shape)):
        raise ValueError(f"The source mask in {path} lies outside its saved box.")
    in_roi = saved_roi[source_points]
    source_points = tuple(points[in_roi] for points in source_points)
    densities = data[source_points]
    positive = np.isfinite(densities) & (densities > 0)
    if not positive.any():
        raise ValueError(f"The source mask in {path} has no finite positive-density peak.")
    peak_index = np.argmax(np.where(positive, densities, -np.inf))
    seed_local = tuple(int(points[peak_index]) for points in source_points)
    peak = tuple((a + b) % n for a, b, n in zip(saved_origin, seed_local, grid))
    pixel_length = cube.phyinfo["pixel_size"]
    if not isfinite(pixel_length) or pixel_length <= 0:
        raise ValueError(f"The saved pixel_size must be positive and finite in {path}.")
    voxel_volume = float(pixel_length) ** 3
    offset = (0, 0, 0)
    shape = saved_shape
    origin = saved_origin
    snapshot = None
    max_shape = tuple(max(1, n // 3) for n in grid)
    needs_density = not saved_roi.all()
    search_domain = "parent_clump" if parent_connectivity is not None else "raw_density"

    while True:
        source = tuple(points - start for points, start in zip(source_points, offset))
        seed = tuple(point - lo for point, lo in zip(seed_local, offset))
        periodic = tuple(n == total for n, total in zip(shape, grid))
        if needs_density:
            status = "clipped"
        else:
            status, mask, mass = _nested_contour_in_window(
                data, seed, periodic, target, tolerance, floor, voxel_volume, source, target > source_mass,
                parent_connectivity,
            )
        if status == "found":
            break
        wider = shape if needs_density else tuple(
            min(cap, n + 2 * max(4, n // 4)) for n, cap in zip(shape, max_shape)
        )
        at_limit = (
            any(n > cap for n, cap in zip(shape, max_shape))
            or (limit is not None and prod(wider) > limit)
            or (not needs_density and wider == shape)
        )
        if search_domain == "parent_clump" and (status == "no_contour" or (at_limit and not needs_density)):
            search_domain = "raw_density"
            parent_connectivity = None
            floor = fallback_floor
            continue
        if status != "clipped":
            return NestedCoreResult(path, None, status, snapshot is not None, None, peak, search_domain)
        if at_limit:
            return NestedCoreResult(path, None, "window_limit", snapshot is not None, None, peak, search_domain)
        if snapshot is None:
            snapshot = get_snapshot(cube)
            if snapshot is None:
                return NestedCoreResult(path, None, "missing_snapshot", False, None, peak, search_domain)
        if wider != shape:
            offset = tuple(a - (new - old) // 2 for a, new, old in zip(offset, wider, shape))
            shape = wider
            origin = tuple(a + b for a, b in zip(saved_origin, offset))
        data = snapshot.read(origin, shape)
        needs_density = False

    extents = [np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis))) for axis in range(3)]
    lower = tuple(min(int(span[0]), -start) for span, start in zip(extents, offset))
    upper = tuple(max(int(span[-1]) + 1, size - start) for span, size, start in zip(extents, saved_shape, offset))
    keep = tuple(slice(a, b) for a, b in zip(lower, upper))
    output_origin = tuple((a + b) % n for a, b, n in zip(origin, lower, grid))
    output_shape = tuple(b - a for a, b in zip(lower, upper))
    old_mask = np.zeros(output_shape, dtype=bool)
    old_mask[tuple(points - lo for points, lo in zip(source, lower))] = True
    extra_fields = {}
    saved_lower = tuple(a + b for a, b in zip(offset, lower))
    if all(0 <= a and a + size <= n for a, size, n in zip(saved_lower, output_shape, saved_shape)):
        slices = tuple(slice(a, a + n) for a, n in zip(saved_lower, output_shape))
        extra_fields.update({name: np.ascontiguousarray(values[slices]) for name, values in cube._extra_data.items()})
    requested = {alias: name for alias, name in extras.items() if alias not in extra_fields}
    if requested:
        snapshot = snapshot or get_snapshot(cube)
        if snapshot is None:
            return NestedCoreResult(path, None, "missing_snapshot", False, None, peak, search_domain)
        for alias, name in requested.items():
            extra_fields[alias] = snapshot.read_field(name, output_origin, output_shape)
    phyinfo = dict(
        cube.phyinfo, nested_peak=peak, nested_source_mass=source_mass, nested_target_mass=target,
        nested_search_domain=search_domain,
    )
    if snapshot is not None:
        phyinfo["axis_order"] = "".join("xyz"[axis] for axis in np.argsort(snapshot.axes))
    output = CoreCube(
        np.ascontiguousarray(data[keep]), extra_fields, None,
        {source_key: old_mask, -target: np.ascontiguousarray(mask[keep])},
        {source_key: output_origin, -target: output_origin}, cube.internal_id,
        snapshot=cube.snapshot, phyinfo=phyinfo,
        file_load_path=cube.file_load_path if snapshot is None else snapshot.dataset.file.filename,
        original_shape=grid,
    )
    return NestedCoreResult(path, output, "found", snapshot is not None, mass, peak, search_domain)


def nest_core_batch(
    target_list, h5_list=None, *, target_mass, source_mass=2.0, mass_tolerance=0.05,
    density_floor=0.0, parent_connectivity=None, fallback_density_floor=0.0,
    density_dataset="gas_density", axis_order=None,
    max_box_voxels=None, extra_datasets=None,
):
    """Yield nested fixed-mass cores at the peaks of saved CoreCube pickles.

    Parameters
    ----------
    target_list : iterable of path-like or mapping
        Saved core pickle paths with a ``snapNNN`` filename token, or snapshot
        numbers mapped to ordered pickle paths.
    h5_list : mapping of int to path-like, optional
        Override the HDF5 source by snapshot. Other paths come from the pickle.
    target_mass, source_mass : float
        Distinct positive masses in the input mass units. The negative
        values are the keys of the target and source masks, respectively.
    mass_tolerance : float, optional
        Maximum fractional error on the target mass. Defaults to 0.05.
    density_floor : float, optional
        Density floor in input density units. With a parent clump search it
        defines the parent. Otherwise it limits the raw density search.
    parent_connectivity : {6, 18, 26}, optional
        First search the peak's parent component at the density floor, using
        this connectivity. If no contour there qualifies, reuse the same
        window and peak to search the surrounding raw density.
    fallback_density_floor : float, optional
        Minimum density for the raw search after the parent search fails.
        Defaults to zero. Has no effect when searching raw density directly.
        Must be no greater than ``density_floor`` for the parent search.
    density_dataset : str, optional
        Source density dataset. Defaults to ``"gas_density"``.
    axis_order : str, optional
        HDF5 storage order. Defaults to the pickle metadata, or legacy ZYX.
    max_box_voxels : int, optional
        Additional limit on the cell count of an HDF5 search window. Each
        expanded axis is capped at one third of its original grid length
        (rounded down, at least one cell). The saved box is searched first
        even if it exceeds the expansion limit.
    extra_datasets : mapping of str to str, optional
        Additional output field names mapped to HDF5 dataset names. Stored
        fields are retained when they already cover the result.

    Yields
    ------
    NestedCoreResult
        The input path, new CoreCube if found, status, whether the snapshot
        was used, measured target mass, the original peak in XYZ, and the
        domain where the search ended.
        Status is ``found``, ``no_contour``, ``missing_snapshot``, or
        ``window_limit``.

    Notes
    -----
    Uses peak-connected 26-neighbor density contours. A larger target must
    contain the original mask. A smaller target stays inside it. The
    contour can extend across the original grid's periodic faces. The output
    keeps the saved box and extends it only as far as the new mask requires.
    Each required density tile in a snapshot is loaded only once, and the
    input pickles are streamed one at a time.
    """
    for name, value in (("target_mass", target_mass), ("source_mass", source_mass),
                        ("mass_tolerance", mass_tolerance), ("density_floor", density_floor),
                        ("fallback_density_floor", fallback_density_floor)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
    if min(target_mass, source_mass) <= 0 or target_mass == source_mass:
        raise ValueError("target_mass and source_mass must be positive and different.")
    if not 0 <= mass_tolerance < 1 or density_floor < 0:
        raise ValueError("mass_tolerance must be in [0, 1) and density_floor nonnegative.")
    if parent_connectivity is not None and (
        not isinstance(parent_connectivity, (int, np.integer)) or parent_connectivity not in (6, 18, 26)
    ):
        raise ValueError("parent_connectivity must be 6, 18, 26, or None.")
    if fallback_density_floor < 0 or (parent_connectivity is not None and fallback_density_floor > density_floor):
        raise ValueError("fallback_density_floor must be nonnegative and no greater than the parent density_floor.")
    if max_box_voxels is not None and (type(max_box_voxels) is not int or max_box_voxels < 1):
        raise ValueError("max_box_voxels must be a positive integer.")
    if axis_order is not None:
        h5_axis_permutation(axis_order)
    h5_list = {} if h5_list is None else h5_list
    extra_datasets = {} if extra_datasets is None else dict(extra_datasets)
    if not isinstance(density_dataset, str) or not density_dataset or not all(
        isinstance(name, str) and name for pair in extra_datasets.items() for name in pair
    ):
        raise ValueError("HDF5 dataset names and aliases must be nonempty strings.")
    options = (target_mass, source_mass, mass_tolerance, density_floor, parent_connectivity,
               fallback_density_floor, max_box_voxels, extra_datasets)
    groups = {}
    if hasattr(target_list, "items"):
        for snap, paths in target_list.items():
            groups.setdefault(int(snap), []).extend(map(Path, paths))
    else:
        for path in map(Path, target_list):
            match = re.search(r"snap(\d+)", path.name)
            if match is None:
                raise ValueError(f"Group {path} by snapshot explicitly or include a snapNNN filename token.")
            groups.setdefault(int(match[1]), []).append(path)

    for snap, paths in sorted(groups.items()):
        with ExitStack() as files:
            handles, readers = {}, {}

            def get_snapshot(cube):
                path = Path(h5_list.get(snap, cube.file_load_path)).resolve()
                if not path.is_file():
                    return None
                order = cube.phyinfo.get("axis_order", "zyx") if axis_order is None else axis_order
                key = path, order, tuple(cube.original_shape)
                if key not in readers:
                    if path not in handles:
                        handles[path] = files.enter_context(h5py.File(path, "r"))
                    readers[key] = _NestedSnapshot(handles[path][density_dataset], h5_axis_permutation(order), key[2])
                return readers[key]

            for path in paths:
                with path.open("rb") as stream:
                    cube = pickle.load(stream)
                if not isinstance(cube, CoreCube) or cube.snapshot != snap or -source_mass not in cube.masks:
                    raise ValueError(f"{path} must contain a CoreCube for snapshot {snap} with a {-source_mass:g} mask.")
                yield _nest_saved_core(cube, path, get_snapshot, options)


# test the class
if __name__ == "__main__":

    # data = np.random.rand(3, 3, 4)
    # mask = np.ones((3, 3, 4), dtype=bool)
    # cube = DataCube(data, mask, phyinfo={"pixel_size": 0.005, "boundary": "periodic"})
    # print("==== Test datacube ====")
    # print(cube)
    # cube.info()
    # # since mask is mutable, the class will be changed if we change the mask element
    # print("==== Test datacube after modify an element of mask ====")
    # mask[0, 0, 0] = False
    # cube.info()
    # # but if we create a same named variable, the class will not be changed
    # print("==== Test datacube after asign new value for mask ====")
    # mask = np.zeros((3, 3, 4), dtype=bool)
    # cube.info()
    # # above point is a little bit dangerous, we should avoid this kind of operation
    # in the future
    # # we can use the class to change the mask
    # print("==== Test datacube after change mask using class method ====")
    # # or cube._mask = np.zeros((3, 3, 4), dtype=bool)
    # cube._mask[0, 0, 0] = True
    # cube.info()
    # print("==== Test maskcube ====")
    # cube2 = MaskCube(
    #     data,
    #     mask,
    #     {1: mask},
    #     {1: [0, 0, 0]},
    #     0,
    #     file_load_path="test.h5",
    #     phyinfo={"pixel_size": 0.005, "boundary": "periodic", "length_unit": "pc"},
    # )
    # print(cube2)
    # cube2.info()

    # # --- test the method of MaskCube ---
    # original = np.arange(5 * 5 * 5).reshape(5, 5, 5)
    # print(original)
    # original_ = np.roll(original, 0, axis=0)
    # original_ = np.roll(original_, 0, axis=1)
    # original_ = np.roll(original_, -1, axis=2)
    # data = original_[0:4, 0:2, 0:3]
    # ROI = np.ones_like(data, dtype=bool)
    # masks = {1: np.ones_like(data, dtype=bool)}
    # refpoints = {1: (0, 0, 1)}
    # maskcube = MaskCube(
    #     data,
    #     ROI,
    #     masks,
    #     refpoints,
    #     internal_id=0,
    #     snapshot=40,
    #     file_load_path="test.h5",
    #     phyinfo={"pixel_size": 0.005,
    #              "boundary": "periodic", "length_unit": "pc"},
    #     original_shape=(5, 5, 5),
    # )
    # maskcube.info()
    # ## -------- the pixel coordinate in the subcube --------
    # print(maskcube._data)
    # print(maskcube._in_largest_subcube((3, 0, 3)))
    # print(original[(3, 0, 3)])
    # # generate a series of random coordinates
    # np.random.seed(0)
    # coords = np.random.randint(0, 5, (1000, 3))
    # # print(coords)
    # for coord in coords:
    #     coord = tuple(coord)
    #     print(
    #         "Two methods equal: ",
    #         maskcube._in_largest_subcube(coord)
    #         == MaskCube._in_subcube(coord, (0, 0, 1), data.shape, (5, 5, 5)),
    #     )
    #     if maskcube._in_largest_subcube(coord):
    #         new_coord = maskcube._pixel_coordinate_in_subcube(coord)
    #         # print(new_coord)
    #         # print(maskcube._data[new_coord])
    #         print(original[coord] == maskcube._data[new_coord])

    # -------- the new subcube update method--------
    # np.random.seed(10)
    # coords = np.random.randint(0, 5, (1000, 3))
    # sizes = np.random.randint(1, 6, (1000, 3))
    # print(
    #     "Current largest subcube: ",
    #     maskcube.refpoints[maskcube._get_threshold_of_largest_subcube()],
    #     maskcube.masks[maskcube._get_threshold_of_largest_subcube()].shape,
    # )
    # for coord, size in zip(coords, sizes):
    #     # coord = (0,0,1)
    #     # size = (1,1,2)
    #     coord = tuple(coord)
    #     size = tuple(size)
    #     if maskcube._covered_by_new_subcube(coord, size):
    #         print("Covered by new subcube: ", np.array(coord), np.array(size))
    #         temp = MaskCube.get_subcube_from_rawcube(coord, size, original)
    #         relative_coord = MaskCube._compute_relative_coord(
    #             coord,
    #             maskcube.refpoints[maskcube._get_threshold_of_largest_subcube()],
    #             (5, 5, 5),
    #         )
    #         temp_ = temp[
    #             relative_coord[0]: relative_coord[0] + maskcube.shape[0],
    #             relative_coord[1]: relative_coord[1] + maskcube.shape[1],
    #             relative_coord[2]: relative_coord[2] + maskcube.shape[2],
    #         ]
    #         print((maskcube._data == temp_).all())
    #     if maskcube._cover_new_subcube(coord, size):
    #         print("Cover new subcube: ", np.array(coord), np.array(size))
    #         temp = MaskCube.get_subcube_from_rawcube(coord, size, original)
    #         relative_coord = maskcube._pixel_coordinate_in_subcube(
    #             coord)
    #         temp_ = maskcube._data[
    #             relative_coord[0]: relative_coord[0] + size[0],
    #             relative_coord[1]: relative_coord[1] + size[1],
    #             relative_coord[2]: relative_coord[2] + size[2],
    #         ]
    #         print((temp == temp_).all())
    #         # pass
    #     else:
    #         # print("Third: ", np.array(coord), np.array(size))
    #         pass

    # ------- dump and load -------
    # maskcube.dump("test.pkl")
    with open(
        "/data/shibo/CoresProject/seed1234/clump_core_data/clump_core_snap045_id001.pickle",
        "rb",
    ) as f:
        maskcube_: MaskCube = pickle.load(f)
    print(maskcube_)
    maskcube_.info()
    # print(maskcube_.data(1, return_data_type="density_roi_mask"))
    print(maskcube_.geometry_info())
    with h5py.File(f"{maskcube_.file_load_path}", "r") as f:
        den = f["gas_density"][...].T
        vx = f["i_velocity"][...].T
        vy = f["j_velocity"][...].T
        vz = f["k_velocity"][...].T

    tempa = maskcube_.get_previous_structure(-2, vx, vy, vz)
    # tempa = maskcube_.get_previous_structure2(-2)

    tempa.dump("testa.pkl")

    with open("testa.pkl", "rb") as f:
        maskcube_a: MaskCube = pickle.load(f)
    print(maskcube_a)
    maskcube_a.info()
