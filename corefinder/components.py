"""Lossless voxel membership and metadata for connected density components."""

import hashlib
import json
import math
from dataclasses import dataclass
from os import PathLike, fspath

import h5py
import numpy as np
from skimage.measure import block_reduce

from .core_finder import _read_h5_subcube, _tag_binary_cube, h5_axis_permutation


@dataclass
class Component:
    """One connected component on an XYZ working grid.

    Attributes
    ----------
    component_id : int
        Stable one-based ID in order of the smallest C-order voxel index.
    source_label : int
        Label in the input volume before stable IDs were assigned.
    voxel_indices : numpy.ndarray
        Sorted C-order linear indices in the full working grid.
    refpoint, shape : tuple of int
        Origin and extent of the smallest axis-aligned box, which may wrap.
    seed : tuple of int
        Native XYZ coordinate of the first voxel in C order.
    voxel_count : int
        Number of member voxels.
    mass : float
        Sum of member densities multiplied by the working voxel volume.
    volume_rank : int
        One-based rank by decreasing voxel count, with ties broken by ID.
    status : str
        Classification assigned by the caller.
    grid_shape : tuple of int
        XYZ shape of the full working grid.
    pixel_size : tuple of float
        Working voxel lengths in XYZ order.
    checksum : str
        SHA-256 of the C-order indices encoded as little-endian uint64.
    """

    component_id: int
    source_label: int
    voxel_indices: np.ndarray
    refpoint: tuple
    shape: tuple
    seed: tuple
    voxel_count: int
    mass: float
    volume_rank: int
    status: str
    grid_shape: tuple
    pixel_size: tuple
    checksum: str


def _connectivity_stencil(connectivity):
    if isinstance(connectivity, (int, np.integer)):
        if connectivity not in (6, 18, 26):
            raise ValueError("connectivity must be 6, 18, 26, or a custom stencil.")
        return int(connectivity)
    stencil = np.asarray(connectivity, dtype=bool)
    if (
        stencil.shape != (3, 3, 3)
        or not stencil[1, 1, 1]
        or not np.array_equal(stencil, stencil[::-1, ::-1, ::-1])
    ):
        raise ValueError("The custom stencil must be centered and symmetric with shape (3, 3, 3).")
    return stencil


def _periodic_axes(periodic):
    if isinstance(periodic, (bool, np.bool_)):
        return (bool(periodic),) * 3
    if not isinstance(periodic, (list, tuple, np.ndarray)) or np.shape(periodic) != (3,):
        raise ValueError("periodic must be a boolean or three axis flags.")
    if not all(isinstance(value, (bool, np.bool_)) for value in periodic):
        raise ValueError("The periodic axis flags must be boolean.")
    return tuple(bool(value) for value in periodic)


def label_components(density, threshold, *, connectivity=6, periodic=True):
    """Label all components in an XYZ density grid.

    Parameters
    ----------
    density : array_like
        Three-dimensional density grid in XYZ order.
    threshold : float
        Voxels with density strictly above this value are foreground.
    connectivity : {6, 18, 26} or numpy.ndarray of bool, optional
        Number of neighbors or a centered, symmetric 3 by 3 by 3 stencil.
    periodic : bool or sequence of bool, optional
        Periodic boundary setting, optionally specified for each XYZ axis.

    Returns
    -------
    numpy.ndarray
        Unsigned integer labels. Zero denotes the below-threshold background.
    """
    density = np.asarray(density)
    if density.ndim != 3 or density.dtype.kind not in "buif":
        raise ValueError("density must be a real 3D array.")
    stencil = _connectivity_stencil(connectivity)
    axes = _periodic_axes(periodic)
    if not density.size:
        return np.zeros(density.shape, dtype=np.uint16)
    labels, _ = _tag_binary_cube(density > threshold, axes, connectivity=stencil)
    return labels


def _pixel_lengths(pixel_size):
    lengths = np.asarray(pixel_size, dtype=np.float64)
    if lengths.ndim == 0:
        lengths = np.repeat(lengths, 3)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("pixel_size must contain positive, finite lengths.")
    return tuple(float(value) for value in lengths)


def _index_dtype(shape):
    size = math.prod(shape)
    return np.uint32 if size <= 2**32 else np.uint64


def _checksum(indices):
    return hashlib.sha256(np.ascontiguousarray(indices, dtype="<u8")).hexdigest()


def _bounding_box(coords, grid_shape):
    origin, shape = [], []
    for axis, length in zip(coords, grid_shape):
        occupied = np.unique(axis)
        gaps = np.diff(occupied, append=int(occupied[0]) + length)
        cut = int(np.argmax(gaps))
        span = length - int(gaps[cut]) + 1
        origin.append(0 if span == length else int(occupied[(cut + 1) % occupied.size]))
        shape.append(span)
    return tuple(origin), tuple(shape)


def build_components(labels, density, *, pixel_size=1.0):
    """Build lossless records from positively labeled voxels.

    Parameters
    ----------
    labels : numpy.ndarray
        Nonnegative integer labels in XYZ order with zero for background.
    density : numpy.ndarray
        Density on the same grid.
    pixel_size : float or sequence of float, optional
        Edge lengths of working grid voxels. Defaults to unit lengths.

    Returns
    -------
    list of Component
        Records ordered by component ID. Every positive label is included.
    """
    labels = np.asarray(labels)
    density = np.asarray(density)
    if labels.ndim != 3 or labels.shape != density.shape or labels.dtype.kind not in "bui":
        raise ValueError("labels must be an integer 3D array with the same shape as density.")
    grid_shape = labels.shape
    pixel_size = _pixel_lengths(pixel_size)
    if labels.flags.c_contiguous or labels.flags.f_contiguous:
        flat = labels.ravel(order="K")
        indices = np.flatnonzero(flat)
        occupied_labels = flat[indices]
        if not labels.flags.c_contiguous:
            indices = np.ravel_multi_index(
                np.unravel_index(indices, grid_shape, order="F"), grid_shape
            )
    else:
        coords = np.nonzero(labels)
        indices = np.ravel_multi_index(coords, grid_shape)
        occupied_labels = labels[coords]
    if not indices.size:
        return []
    if np.any(occupied_labels < 0):
        raise ValueError("labels must be nonnegative.")

    order = np.lexsort((indices, occupied_labels))
    indices = indices[order].astype(_index_dtype(grid_shape), copy=False)
    occupied_labels = occupied_labels[order]
    starts = np.r_[0, np.flatnonzero(occupied_labels[1:] != occupied_labels[:-1]) + 1]
    stops = np.r_[starts[1:], indices.size]
    voxel_volume = math.prod(pixel_size)
    records = []
    for start, stop in zip(starts, stops):
        voxels = indices[start:stop]
        coords = np.unravel_index(voxels, grid_shape)
        refpoint, shape = _bounding_box(coords, grid_shape)
        records.append(
            Component(
                component_id=0,
                source_label=int(occupied_labels[start]),
                voxel_indices=voxels,
                refpoint=refpoint,
                shape=shape,
                seed=tuple(int(axis[0]) for axis in coords),
                voxel_count=voxels.size,
                mass=float(density[coords].sum(dtype=np.float64) * voxel_volume),
                volume_rank=0,
                status="unclassified",
                grid_shape=grid_shape,
                pixel_size=pixel_size,
                checksum=_checksum(voxels),
            )
        )
    records.sort(key=lambda component: int(component.voxel_indices[0]))
    for component_id, component in enumerate(records, start=1):
        component.component_id = component_id
    for rank, component in enumerate(
        sorted(records, key=lambda component: -component.voxel_count), start=1
    ):
        component.volume_rank = rank
    return records


def _json_type(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, PathLike):
        return fspath(value)
    raise TypeError(f"Cannot serialize component metadata of type {type(value).__name__}.")


def write_components(group, components, *, storage, metadata):
    """Write one snapshot of component records to an HDF5 group.

    Parameters
    ----------
    group : h5py.Group
        Destination group, which must be empty.
    components : iterable of Component
        The records, including any components excluded from tracking.
    storage : {'indices', 'less_data'}
        Store the exact index arrays or the information to reconstruct them.
    metadata : dict
        Snapshot metadata. ``grid_shape`` and ``pixel_size`` describe the
        working grid. ``density_threshold``, ``periodic`` and ``connectivity``
        record the segmentation settings for ``less_data`` reconstruction.
    """
    if storage not in ("indices", "less_data"):
        raise ValueError("storage must be 'indices' or 'less_data'.")
    if len(group) or group.attrs:
        raise ValueError("The destination group must be empty.")
    records = list(components)
    metadata = dict(metadata)
    if records:
        metadata.setdefault("grid_shape", records[0].grid_shape)
        metadata.setdefault("pixel_size", records[0].pixel_size)
    if "grid_shape" not in metadata:
        raise ValueError("Component metadata must specify grid_shape for an empty catalogue.")
    grid_shape = tuple(metadata["grid_shape"])
    if len(grid_shape) != 3 or any(
        not isinstance(value, (int, np.integer)) or value < 0 for value in grid_shape
    ):
        raise ValueError("grid_shape must contain three nonnegative dimensions.")
    if storage == "less_data" and "density_threshold" not in metadata:
        raise ValueError("less_data metadata must specify density_threshold.")
    pixel_size = _pixel_lengths(metadata.get("pixel_size", 1.0))
    if any(
        record.grid_shape != grid_shape or record.pixel_size != pixel_size
        for record in records
    ):
        raise ValueError("All component records must agree with the working grid metadata.")
    metadata_json = json.dumps(metadata, default=_json_type)

    group.attrs["schema_version"] = 1
    group.attrs["storage"] = storage
    group.attrs["metadata"] = metadata_json
    for field in ("component_id", "source_label", "voxel_count", "volume_rank"):
        group.create_dataset(field, data=[getattr(record, field) for record in records], dtype="u8")
    for field in ("refpoint", "shape", "seed"):
        values = np.asarray([getattr(record, field) for record in records], dtype="u8")
        group.create_dataset(field, data=values.reshape(-1, 3))
    group.create_dataset("mass", data=[record.mass for record in records], dtype="f8")
    group.create_dataset(
        "status", data=[record.status for record in records], dtype=h5py.string_dtype("utf-8")
    )
    group.create_dataset(
        "checksum", data=[record.checksum.encode("ascii") for record in records], dtype="S64"
    )

    if storage == "indices":
        offsets = np.r_[np.uint64(0), np.cumsum(group["voxel_count"][:], dtype=np.uint64)]
        group.create_dataset("offsets", data=offsets)
        data = group.create_dataset(
            "voxel_indices", (int(offsets[-1]),), dtype=_index_dtype(grid_shape)
        )
        for record, left, right in zip(records, offsets[:-1], offsets[1:]):
            data[int(left):int(right)] = record.voxel_indices


def _working_density(density, metadata):
    """Resolve the working density grid and its storage-to-XYZ permutation.

    Parameters
    ----------
    density : numpy.ndarray or h5py.Dataset
        A working grid or original snapshot. NumPy arrays use XYZ order;
        HDF5 datasets use the metadata's declared storage order.
    metadata : dict
        Component catalogue metadata describing the grid sizes, binning,
        and source axis order.

    Returns
    -------
    density : numpy.ndarray or h5py.Dataset
        Working density source, reduced in memory when required.
    axes : tuple of int
        Transpose axes to obtain XYZ from this source.
    """
    block_size = tuple(metadata.get("block_size", (1, 1, 1)))
    grid_shape = tuple(metadata["grid_shape"])
    if isinstance(density, h5py.Dataset):
        if density.ndim != 3:
            raise ValueError("The supplied density dataset must have three axes.")
        axes = h5_axis_permutation(metadata.get("axis_order", "xyz"))
        source_shape = tuple(density.shape[axis] for axis in axes)
    else:
        density = np.asarray(density)
        axes = (0, 1, 2)
        source_shape = density.shape
    if source_shape == grid_shape:
        return density, axes
    if (
        block_size == (1, 1, 1)
        or source_shape != tuple(metadata.get("original_shape", ()))
    ):
        raise ValueError("The supplied density source has the wrong grid shape.")
    density = block_reduce(density[...].transpose(axes), block_size, np.mean)
    if density.shape != grid_shape:
        raise ValueError("The reduced density does not match the catalogue grid shape.")
    return density, (0, 1, 2)


def _reconstruct_indices(density, axes, record, metadata):
    refpoint, shape, grid_shape = record.refpoint, record.shape, record.grid_shape
    if isinstance(density, h5py.Dataset):
        crop = _read_h5_subcube(density, refpoint, shape, axes, grid_shape)
    elif all(
        start + extent <= period
        for start, extent, period in zip(refpoint, shape, grid_shape)
    ):
        bounds = tuple(slice(start, start + extent) for start, extent in zip(refpoint, shape))
        crop = density[bounds]
    else:
        indices = [
            (start + np.arange(extent)) % period
            for start, extent, period in zip(refpoint, shape, grid_shape)
        ]
        crop = density[np.ix_(*indices)]
    # A wrapped crop puts the interior seam in adjacent cells. Only a crop
    # spanning an entire periodic axis may connect its two outer faces.
    periodic_axes = _periodic_axes(metadata.get("periodic", True))
    periodic = tuple(
        wraps and extent == period for wraps, extent, period in zip(periodic_axes, shape, grid_shape)
    )
    labels = label_components(
        crop, metadata["density_threshold"],
        periodic=periodic, connectivity=metadata.get("connectivity", 6),
    )
    seed = tuple(
        (value - start) % period for value, start, period in zip(record.seed, refpoint, grid_shape)
    )
    label = labels[seed]
    if label == 0:
        raise ValueError(
            f"The seed is outside component {record.component_id} in the supplied density."
        )
    coords = tuple(
        (axis + start) % period
        for axis, start, period in zip(np.nonzero(labels == label), refpoint, grid_shape)
    )
    indices = np.ravel_multi_index(coords, grid_shape).astype(_index_dtype(grid_shape), copy=False)
    indices.sort()
    return indices


def read_components(group, *, density=None):
    """Read one snapshot of components and verify their exact membership.

    Parameters
    ----------
    group : h5py.Group
        Group previously populated by `write_components`.
    density : numpy.ndarray or h5py.Dataset, optional
        Density source used by ``less_data``. A NumPy array uses XYZ order.
        An HDF5 dataset uses the stored snapshot axis order. Binned records
        accept either the working XYZ array or the original density source.

    Returns
    -------
    list of Component
        The saved records, including sorted member voxel indices.
    """
    if int(group.attrs["schema_version"]) != 1:
        raise ValueError("Unsupported component catalogue schema version.")
    metadata = json.loads(group.attrs["metadata"])
    storage = group.attrs["storage"]
    if storage not in ("indices", "less_data"):
        raise ValueError(f"Unsupported component catalogue storage mode {storage!r}.")
    fields = {
        field: group[field][:]
        for field in (
            "component_id", "source_label", "refpoint", "shape", "seed", "voxel_count",
            "mass", "volume_rank", "status", "checksum",
        )
    }
    if not fields["component_id"].size:
        return []
    if storage == "less_data":
        if density is None:
            raise ValueError("A density source is required to read less_data component indices.")
        density, axes = _working_density(density, metadata)
    else:
        offsets = group["offsets"][:]

    records = []
    grid_shape = tuple(metadata["grid_shape"])
    pixel_size = _pixel_lengths(metadata.get("pixel_size", 1.0))
    for i in range(fields["component_id"].size):
        record = Component(
            component_id=int(fields["component_id"][i]),
            source_label=int(fields["source_label"][i]),
            voxel_indices=None,
            refpoint=tuple(map(int, fields["refpoint"][i])),
            shape=tuple(map(int, fields["shape"][i])),
            seed=tuple(map(int, fields["seed"][i])),
            voxel_count=int(fields["voxel_count"][i]),
            mass=float(fields["mass"][i]),
            volume_rank=int(fields["volume_rank"][i]),
            status=fields["status"][i].decode("utf-8"),
            grid_shape=grid_shape,
            pixel_size=pixel_size,
            checksum=fields["checksum"][i].decode("ascii"),
        )
        if storage == "less_data":
            record.voxel_indices = _reconstruct_indices(density, axes, record, metadata)
        else:
            record.voxel_indices = group["voxel_indices"][int(offsets[i]):int(offsets[i + 1])]
        if (
            record.voxel_indices.size != record.voxel_count
            or _checksum(record.voxel_indices) != record.checksum
        ):
            raise ValueError(f"Membership checksum mismatch for component {record.component_id}.")
        records.append(record)
    return records
