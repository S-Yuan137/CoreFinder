from collections import deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import islice
from math import hypot, isfinite, sqrt
from pathlib import Path
from types import MappingProxyType

import h5py
import numpy as np


def convert_box_from_downpixel_to_real(
    downpixeled_boxes: dict,
    block_size: tuple
) -> dict:
    """
    Convert the bounding boxes from downpixel to real size.

    Parameters
    ----------
    downpixeled_boxes: dict
        The bounding boxes in downpixel.
    block_size: tuple
        The block size for downpixel.

    Returns
    -------
    box_from_downpixel_to_real: dict
        The bounding boxes in real size.

    """
    box_real = {}
    for tag, (lower_indices, size) in downpixeled_boxes.items():
        lower_indices_real = [lower_indices[i]*block_size[i] for i in range(3)]
        size_real = [size[i] * block_size[i] for i in range(3)]
        box_real[tag] = (lower_indices_real, size_real)
    return box_real


def uppixel(binary_cube, block_size: tuple):
    """
    Up pixel (upsample) the binary cube by a factor.

    Parameters:
    - binary_cube: numpy.ndarray
        The binary cube to be upsampled.
    - block_size: tuple
        The block size for upsample.

    Returns:
    - upsampled_cube: numpy.ndarray
        The upsampled binary cube.
    """
    assert len(binary_cube.shape) == 3, "Only 3D data cube is supported."
    uppixel_cube = np.repeat(
        np.repeat(
            np.repeat(binary_cube, block_size[0], axis=0), block_size[1], axis=1),
        block_size[2],
        axis=2,
    )
    return uppixel_cube


def _vector_field_names(names, option):
    names = (names,) if isinstance(names, str) else names
    try:
        names = tuple(names)
    except TypeError as error:
        raise ValueError(f"{option} must contain three field names in XYZ order.") from error
    if len(names) != 3 or not all(isinstance(name, str) and name for name in names):
        raise ValueError(f"{option} must contain three field names in XYZ order.")
    return names


def _prefetch(executor, function, items, capacity=1):
    """Return ordered results while keeping a bounded queue of work in flight."""
    items = iter(items)
    pending = deque(executor.submit(function, item) for item in islice(items, capacity))
    try:
        while pending:
            result = pending.popleft().result()
            pending.extend(executor.submit(function, item) for item in islice(items, 1))
            yield result
            del result
    finally:
        for future in pending:
            future.cancel()


def _read_snapshot_fields(path, datasets, axes):
    """Read each declared HDF5 dataset once and share read-only XYZ views."""
    loaded, fields = {}, {}
    with h5py.File(path, "r") as source:
        for name in dict.fromkeys(datasets.values()):
            field = source.get(name)
            if not isinstance(field, h5py.Dataset):
                raise ValueError(f"Missing HDF5 dataset {name!r} in {path!s}.")
            if field.id not in loaded:
                array = np.asarray(field[...])
                array.setflags(write=False)
                loaded[field.id] = array.transpose(axes) if array.ndim == 3 else array
            fields[name] = loaded[field.id]
    return MappingProxyType({alias: fields[name] for alias, name in datasets.items()})


def clump_batch_scan(
    stats_func, target_list, h5_list, *, datasets=(), axis_order="xyz", workers=1,
    stats_kwargs=None, progress=None, load_target=None,
):
    """Measure clumps, cores or progenitors with one HDF5 pass per snapshot file.

    Parameters
    ----------
    stats_func : callable
        Called as ``stats_func(target, snapshot_fields, **stats_kwargs)`` for
        each target. Use the supplied fields for snapshot data so that the
        scanner owns all HDF5 reads. With multiple workers the callable must
        be safe to call in parallel threads.
    target_list : mapping
        Snapshot keys mapped to ordered iterables of objects, paths, or user
        records. Include all properties needed by the callback in one scan.
    h5_list : mapping
        Snapshot keys mapped to HDF5 paths. Only files with targets and
        declared fields are opened. Keys may share a source path.
    datasets : sequence of str or mapping of str to str, optional
        HDF5 dataset paths to read, or callback field names mapped to dataset
        paths. Each named dataset is read once per source file. An empty
        sequence is appropriate when the targets already contain all fields.
    axis_order : str, optional
        On-disk spatial axis order. Three-dimensional fields are passed to
        the callback in XYZ as read-only arrays. Other dimensions keep their
        on-disk order. The mapping is also read-only.
    workers : int, optional
        Number of statistics workers sharing the arrays. Defaults to one.
        A separate thread prefetches the next file while statistics run.
        At most two files' declared fields are held by the scanner at once.
        Return compact results to avoid keeping snapshot arrays alive.
    stats_kwargs : mapping, optional
        Keyword arguments passed to every call to ``stats_func``.
    progress : callable, optional
        Called as ``progress(snapshot_key, target_count)`` after a group.
    load_target : callable, optional
        Converts a target record before statistics, for example loading a
        pickle from a path. The next target is prefetched on a separate thread.
        Use this loader for per-object data and leave HDF5 reads to the scanner.

    Returns
    -------
    dict
        Snapshot keys in input order, each mapped to results in target order.
    """
    from .core_finder import h5_axis_permutation

    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer.")
    axes = h5_axis_permutation(axis_order)
    if isinstance(datasets, str):
        raise ValueError("datasets must be a sequence of HDF5 names or an alias mapping.")
    if isinstance(datasets, Mapping):
        datasets = dict(datasets)
    else:
        datasets = {name: name for name in datasets}
    if not all(isinstance(name, str) and name for pair in datasets.items() for name in pair):
        raise ValueError("datasets must contain nonempty HDF5 names and aliases.")
    stats_kwargs = {} if stats_kwargs is None else dict(stats_kwargs)

    results = {}
    files = {}
    for snapshot, targets in target_list.items():
        targets = tuple(targets)
        results[snapshot] = []
        if not targets:
            continue
        if datasets:
            path = Path(h5_list[snapshot]).resolve(strict=True)
            stat = path.stat()
            _, groups = files.setdefault((stat.st_dev, stat.st_ino), (path, []))
        else:
            _, groups = files.setdefault(None, (None, []))
        groups.append((snapshot, targets))

    def load_file(file):
        path, groups = file
        fields = _read_snapshot_fields(path, datasets, axes) if path is not None else MappingProxyType({})
        return groups, fields

    with ExitStack() as stack:
        reader = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if datasets else None
        loader = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if load_target is not None else None
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers)) if workers > 1 else None
        batches = map(load_file, files.values()) if reader is None else _prefetch(reader, load_file, files.values())
        for groups, fields in batches:
            def measure(target):
                return stats_func(target, fields, **stats_kwargs)

            for snapshot, targets in groups:
                if loader is not None:
                    targets = _prefetch(loader, load_target, targets)
                measured = map(measure, targets) if pool is None else _prefetch(pool, measure, targets, workers)
                results[snapshot] = list(measured)
                if progress is not None:
                    progress(snapshot, len(results[snapshot]))
            del fields
    return results


def magnetic_density(
    cube, threshold, *, magnetic_fields=("Bx", "By", "Bz"),
    magnetic_datasets=None, axis_order=None, snapshot_fields=None,
):
    """Compute mean density and density-weighted magnetic field strength in code units.

    Parameters
    ----------
    cube : CoreCube or MaskCube
        Extracted structure with density and a mask in XYZ order.
    threshold : float
        Key of the stored mask to measure. Measure voxels within both this
        mask and the cube's region of interest.
    magnetic_fields : sequence of str, optional
        Names of stored magnetic components in XYZ order. Defaults to
        ``("Bx", "By", "Bz")``.
    magnetic_datasets : sequence of str, optional
        Source HDF5 dataset paths in XYZ component order. For any component
        absent from the object, read its periodic mask box from the source.
    axis_order : str, optional
        Spatial axis order in the source HDF5 file. Uses the cube's stored
        layout or the legacy ZEUS ZYX order when omitted.
    snapshot_fields : mapping of str to numpy.ndarray, optional
        Preloaded full XYZ fields keyed by ``magnetic_datasets``, such as
        the mapping passed by `clump_batch_scan`. Stored fields take
        precedence. With this mapping supplied all fallback values come
        from it.

    Returns
    -------
    rho, B : float
        Arithmetic mean density and the magnitude of the density-weighted
        mean magnetic vector. Both values retain their stored field units.
    """
    return _region_statistics(
        cube, threshold, magnetic_fields, magnetic_datasets, axis_order, snapshot_fields,
    )


def magnetic_density_velocity(
    cube, threshold, *, magnetic_fields=("Bx", "By", "Bz"),
    magnetic_datasets=None, velocity_fields=("Vx", "Vy", "Vz"),
    velocity_datasets=None, axis_order=None, snapshot_fields=None,
):
    """Measure mean density, magnetic strength and velocity dispersion in code units.

    Parameters
    ----------
    cube : CoreCube or MaskCube
        Extracted structure with a density field and a mask in XYZ order.
    threshold : float
        Key of the mask. Only voxels inside both the mask and the region
        of interest contribute to the statistics.
    magnetic_fields, velocity_fields : sequence of str, optional
        Names of stored magnetic and velocity components in XYZ order.
    magnetic_datasets, velocity_datasets : sequence of str, optional
        Source dataset names in XYZ component order for fields absent from
        the object.
    axis_order : str, optional
        On-disk spatial axis order for direct HDF5 access. Defaults to the
        cube's metadata or the legacy ZEUS ZYX order.
    snapshot_fields : mapping of str to numpy.ndarray, optional
        Preloaded full XYZ fields keyed by their source dataset names.

    Returns
    -------
    rho, B, sigma_v : float
        Arithmetic mean density, magnitude of the density-weighted mean
        magnetic vector, and density-weighted three-dimensional RMS velocity
        around the density-weighted mean vector.
    """
    velocity_fields = _vector_field_names(velocity_fields, "velocity_fields")
    return _region_statistics(
        cube, threshold, magnetic_fields, magnetic_datasets, axis_order, snapshot_fields,
        velocity_fields=velocity_fields, velocity_datasets=velocity_datasets,
    )


def _region_statistics(
    cube, threshold, magnetic_fields, magnetic_datasets, axis_order, snapshot_fields, *,
    velocity_fields=None, velocity_datasets=None,
):
    """Evaluate the requested stats on one common set of selected voxels."""
    # core_finder imports this module for other cube statistics.
    from .core_finder import MaskCube, _read_h5_subcube, h5_axis_permutation

    if not isinstance(cube, MaskCube):
        raise TypeError("cube must be a CoreCube or MaskCube instance.")
    if threshold not in cube.masks:
        raise ValueError(f"Unknown mask threshold {threshold!r}.")
    data, roi, mask = cube.data(threshold, return_data_type="subcube_roi_mask")
    selected = roi & mask
    density = data[selected]
    if not density.size:
        raise ValueError("The selected mask and region of interest contain no voxels.")
    if density.dtype.kind not in "iuf" or not np.isfinite(density).all() or np.any(density < 0):
        raise ValueError("Selected density values must be finite, real and nonnegative.")
    weight = density.sum(dtype=np.float64)
    if not isfinite(weight) or weight <= 0:
        raise ValueError("Selected density must have a finite positive sum.")

    stored = getattr(cube, "_extra_data", {})
    with ExitStack() as files:
        snapshot = None
        axes = None
        coordinates = None

        def read_values(name, dataset, quantity):
            nonlocal snapshot, axes, coordinates
            if name in stored:
                field = cube.data(threshold, dataset_name=name, return_data_type="subcube")
            elif dataset is None:
                raise ValueError(f"Missing {quantity.lower()} field {name!r}. Supply {quantity.lower()}_datasets for HDF5 input.")
            elif snapshot_fields is not None:
                if dataset not in snapshot_fields:
                    raise ValueError(f"Missing {quantity.lower()} dataset {dataset!r} in snapshot_fields.")
                field = snapshot_fields[dataset]
                grid_shape = tuple(cube.original_shape)
                if field.shape != grid_shape or field.dtype.kind not in "iuf":
                    raise ValueError(f"{quantity} dataset {dataset!r} must be real with the original XYZ cube shape.")
                if coordinates is None:
                    coordinates = tuple(
                        (local + origin) % length for local, origin, length in
                        zip(np.nonzero(selected), cube.refpoints[threshold], grid_shape)
                    )
                return field[coordinates]
            else:
                if snapshot is None:
                    order = axis_order if axis_order is not None else cube.phyinfo.get("axis_order", "zyx")
                    axes = h5_axis_permutation(order)
                    snapshot = files.enter_context(h5py.File(cube.file_load_path, "r"))
                if dataset not in snapshot:
                    raise ValueError(f"Missing {quantity.lower()} dataset {dataset!r} in {cube.file_load_path!s}.")
                field = _read_h5_subcube(snapshot[dataset], cube.refpoints[threshold], selected.shape,
                                         axes, cube.original_shape)
            if field.shape != selected.shape or field.dtype.kind not in "iuf":
                raise ValueError(f"{quantity} field {name!r} must be real with the shape of the selected mask.")
            return field[selected]

        def components(fields, datasets, quantity):
            fields = _vector_field_names(fields, f"{quantity.lower()}_fields")
            datasets = (None,) * 3 if datasets is None else _vector_field_names(
                datasets, f"{quantity.lower()}_datasets",
            )
            for name, dataset in zip(fields, datasets):
                values = read_values(name, dataset, quantity)
                if not np.isfinite(values).all():
                    raise ValueError(f"{quantity} field {name!r} must be finite within the selected mask.")
                yield values

        def average(values):
            return np.einsum("i,i->", density, values, dtype=np.float64, casting="same_kind") / weight

        rho = float(weight / density.size)
        B = hypot(*(average(values) for values in components(magnetic_fields, magnetic_datasets, "Magnetic")))
        if not isfinite(B):
            raise ValueError("The density-weighted magnetic field strength must be finite.")
        if velocity_fields is None:
            return rho, B

        variance = 0.0
        for values in components(velocity_fields, velocity_datasets, "Velocity"):
            offsets = np.subtract(values, average(values), dtype=np.float64)
            np.square(offsets, out=offsets)
            variance += average(offsets)
        dispersion = sqrt(variance)
        if not isfinite(dispersion):
            raise ValueError("The density-weighted velocity dispersion must be finite.")
        return rho, B, dispersion


def geometry_info(masked_density: np.ndarray) -> tuple[float, float, float]:
    # one ref https://www.sciencedirect.com/science/article/pii/S003132030700324X
    # ! Some CAS parameters for 3D data
    return masked_density.shape
    # pass


def discrete_compactness(mask: np.ndarray[bool]) -> float:
    """
    Compute the discrete compactness for the (binary) mask. The discrete compactness is
    in the range of [0, 1], where 0 means the mask is not compact at all and 1 means
    the mask is the most compact.

    Parameters
    ----------
    mask : np.ndarray[bool]
        The binary mask of volumetric data.

    Returns
    -------
    discrete_compactness : float
        The discrete compactness of the mask, defined as $A_c / A_{c, max}$,
        where $A_c$ is the contact area and $A_{c, max}$ is the maximum contact area.
        See [Bribiesca E. 2008](https://www.sciencedirect.com/science/article/pii/S003132030700324X)
    """
    # ! TODO: Implement 26-connectivity support
    front_contact = np.zeros_like(mask, dtype=bool)
    front_contact[1:, :, :] = mask[:-1, :, :] * mask[1:, :, :]
    top_contact = np.zeros_like(mask, dtype=bool)
    top_contact[:, :, 1:] = mask[:, :, :-1] * mask[:, :, 1:]
    left_contact = np.zeros_like(mask, dtype=bool)
    left_contact[:, 1:, :] = mask[:, :-1, :] * mask[:, 1:, :]
    area = np.sum(front_contact) + np.sum(top_contact) + np.sum(left_contact)
    max_contact = 3 * (mask.sum() - mask.sum() ** (2 / 3))
    return area / max_contact
    
    

def energy_info():
    # ! Some energy parameters for 3D data
    pass


def self_gravity_potential():
    # ! Compute the gravity potential for the 3D data
    pass


def virial_analysis():
    # ! Perform the virial analysis for the 3D data
    pass

def forces_analysis():
    # ! Perform the forces analysis for the 3D data
    pass
