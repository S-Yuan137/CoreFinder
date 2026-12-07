"""Measure spatial overlap and build evolution tracks."""

import logging
import os
import pickle
from collections import defaultdict, deque
from dataclasses import dataclass
from numbers import Real
from operator import index
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .core_finder import MaskCube, CoreCube

if TYPE_CHECKING:
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection, PathCollection


def is_moving(next_overlap_tuple: tuple) -> int | None:
    """
    Gives the next core ID if the core is moving to another position.

    - displace/translocate:
    ```plaintext
        overlap_components_in_v2: [0, tag_next] or [tag_next]
        overlap_ratio_over_v1: [f0, f1] or [f1], where f1 > 0.5
        overlap_ratio_over_v2: [f0, f1] or [f1], where f1 > 0.5
        other tags in `overlap_components_in_v2` must be negligible
        overlap except tag_next.
    ```

    Parameters
    ----------
    next_overlap_tuple : tuple
        (new_coreID, ratio_1, ratio_2)

    Returns
    -------
    next_index : int | None
        The next core ID if the core is moving to another position, otherwise None.
    """
    # overlap tuple is (next_indices, ratio_1, ratio_2)
    next_index = next_overlap_tuple[0]
    ratio_1 = next_overlap_tuple[1]
    ratio_2 = next_overlap_tuple[2]

    if ratio_1.max() > 0.5:
        if ratio_2[ratio_1.argmax()] > 0.5:
            return next_index[ratio_1.argmax()]
        else:
            return None
    else:
        return None


def is_disappearing(next_overlap_tuple: tuple) -> int | None:
    """
    Gives the next core ID if the core is disappearing (to background).

    - disappear/dissipate/dissolve:
    ```plaintext
        overlap_components_in_v2: [0] or [0, tag_next]
        overlap_ratio_over_v1: [f0] or [f0, f1], where f0 ~= 1, f1 < 0.2
        overlap_ratio_over_v2: [f0] or [f0, f1], where f0 ~= 0, f1 < 0.2
        other tags in `overlap_components_in_v2` must be negligible
        overlap besides tag_next.
        That is, all the tags in `overlap_components_in_v2` are negligible
        overlap except tag 0.
    ```
    Parameters
    ----------
    next_overlap_tuple : tuple
        (new_coreID, ratio_1, ratio_2)

    Returns
    -------
    next_index : int | None
        The core ID 0 if the core is disappearing, otherwise None.
    """
    # overlap tuple is (next_indices, ratio_1, ratio_2)
    next_index = next_overlap_tuple[0]
    ratio_1 = next_overlap_tuple[1]
    ratio_2 = next_overlap_tuple[2]
    # background is 0 index and only appears once
    bg = np.where(next_index == 0)[0]
    if bg.size == 0:
        return None
    else:
        if ratio_1[bg] > 0.8:
            # all components in ratio_2 should be less than 0.2
            if np.all(ratio_2 < 0.2):
                return 0
            else:
                return None
        else:
            return None


def is_expand(next_overlap_tuple: tuple) -> int | None:
    """
    Gives the next core ID if the core is expanding.

    - expand:
    ```plaintext
        overlap_components_in_v2: [0, tag_next] or [tag_next]
        overlap_ratio_over_v1: [f0, f1] or [f1], where f1 > 0.5
        overlap_ratio_over_v2: [f0, f1] or [f1], where f1 < 0.5
        There might be other tags in `overlap_components_in_v2` with
        negligible overlap.
    ```
    Parameters
    ----------
    next_overlap_tuple : tuple
        (new_coreID, ratio_1, ratio_2)

    Returns
    -------
    next_index : int | None
        The next core ID if the core is expanding, otherwise None.
    """

    # overlap tuple is (next_indices, ratio_1, ratio_2)
    next_index = next_overlap_tuple[0]
    ratio_1 = next_overlap_tuple[1]
    ratio_2 = next_overlap_tuple[2]

    if ratio_1.max() > 0.5 and ratio_1.max() < 0.8:
        # if ratio_1.max() > 0.5 and ratio_1.max() < 0.8:
        if ratio_2[ratio_1.argmax()] < 0.5 and ratio_2[ratio_1.argmax()] > 0.2:
            return next_index[ratio_1.argmax()]
        else:
            return None
    else:
        return None


def is_collapse(next_overlap_tuple: tuple) -> int | None:
    """
    Gives the next core ID if the core is collapsing.

    - collapse/shrink/contract:
    ```plaintext
        overlap_components_in_v2: [0, tag_next] or [tag_next]
        overlap_ratio_over_v1: [f0, f1] or [f1], where f1 < 0.5
        overlap_ratio_over_v2: [f0, f1] or [f1], where f1 > 0.5
        There might be other tags in `overlap_components_in_v2` with
        negligible overlap.
    ```

    Parameters
    ----------
    next_overlap_tuple : tuple
        (new_coreID, ratio_1, ratio_2)

    Returns
    -------
    next_index : int | None
        The next core ID if the core is collapsing, otherwise None.
    """

    # overlap tuple is (next_indices, ratio_1, ratio_2)
    next_index = next_overlap_tuple[0]
    ratio_1 = next_overlap_tuple[1]
    ratio_2 = next_overlap_tuple[2]

    if ratio_1.max() < 0.5:
        if ratio_2[ratio_1.argmax()] > 0.5:
            return next_index[ratio_1.argmax()]
        else:
            return None
    else:
        return None


def is_merge(next_overlap_tuple: tuple) -> int | None:
    """
    Gives the next core ID if the core is merging.

    - merge:
    ```plaintext
        candidate 1 is expanded, candidate 2 is expanded
        where two candidates' tag_next must be the same. Candidates can be
        more than 2.
    ```
    Parameters
    ----------
    next_overlap_tuple : tuple
        (new_coreID, ratio_1, ratio_2)

    Returns
    -------
    next_index : int | None
        The next core ID if the core is merging, otherwise None.
    """
    pass


def is_split(next_overlap_tuple: tuple) -> int | None:
    """
    Gives the next core ID if the core is splitting.

    - split/segment/fragement:
    ```plaintext
        overlap_components_in_v2: [0, tag_next1, tag_next2] or [tag_next1,
        tag_next2]
        overlap_ratio_over_v1: [f0, f1, f2] or [f1, f2], where f0 < 0.3,
        f1 > 0.2, f2 > 0.2
        overlap_ratio_over_v2: [f0, f1, f2] or [f1, f2], where f0 < 0.3,
        f1 > 0.2, f2 > 0.2
        where tag_next1 != tag_next2 and they can be more than 2.
    ```

    Parameters
    ----------
    next_overlap_tuple : tuple
        (new_coreID, ratio_1, ratio_2)

    Returns
    -------
    next_index : int | None
        The next core ID if the core is splitting, otherwise None.
    """
    pass



def periodic_coord_set(point1: np.ndarray, point2: np.ndarray,
                       original_size: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    def get_short_array(arr1, arr2):
        if len(arr1) <= len(arr2):
            return arr1
        else:
            return arr2
        
    # convert to periodic coordinates first
    point1 = point1 % original_size
    point2 = point2 % original_size
    lower = np.minimum(point1, point2)
    upper = np.maximum(point1, point2)
    direct_x = np.arange(lower[0], upper[0]+1, dtype=np.int32)
    direct_y = np.arange(lower[1], upper[1]+1, dtype=np.int32)
    direct_z = np.arange(lower[2], upper[2]+1, dtype=np.int32)
    cross = []
    for i in range(3):
        cross_axis = []
        cross_axis.extend(list(np.arange(0, lower[i]+1, dtype=np.int32)))
        cross_axis.extend(list(np.arange(upper[i], original_size[i], dtype=np.int32)))
        cross.append(np.array(cross_axis))
    cross_x, cross_y, cross_z = cross 
    out_x = get_short_array(direct_x, cross_x)
    out_y = get_short_array(direct_y, cross_y)
    out_z = get_short_array(direct_z, cross_z)
    return out_x, out_y, out_z


def compute_pixel_range(lower_x: np.ndarray, lower_y: np.ndarray, lower_z: np.ndarray,
                        upper_x: np.ndarray, upper_y: np.ndarray, upper_z: np.ndarray,
                        original_size: tuple[int, int, int]) -> tuple[int, int, int, int, int, int]:
    """
    Compute the bounded box of multiple boxes in periodic 3D, which is defined by the lower-left and
    upper-right coordinates.
    """
    # build all the possible point pairs from the lower-left and upper-right coordinates
    point_pairs = []
    for i in range(len(lower_x)):
        for j in range(len(upper_x)):
            point_pairs.append((np.array([lower_x[i], lower_y[i], lower_z[i]]), 
                                np.array([upper_x[j], upper_y[j], upper_z[j]])))
    out_x, out_y, out_z = set(), set(), set()
    for point1, point2 in point_pairs:
        temp_x, temp_y, temp_z = periodic_coord_set(point1, point2, original_size)
        out_x.update(temp_x)
        out_y.update(temp_y)
        out_z.update(temp_z)
    out_x = np.array(sorted(out_x))
    out_y = np.array(sorted(out_y))
    out_z = np.array(sorted(out_z))
    out_lower_x = np.min(out_x)
    out_upper_x = np.max(out_x)
    out_lower_y = np.min(out_y)
    out_upper_y = np.max(out_y)
    out_lower_z = np.min(out_z)
    out_upper_z = np.max(out_z)
    if out_lower_x == 0 and out_upper_x == original_size[0] - 1:
        lost_x = np.setdiff1d(np.arange(original_size[0]), out_x)
        if len(lost_x) > 0:
            out_lower_x = np.max(lost_x)+1
            out_upper_x = np.min(lost_x)-1 + original_size[0]
    if out_lower_y == 0 and out_upper_y == original_size[1] - 1:
        lost_y = np.setdiff1d(np.arange(original_size[1]), out_y)
        if len(lost_y) > 0:
            out_lower_y = np.max(lost_y)+1
            out_upper_y = np.min(lost_y)-1 + original_size[1]
    if out_lower_z == 0 and out_upper_z == original_size[2] - 1:
        lost_z = np.setdiff1d(np.arange(original_size[2]), out_z)
        if len(lost_z) > 0:
            out_lower_z = np.max(lost_z)+1
            out_upper_z = np.min(lost_z)-1 + original_size[2]
    out_lower_x = int(out_lower_x)
    out_lower_y = int(out_lower_y)
    out_lower_z = int(out_lower_z)
    out_upper_x = int(out_upper_x)
    out_upper_y = int(out_upper_y)
    out_upper_z = int(out_upper_z)
    return (out_lower_x, out_lower_y, out_lower_z,
            out_upper_x, out_upper_y, out_upper_z)
    


def get_bound_box_per_snap(
    corelist: list["MaskCube"] | list["CoreCube"], threshold: float = 17.682717 * 30,
    original_size: tuple[int, int, int] = (960, 960, 960)
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """
    Get the motion coordinates of Cubes lower-left and upper-right coordinates in 3D.
    
    Parameters
    ----------
    corelist : list[MaskCube] | list[CoreCube]
        The list of MaskCube or CoreCube objects.
    threshold : float, optional
        The threshold value, by default 17.682717 * 30
    
    Returns
    -------
    tuple[list[int], list[int], list[int], list[int], list[int], list[int]]
        The motion coordinates of lower-left and upper-right coordinates in 3D.
        (lower_x, lower_y, lower_z, upper_x, upper_y, upper_z)
    """
    # sort the corelist by snapshot
    corelist.sort(key=lambda x: x.snapshot)
    unique_snaps = np.unique([core.snapshot for core in corelist])
    
    
    list_len = len(unique_snaps)
    lower_x = np.zeros(list_len, dtype=np.int32)
    lower_y = np.zeros(list_len, dtype=np.int32)
    lower_z = np.zeros(list_len, dtype=np.int32)
    upper_x = np.zeros(list_len, dtype=np.int32)
    upper_y = np.zeros(list_len, dtype=np.int32)
    upper_z = np.zeros(list_len, dtype=np.int32)
    for i, snap in enumerate(unique_snaps):
        cores_in_snap = [core for core in corelist if core.snapshot == snap]
        if len(cores_in_snap) == 0:
            raise ValueError(f"No cores found in snapshot {snap}.")
        elif len(cores_in_snap) == 1:
            core = cores_in_snap[0]
            lower_x[i], lower_y[i], lower_z[i] = core.refpoints[threshold]
            size_x, size_y, size_z = core.masks[threshold].shape
            upper_x[i] = lower_x[i] + size_x 
            upper_y[i] = lower_y[i] + size_y
            upper_z[i] = lower_z[i] + size_z 
        elif len(cores_in_snap) > 1:
            temp_lower_x = np.array([core.refpoints[threshold][0] for core in cores_in_snap])
            temp_lower_y = np.array([core.refpoints[threshold][1] for core in cores_in_snap])
            temp_lower_z = np.array([core.refpoints[threshold][2] for core in cores_in_snap])
            temp_upper_x = np.array([core.refpoints[threshold][0] + core.masks[threshold].shape[0] for core in cores_in_snap])
            temp_upper_y = np.array([core.refpoints[threshold][1] + core.masks[threshold].shape[1] for core in cores_in_snap])
            temp_upper_z = np.array([core.refpoints[threshold][2] + core.masks[threshold].shape[2] for core in cores_in_snap])
            # here is a complex logic to find the lower and upper coordinates
            lower_x[i], lower_y[i], lower_z[i], \
            upper_x[i], upper_y[i], upper_z[i] = compute_pixel_range(
                temp_lower_x, temp_lower_y, temp_lower_z,
                temp_upper_x, temp_upper_y, temp_upper_z,
                original_size=original_size
            )
    size_x = (upper_x - lower_x).astype(np.int32)
    size_y = (upper_y - lower_y).astype(np.int32)
    size_z = (upper_z - lower_z).astype(np.int32)
    return (size_x, size_y, size_z), (lower_x, lower_y, lower_z), unique_snaps


class CoreTrack:
    def __init__(self, track: list[tuple[int, int]]) -> None:
        # sort the track by the snap and id
        # [(snap, coreID), ...]
        self.track = sorted(track, key=lambda x: (x[0], x[1]))

    def __str__(self):
        return f"CoreTrack (snap, ID): {self.track}"

    def __repr__(self):
        return f"CoreTrack (snap, ID): {self.track}"

    def __contains__(self, item):
        return item in self.track

    def __iter__(self):
        return iter(self.track)

    def get_file_list(self, directory: str, file_name_format: str) -> list[str]:
        """get a list of file names based on the track

        Parameters
        ----------
        directory : str
            The directory where the files are stored.
        file_name_format : str
            The format of the file name. It should contain the format string
            for snap and coreID, e.g., "core_snap{snap:03d}_id{coreID:03d}.pickle"

        Returns
        -------
        list[str]
            The list of file names.

        Raises
        ------
        FileNotFoundError
            If the file is not found.
        """
        
        # this is based on the naming convention of the files
        # clump_core_snap{snap:03d}_id{coreID:03d}.pickle
        #
        file_list = []
        for snap, coreID in self.track:
            if isinstance(coreID, (float, np.floating)) and coreID.is_integer():
                coreID = int(coreID)
            if isinstance(coreID, (int, np.integer)):
                if coreID == 0:  # background, skip, normally it should be the last one in a track
                    break
                formatted_file_name = file_name_format.format(snap=snap, coreID=coreID)
                file_list.append(
                    f"{directory}/{formatted_file_name}"
                )
        # verify that all files exist
        for file in file_list:
            if not os.path.exists(file):
                raise FileNotFoundError(f"File {file} not found")
        return file_list

    def get_cores(self, directory: str, file_name_format: str) -> list["MaskCube"] | list["CoreCube"]:
        """
        load the cores from the directory

        Returns
        -------
        cores : list[MaskCube]
            The list of MaskCube objects
        """
        cores = []
        file_list = self.get_file_list(directory, file_name_format)
        for file in file_list:
            with open(file, "rb") as f:
                core = pickle.load(f)
            cores.append(core)
        return cores

    def get_filled_canvas3d_list_float_position(
        self, coreslist: list["MaskCube"] | list["CoreCube"], threshold: float = 17.682717 * 30
    ) -> tuple[list[np.ndarray], list[tuple[int, int, int]]]:
        """
        Fill in the canvas with the data (masked_density in MaskCube list), where the
        positions of canvas in each snap are float (not fixed).

        Parameters
        ----------
        coreslist : list[MaskCube], optional
            The list of MaskCube objects.
        threshold : float, optional
            The threshold value, by default 17.682717 * 30

        Returns
        -------
        canvas3d_list: list[np.ndarray]
            The list of filled canvas in 3D.
        refpoints: list[tuple[int, int, int]]
            The most lower-left point cooridinate of the canvas in 3D.
        """
        original_size = coreslist[0].original_shape
        canvas_sizes, canvas_refs, unique_snaps = get_bound_box_per_snap(
            coreslist, threshold=threshold, original_size=original_size
        )
        canvas3d_list = []
        canvas3d_refs = []
        for i, snap in enumerate(unique_snaps):
            canvas_ref = (canvas_refs[0][i], canvas_refs[1][i], canvas_refs[2][i])
            canvas_size = (canvas_sizes[0][i], canvas_sizes[1][i], canvas_sizes[2][i])
            canvas = np.zeros(canvas_size, dtype=np.float32)
            for core in coreslist:
                if core.snapshot == snap:
                    # get the mask and refpoint for this core
                    data = core.data(threshold=threshold,return_data_type="masked")
                    refpoint = core.refpoints[threshold]
                    start_x = refpoint[0] - canvas_ref[0] if refpoint[0] - canvas_ref[0] >= 0 else refpoint[0] - canvas_ref[0]+ original_size[0]
                    start_y = refpoint[1] - canvas_ref[1] if refpoint[1] - canvas_ref[1] >= 0 else refpoint[1] - canvas_ref[1]+ original_size[1]
                    start_z = refpoint[2] - canvas_ref[2] if refpoint[2] - canvas_ref[2] >= 0 else refpoint[2] - canvas_ref[2]+ original_size[2]
                    canvas[
                        start_x:start_x + data.shape[0],
                        start_y:start_y + data.shape[1],
                        start_z:start_z + data.shape[2]
                    ] = data
            canvas3d_list.append(canvas)
            canvas3d_refs.append(canvas_ref)
        return canvas3d_list, canvas3d_refs
        

    def get_filled_canvas3d_list(
        self, coreslist: list["MaskCube"] = None, threshold: float = 17.682717 * 30
    ) -> tuple[list[np.ndarray], tuple[int, int, int]]:
        """
        Fill in the canvas with the data (masked_density in MaskCube list), where the
        positions of canvas in snaps have correct relative distances.

        Parameters
        ----------
        coreslist : list[MaskCube], optional
            The list of MaskCube objects, by default None. However, this should be
            provided if the MaskCube objects are not loaded from the directory.
            And for computation efficiency, it is recommended to provide the MaskCube.
        threshold : float, optional
            The threshold value, by default 17.682717 * 30

        Returns
        -------
        canvas3d_list: list[np.ndarray]
            The list of filled canvas in 3D.
        refpoints: list[tuple[int, int, int]]
            The most lower-left point cooridinate of the canvas in 3D.
        """
        canvs3d_list, refpoints = self.get_filled_canvas3d_list_float_position(
            coreslist, threshold
        )
        original_size = coreslist[0].original_shape
        def get_bounding_canvas_size(
            canvases: list[np.ndarray], refpoints: list[tuple[int, int, int]],
            original_size: tuple[int, int, int] = (960, 960, 960)
        ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
            """
            Get the size of the bounding canvas for plotting
            """
            lower_x = []
            lower_y = []
            lower_z = []
            upper_x = []
            upper_y = []
            upper_z = []
            for i, canvas in enumerate(canvases):
                lower_x.append(refpoints[i][0])
                lower_y.append(refpoints[i][1])
                lower_z.append(refpoints[i][2])
                upper_x.append(refpoints[i][0] + canvas.shape[0])
                upper_y.append(refpoints[i][1] + canvas.shape[1])
                upper_z.append(refpoints[i][2] + canvas.shape[2])
            # compute the bounding box of all the canvases
            out_lower_x, out_lower_y, out_lower_z, \
            out_upper_x, out_upper_y, out_upper_z = compute_pixel_range(
                np.array(lower_x), np.array(lower_y), np.array(lower_z),
                np.array(upper_x), np.array(upper_y), np.array(upper_z),
                original_size=original_size
            )
            
            bounding_x = out_upper_x - out_lower_x
            bounding_y = out_upper_y - out_lower_y
            bounding_z = out_upper_z - out_lower_z
            
            return (bounding_x, bounding_y, bounding_z), (out_lower_x, out_lower_y, out_lower_z)
        
        bc_size, min_ref_bc = get_bounding_canvas_size(canvs3d_list, refpoints, original_size)
        fixed_position_canvs3d_list = []
        for i, canvas in enumerate(canvs3d_list):
            temp_canvas = np.zeros(bc_size)
            s_x = refpoints[i][0] - min_ref_bc[0] if refpoints[i][0] - min_ref_bc[0] >= 0 else refpoints[i][0] - min_ref_bc[0] + original_size[0]
            s_y = refpoints[i][1] - min_ref_bc[1] if refpoints[i][1] - min_ref_bc[1] >= 0 else refpoints[i][1] - min_ref_bc[1] + original_size[1]
            s_z = refpoints[i][2] - min_ref_bc[2] if refpoints[i][2] - min_ref_bc[2] >= 0 else refpoints[i][2] - min_ref_bc[2] + original_size[2]
            temp_canvas[s_x:s_x + canvas.shape[0],
                        s_y:s_y + canvas.shape[1],
                        s_z:s_z + canvas.shape[2]
            ] = canvas
            fixed_position_canvs3d_list.append(temp_canvas)

        return fixed_position_canvs3d_list, min_ref_bc

    def get_filled_canvas2d_list(
        self,
        coreslist: list["MaskCube"] = None,
        threshold: float = 17.682717 * 30,
        LOS_direction=(1, 0, 0),
    ) -> list[np.ndarray]:
        """
        Fill in the canvas with the data (masked_density in MaskCube list) for 2D

        Parameters
        ----------
        coreslist : list[&quot;MaskCube&quot;], optional
            The list of MaskCube objects, by default None. However, this should be
            provided if the MaskCube objects are not loaded from the directory.
            And for computation efficiency, it is recommended to provide the MaskCube.
        threshold : float, optional
            The threshold value, by default 17.682717 * 30
        LOS_direction : tuple[int, int, int], optional
            The line of sight direction, by default (1, 0, 0).

        Returns
        -------
        canvas2d: list[np.ndarray]
            The filled canvas in 2D.
        """
        pass

    def add_core(self, snap_coreID: tuple[int, int]) -> None:
        self.track.append(snap_coreID)

    def get_random_core(self) -> "MaskCube":
        pass

    def dump(self, file_path: str) -> None:
        with open(file_path, "wb") as f:
            pickle.dump(self, f)


class OverLap:
    """Spatial overlap between a snapshot and its successor.

    Parameters
    ----------
    snap : int
        Index of the first snapshot.
    files_path : str or path-like, optional
        Path to a pickled spatial overlap dictionary.
    overlap : dict, optional
        In-memory dictionary returned by `SimCube.get_spatial_overlap`.
        Supply either `files_path` or `overlap`.
    """

    def __init__(
        self,
        snap: int,
        files_path: str | os.PathLike | None = None,
        *,
        overlap: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        if (files_path is None) == (overlap is None):
            raise ValueError("Supply either files_path or overlap.")
        self.snap = snap
        self.files_path = files_path
        self._source_overlap = overlap
        self.overlap = self.load_overlap()

    def load_overlap(
        self,
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self.files_path is None:
            return self._source_overlap
        with open(self.files_path, "rb") as f:
            overlap = pickle.load(f)
        return overlap

    def filter_overlap(self, negligible_ratio: float = 0.01) -> None:
        filtered_overlap = {}
        for CoreID, overlap_tuple in self.overlap.items():
            next_ID = overlap_tuple[0]
            ratio_1 = overlap_tuple[1].copy()
            ratio_2 = overlap_tuple[2].copy()
            ratio_1[ratio_1 <= negligible_ratio] = 0
            ratio_2[ratio_2 <= negligible_ratio] = 0
            negligible_indices = np.where((ratio_1 == 0) & (ratio_2 == 0))[0]
            next_ID = np.delete(next_ID, negligible_indices)
            ratio_1 = np.delete(ratio_1, negligible_indices)
            ratio_2 = np.delete(ratio_2, negligible_indices)
            filtered_overlap[CoreID] = (next_ID, ratio_1, ratio_2)
        self.overlap = filtered_overlap

    def get_next_core(self, coreID_window: int = 20) -> dict[int, tuple[int]]:
        next_core = {}
        for CoreID, overlap_tuple in self.overlap.items():
            if CoreID <= coreID_window:
                next_index = overlap_tuple[0]
                ratio_1 = overlap_tuple[1]
                if len(next_index) == 1 and next_index <= coreID_window:
                    next_core[CoreID] = tuple(next_index.tolist())
                elif len(next_index) > 1:
                    # find the index of 0 in the next core ID
                    bg = np.where(next_index == 0)[0]
                    if np.any(ratio_1[bg] > 0.9):
                        next_core[CoreID] = (0, )
                    else:
                        temp_less = next_index <= coreID_window
                        if np.all(temp_less):
                            next_core[CoreID] = tuple(
                                np.delete(next_index, bg).tolist()
                            )
                        elif (ratio_1[temp_less]).sum() > 0.8:
                            # delete the over window core ID
                            next_core[CoreID] = tuple(
                                np.delete(next_index[temp_less], bg).tolist()
                            )
                        else:
                            continue
        return next_core

    def get_previous_core(self) -> dict[int, int | tuple[int]]:
        pass


def overlaps2tracks(
    overlaps: list["OverLap"], passing_node: tuple[int, int] = None
) -> list["CoreTrack"]:
    """
    Convert a list of OverLap objects to a list of CoreTrack objects.
    BFS algorithm is used to find the tracks.

    Parameters
    ----------
    overlaps : list[OverLap]
        A list of OverLap objects.

    passing_node : tuple[int, int], optional
        The node that the track must pass through, by default None.

    Returns
    -------
    track : list[CoreTrack]
        A list of CoreTrack objects. Each CoreTrack object represents a track.
        If passing_node is not None, then the list contains all the tracks that
        pass through the passing_node.
    """
    mappings = {}
    for overlap in overlaps:
        overlap.filter_overlap(0.01)
        snap = overlap.snap
        for key, value in overlap.get_next_core().items():
            if len(value) == 1:
                mappings[(snap, int(key))] = [(snap + 1, value[0])]
            elif len(value) > 1:
                mappings[(snap, int(key))] = [(snap + 1, int(v)) for v in value]
    # construct the graph
    graph = defaultdict(list)
    for key, value in mappings.items():
        for v in value:
            graph[key].append(v)
            graph[v].append(key)

    evolution_paths = []
    visited = set()
    for key in graph.keys():
        if key not in visited:
            path = []
            queue = deque([key])
            visited.add(key)
            while queue:
                node = queue.popleft()
                path.append(node)
                for neighbor in graph[node]:
                    if neighbor not in visited:
                        queue.append(neighbor)
                        visited.add(neighbor)
            evolution_paths.append(CoreTrack(path))
    if passing_node is None:
        return evolution_paths
    else:
        passing_paths = []
        for path in evolution_paths:
            if passing_node in path:
                passing_paths.append(path)
        return passing_paths


def tracks_branch(
    overlaps: list["OverLap"], passing_node: tuple[int, int] = None
) -> dict[str, list["CoreTrack"]]:
    """
    Branch the tracks into different branches.

    Parameters
    ----------
    overlaps : list[OverLap]
        A list of OverLap objects.

    passing_node : tuple[int, int], optional
        The node that the track must pass through, by default None.

    Returns
    -------
    branches : dict[str, list[CoreTrack]]
        A dictionary of branches. The key is the branch name, and the value is
        a list of CoreTrack objects.
    """
    mappings = {}
    for overlap in overlaps:
        overlap.filter_overlap(0.01)
        snap = overlap.snap
        for key, value in overlap.get_next_core().items():
            if len(value) == 1:
                mappings[(snap, int(key))] = [(snap + 1, value[0])]
            elif len(value) > 1:
                mappings[(snap, int(key))] = [(snap + 1, int(v)) for v in value]

    clusters = overlaps2tracks(overlaps, passing_node)

    def is_continous_subset(a, b):
        # if longer one contains shorter one, return True
        # note the elements is ordered, ie, [1,2,3,4] not contain [1,3,4]
        if len(a) <= len(b):
            for i in range(len(b) - len(a) + 1):
                if a == b[i:i+len(a)]:
                    return True
        else:
            for i in range(len(a) - len(b) + 1):
                if b == a[i:i+len(b)]:
                    return True
        return False

    def dfs_chains(graph, node, visited, path, cluster_paths, recorded_paths):
        visited.add(node)
        path.append(node)

        # if the current node has no out-edges, it is a terminal
        if not graph[node]:
            current_path = tuple(path)
            if current_path not in recorded_paths:
                cluster_paths.append(list(path))
                recorded_paths.add(current_path)

        for neighbor in graph[node]:
            if neighbor not in visited:
                dfs_chains(
                    graph, neighbor, visited, path, cluster_paths, recorded_paths
                )

        path.pop()
        visited.remove(node)

    # construct directed graph
    graph = defaultdict(list)
    for key, value in mappings.items():
        for v in value:
            graph[key].append(v)

    result = {}
    for i, cluster in enumerate(clusters):
        cluster_paths = []
        visited = set()
        recorded_paths = set()

        for node in cluster:
            if node not in visited:
                path = []
                dfs_chains(graph, node, visited, path, cluster_paths, recorded_paths)
        # filter out the redundant paths
        # sort lists by length, from longest to shortest
        cluster_paths = sorted(cluster_paths, key=lambda x: len(x), reverse=True)
        unique_branches = []
        for branch in cluster_paths:
            if not any([is_continous_subset(branch, unique_branch) for unique_branch in unique_branches]):
                unique_branches.append(branch)
        # ! Track the unique paths?
        # currently, [A, B, C, D] and [A, B, C, E] are considered as two different paths
        # this is because their terminal nodes are different

        result[f"cluster{i}"] = unique_branches

    return result


_VOXEL_CHUNK_SIZE = 2**18
_Node = tuple[int, int]


@dataclass(frozen=True)
class Footprint:
    """A labeled mask on a periodic grid before its integer XYZ displacement.

    Parameters
    ----------
    component_id : int
        Positive label, unique within one snapshot.
    voxel_indices : ndarray
        One-dimensional C-order flat indices into the original grid.
    refpoint, shape : tuple[int, int, int]
        Origin and extents of the mask's periodic bounding box in XYZ
        order. Overlap uses the indices directly. The box describes their
        source region for callers that also use spatial crops.
    displacement : tuple[int, int, int], optional
        Integer displacement to apply to the indices and box origin.
    """

    component_id: int
    voxel_indices: np.ndarray
    refpoint: tuple[int, int, int]
    shape: tuple[int, int, int]
    displacement: tuple[int, int, int] = (0, 0, 0)

    @classmethod
    def from_mask(cls, component_id, mask, refpoint, grid_shape):
        """Create a sparse footprint from a boolean mask on a periodic grid.

        Parameters
        ----------
        component_id : int
            Positive label, unique within its snapshot.
        mask : ndarray of bool
            Three-dimensional local mask with axes in XYZ order.
        refpoint : tuple[int, int, int]
            XYZ coordinates of the mask origin in the periodic grid.
        grid_shape : tuple[int, int, int]
            Full grid extents in XYZ order.

        Returns
        -------
        Footprint
            Flat C-order grid indices for the true mask voxels. The
            indices retain the order in which the true voxels were found.
        """
        mask = np.asarray(mask)
        if mask.ndim != 3 or mask.dtype.kind != "b":
            raise ValueError("mask must be a three-dimensional boolean array in XYZ order.")
        grid_shape, _, index_dtype = _grid_layout(grid_shape)
        refpoint = _xyz_integers(refpoint, "refpoint")
        offset = tuple(origin % width - width for origin, width in zip(refpoint, grid_shape))
        coords = (np.argwhere(mask) + offset) % grid_shape
        flat = np.ravel_multi_index(coords.T, grid_shape)
        return cls(component_id, flat.astype(index_dtype), refpoint, mask.shape)


class OverlapCounts(NamedTuple):
    """Destination labels, overlap ratios, and their voxel counts.

    Attributes
    ----------
    target_ids : ndarray
        One-dimensional array of destination labels with an intersection.
        Label zero denotes background.
    source_ratios, target_ratios : ndarray
        Intersection divided by the source or respective destination size.
    intersections : ndarray
        Number of shared voxels for each destination, in `target_ids` order.
    source_size : int
        Number of distinct voxels in the displaced source footprint.
    target_sizes : ndarray
        Number of distinct voxels in each intersecting destination.
    """

    target_ids: np.ndarray
    source_ratios: np.ndarray
    target_ratios: np.ndarray
    intersections: np.ndarray
    source_size: int
    target_sizes: np.ndarray


def _xyz_integers(values, name):
    """Normalize a three-element XYZ vector of Python or NumPy integers."""
    try:
        values = tuple(index(value) for value in values)
    except TypeError as error:
        raise ValueError(f"{name} must contain three integers in XYZ order.") from error
    if len(values) != 3:
        raise ValueError(f"{name} must contain three integers in XYZ order.")
    return values


def _grid_layout(grid_shape):
    """Validate grid extents and choose the smallest supported index dtype."""
    grid_shape = _xyz_integers(grid_shape, "grid_shape")
    if min(grid_shape) < 1:
        raise ValueError("grid_shape must contain three positive integers.")
    grid_size = grid_shape[0] * grid_shape[1] * grid_shape[2]
    if grid_size > np.iinfo(np.intp).max:
        raise ValueError("Grid size exceeds the NumPy index range.")
    index_dtype = np.uint32 if grid_size - 1 <= np.iinfo(np.uint32).max else np.uint64
    return grid_shape, grid_size, index_dtype


def _translated_voxels(indices, displacement, grid_shape, index_dtype):
    """Return sorted, unique C-order indices after a periodic XYZ shift."""
    indices = indices.astype(index_dtype, copy=False)
    if not any(displacement):
        for start in range(1, indices.size, _VOXEL_CHUNK_SIZE):
            chunk = indices[start - 1 : start + _VOXEL_CHUNK_SIZE]
            if np.any(chunk[1:] <= chunk[:-1]):
                return np.unique(indices)
        return indices

    shifted = np.empty(indices.size, dtype=index_dtype)
    offsets = tuple(step % width - width for step, width in zip(displacement, grid_shape))
    for start in range(0, indices.size, _VOXEL_CHUNK_SIZE):
        chunk = slice(start, start + _VOXEL_CHUNK_SIZE)
        coords = np.unravel_index(indices[chunk], grid_shape)
        moved = tuple(
            (coord + offset) % width for coord, offset, width in zip(coords, offsets, grid_shape)
        )
        shifted[chunk] = np.ravel_multi_index(moved, grid_shape)
    return np.unique(shifted)


def _prepare_footprints(footprints, grid_shape, grid_size, index_dtype):
    """Validate labels and flatten each footprint's displaced membership."""
    prepared = {}
    for footprint in footprints:
        label = int(footprint.component_id)
        if label <= 0 or label != footprint.component_id or label in prepared:
            raise ValueError("Footprint labels must be positive and unique within a snapshot.")
        indices = np.asarray(footprint.voxel_indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or (
            indices.size and (indices.min() < 0 or int(indices.max()) >= grid_size)
        ):
            raise ValueError("Footprint indices must be a one-dimensional integer array within the grid.")
        displacement = _xyz_integers(footprint.displacement, "displacement")
        prepared[label] = _translated_voxels(indices, displacement, grid_shape, index_dtype)
    return prepared


def _destination_index(destination, index_dtype):
    """Order destination voxel indices alongside their corresponding labels."""
    labels = list(destination)
    sizes = [destination[label].size for label in labels]
    if not labels or not any(sizes):
        return labels, sizes, np.empty(0, dtype=index_dtype), np.empty(0, dtype=np.intp)
    positions = np.concatenate(list(destination.values()))
    owner_dtype = np.min_scalar_type(len(labels) - 1)
    owners = np.repeat(np.arange(len(labels), dtype=owner_dtype), sizes)
    order = np.argsort(positions, kind="stable")
    return labels, sizes, positions[order], owners[order]


def _overlap_counts(indices, positions, owners, destination_overlaps):
    """Count destination memberships and unoccupied voxels in one source."""
    result = defaultdict(int)
    for start in range(0, indices.size, _VOXEL_CHUNK_SIZE):
        chunk = indices[start : start + _VOXEL_CHUNK_SIZE]
        offsets = np.searchsorted(positions, chunk)
        if positions.size:
            np.minimum(offsets, positions.size - 1, out=offsets)
            matched = positions[offsets] == chunk
            offsets = offsets[matched]
            labels, counts = np.unique(owners[offsets], return_counts=True)
            for label, count in zip(labels.tolist(), counts.tolist()):
                result[label] += count
            if destination_overlaps:
                ends = np.searchsorted(positions, chunk[matched], side="right")
                for i in np.flatnonzero(ends > offsets + 1):
                    for label in owners[offsets[i] + 1 : ends[i]].tolist():
                        result[label] += 1
        else:
            offsets = offsets[:0]
        result[-1] += chunk.size - offsets.size
    return result


def compute_overlap(source, destination, grid_shape):
    """Compute exact directional overlap ratios without a grid-sized label array.

    Parameters
    ----------
    source, destination : iterable of Footprint
        Earlier predicted and later actual masks. Memberships from separate
        objects are counted independently.
    grid_shape : tuple[int, int, int]
        Original periodic grid in XYZ order.

    Returns
    -------
    dict[int, OverlapCounts]
        Sorted destination labels and both ratios for each occupied source
        label. Background is label zero and uses the complement of the union
        of destination masks. Counts and denominators are in native voxels.
    """
    grid_shape, grid_size, index_dtype = _grid_layout(grid_shape)
    source = _prepare_footprints(source, grid_shape, grid_size, index_dtype)
    destination = _prepare_footprints(destination, grid_shape, grid_size, index_dtype)
    labels, sizes, positions, owners = _destination_index(destination, index_dtype)
    union_size = int(bool(positions.size))
    for start in range(1, positions.size, _VOXEL_CHUNK_SIZE):
        end = min(start + _VOXEL_CHUNK_SIZE, positions.size)
        union_size += np.count_nonzero(positions[start:end] != positions[start - 1 : end - 1])
    labels.append(0)
    sizes.append(grid_size - union_size)
    label_dtype = np.uint64 if max(labels) > np.iinfo(np.int64).max else np.int64

    result = {}
    for label, indices in sorted(source.items()):
        if indices.size == 0:
            continue
        counts = _overlap_counts(indices, positions, owners, union_size < positions.size)
        ordered = sorted((i for i, count in counts.items() if count), key=labels.__getitem__)
        intersections = np.array([counts[i] for i in ordered], dtype=np.int64)
        target_sizes = np.array([sizes[i] for i in ordered], dtype=np.int64)
        result[label] = OverlapCounts(
            np.array([labels[i] for i in ordered], dtype=label_dtype),
            intersections / indices.size,
            intersections / target_sizes,
            intersections,
            indices.size,
            target_sizes,
        )
    return result


def project_clump_branches(branches, core_nodes):
    """Keep the core states of clump paths and retain temporal gaps.

    Parameters
    ----------
    branches : mapping
        Group names mapped to lists of paths of (snapshot, component ID)
        tuples. Components that enclose cores use the same ID as their core.
    core_nodes : iterable of tuple[int, int]
        The (snapshot, component ID) pairs that contain a core.

    Returns
    -------
    dict
        Groups of nonempty projected paths. Input order and duplicate paths
        are retained.
    """
    core_nodes = set(core_nodes)
    projected = {}
    for name, paths in branches.items():
        kept_paths = [[node for node in path if node in core_nodes] for path in paths]
        kept_paths = [path for path in kept_paths if path]
        if kept_paths:
            projected[name] = kept_paths
    return projected


def branches_heads(branches, *, min_frames=1):
    """Select starts that never occur later on a path in the same group.

    Parameters
    ----------
    branches : mapping
        Group names mapped to lists of paths of (snapshot, component ID)
        tuples, ordered in time.
    min_frames : int, optional
        Minimum number of distinct snapshots in a qualifying path.

    Returns
    -------
    list of tuple[int, int]
        Unique heads, sorted by snapshot and component ID.
    """
    if index(min_frames) < 1:
        raise ValueError("min_frames must be a positive integer.")
    heads = set()
    for paths in branches.values():
        interior = {node for path in paths for node in path[1:]}
        heads.update(
            (int(path[0][0]), int(path[0][1]))
            for path in paths
            if path and path[0] not in interior and len({node[0] for node in path}) >= min_frames
        )
    return sorted(heads)


def _parent_nodes(children):
    """Index the incoming edges of a directed graph."""
    parents = defaultdict(list)
    for parent, descendants in children.items():
        for child in descendants:
            parents[child].append(parent)
    return parents


def _connected_groups(nodes, children, parents):
    """Yield weakly connected groups in the order encountered in nodes."""
    neighbors = defaultdict(set)
    for node in nodes:
        for neighbor in (*children.get(node, ()), *parents.get(node, ())):
            neighbors[node].add(neighbor)
            neighbors[neighbor].add(node)
    visited = set()
    for node in nodes:
        if node in visited:
            continue
        group = []
        pending = deque([node])
        visited.add(node)
        while pending:
            current = pending.popleft()
            group.append(current)
            for neighbor in neighbors[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
        yield group


def _rooted_paths(group, children, parents):
    """Yield paths from the roots to the leaves of a connected DAG group."""
    for root in group:
        if root in parents:
            continue
        pending = [(root,)]
        while pending:
            path = pending.pop()
            descendants = children.get(path[-1])
            if descendants:
                pending.extend((*path, child) for child in reversed(tuple(descendants)))
            else:
                yield path


def _exceeds_path_limit(group, children, parents, limit):
    """Count complete paths up to the point where the group's limit is exceeded."""
    paths_below = {}
    root_paths = 0
    for node in reversed(sorted(group)):
        descendants = children.get(node)
        count = sum(paths_below[child] for child in descendants) if descendants else 1
        # Every node in a finite DAG is reachable from at least one root.
        if count > limit:
            return True
        paths_below[node] = count
        if node not in parents:
            root_paths += count
            if root_paths > limit:
                return True
    return False


def _project_track_edges(group, children, chosen):
    """Connect chosen states that have only omitted states between them."""
    projected = {}
    first_chosen = {}
    for node in reversed(sorted(group)):
        descendants = children.get(node, ())
        if len(descendants) == 1:
            targets = first_chosen[next(iter(descendants))]
        else:
            targets = frozenset().union(*(first_chosen[child] for child in descendants))
        if node in chosen:
            if targets:
                projected[node] = targets
            first_chosen[node] = frozenset((node,))
        else:
            first_chosen[node] = targets
    return projected


def _track_segments(nodes, children, parents):
    """Partition edges into chains between roots, splits, merges and leaves."""
    for node in nodes:
        descendants = children.get(node, ())
        incoming = parents.get(node, ())
        if not incoming and not descendants:
            yield (node,)
        if len(incoming) == len(descendants) == 1:
            continue
        for child in descendants:
            path = [node, child]
            following = children.get(child, ())
            while len(parents[child]) == len(following) == 1:
                child = next(iter(following))
                path.append(child)
                following = children.get(child, ())
            yield tuple(path)


class TrackGraph:
    """Directed acyclic graph of (snapshot, component ID) states.

    Register isolated states with `add_snapshot`. Use `add_overlaps` to
    connect states when their predicted and actual masks sufficiently overlap.
    """

    def __init__(self):
        self._nodes: set[_Node] = set()
        self._children: dict[_Node, set[_Node]] = defaultdict(set)

    def add_snapshot(self, snap, ids):
        """Register a snapshot's states, including isolated ones.

        Parameters
        ----------
        snap : int
            Snapshot number.
        ids : iterable of int
            Component IDs. Only positive labels represent tracked objects.
        """
        snap = index(snap)
        nodes = {(snap, index(label)) for label in ids if label > 0}
        self._nodes.update(nodes)

    def add_overlaps(self, snap, next_snap, result, threshold, allowed_source=None, allowed_target=None):
        """Add edges where either directional overlap exceeds the threshold.

        Parameters
        ----------
        snap, next_snap : int
            Snapshot numbers in increasing order.
        result : mapping
            Source label mapped to an `OverlapCounts` or a tuple with
            destination labels, source ratios and destination ratios as its
            first three entries. The entries are aligned one-dimensional arrays.
        threshold : float
            Ratio cutoff between zero and one. Only ratios strictly greater
            than the cutoff can create an edge.
        allowed_source, allowed_target : iterable of int, optional
            Include edges only for labels in these collections. Nonpositive
            labels do not create graph nodes.
        """
        snap, next_snap = index(snap), index(next_snap)
        if next_snap <= snap:
            raise ValueError("The target snapshot must follow the source snapshot.")
        if not 0 <= threshold <= 1:
            raise ValueError("Overlap threshold must be between zero and one.")
        allowed_source = set(allowed_source) if allowed_source is not None else None
        allowed_target = set(allowed_target) if allowed_target is not None else None
        edges = []
        for label, row in result.items():
            if label <= 0 or (allowed_source is not None and label not in allowed_source):
                continue
            targets, ratios_1, ratios_2 = map(np.asarray, row[:3])
            if targets.ndim != 1 or targets.shape != ratios_1.shape or targets.shape != ratios_2.shape:
                raise ValueError("Destination labels and ratios must be aligned one-dimensional arrays.")
            accepted = (ratios_1 > threshold) | (ratios_2 > threshold)
            node = (snap, index(label))
            for target in targets[accepted]:
                if target <= 0 or (allowed_target is not None and target not in allowed_target):
                    continue
                edges.append((node, (next_snap, index(target))))
        for node, next_node in edges:
            self._nodes.update((node, next_node))
            self._children[node].add(next_node)

    def get_clusters_branches(self, selected_nodes=None, *, max_paths=None):
        """Return connected groups and rooted paths.

        Parameters
        ----------
        selected_nodes : iterable of tuple[int, int], optional
            (Snapshot, component ID) states to keep. Established paths are
            projected onto these states, retaining gaps.
        max_paths : int, optional
            Positive limit on the number of unprojected root-to-leaf paths
            to enumerate per group. Above the limit, return chains between
            roots, splits, merges and leaves. None enumerates all paths.

        Returns
        -------
        clusters : dict
            Group names mapped to sorted nodes. Isolated states form their
            own groups.
        branches : dict
            Branch group names mapped to sorted paths or chains. In either
            form, consecutive states describe the same directed links.
            Chains record each link once and include any isolated states.
        """
        if max_paths is not None:
            max_paths = index(max_paths)
            if max_paths < 1:
                raise ValueError("max_paths must be a positive integer.")
        selected = None if selected_nodes is None else {tuple(map(int, node)) for node in selected_nodes}
        parents = _parent_nodes(self._children)
        clusters = {}
        branches = {}
        for group in _connected_groups(sorted(self._nodes), self._children, parents):
            chosen = set(group) if selected is None else selected.intersection(group)
            if not chosen:
                continue
            group_num = len(clusters)
            if (max_paths is not None and len(group) > 1
                    and _exceeds_path_limit(group, self._children, parents, max_paths)):
                logging.getLogger(__name__).warning(
                    "Track group %d (%d states) exceeds %d root-to-leaf paths. Writing chains of causal links.",
                    group_num, len(chosen), max_paths,
                )
                children = self._children
                chain_parents = parents
                if len(chosen) != len(group):
                    children = _project_track_edges(group, self._children, chosen)
                    chain_parents = _parent_nodes(children)
                paths = _track_segments(chosen, children, chain_parents)
            else:
                paths = set()
                for path in _rooted_paths(group, self._children, parents):
                    projected = tuple(node for node in path if node in chosen)
                    if projected:
                        paths.add(projected)
            clusters[f"cluster{group_num}"] = sorted(chosen)
            branches[f"branches_in_cluster{group_num}"] = [
                list(path) for path in sorted(paths, key=lambda path: (len(path), path))
            ]
        return clusters, branches

    def get_heads(self, min_frames=2, selected_nodes=None):
        """Return heads of sufficiently long paths.

        Parameters
        ----------
        min_frames : int, optional
            Minimum number of distinct snapshots in a qualifying path.
        selected_nodes : iterable of tuple[int, int], optional
            States to keep when projecting the established paths.

        Returns
        -------
        list of tuple[int, int]
            Unique (snapshot, component ID) pairs sorted in time.
        """
        _, branches = self.get_clusters_branches(selected_nodes)
        return branches_heads(branches, min_frames=min_frames)


def get_clusters_branches(
    overlaps: list["OverLap"],
) -> tuple[dict[str, list[tuple[int, int]]], dict[str, list[list[tuple[int, int]]]]]:
    """
    Get the clusters and branches from the overlaps.

    Parameters
    ----------
    overlaps : list[OverLap]
        A list of OverLap objects.

    Returns
    -------
    clusters : dict
        Cluster names mapped to lists of (snapshot, core ID) nodes.
    branches : dict
        Cluster branch names mapped to lists of paths through the nodes.
    """
    children = {}
    for overlap in overlaps:
        overlap.filter_overlap(0.01)
        snap = overlap.snap
        for label, targets in overlap.get_next_core().items():
            if not len(targets) or (len(targets) == 1 and targets == (0,)):
                continue
            children[(snap, int(label))] = [
                (snap + 1, target if len(targets) == 1 else int(target)) for target in targets
            ]

    # Keep the historical cluster order for consumers of pickled branches.
    parents = _parent_nodes(children)
    nodes = set()
    nodes.update(children.keys())
    for descendants in children.values():
        nodes.update(descendants)
    nodes.update(parents.keys())
    for ancestors in parents.values():
        nodes.update(ancestors)
    clusters = {}
    branches = {}
    for group_num, group in enumerate(_connected_groups(list(nodes), children, parents)):
        paths = sorted(_rooted_paths(group, children, parents), key=lambda path: (len(path), path))
        clusters[f"cluster{group_num}"] = sorted(group)
        branches[f"branches_in_cluster{group_num}"] = [list(path) for path in paths]
    return clusters, branches


class TrackPlotArtists(NamedTuple):
    """Collections for regular links, transition links, points, and colorbars."""

    lines: "LineCollection | None"
    transitions: "LineCollection | None"
    points: "PathCollection | None"
    mappable: "ScalarMappable | None"


def _progenitor_transition(source, target):
    """Recognize a link from a native progenitor tuple to an observed state."""
    return (
        isinstance(source, tuple) and len(source) == 4
        and isinstance(target, tuple) and len(target) == 3
        and isinstance(source[2], Real) and isinstance(target[2], Real)
        and source[2] < 0 < target[2]
    )


def plot_colorful_tracks(
    ax,
    tracks,
    x_dict,
    y_dict,
    color_dict=None,
    excluded=None,
    *,
    cmap="viridis",
    clims=None,
    color_scale="linear",
    norm=None,
    show_points=True,
    line_kwargs=None,
    transition_kwargs=None,
    scatter_kwargs=None,
    is_transition=None,
):
    """Plot the distinct links and states of grouped evolution branches.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes. Set their scales, labels, and limits as needed.
    tracks : mapping
        Cluster keys mapped to sequences of ordered paths, as in
        ``evolution_track_info.pickle``. Nodes are hashable state IDs, and
        each consecutive pair on a path describes a directed link.
    x_dict, y_dict : mapping
        Scalar coordinates keyed by state ID. States with missing or
        nonfinite coordinates are omitted along with links touching them.
    color_dict : mapping, optional
        Scalar values keyed by state ID. Markers use the value at the state
        and each half of a colored link takes the value of its endpoint.
        When supplied, omit states with missing or invalid color values.
    excluded : mapping, optional
        Truthy entries exclude a state and its incident links. A missing
        entry leaves the state visible.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap used with ``color_dict``.
    clims : tuple of float, optional
        Lower and upper color limits in the original units of ``color_dict``.
        By default, use the range of visible state values.
    color_scale : {"linear", "log10", "log2"}, optional
        Color normalization. Either logarithmic base gives the same mapping
        of colors over a fixed range and uses positive values.
    norm : matplotlib.colors.Normalize, optional
        Custom normalization in place of ``color_scale`` and ``clims``.
    show_points : bool, optional
        Draw one marker per visible state, including isolated states.
    line_kwargs : dict, optional
        Styling passed to `matplotlib.collections.LineCollection` for links.
    transition_kwargs : dict, optional
        Overrides to the link style for progenitor-to-observed transitions.
        These links default to a dashed linestyle.
    scatter_kwargs : dict, optional
        Styling passed to ``ax.scatter`` for markers. When ``color_dict`` is
        supplied, it controls marker colors and link colors.
    is_transition : callable, optional
        Predicate called with the source and target IDs of a link. By default,
        a four-item native tuple with a negative component ID followed by a
        three-item tuple with a positive ID is treated as a transition.

    Returns
    -------
    TrackPlotArtists
        ``lines``, ``transitions`` and ``points`` are the respective added
        collections or None when absent. ``mappable`` can be passed to
        ``ax.figure.colorbar`` when scalar colors are available.

    Notes
    -----
    Removing a state leaves a break in the original path. Shared links are
    drawn once across branches and groups, including at splits and merges.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LogNorm, Normalize

    if color_scale not in ("linear", "log10", "log2"):
        raise ValueError(f"Unknown color_scale: {color_scale!r}.")
    if norm is not None and clims is not None:
        raise ValueError("Specify either norm or clims.")
    if norm is None:
        norm_class = Normalize if color_scale == "linear" else LogNorm
        if clims is None:
            norm = norm_class()
        else:
            low, high = clims
            if not np.isfinite((low, high)).all() or low > high or (norm_class is LogNorm and low <= 0):
                raise ValueError("clims must be finite and ordered, with positive limits for a log scale.")
            norm = norm_class(vmin=low, vmax=high)

    nodes = {}
    edges = {}
    for branches in tracks.values():
        for path in branches:
            nodes.update(dict.fromkeys(path))
            edges.update(dict.fromkeys(zip(path, path[1:])))

    excluded = {} if excluded is None else excluded
    keys = [node for node in nodes if not excluded.get(node, False)]
    coordinates = np.asarray([(x_dict.get(node), y_dict.get(node)) for node in keys], dtype=float).reshape(-1, 2)
    visible = np.isfinite(coordinates).all(axis=1)
    colors = mappable = None
    if color_dict is not None:
        colors = np.asarray([color_dict.get(node) for node in keys], dtype=float)
        visible &= np.isfinite(colors)
        if isinstance(norm, LogNorm):
            visible &= colors > 0
        if visible.any():
            mappable = ScalarMappable(norm=norm, cmap=cmap)
            mappable.set_array(colors[visible])
            mappable.autoscale_None()

    positions = {keys[i]: i for i in np.flatnonzero(visible)}
    is_transition = _progenitor_transition if is_transition is None else is_transition
    ordinary, transitions = [], []
    for source, target in edges:
        if source != target and source in positions and target in positions:
            links = transitions if is_transition(source, target) else ordinary
            links.append((positions[source], positions[target]))

    def draw_links(links, style):
        if not links:
            return None
        indices = np.asarray(links, dtype=np.intp)
        segments = coordinates[indices]
        if mappable is None:
            if "color" not in style:
                style.setdefault("colors", "C0")
        else:
            style.update(cmap=mappable.cmap, norm=mappable.norm)
            midpoints = 0.5 * segments[:, 0] + 0.5 * segments[:, 1]
            segments = np.repeat(segments, 2, axis=0)
            segments[::2, 1] = midpoints
            segments[1::2, 0] = midpoints
        collection = LineCollection(segments, **style)
        if mappable is not None:
            collection.set_array(colors[indices].ravel())
        return ax.add_collection(collection)

    line_style = {"linewidths": 1.5, **(line_kwargs or {})}
    transition_style = {**line_style, "linestyles": "dashed", **(transition_kwargs or {})}
    lines = draw_links(ordinary, line_style)
    transition_lines = draw_links(transitions, transition_style)
    points = None
    if show_points and positions:
        point_style = {"s": 12, "zorder": 3, **(scatter_kwargs or {})}
        if mappable is not None:
            point_style.pop("color", None)
            point_style.update(c=colors[visible], cmap=mappable.cmap, norm=mappable.norm)
        elif "c" not in point_style:
            point_style.setdefault("color", "C0")
        points = ax.scatter(*coordinates[visible].T, **point_style)
    if lines is not None or transition_lines is not None or points is not None:
        ax.autoscale_view()
    return TrackPlotArtists(lines, transition_lines, points, mappable)


if __name__ == "__main__":
    # ================= Test CoreTrack =================
    # track = [(20, 1), (21, 1), (22, 1), (23, 1), (24, 1), (25, 2)]
    # core_track = CoreTrack(track)
    # print(
    #     core_track.get_file_list("/data/shibo/CoresProject/seed1234/clump_core_data")
    # )

    # # ================= Test OverLap =================
    file_dir = "/data/shibo/CoresProject/seed1234/clump_core_data"
    overlaps = []
    for snap in range(20, 22):
        overlap = OverLap(
            snap,
            f"{file_dir}/thres30ini_overlap_result_downpixel_predict{snap}toreal{snap+1}.pickle",
        )
        # print(snap)
        overlap.filter_overlap(0.01)
        overlaps.append(overlap)

    a = overlaps2tracks(overlaps)
    print(a)
    # print(a.get_cores(file_dir))
    b = tracks_branch(overlaps)
    print(b)
