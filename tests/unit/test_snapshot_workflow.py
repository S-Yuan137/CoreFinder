import pickle

import h5py
import numpy as np

from corefinder import CoreCube, MaskCube, OverLap, SimCube, get_clusters_branches


def test_native_snapshots_to_core_and_evolution_pickles(tmp_path):
    shape = (8, 5, 4)
    density = np.zeros(shape, dtype=np.float32)
    density[[7, 0, 1], 2, 1] = [4, 7, 3]
    simulation = tmp_path / "simulation"
    simulation.mkdir()
    snapshots = []
    for snap, raw in enumerate((density, np.roll(density, 1, axis=0))):
        path = simulation / f"snapshot_{snap}.h5"
        with h5py.File(path, "w") as file:
            file["density"] = raw
            file["vx"] = np.ones_like(raw)
            file["vy"] = np.zeros_like(raw)
            file["vz"] = np.zeros_like(raw)
        snapshots.append(SimCube.load_h5_snapshot(path, snapshot=snap, phyinfo={"pixel_size": 1.0}))

    threshold = 2.0
    first, second = snapshots
    first_tags = first.tag_connected_volume(threshold, count_pixel_no_less_than=1, out_dtype=None)
    second_tags = second.tag_connected_volume(threshold, count_pixel_no_less_than=1, out_dtype=None)
    projected = first.predict_next_position(first_tags, time_step=1)
    overlap = OverLap(first.snapshot, overlap=SimCube.get_spatial_overlap(projected, second_tags))
    _, branches = get_clusters_branches([overlap])

    refpoint, extent = second.get_box_of_tags(second_tags)[1]
    full_density = np.roll(density, 1, axis=0)
    crop = MaskCube.get_subcube_from_rawcube(refpoint, extent, full_density)
    mask = MaskCube.get_subcube_from_rawcube(refpoint, extent, second_tags) == 1
    core = CoreCube(
        crop, {}, None, {threshold: mask}, {threshold: refpoint}, 1,
        snapshot=second.snapshot, phyinfo=second.phyinfo,
        file_load_path=second.file_load_path, original_shape=second.original_shape,
    )
    assert core.find_core(-7, parental_threshold=threshold)["status"] == "found"
    previous_core = core.get_previous_core(
        -7, time_step=1, gaussian_sigma=0,
        previous_file_load_path=first.file_load_path, axis_order="xyz",
        density_dataset="density", velocity_datasets=("vx", "vy", "vz"), extra_datasets={},
    )
    assert previous_core.data(-7).sum() == 7

    output = tmp_path / "output"
    output.mkdir()
    core.dump(output / "core_snap001id001.pickle")
    track_path = output / "evolution_tracks.pickle"
    with track_path.open("wb") as file:
        pickle.dump(branches, file)
    with (output / "core_snap001id001.pickle").open("rb") as file:
        assert pickle.load(file).data(-7).sum() == 7
    with track_path.open("rb") as file:
        assert pickle.load(file) == {"branches_in_cluster0": [[(0, 1), (1, 1)]]}
    assert sorted(path.name for path in output.iterdir()) == [
        "core_snap001id001.pickle", "evolution_tracks.pickle",
    ]
