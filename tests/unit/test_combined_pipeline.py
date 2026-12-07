import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest

from corefinder import pipeline


def _write_series(directory):
    """Write a wrapping core track and a distinct, lower-overlap clump track."""
    for snap in range(3):
        density = np.full((11, 6, 5), 0.5, dtype=np.float32)
        vx = np.zeros_like(density)
        if snap:
            x = (9, 10, 0) if snap == 1 else (10, 0, 1)
            density[list(x), 1, 1] = [1.5, 3, 1.5]
            vx[list(x), 1, 1] = [0.25, 1, 1.75]
            density[snap + 3 : snap + 5, 4, 3] = 1.1
        with h5py.File(directory / f"hdfaa.{snap:03d}", "w") as snapshot:
            snapshot["gas_density"] = density.T
            snapshot["i_velocity"] = vx.T
            snapshot["j_velocity"] = np.zeros_like(density.T)
            snapshot["k_velocity"] = np.zeros_like(density.T)
            snapshot["i_mag_field"] = np.arange(density.size).reshape(density.shape).T
            snapshot["time"] = [float(snap)]


@pytest.mark.parametrize("workers", [1, 2])
def test_combined_outputs_match_independent_tracks(tmp_path, monkeypatch, workers):
    _write_series(tmp_path)
    config = {
        "snapshots": str(tmp_path / "hdfaa.*"), "axis_order": "zyx", "pixel_size": 1,
        "target_mass": 3, "density_threshold": 1, "min_clump_voxels": 1, "backtrack_gaussian_sigma": 0,
        "overlap_core_threshold": 0.75, "overlap_clump_threshold": 0.25,
    }

    labels, density_reads, velocity_crops = [], [], []
    label_components, read_dataset, crop_fields = (
        pipeline.label_components, h5py.Dataset.__getitem__, pipeline._crop_fields,
    )

    def label(density, *args, **kwargs):
        labels.append(density.shape)
        return label_components(density, *args, **kwargs)

    def read(dataset, key, *args, **kwargs):
        if dataset.name == "/gas_density" and key is Ellipsis:
            density_reads.append(Path(dataset.file.filename).name)
        return read_dataset(dataset, key, *args, **kwargs)

    def crop(source, datasets, refpoint, shape, *args):
        if tuple(datasets) == ("Vx", "Vy", "Vz"):
            velocity_crops.append(shape)
        return crop_fields(source, datasets, refpoint, shape, *args)

    with monkeypatch.context() as patch:
        if workers == 1:
            patch.setattr(pipeline, "label_components", label)
            patch.setattr(h5py.Dataset, "__getitem__", read)
            patch.setattr(pipeline, "_crop_fields", crop)
        combined = pipeline.run_pipeline({
            **config, "output": tmp_path / "combined", "output_kind": "core_and_clump", "workers": workers,
        })
    if workers == 1:
        assert labels == [(11, 6, 5)] * 3
        assert density_reads == ["hdfaa.000", "hdfaa.001", "hdfaa.002"]
        assert sorted(velocity_crops) == [(2, 1, 1)] * 2 + [(3, 1, 1)] * 2
    assert {path.name for path in combined.iterdir()} == {"components.h5", "cores", "clumps"}

    histories = {}
    with h5py.File(combined / "components.h5", "r") as shared_catalogue:
        for kind, threshold in (("core", 0.75), ("clump", 0.25)):
            independent = pipeline.run_pipeline({
                **config, "output": tmp_path / kind, "output_kind": kind, "overlap_kind": kind, "workers": 1,
            })
            actual = combined / f"{kind}s"
            assert {path.name for path in actual.iterdir()} == (
                {path.name for path in independent.iterdir()} - {"components.h5"}
            )
            assert list(actual.glob(f"prev_{kind}_*.pickle"))
            for path in actual.glob("*.pickle"):
                assert path.read_bytes() == (independent / path.name).read_bytes()

            with h5py.File(actual / "overlap_ratio.h5", "r") as ratios, h5py.File(
                independent / "overlap_ratio.h5", "r"
            ) as baseline:
                assert ratios.attrs["overlap_kind"] == kind
                assert ratios.attrs["overlap_threshold"] == threshold
                assert set(ratios) == set(baseline)
                for pair in baseline:
                    np.testing.assert_array_equal(ratios[pair]["ratios"][:], baseline[pair]["ratios"][:])
            with h5py.File(independent / "components.h5", "r") as catalogue:
                for snap, frame in catalogue.items():
                    for field in ("evolution_index", "multi_frame_track"):
                        np.testing.assert_array_equal(
                            shared_catalogue[snap][f"in_{kind}_{field}"][:], frame[f"in_{field}"][:],
                        )
            histories[kind] = pickle.loads((actual / "evolution_track_info.pickle").read_bytes())

    assert len(histories["core"]) == 1
    assert len(histories["clump"]) == 2
    assert all(len(paths[0]) == 3 for paths in histories["clump"].values())
