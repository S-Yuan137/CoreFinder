import pickle

import h5py
import numpy as np
import pytest

from corefinder.components import read_components
from corefinder.pipeline import _validate, load_config, run_pipeline


def _write_series(directory, cells, next_cells=None):
    if next_cells is None:
        next_cells = cells
    for snap, snapshot_cells in ((41, cells), (42, next_cells)):
        density = np.zeros((24, 12, 12), dtype=np.float32)
        for x, values in snapshot_cells.items():
            density[x, 2 : 2 + len(values), 2] = values
        with h5py.File(directory / f"hdfaa.{snap:03d}", "w") as source:
            source["gas_density"] = density
            for component in ("i", "j", "k"):
                source[f"{component}_velocity"] = np.zeros_like(density)
            source["time"] = [float(snap)]


def _config(directory, criteria="", *, multiple_cores=None):
    path = directory / "run.toml"
    core_config = "" if multiple_cores is None else f"multiple_cores_per_clump = {multiple_cores}"
    path.write_text(f"""
[io-control]
snapshots = "hdfaa.*"
output = "runs/"
seed = 1234

[output]
type = "core_and_clump"

[physics-info]
pixel_size = 1.0

[finder-criteria]
density_threshold = 1.0
target_mass = 6.0
{criteria}

[cores-in-clump]
{core_config}

[compute]
workers = 1
""")
    return load_config(path)


@pytest.mark.parametrize(("rank", "minimum", "top_k", "ranked_x", "selected_x"), [
    ("volume", 2, 1, (15, 5, 10), (15,)),
    ("mass", 2, 1, (5, 10, 15), (5,)),
    ("mass", 2, 0, (5, 10, 15), (5, 10, 15)),
    ("mass", 2, 20, (5, 10, 15), (5, 10, 15)),
    ("mass", 1, 0, (1, 5, 10, 15, 3), (1, 5, 10, 15, 3)),
    ("volume", 6, 2, (), ()),
])
def test_clump_selection_controls_ranked_pickles_and_both_graphs(
    tmp_path, rank, minimum, top_k, ranked_x, selected_x,
):
    # The densest fragment fails the size cut of two. Positions 5 and 10
    # have the same mass and volume and therefore keep C-order tie order.
    cells = {1: [50], 3: [6], 5: [6, 5, 5, 5], 10: [6, 5, 5, 5], 15: [6, 4, 2, 2, 2]}
    _write_series(tmp_path, cells)
    output = run_pipeline(_config(tmp_path, f"""
min_clump_voxels = {minimum}
index_clump_id_criteria = "{rank}"
top_k_clumps = {top_k}
"""))
    ranked_ids = {x: clump_id for clump_id, x in enumerate(ranked_x, 1)}
    clump_ids = {ranked_ids[x] for x in selected_x}
    core_ids = {ranked_ids[x] for x in selected_x if x != 1}

    with h5py.File(output / "components.h5", "r") as catalogue:
        for snap in (41, 42):
            group = catalogue[str(snap)]
            records = read_components(group)
            assert [record.seed[0] for record in records] == list(cells)
            assert [record.component_id for record in records] == list(range(1, len(cells) + 1))
            assert group["clump_id"][:].tolist() == [ranked_ids.get(x, 0) for x in cells]
            assert group.attrs["index_clump_id_criteria"] == rank
            assert group.attrs["min_clump_voxels"] == minimum
            assert group.attrs["top_k_clumps"] == top_k
            assert {record.seed[0]: record.volume_rank for record in records} == {
                x: rank_id for rank_id, x in enumerate((15, 5, 10, 1, 3), 1)
            }
            for record in records:
                x = record.seed[0]
                assert record.voxel_count == len(cells[x])
                assert record.mass == sum(cells[x])
                if len(cells[x]) < minimum:
                    assert record.status == "below_minimum_size"
                elif x not in selected_x:
                    assert record.status == "outside_top_k"
            for kind, expected_ids in (("core", core_ids), ("clump", clump_ids)):
                membership = group[f"in_{kind}_evolution_index"][:]
                assert set(group["clump_id"][:][membership]) == expected_ids

    for kind, expected_ids in (("core", core_ids), ("clump", clump_ids)):
        folder = output / f"{kind}s"
        files = list(folder.glob(f"{kind}_snap*.pickle"))
        assert len(files) == 2 * len(expected_ids)
        for path in files:
            obj = pickle.loads(path.read_bytes())
            assert obj.internal_id in expected_ids
            assert path.name == f"{kind}_snap{obj.snapshot:03d}id{obj.internal_id:03d}.pickle"
            x = ranked_x[obj.internal_id - 1]
            threshold = -6.0 if kind == "core" else 1.0
            assert obj.refpoints[threshold] == (x, 2, 2)
            assert obj.data(threshold).sum() == (6 if kind == "core" else sum(cells[x]))
        with h5py.File(folder / "overlap_ratio.h5", "r") as overlaps:
            rows = overlaps["041_to_042"]["ratios"][:]
            assert set(rows["source_id"]) == expected_ids
            linked = rows[rows["linked"]]
            assert set(zip(linked["source_id"], linked["target_id"])) == {
                (component_id, component_id) for component_id in expected_ids
            }
        history = pickle.loads((folder / "evolution_track_info.pickle").read_bytes())
        assert {tuple(branch) for branches in history.values() for branch in branches} == {
            ((1234, 41, component_id), (1234, 42, component_id)) for component_id in expected_ids
        }


def test_forward_overlap_tracks_members_through_rank_changes(tmp_path):
    lighter, heavier = [6, 2, 2], [6, 5, 5]
    _write_series(tmp_path, {1: heavier, 10: lighter}, {1: lighter, 10: heavier})
    output = run_pipeline(_config(tmp_path, 'min_clump_voxels = 2\nindex_clump_id_criteria = "mass"'))

    with h5py.File(output / "components.h5", "r") as catalogue:
        np.testing.assert_array_equal(catalogue["41"]["clump_id"][:], [1, 2])
        np.testing.assert_array_equal(catalogue["42"]["clump_id"][:], [2, 1])
    expected = {((1234, 41, 1), (1234, 42, 2)), ((1234, 41, 2), (1234, 42, 1))}
    for kind in ("core", "clump"):
        history = pickle.loads((output / f"{kind}s" / "evolution_track_info.pickle").read_bytes())
        assert {tuple(branch) for branches in history.values() for branch in branches} == expected


def test_native_clump_selection_defaults(tmp_path):
    options = _validate(_config(tmp_path))
    assert options["min_clump_voxels"] == 1000
    assert options["index_clump_id_criteria"] == "volume"
    assert options["top_k_clumps"] == 0
    assert options["multiple_cores_per_clump"] is False


@pytest.mark.parametrize(("criteria", "multiple_cores", "invalid"), [
    ('index_clump_id_criteria = "density"', "false", "index_clump_id_criteria"),
    ("top_k_clumps = -1", "false", "top_k_clumps"),
    ("top_k_clumps = true", "false", "top_k_clumps"),
    ("min_clump_voxels = 0", "false", "min_clump_voxels"),
    ("", "true", "multiple_cores_per_clump.*not implemented"),
    ("", '"false"', "multiple_cores_per_clump"),
])
def test_reject_invalid_clump_options(tmp_path, criteria, multiple_cores, invalid):
    with pytest.raises(ValueError, match=invalid):
        run_pipeline(_config(tmp_path, criteria, multiple_cores=multiple_cores))
    assert not (tmp_path / "runs").exists()


def test_clump_minimum_counts_working_grid_cells(tmp_path):
    _write_series(tmp_path, {4: [2, 2], 5: [2, 2]})
    output = run_pipeline(_config(tmp_path, 'min_clump_voxels = 3\nblock_size = [2, 1, 1]'))
    with h5py.File(output / "components.h5", "r") as catalogue:
        (clump,) = read_components(catalogue["41"])
        assert clump.voxel_count == 2
        assert clump.status == "below_minimum_size"
    assert not list((output / "clumps").glob("clump_snap*.pickle"))
