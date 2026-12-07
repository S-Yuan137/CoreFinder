# corefinder

**corefinder** is a Python package designed to identify and trace dense cores in 3D magnetohydrodynamics (MHD) astrophysical simulations, with a focus on Eulerian grid data and periodic boundary conditions. The package implements a moving isosurface method to robustly track the evolution of cores across simulation snapshots.

## Features

- **Core Identification:** Find dense cores in 3D simulation data using isosurface-based segmentation.
- **Periodic Boundary Support:** Handles periodic boundary conditions, ideal for Eulerian grid simulations.
- **Core Evolution Tracking:** Trace the evolution of individual cores across time steps.
- **Flexible Input:** Works with standard NumPy arrays and supports common astrophysical data formats.
- **Extensible:** Easily integrates with other analysis pipelines.

## Installation

```sh
pip install corefinder3d
```

**Note**: The package name on PyPI is `corefinder3d` for compatibility reasons.

Or, for development:

```sh
pip install -e .
```

## Usage

`core_finder` loads snapshot grids and extracts cores and clumps. `components`
provides connected-component labels and their sparse catalog. `core_track`
provides overlap calculations and directed graphs for split and merge histories.
`core_stats` holds physical and geometric utilities. `pipeline` connects these
operations for a series of snapshots.

### Run a snapshot series

```sh
corefinder run --config examples/run.toml --workers 4
python -m examples.run_corefinder --config examples/run.toml --workers 4
```

Both commands use the same pipeline. Run the module form from the checkout.
With CoreFinder installed, `python examples/run_corefinder.py` accepts the same
flags. Use a new or empty output directory for each run.

Use TOML for the full configuration. Relative paths in TOML start at the
configuration file's directory. Paths passed on the command line start at the
current working directory. Explicit CLI flags override the corresponding TOML
values for that invocation. For example, `--workers 2` changes
`compute.workers`, and `--debug-level 1` enables diagnostic label arrays.
Run `corefinder run --help` for the available overrides.
The [example TOML](examples/run.toml) shows all sections. A minimal configuration
for HDF5 files using the default dataset names can start with the following.

```toml
[io-control]
snapshots = { 40 = "snapshots/state40.h5", 41 = "snapshots/state41.h5" }
output = "runs/generic"

[finder-criteria]
density_threshold = 530.48151
```

#### Select snapshots

To run snapshots 42 through 45, set the range under `[io-control]`.
The endpoints are inclusive. CoreFinder opens only the available files in
the range that match `snapshots`. Forward links and backtracking use the
selected series.

```toml
[io-control]
snapshots = "../snapshots/hdfaa.*"
snapshot_range = [42, 45]
output = "../runs/snap_042_045"
```

To process one snapshot, give its path directly or set `snapshot_range = [42, 42]`
with the glob above.

```toml
[io-control]
snapshots = "../snapshots/hdfaa.042"
output = "../runs/snap_042"
```

A single-snapshot run writes the component catalog and selected objects.
The evolution history lists the objects as single-state tracks, and
`overlap_ratio.h5` has no snapshot-pair tables.

#### Array and coordinate order

CoreFinder uses XYZ for its NumPy array-like API. A three-dimensional field
has shape `(nx, ny, nz)` and is indexed as `field[x, y, z]`. Masks, boxes,
voxel indices, and `block_size` follow the same axis order.

Set `input-hdf5-array.axis_order` to the axis order on disk. The HDF5 reader
converts gridded fields to XYZ and records the source order in the component
catalog and output objects. The default `"xyz"` keeps the axes in place.
Use `"zyx"` for the ZEUS-MP files in the example, or the permutation of
`xyz` matching your file. The `--axis-order` flag overrides it for one run.
All gridded datasets in a series use the same storage order. List the dataset
names in `velocity_datasets` and `magnetic_datasets` by physical component X,
Y, and Z.

#### Configuration sections

- **`[io-control]`** Set `snapshots` to a glob, a list of paths, or a table
  mapping snapshot numbers to paths. Set `output` to the output directory.
  `snapshot_range` optionally filters by inclusive snapshot numbers. The
  simulation identifier `seed` defaults to 0.
- **`[input-hdf5-array]`** Set storage axis order and HDF5 dataset names.
  The default field names are `gas_density`, `i_velocity`, `j_velocity`, and
  `k_velocity`. `magnetic_datasets` maps three input components to `Bx`, `By`,
  and `Bz`. `extra_datasets = ["grav_pot"]` stores the listed fields under
  their HDF5 names. A table such as `{ Gp = "grav_pot" }` assigns output names.
  Give an additional field a distinct alias if its name is already used by
  the density, velocity, or configured magnetic field.
  When `extra_datasets` is omitted, the standard ZEUS fields are detected
  where present. Use `extra_datasets = []` to keep only fields explicitly
  configured by `velocity_datasets` and `magnetic_datasets`. The default
  time dataset is `"time"` and stores time in `physics-info.time_unit`. Supply
  `finder-criteria.snapshot_interval` when timestamps are unavailable. An empty
  `time_dataset` skips the time field.
- **`[physics-info]`** CoreFinder reads and saves physical fields in their
  original units without rescaling. `core_stats` also returns values in the
  input units. Apply any unit conversions when analyzing the results.
  By default `length_unit`, `time_unit`, and `density_unit`
  are `pc`, `Myr`, and `Msun/pc^3`. `pixel_size` is the length of an original
  grid cell and defaults to 0.005 in `length_unit`. Velocities are expected
  in `length_unit / time_unit`.
- **`[finder-criteria]`** `density_threshold` is the clump segmentation
  threshold and defaults to 530.48151 in the input density units.
  `min_clump_voxels` defaults to 1,000 working-grid cells, the volume of a
  10×10×10 block of working cells. Use `1` to consider every connected
  component. `index_clump_id_criteria` ranks eligible clumps per snapshot
  by decreasing `"volume"` (default) or `"mass"`, with ties broken by
  C-order component ID. Both quantities are measured on the working grid.
  `top_k_clumps` retains at most that many clumps **after** applying the size
  cut. Its default `0` keeps all size-eligible clumps. Together these
  settings select the clumps used for exports, overlap, tracking and fixed-mass
  core finding.
  `connectivity` defaults to six periodic neighbors
  and accepts 6, 18, 26, or a centered symmetric 3×3×3 Boolean stencil.
  The default `block_size = [1, 1, 1]` uses full resolution. Binning requires
  block lengths that divide the input grid. `snapshot_interval` optionally
  prescribes a fixed interval per snapshot number in `time_unit`.
- **`[cores-in-clump]`** `multiple_cores_per_clump = false` uses the existing
  fixed-mass finder. It searches around each selected clump's density peak
  for one core entirely within that clump. The target and tolerance are
  controlled by `finder-criteria.target_mass` (default 2 in input mass units)
  and `finder-criteria.mass_tolerance` (default 0.05 of the target).
  `multiple_cores_per_clump = true` is reserved for a future finder.
- **`[output]`** Set `type` to `"core"` (default), `"clump"`, or
  `"core_and_clump"`. Each kind has its own graph and backtracking heads.
  `core_and_clump` extracts both kinds in one pass through the snapshots.
  `core_has_extra_datasets` defaults to `true` and `clump_has_extra_datasets`
  defaults to `false`. These flags control whether each kind and its progenitors
  save subcubes of the velocity, magnetic, and extra fields alongside their
  density subcube and masks. The same velocity fields are used for tracking
  with either setting. `core_stats.magnetic_density` can read the magnetic
  subcube from the source HDF5 when it is absent from the pickle.
- **`[forward-tracing]`** Set `overlap_core_threshold` and
  `overlap_clump_threshold` for their respective graphs. A link is added if
  the shared volume divided by either object's volume exceeds its graph's
  threshold. Both thresholds default to 0.1.
- **`[backward-tracing]`** Tracing uses the current frame's velocities and
  starts at heads of multi-frame paths. Single-frame objects remain in the
  history. Set `single_head = true` to start a backtrack from such a core or
  clump if an earlier snapshot is available. `gaussian_sigma` sets the
  smoothing width (default 2 original-grid pixels). Tracing stops before
  allocating a box beyond `max_voxels` (default 64,000,000 original-grid cells).
- **`[compute]`** `workers` defaults to 4. `debug_level = 0` is the
  default. Set level 1 or pass `--debug` to save per-snapshot label arrays.
  `component_storage` controls the detail stored in the catalog.

#### Snapshot times and tracers

Both tracing directions use the actual difference between adjacent HDF5
timestamps. The displacement `v * Δt / pixel_size` is in original-grid cells.
The forward prediction shifts the footprint by its mean velocity before
computing overlap. Backward Euler applies the opposite sign and takes velocity
from the current frame. For example, `1 pc/Myr` over `0.02 Myr` with `0.005 pc`
cells gives 4 cells. An
explicit `finder-criteria.snapshot_interval` sets a fixed cadence for both
directions and takes precedence when present. The historical raw paper recipe
uses this setting to reproduce its fixed 0.02 Myr cadence.

`backward-tracing.tracers_per_cell = 1` uses the cell-centre method, with one
tracer per occupied mask cell at every backward step. A larger integer sets
the average number of particles per occupied cell at the head. The head's
particles are distributed across cells in proportion to density with a fixed
total, then placed uniformly at random within their cells using a reproducible
seed. Their continuous positions are carried through successive Euler steps.
Saved progenitors contain a reconstructed mask that retains the occupied cells
alongside the Gaussian-smoothed region.

In multi-particle mode, set `backward-tracing.interpolate_velocity = true` to
use trilinear interpolation of cell-centred velocity samples. The default
uses the velocity indexed by the containing cell. Confirm sample centering
with the exporter before enabling interpolation for staggered-grid simulations.

Each snapshot is prepared once and reused for its adjacent overlap pairs. The
coordinator writes final HDF5 files and assembles the graph in snapshot order.
Current-velocity backtracking runs across independent heads. With multiple
workers, use the CLI or call `run_pipeline` from a script guarded by
`if __name__ == "__main__":`. Set `workers` to 1 for interactive calls.
Reduce `workers` if available memory or storage throughput limits the run.

The native pipeline writes object pickles directly to the configured output
directory as each frame is extracted. The CLI logs the output path and progress
through extraction, graph assembly, and backward tracing. `components.h5` and
the overlap tables are closed before graph assembly. A kind's evolution pickle
is written after its backward tracing finishes.

Each run writes the following outputs.

| Output | Contents |
| --- | --- |
| `components.h5` | One group per snapshot with all segmented density components, including those excluded by the size or top-k cut. `component_id` is the stable voxel-order ID and `volume_rank` covers all components. `clump_id` gives the ranked ID used in pickles and tracks. A value of zero means the component failed the size cut. A core shares its parent clump's ranked ID. |
| `overlap_ratio.h5` | One table per adjacent pair in the input series. Each row includes the intersection count and its ratios relative to the predicted source and the target. A non-background pair is linked when either ratio exceeds the threshold for that object's graph. |
| `evolution_track_info.pickle` | Paths by seed and cluster, including any successfully traced progenitors. |
| `core_snap<snapshot>id<id>.pickle`, `clump_snap<snapshot>id<id>.pickle` | Per-object data selected by `output.type`, with `prev_` files for traced ancestors. |

A `core_and_clump` run writes one shared `components.h5` at the output root.
Each of `cores/` and `clumps/` contains its own objects, overlap ratios, and
evolution history. The shared catalog records track membership separately
for both kinds. Single-kind runs write these files directly at the output root.

For a native evolution group with more than 1,000 possible root-to-leaf paths,
the history stores chains between roots, splits, merges and leaves. Consecutive
states in these chains represent all causal links. The pickle keeps the same
group, list and tuple structure. The CLI log identifies these groups.

`compute.component_storage` has two modes. The default `indices` stores the exact
member voxel indices on the working XYZ grid. `less_data` stores each component's
periodic bounding box, seed, membership checksum, and segmentation metadata.
It uses less space and requires the original density source and a local
connected-component calculation to recover the members. `read_components`
verifies the recovered membership against the stored checksum. For binned records,
pass the working-grid density in XYZ order or let the reader bin the original
density source.

```python
import h5py
from corefinder.components import read_components

with h5py.File("runs/core_2msun/components.h5", "r") as catalogue:
    records = read_components(catalogue["40"])

# With component_storage set to "less_data", supply the density dataset.
with h5py.File("runs/compact/components.h5", "r") as catalogue:
    with h5py.File("snapshots/hdfaa.040", "r") as snapshot:
        records = read_components(catalogue["40"], density=snapshot["gas_density"])
```

### Replay the paper archives

The paper workflow is a user-side example. Run it from the checkout with the
[archive TOML](examples/paper_replay.toml) or the [raw snapshot TOML](examples/paper_raw.toml).

```sh
python -m examples.paper_replay --config examples/paper_replay.toml --output runs/paper-archive
```

Put one `[[io-control.paper_inputs]]` table per seed in the replay config. Each table
supplies the 1123 forward branches, the list of saved 043test-head CurrentV
progenitors, and the archived overlap directory. Include `core_dir`,
`ancestor_dir`, or `clump_dir` to copy the corresponding pickles. Replay writes
the reconstructed paths and archived overlap ratios. `counts_available = False`
marks unavailable intersection and size counts. The component catalog includes
any supplied positive core masks and sets `catalogue_complete = False`.

For a raw run, pass `--config examples/paper_raw.toml` and set the consecutive
snapshot paths for one seed. This recipe retains historical 3×3×3 binning,
1123 core-overlap forward links, 043test clump-overlap head selection, and the
fixed-mass core masks for starting CurrentV tracing.

### Segment a snapshot at full resolution

```python
from corefinder import SimCube, h5_axis_permutation

sim = SimCube.load_h5_snapshot(
    "snapshot_040.h5",
    density_dataset="rho",
    velocity_datasets=("velocity_x", "velocity_y", "velocity_z"),
    axis_order="zyx",
    snapshot=40,
    phyinfo={"pixel_size": 0.005},
)
tags = sim.tag_connected_volume(530.48151, out_dtype=None)
boxes = sim.get_box_of_tags(tags)

# For readers supplying their own arrays from a YZX dataset.
axes = h5_axis_permutation("yzx")  # (2, 0, 1), to pass to ndarray.transpose
```

`axis_order` describes the order in the file. Arrays and box coordinates use XYZ.
`load_h5_snapshot` uses the native grid by default. `load_zeus_snapshot` retains
its default 3×3×3 binning and accepts `compute_speedup=False` for the native grid.
If you bin a snapshot, use `sim.block_size` with
`convert_box_from_downpixel_to_real` to map box coordinates. Use
`time_step=Δt / pixel_size` for forward prediction at native resolution and
divide it by the block lengths for prediction on a binned grid. A tuple in XYZ
order supports different block lengths. `out_dtype=None` lets cc3d choose a
compact label dtype. The default remains `np.uint64`. The minimum component
size `count_pixel_no_less_than` counts cells on the working grid.

For reverse tracing on other HDF5 formats, pass `previous_file_load_path`,
`axis_order`, `density_dataset`, `velocity_datasets` and `time_dataset` to
`MaskCube.get_previous_structure` or `CoreCube.get_previous_core`. Pass
`extra_datasets={}` to `get_previous_core` when the file has no additional fields
besides density and velocity. These methods use a stored `phyinfo["axis_order"]`
when available and fall back to ZYX on older pickles. Pass `axis_order` to
override the stored value when changing the source dataset layout.
Use `MaskCube.get_previous_structure_current_velocity` or
`CoreCube.get_previous_core_current_velocity` to trace with the current frame's
velocities. These methods support the same format options and an optional
`max_box_voxels` limit.

### Keep intermediate overlaps in memory

```python
from corefinder import OverLap, SimCube

overlap_data = SimCube.get_spatial_overlap(predicted_tags, next_tags)
overlap = OverLap(first_snapshot, overlap=overlap_data)
```

Pass a sequence of these `OverLap` objects to `overlaps2tracks`, `tracks_branch`
or `get_clusters_branches`. Tag volumes, boxes and overlap dictionaries can stay
in memory between stages. Save them with NumPy or pickle when you want to inspect
or resume a stage. `OverLap(first_snapshot, files_path=...)` reads a saved overlap.
Save the final core and track objects or the assembled evolution history explicitly.
For sparse masks, use `Footprint.from_mask` and `compute_overlap` from
`corefinder.core_track`, and add the resulting edges to a `TrackGraph`.

### Find nested fixed-mass cores

Set the input pickle paths in `examples/nest_core.toml`, then run
`python -m examples.nest_core --config examples/nest_core.toml`. Use
`source_mass = 2.0` and `target_mass = 4.0` for a search around the peak
voxel of each saved 2-mass core. The masses use the input density unit
times the cube of the input length unit.

The search fixes the peak to its position in the source mask. A larger
contour contains that mask, and a smaller one stays inside it. Contours
use 26-neighbor connectivity. Set `density_floor` to the original segmentation
threshold and `parent_connectivity` to the original connectivity to search
the parent clump first on the native grid. If it has no qualifying contour,
the same peak anchors a search in the surrounding raw density. The raw
search can go down to `fallback_density_floor` (default 0 in input density
units). Omit `parent_connectivity` to search raw density directly using
`density_floor`.

A complete contour in the saved subcube needs no source read. If the
search touches an open subcube face, CoreFinder grows the periodic search
window in steps. Each axis is capped at one third of the original grid
length, for example `320 × 320 × 320` on a `960³` grid. Use
`max_box_voxels` for a stricter cell-count limit. The batch groups input
pickles by snapshot and shares the open
HDF5 file and cached density tiles. Native core pickles often store a
tight box, so a larger contour typically needs the HDF5 source. For
relocated snapshots, set `io-control.snapshots` to override the source
paths in the pickles.

Each successful CoreCube retains the original base subcube, enlarged only
where needed to include the new mass mask. To save additional fields
across an enlarged box, specify their datasets in `extra_datasets`.
The `nest_core_status.csv` report records each
outcome and the search domain. `no_contour` means that no closed contour
met the mass tolerance in the raw search. `missing_snapshot` and
`window_limit` identify searches that could not be resolved. Call
`corefinder.core_finder.nest_core_batch` for the same operation from Python.

### Measure and plot B–n along tracks

`magnetic_density` accepts a `CoreCube` or `MaskCube`, including a progenitor,
and the key of its stored mask. It returns the mean density and the magnitude
of the density-weighted mean magnetic vector in the original code units.
Apply unit conversions in the analysis or plotting script. For clumps with magnetic fields in their
source HDF5 file, supply the three dataset names in physical XYZ order. Only
the mask's periodic bounding box is read.

```python
from corefinder.core_stats import magnetic_density

rho, B_code = magnetic_density(
    clump, 530.48151,
    magnetic_datasets=("i_mag_field", "j_mag_field", "k_mag_field"),
)
n = rho * density_conversion
B = B_code * magnetic_conversion
```

For a series, group cores, clumps, and progenitors by their **own snapshot**
and pass them to `clump_batch_scan`. The scanner opens each referenced HDF5
file once and loads each declared field once. The callback reuses read-only
XYZ arrays, and a reader thread prefetches the next snapshot during
calculation. A separate `load_target` callback can prefetch saved objects.
Only the active and prefetched snapshots are held in memory. For example,
three 960³ float32 fields across two snapshots occupy about 20 GiB.
Pass no `datasets` when all needed fields are already stored on the objects.

Here `targets_by_snapshot` maps snapshot numbers to ordered `(node, cube)`
pairs, and `h5_by_snapshot` maps snapshot numbers to source paths.

```python
from corefinder.core_stats import clump_batch_scan, magnetic_density_velocity

magnetic = ("i_mag_field", "j_mag_field", "k_mag_field")
velocity = ("i_velocity", "j_velocity", "k_velocity")

def measure(target, fields):
    node, cube = target
    return node, magnetic_density_velocity(
        cube, 530.48151, magnetic_datasets=magnetic,
        velocity_datasets=velocity, snapshot_fields=fields,
    )

groups = clump_batch_scan(
    measure, targets_by_snapshot, h5_by_snapshot,
    datasets=magnetic + velocity, axis_order="zyx", workers=2,
)
properties = dict(record for group in groups.values() for record in group)
```

The built-in statistic returns mean density, the magnitude of the
density-weighted mean magnetic vector, and the density-weighted 3D RMS
velocity about its mean. All values retain their code units. A custom
callback can return any additional properties it computes from the supplied
fields in the same pass. Use the node keys from
`evolution_track_info.pickle` for plotted properties.

```python
from corefinder.core_track import plot_colorful_tracks

artists = plot_colorful_tracks(ax, history, n_by_node, B_by_node, snapshot_by_node)
fig.colorbar(artists.mappable, ax=ax, label="Snapshot")
```

The plotter draws shared edges once and retains splits, merges, and isolated
states. Colored links use the value at each endpoint on its half of the link.
Pass Boolean flags in `excluded` to hide individual nodes and their
incident edges. Axis scales, labels, colors, and output format are controlled
by the caller. Plotting requires the optional Matplotlib dependency.

### Basic Example

```python
import corefinder as cf
import pickle
import numpy as np


# Load the core
with open("./tests/core_snap042id001.pickle", "rb") as f:
    core: cf.CoreCube = pickle.load(f)


print(core)  # oneline summary

core.info()  # detailed summary

print(core.phyinfo)  # physical information

# example of the mass
core_array = core.data(-2, dataset_name="density", return_data_type="masked")
core_mass = core_array.sum() * core.phyinfo["pixel_size"] ** 3
print(f"Mass of the core: {core_mass:.2e} Msun")

# example of the vx
vx, roi, mask = core.data(-2, dataset_name="Vx", return_data_type="subcube_roi_mask")
# currently, ROI (region of interest) is not used, simply being np.ones_like(data)
print("The std of vx: ", np.std(vx[mask]))
print("The mean of vx: ", np.mean(vx[mask]))

```

### Refine an existing result

Give `find_contour` an explicit parent mask and data source. The stored route
uses the density and membership within that parent, intersected with its ROI.
The snapshot route starts at the same parent peak and can follow the contour
across the original periodic grid. Both return a mask and its XYZ starting
coordinate. Supply a full XYZ array as `density_cube` or an HDF5 path with its
dataset name and storage axes for the snapshot route.

```python
mask, refpoint = core.find_contour(1000.0, -2, source="stored")

mask, refpoint = core.find_contour(
    1000.0, -2, source="snapshot", file_load_path="snapshots/hdfaa.042",
    density_dataset="gas_density", axis_order="zyx",
)

# Try a smaller fixed mass inside the archived 2-unit core.
result = core.find_core(-1, parental_threshold=-2)
if result["status"] == "found":
    smaller_core = core.data(-1)
```

`find_contour` returns a result without modifying the stored object.
`find_core` adds the smaller mass mask on success. Its accuracy depends on the
voxel masses and search tolerance. The two stored operations can run with the
pickle alone.

### Evolution history reading

```python
import corefinder as cf
import pickle

with open("tests/evolution_history_tracks.pickle", "rb") as f:
    histories = pickle.load(f)

print(histories.keys())
# will print dict_keys([(1234, 'branches_in_cluster0'), (1234, 'branches_in_cluster1'), ...])
# where 1234 is the simulation random seed, and 'branches_in_cluster0' is group of many tracks that are in the same cluster (i.e., they are close to each other in the 3D space and time)

print(histories[(1234, "branches_in_cluster0")])  # list of tracks, each a list of tuples
# [[(1234, 11, -3, 46), (1234, 12, -3, 46),...，(1234, 69, 3.0), (1234, 70, 3.0)]]

# one can use coreid to find the corresponding CoreTrack object in the list, e.g.,

coreid = histories[(1234, "branches_in_cluster0")][0][0]  # (1234, 11, -3, 46)；
# coreid = histories[(1234, "branches_in_cluster0")][0][-1]  # (1234, 70, 3.0)

# coreid uniquely identifies a core/progenitor in the simulation, and can be used to find the corecube object
if len(coreid) == 4:
    seed, snapshot_index, core_id, start_snapshot_index = coreid
    core_id = int(core_id)
    with open(f"tests/prev_core_snap{snapshot_index:03d}_id{core_id:03d}_from_snap{start_snapshot_index:03d}id{-core_id:03d}.pickle", "rb") as f:
        core: cf.CoreCube = pickle.load(f)
else:
    seed, snapshot_index, core_id = coreid
    core_id = int(core_id)
    with open(f"tests/core_snap{snapshot_index:03d}id{core_id:03d}.pickle", "rb") as f:
        core: cf.CoreCube = pickle.load(f)
```

The branches are a list of lists, where the most fundamental element is the `coreid` (unique identifier), which is
a tuple of (seed, current_snapshot_index, core_id, start_snapshot_index) for the progenitor or (seed, current_snapshot_index, core_id) for the core. In this example, the cores are fixed 2-solar-mass isosurface cores located at the peak density of the clump. The progenitor is the back-traced diffuse ancestor of the core. The start_snapshot_index is the snapshot index where the earliest core in the branch is found. The current_snapshot_index is the snapshot index of the core or progenitor in the branch. A negative core_id identifies a progenitor.

### A simplfied example for illustration

Assume a megering event of two cores, the evolution history of the two cores can be represented as follows:

```mermaid
graph TD
    
    A1(progenitor A at t0) --> A2(Core A at t1) 
    B1(progenitor B at t0) --> B2(Core B at t1)
    A2 --> C1(Merged Core C at t2)
    B2 --> C1
```

we can store the evolution history of the two cores as follows:

```python
{
    ABC_branch: [
        [(seed, t0, progenitor_A, t1), (seed, t1, core_A), (seed, t2, core_C)],
        [(seed, t0, progenitor_B, t1), (seed, t1, core_B), (seed, t2, core_C)]
    ]
}       
```

Each track in the branch is a list of coreid, which starts from the very beginning of the track and ends at the very end of the track. The common coreid is the spatial-temporal intersection of the two tracks, which is the merged core C in this example. The branch is a list of tracks, where each track is a list of coreid. The multi-interaction with higher-order branches can be represented in a similar way, where the branch is a list of tracks, and each track is a list of coreid.

## Requirements

- Python >= 3.10
- numpy >= 2.0.0
- scikit-image >= 0.24.0
- connected-components-3d >= 3.18.0
- h5py >= 3.10.0
- scipy >= 1.14.0

## Tests

```sh
python -m pip install -e '.[test]'
python -m pytest
```

The automated suite uses small generated arrays and HDF5 files and reads the
committed compatibility fixtures. Local datasets and exploratory scripts under
`tests/` are kept outside the default test collection.

## License

MIT License

## Citation

If you use **corefinder** in your research, please contact the author for citation information (because it is still in a developing status, though usable)

~~please cite:~~

> ~~Yuan, S. (2025). CoreFinder: A Python package for core identification in 3D MHD simulations (in perp.). [GitHub repository](https://github.com/S-Yuan137/CoreFinder).~~

---
For questions or contributions, please open an issue or pull request on GitHub.

## Acknowledge

This package was developed within the vibrant research environment of CUHK-SFG. Its development draws heavily on the foundational codebase kindly shared by Dr. Cao, an inspiring collaborator whose expertise in astrophysics and AI has profoundly influenced the project's trajectory. Special thanks are also due to Mr. Chen and Mr. Sun for their substantial support in the technical development of this package, especially in debugging, data processing, and system optimization.
