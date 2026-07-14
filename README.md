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

### Evolution history reading

```python
import corefinder as cf
import pickle

with open("tests/evolution_history_tracks.pickle", "rb") as f:
    histories = pickle.load(f)

print(histories.keys())
# will print dict_keys([(1234, 'branches_in_cluster0'), (1234, 'branches_in_cluster1'), ...])
# where 1234 is the simulation random seed, and 'branches_in_cluster0' is group of many tracks that are in the same cluster (i.e., they are close to each other in the 3D space and time)

print(histories[(1234, "branches_in_cluster0")])  # will print a list of CoreTrack objects
# [[(1234, 11, -3, 46), (1234, 12, -3, 46),...，(1234, 69, 3.0), (1234, 70, 3.0)]]

# one can use coreid to find the corresponding CoreTrack object in the list, e.g.,

coreid = histories[(1234, "branches_in_cluster0")][0][0]  # (1234, 11, -3, 46)；
# coreid = histories[(1234, "branches_in_cluster0")][0][-1]  # (1234, 70, 3.0)

# coreid uniquely identifies a core/progenitor in the simulation, and can be used to find the corecube object
if len(coreid) == 4:
    seed, snapshot_index, core_id, start_snapshot_index = coreid
    with open(f"tests/prev_core_snap{snapshot_index:03d}_id{core_id:03d}_from_snap{start_snapshot_index:03d}id{-core_id:03d}.pickle", "rb") as f:
        core: cf.CoreCube = pickle.load(f)
else:
    seed, snapshot_index, core_id = coreid
    with open(f"tests/core_snap{snapshot_index:03d}id{core_id:03d}.pickle", "rb") as f:
        core: cf.CoreCube = pickle.load(f)
```

The branches are a list of lists, where the most fundamental element is the `coreid` (unique identifier), which is
a tuple of (seed, current_snapshot_index, core_id, start_snapshot_index) for the progenitor or (seed, current_snapshot_index, core_id) for the core. The cores are fixed 2-solar mass least isosurface cores located at the peak density of the clump, the progenitor is the back-traced non-fixed-mass diffuse structure that is the ancestor of the core. The start_snapshot_index is the snapshot index where the earliest core in the branch is found. The current_snapshot_index is the snapshot index of the core/progenitor in the branch. The core_id is the unique identifier of the core in that snapshot. Negative snapshot simply means this is a progenitor.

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

See the [documentation](https://github.com/yourusername/corefinder) (in prep.) for more details and advanced usage.

## Requirements

- Python >= 3.9
- numpy >= 2.0.0
- scikit-image >= 0.24.0
- connected-components-3d >= 3.18.0
- h5py >= 3.10.0
- scipy >= 1.14.0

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
