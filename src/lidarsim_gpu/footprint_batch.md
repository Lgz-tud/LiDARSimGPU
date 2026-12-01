# footprint_batch.py — batched GEDI large-footprint waveform simulation

## 1. Overview

### 1.1 Purpose

Simulate **M** GEDI-style large-footprint waveforms in one vectorised call —
the batched GPU/NumPy counterpart of `make_large_footprint_lidar_pulse` from
slidaRtools (GPL-3). Designed for large collections of independent 25 m
footprint patches, with CPU (`"numpy"`, optional multiprocessing) and PyTorch
(`"gpu"`) backends.

## Function

```python
make_footprint_batch(patches, centers, *, fid=None, input="lid",
                     diameter=25.0, binwidth=1.0, k=0.2, sd=6.25,
                     VG_ratio=2.5, weight_var=None, z_range=None,
                     backend="numpy", n_jobs=1, chunk=10000, device="cuda")
```

### 1.2 Entities, State Variables, and Scales

- **Input entities**: `M` patch point clouds or voxel forests (columns
  `X, Y, Z`, plus `LAI` when `input="vxf"`), and `M` footprint centres
  `(Xctr, Yctr)`.
- **Output entities**: dense waveform matrix `(M, Zbins)` on a shared vertical
  axis, plus the `z_bins` lower-edge vector.
- **Scale**: default circular footprint diameter 25 m (GEDI beam), Gaussian
  spatial `sd = 6.25` m, vertical `binwidth = 1.0` m.

### 1.3 Process Overview

1. Flatten all patch clouds into flat coordinate arrays paired with a footprint
   index `fid` in `[0, M)` (using `M = len(centers)`).
2. Compute squared radial distance to each point's assigned centre and retain
   points inside `diameter / 2`.
3. Assign initial return intensity (`1.0` for `input="lid"`, `exp(-k * LAI)`
   for `input="vxf"`), apply optional `weight_var`, divide ground returns
   (`Z == 0`) by `VG_ratio`, and apply 2D Gaussian beam weighting.
4. Accumulate weighted intensities into `(M, Zbins)` bins via `np.bincount`
   (NumPy) or `torch.scatter_add_` (GPU).
5. Normalise each footprint row to sum to `1.0` (footprints with no points
   inside the aperture yield an all-zero row).

## 2. Design Concepts

### 2.1 Basic Principles

Applies the same footprint physics as slidaRtools (Beer-Lambert attenuation,
vegetation-to-ground reflectance ratio, and 2D Gaussian spatial energy weight)
across all `M` footprints simultaneously without a Python per-footprint loop.

### 2.2 Key Assumptions

- **Patch layout**: each footprint corresponds to an independent patch cloud
  (or one concatenated cloud indexed by `fid`).
- **Default `input="lid"`**: `make_footprint_batch` defaults to `"lid"` so
  discrete point clouds work directly without an `LAI` column, whereas the R
  single-footprint routine defaults to `"vxf"`. Pass `input="vxf"` when
  simulating waveforms from a voxel forest.
- **Tensor-dict inputs**: dicts of PyTorch tensors (for instance from
  `make_voxelforest_gpu(..., return_tensors=True)`) are supported and converted
  via NumPy arrays during batch flattening (not zero-copy).
- **Empty footprints**: footprints containing zero points inside the circular
  aperture produce an all-zero row instead of raising on empty bounds.

## 3. Details

### 3.1 Input Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `patches` | sequence or cloud | -- | Sequence of DataFrames/dicts (including tensor dicts), or one concatenated cloud paired with `fid` |
| `centers` | `(M, 2)` array-like | -- | Per-footprint `(Xctr, Yctr)` coordinates |
| `fid` | 1-D int array | `None` | Footprint index in `[0, M)` per point for concatenated `patches` |
| `input` | `"lid"` \| `"vxf"` | `"lid"` | `"lid"` (uniform `1.0`) or `"vxf"` (`exp(-k * LAI)`) |
| `diameter` | float | `25.0` | Circular footprint diameter (m) |
| `binwidth` | float | `1.0` | Vertical bin width (m) |
| `k` | float | `0.2` | Light extinction coefficient (`input="vxf"`) |
| `sd` | float | `6.25` | 2D Gaussian beam standard deviation (m) |
| `VG_ratio` | float | `2.5` | Vegetation-to-ground reflectance ratio at `Z == 0` |
| `weight_var` | str | `None` | Optional column multiplying intensity before weighting |
| `z_range` | `(zmin, zmax)` | `None` | Explicit shared height bounds (skips GPU axis pre-pass) |
| `backend` | `"numpy"` \| `"gpu"` | `"numpy"` | Execution backend |
| `n_jobs` | int | `1` | Worker processes for `backend="numpy"` (sequence input only) |
| `chunk` | int | `10000` | Footprints per batch for `backend="gpu"` |
| `device` | str | `"cuda"` | PyTorch device for `backend="gpu"` (falls back to `"cpu"`) |

### 3.2 Output

Tuple `(waveforms, z_bins)`:
- `waveforms`: `float64` ndarray of shape `(M, Zbins)`, each non-empty row summing to `1.0`.
- `z_bins`: `float64` ndarray of shape `(Zbins,)` giving lower bin edges in metres.

## 4. Validation

Validated against R `slidaRtools::make_large_footprint_lidar_pulse` across 7
parameter configurations in `benchmark/r_reference/r_footprint_profiles.csv`, as
well as multi-footprint batching, `(cloud, fid)` equivalence, empty-footprint
rows, CPU/GPU parity, and end-to-end `make_voxelforest_gpu -> make_footprint_batch`
chaining; see `benchmark/test_footprint_vs_r.py`.

## 5. Usage Example

```python
import numpy as np
from lidarsim_gpu import make_footprint_batch

waves, z_bins = make_footprint_batch(
    [patch0, patch1, patch2],
    centers=np.array([[50.0, 50.0], [30.0, 70.0], [60.0, 40.0]]),
    input="lid",
    backend="gpu",
)
```
