# voxel_forest_gpu.py — tree inventory to 3D voxel forest

## Purpose

Build a 3D voxel forest from a tree inventory on the GPU. All trees of the same
crown shape are processed in a single batched PyTorch kernel call (no per-tree
Python loop). GPU reimplementation of `make_voxelforest` from slidaRtools (GPL-3).

## Function

```python
make_voxelforest_gpu(trees_df, minx, maxx, miny, maxy,
                     vxl_per_sqm=4, stems=False, ground=True,
                     aggregation_func="max", keep=None, lad_value=1,
                     roots=False, root_ratio=0.15, decay_rate=0.4,
                     device="cuda", return_tensors=False)
```

## Input

Inventory DataFrame with columns:

| Column | Meaning |
|--------|---------|
| `X`, `Y` | stem position (m) |
| `H` | tree height (m) |
| `CD` | crown diameter (m) |
| `CL` | crown length (m) |
| `CS` | crown shape code |
| `TreeID` | optional tree id (unused by the uniform-LAD GPU builder) |

Crown shape codes (`CS`): 1 cylinder, 2 spheroid, 3 cone, 4 ice-cone,
5 inverted cone.

## Key parameters

| Parameter | Meaning |
|-----------|---------|
| `vxl_per_sqm` | voxels per m² (horizontal resolution) |
| `stems`, `ground` | include stem column / ground layer |
| `aggregation_func`, `keep` | retained for R signature compatibility (uniform `lad_value`, columns `X, Y, Z, LAD, LAI`) |
| `lad_value` | uniform leaf area density per voxel |
| `roots`, `root_ratio`, `decay_rate` | optional trumpet-shaped root voxels below stem |
| `device` | `"cuda"` or `"cpu"` (falls back to CPU if no GPU) |
| `return_tensors` | return `dict[str, Tensor]` for zero-copy chaining into the scan |

## Output

DataFrame `(X, Y, Z, LAD, LAI)` — or a tensor dict when `return_tensors=True`.

## Method

Candidate voxels are evaluated in batches per crown shape, deduplicated, and
ordered lexicographically by `(X asc, Y asc, Z desc)` via three stable
coordinate passes. Keeping each axis separate preserves exact vertical order
across large spatial extents and guarantees identical column ordering and top-down
cumulative `LAI` on both CPU and CUDA.

## Validation

Voxel forest is deterministic and reproduces the R slidaRtools reference
(spatial Jaccard = 1.0, identical Z histogram, canopy `LAD`/`LAI`, above-ground
cumulative `LAI - LAD` at `Z == 0`, strict `(X asc, Y asc, Z desc)` row order,
and exact CPU/CUDA consistency); see `benchmark/test_voxelforest_vs_r.py`.
