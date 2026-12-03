# LiDARSimGPU

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24783448.svg)](https://doi.org/10.5281/zenodo.24783448)

GPU-accelerated forest voxelisation and LiDAR simulation in PyTorch.

## Introduction

LiDARSimGPU builds a 3D voxel forest from a tree inventory, simulates a
discrete LiDAR point cloud using a Beer-Lambert light-extinction approach, and
simulates batched GEDI-style large-footprint waveforms from either voxel
forests or point clouds. `make_voxelforest_gpu` and `make_lidarscan_gpu` run
fully batched on the GPU and chain zero-copy via `return_tensors=True`;
`make_footprint_batch` vectorises waveform simulation across footprints on CPU
(NumPy) or GPU (PyTorch). It is a GPU-accelerated reimplementation of the
corresponding routines in
[slidaRtools](https://github.com/nikoknapp/slidaRtools) (v0.2.0, commit
`6184a43a`), validated against it.

| Function | Purpose | Docs |
|----------|---------|------|
| `make_voxelforest_gpu` | inventory -> 3D voxel forest | [voxel_forest_gpu.md](src/lidarsim_gpu/voxel_forest_gpu.md) |
| `make_lidarscan_gpu`   | voxel forest -> LiDAR point cloud | [lidar_scan_gpu.md](src/lidarsim_gpu/lidar_scan_gpu.md) |
| `make_footprint_batch` | voxel forest / point cloud -> GEDI waveforms | [footprint_batch.md](src/lidarsim_gpu/footprint_batch.md) |
| `display_point_cloud`  | 3D view | [display.md](src/lidarsim_gpu/display.md) |
| `point_cloud_to_chm`   | point cloud -> canopy height model | [raster.md](src/lidarsim_gpu/raster.md) |

Each function is documented in a companion `.md` next to its module, with a
structure inspired by the ODD protocol ([Grimm et al. 2006](https://doi.org/10.1016/j.ecolmodel.2006.04.023)):
overview/purpose, inputs, parameters, outputs, and validation.

## Install

Requires [uv](https://docs.astral.sh/uv/). Install uv first if needed:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then install the package:

```bash
uv pip install "LiDARSimGPU[viz,raster] @ git+https://github.com/Lgz-tud/LiDARSimGPU.git"
```

## Usage

```python
import numpy as np
import pandas as pd
from lidarsim_gpu import (
    make_voxelforest_gpu,
    make_lidarscan_gpu,
    make_footprint_batch,
)

# inventory columns: TreeID, X, Y, H, CD, CL, CS
trees = pd.read_csv("data/tree_inventory_traunstein.csv")

vxf = make_voxelforest_gpu(trees, minx=0, maxx=100, miny=0, maxy=100,
                           lad_value=0.3, device="cuda", return_tensors=True)
scan = make_lidarscan_gpu(vxf, P0_AGR=0.2, P0_GR=0.2, k=0.2, device="cuda")

centers = np.array([[50.0, 50.0], [30.0, 70.0]])
waves, z_bins = make_footprint_batch(
    [scan, scan], centers, input="lid", backend="gpu", device="cuda"
)
```

## Demo

```bash
uv run --extra viz python examples/run_demo.py
```

Reproduce the R reference benchmark (voxel forest, discrete LiDAR scan, and
7-case GEDI large-footprint waveforms in `benchmark/r_reference/`):

```bash
uv run --extra dev python -m pytest benchmark/ -q
```

## Citation

If you use `LiDARSimGPU` in your research, please cite both the accompanying
paper introducing this GPU workflow (Liu et al., 2027) and the upstream
`slidaRtools` methodology paper (Knapp et al., 2018):

- Liu, G., Wimmler, M.-C., Fischer, R., Grimm, V., Berger, U., 2027. Virtual
  forest experiments reveal how scale and disturbance shape LiDAR–AGB
  relationships in mangroves. *Ecological Modelling* 524, 111904.
  https://doi.org/10.1016/j.ecolmodel.2026.111904
- Knapp, N., Fischer, R., Huth, A., 2018. Linking lidar and forest modeling to
  assess biomass estimation across scales and disturbance states. *Remote
  Sensing of Environment* 205, 199–209.
  https://doi.org/10.1016/j.rse.2017.11.018

```bibtex
@article{liu_2027_virtual,
  author  = {Liu, Guanzhen and Wimmler, Marie-Christin and Fischer, Rico and Grimm, Volker and Berger, Uta},
  title   = {Virtual forest experiments reveal how scale and disturbance shape {LiDAR}--{AGB} relationships in mangroves},
  journal = {Ecological Modelling},
  volume  = {524},
  pages   = {111904},
  year    = {2027},
  doi     = {10.1016/j.ecolmodel.2026.111904}
}

@article{knapp_2018_linking,
  author  = {Knapp, Nikolai and Fischer, Rico and Huth, Andreas},
  title   = {Linking lidar and forest modeling to assess biomass estimation across scales and disturbance states},
  journal = {Remote Sensing of Environment},
  volume  = {205},
  pages   = {199--209},
  year    = {2018},
  doi     = {10.1016/j.rse.2017.11.018}
}
```

## References

- Knapp, N., Fischer, R., Huth, A., 2018. Linking lidar and forest modeling to
  assess biomass estimation across scales and disturbance states. Remote Sens.
  Environ. 205, 199–209. https://doi.org/10.1016/j.rse.2017.11.018
- Liu, G., Wimmler, M.-C., Fischer, R., Grimm, V., Berger, U., 2027. Virtual
  forest experiments reveal how scale and disturbance shape LiDAR–AGB
  relationships in mangroves. Ecological Modelling 524, 111904.
  https://doi.org/10.1016/j.ecolmodel.2026.111904
- Knapp, N., Huth, A., Kugler, F., Papathanassiou, K., Condit, R., Hubbell, S.P.,
  Fischer, R., 2018. Model-assisted estimation of tropical forest biomass change.
  Remote Sens. 10, 731. https://doi.org/10.3390/rs10050731
- Rödig, E., Knapp, N., Fischer, R., Bohn, F.J., Dubayah, R., Tang, H., Huth, A.,
  2019. From small-scale forest structure to Amazon-wide carbon estimates. Nat.
  Commun. 10. https://doi.org/10.1038/s41467-019-13063-y
- Fischer, R., Knapp, N., Bohn, F., Shugart, H.H., Huth, A., 2019. The Relevance
  of Forest Structure for Biomass and Productivity in Temperate Forests. Surv.
  Geophys. https://doi.org/10.1007/s10712-019-09519-x
- Knapp, N., Huth, A., Fischer, R., 2021. Tree Crowns Cause Border Effects in
  Area-Based Biomass Estimations from Remote Sensing. Remote Sens. 13, 1592.
  https://doi.org/10.3390/rs13081592
- Bauer, L., Knapp, N., Fischer, R., 2021. Mapping Amazon Forest Productivity by
  Fusing GEDI Lidar Waveforms with an Individual-Based Forest Model. Remote Sens.
  13. https://doi.org/10.3390/rs13224540
- Bruening, J.M., Fischer, R., Bohn, F.J., Armston, J., Armstrong, A.H., Knapp, N.,
  Tang, H., Huth, A., Dubayah, R., 2021. Challenges to aboveground biomass
  prediction from waveform lidar. Environ. Res. Lett. 16, 125013.
  https://doi.org/10.1088/1748-9326/ac3cec

## License

[GPL-3](LICENSE).
