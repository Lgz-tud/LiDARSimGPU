"""LiDARSimGPU — GPU-accelerated forest voxelisation and LiDAR simulation.

A minimal, citable distribution of the GPU and vectorised simulation functions:

- :func:`make_voxelforest_gpu` — tree inventory -> 3D voxel forest (PyTorch)
- :func:`make_lidarscan_gpu`   — voxel forest -> Beer-Lambert LiDAR point cloud
- :func:`make_footprint_batch` — voxel forest / point cloud -> batched GEDI waveforms
- :func:`display_point_cloud`  — 3D scatter view of voxel or point clouds (matplotlib)
- :func:`point_cloud_to_chm`   — point cloud -> multi-resolution CHM (rasterio)

The core simulation functions require only numpy / pandas / torch, and
:func:`make_voxelforest_gpu` chains zero-copy on the GPU with
:func:`make_lidarscan_gpu` via ``return_tensors=True``. Visualisation and
rasterisation helpers use optional extras (``LiDARSimGPU[viz,raster]``).

This package is a GPU reimplementation derived from the R package
``slidaRtools`` v0.2.0 (commit ``6184a43a4bb7bb8b2c08dce682c2fe92c585de2f``,
https://github.com/nikoknapp/slidaRtools; author Nikolai Knapp; (C) 2017
Helmholtz-Zentrum fuer Umweltforschung GmbH - UFZ), GPL-3. See LICENSE.
"""

from lidarsim_gpu.voxel_forest_gpu import make_voxelforest_gpu
from lidarsim_gpu.lidar_scan_gpu import make_lidarscan_gpu
from lidarsim_gpu.footprint_batch import make_footprint_batch

__version__ = "0.2.0"

__all__ = [
    "make_voxelforest_gpu",
    "make_lidarscan_gpu",
    "make_footprint_batch",
]

# Visualisation is optional — only exposed if matplotlib is installed, so the
# core simulation functions stay importable on a minimal numpy/pandas/torch env.
try:
    from lidarsim_gpu.display import display_point_cloud
    __all__.append("display_point_cloud")
except ImportError:
    pass

# Rasterisation (CHM) is optional — needs rasterio. Output is bit-identical to
# the research pipeline (see lidarsim_gpu/raster.py).
try:
    from lidarsim_gpu.raster import point_cloud_to_chm
    __all__.append("point_cloud_to_chm")
except ImportError:
    pass
