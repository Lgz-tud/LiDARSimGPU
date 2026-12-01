# LiDARSimGPU — derived from slidaRtools (author Nikolai Knapp;
# (C) 2017 Helmholtz-Zentrum fuer Umweltforschung GmbH - UFZ), GPL-3.
# This is a modified, GPU-accelerated reimplementation. Per GPL-3 (5),
# this file is a changed version of the original algorithm. See LICENSE.
"""Batched GEDI large-footprint waveform simulation.

Vectorised over M footprints without a Python loop over footprints. Each
footprint is an independent patch point cloud (or voxel forest) with its own
centre — matching GEDI waveform forward modelling (circle cutoff, Beer-Lambert
intensity for voxel forests, ground reflectance adjustment, 2D Gaussian spatial
weighting, and sum-normalised vertical profile).

Output is a dense ``(M, Zbins)`` waveform matrix on a shared height axis,
together with the ``z_bins`` lower-edge vector.

Backends
--------
- ``"numpy"`` : single vectorised pass via ``np.bincount`` with optional
  multiprocessing over footprints (``n_jobs``).
- ``"gpu"``   : PyTorch ``scatter_add_`` chunked over footprints for VRAM
  safety.

A footprint with no points inside its circular aperture produces an all-zero
row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # torch optional; only the GPU backend needs it
    torch = None

# GEDI beam diameter is 25 m -> default Gaussian spatial std is 0.5 * 12.5 m
DEFAULT_SD = 0.5 * 12.5


# Input extraction

def _to_numpy(arr, dtype):
    """Convert array-like or PyTorch tensor to a host NumPy array."""
    if torch is not None and isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(arr, dtype=dtype)


def _col(patch, name):
    """Extract one column from a DataFrame or dict as a float64 numpy array."""
    return _to_numpy(patch[name], np.float64)


def _require_1d(arr, name, expected_len=None):
    """Validate 1-D column shape and length."""
    if arr.ndim != 1:
        raise ValueError(f"Column '{name}' must be 1-D, got shape {arr.shape}")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(
            f"Column '{name}' length ({arr.shape[0]}) must match ({expected_len})"
        )
    return arr


def _concat_numpy(patches, fid, input, weight_var, n_footprints=None):
    """Flatten patches into flat X, Y, Z, LAI, W arrays plus fid and M.

    ``patches`` is either a sequence of patch clouds (fid derived from index)
    or one concatenated cloud paired with an explicit ``fid`` array. When
    ``n_footprints`` is provided, ``M`` equals ``n_footprints`` even if
    trailing footprints have zero points.
    """
    if fid is not None:
        fid = _to_numpy(fid, np.int64)
        if fid.ndim != 1:
            raise ValueError(f"fid must be a 1-D array, got shape {fid.shape}")
        n_pts = fid.shape[0]
        X = _require_1d(_col(patches, "X"), "X", n_pts)
        Y = _require_1d(_col(patches, "Y"), "Y", n_pts)
        Z = _require_1d(_col(patches, "Z"), "Z", n_pts)
        lai = _require_1d(_col(patches, "LAI"), "LAI", n_pts) if input == "vxf" else None
        w = _require_1d(_col(patches, weight_var), weight_var, n_pts) if weight_var is not None else None
        M = int(n_footprints) if n_footprints is not None else (int(fid.max()) + 1 if fid.size else 0)
        if fid.size and (fid.min() < 0 or fid.max() >= M):
            raise ValueError(
                f"fid values must lie in [0, {M}), got [{int(fid.min())}, {int(fid.max())}]"
            )
        return X, Y, Z, lai, w, fid, M

    if n_footprints is not None and len(patches) != n_footprints:
        raise ValueError(
            f"Number of patches ({len(patches)}) must equal len(centers) ({n_footprints})"
        )

    xs, ys, zs, lais, ws, fids = [], [], [], [], [], []
    for i, p in enumerate(patches):
        X = _require_1d(_col(p, "X"), "X")
        n_pts = X.shape[0]
        xs.append(X)
        ys.append(_require_1d(_col(p, "Y"), "Y", n_pts))
        zs.append(_require_1d(_col(p, "Z"), "Z", n_pts))
        if input == "vxf":
            lais.append(_require_1d(_col(p, "LAI"), "LAI", n_pts))
        if weight_var is not None:
            ws.append(_require_1d(_col(p, weight_var), weight_var, n_pts))
        fids.append(np.full(n_pts, i, dtype=np.int64))

    X = np.concatenate(xs) if xs else np.zeros(0, dtype=np.float64)
    Y = np.concatenate(ys) if ys else np.zeros(0, dtype=np.float64)
    Z = np.concatenate(zs) if zs else np.zeros(0, dtype=np.float64)
    lai = np.concatenate(lais) if lais else None
    w = np.concatenate(ws) if ws else None
    fid = np.concatenate(fids) if fids else np.zeros(0, dtype=np.int64)
    M = int(n_footprints) if n_footprints is not None else len(patches)
    return X, Y, Z, lai, w, fid, M


def _axis(zmin, zmax, binwidth):
    """Shared height axis in integer bin units, matching R seq(floor..ceil)."""
    k0 = int(np.floor(zmin / binwidth))
    k1 = int(np.ceil(zmax / binwidth))
    z_bins = (k0 + np.arange(k1 - k0 + 1)) * binwidth
    return k0, k1, z_bins


# NumPy core

def _batch_numpy(X, Y, Z, lai, w, fid, Xc, Yc, M, *, input, diameter, binwidth,
                 k, sd, VG_ratio, axis=None):
    radius = diameter / 2.0
    dx = X - Xc[fid]
    dy = Y - Yc[fid]
    d2 = dx * dx + dy * dy
    m = d2 <= radius * radius
    if not m.any():
        if axis is not None:
            k0, k1, z_bins = axis
            return np.zeros((M, k1 - k0 + 1)), z_bins
        return np.zeros((M, 1)), np.array([0.0])

    Zc, d2c, fidc = Z[m], d2[m], fid[m]
    if input == "vxf":
        I = np.exp(-k * lai[m])
    else:
        I = np.ones(Zc.shape[0], dtype=np.float64)
    if w is not None:
        I = I * w[m]
    I = np.where(Zc == 0, I / VG_ratio, I)          # ground reflectance adjustment
    I = I * np.exp(-d2c / (2.0 * sd * sd))            # 2D Gaussian energy weighting

    if axis is None:
        k0, k1, z_bins = _axis(Zc.min(), Zc.max(), binwidth)
    else:
        k0, k1, z_bins = axis
    Zbins = k1 - k0 + 1

    kZ = np.floor(Zc / binwidth).astype(np.int64) - k0
    inb = (kZ >= 0) & (kZ < Zbins)
    flat = fidc[inb] * Zbins + kZ[inb]
    acc = np.bincount(flat, weights=I[inb], minlength=M * Zbins).astype(np.float64, copy=False)
    wave = acc.reshape(M, Zbins)
    s = wave.sum(axis=1, keepdims=True)
    wave = np.divide(wave, s, out=np.zeros_like(wave), where=s > 0)
    return wave, z_bins


def _global_axis_numpy(patches, fid, centers, diameter, binwidth):
    """Lightweight reduction pass to determine a shared height axis."""
    X, Y, Z, _, _, fid_arr, _ = _concat_numpy(
        patches, fid, "lid", None, n_footprints=len(centers)
    )
    r2 = (diameter / 2.0) ** 2
    d2 = (X - centers[fid_arr, 0]) ** 2 + (Y - centers[fid_arr, 1]) ** 2
    m = d2 <= r2
    if not m.any():
        return (0, 0, np.array([0.0]))
    return _axis(Z[m].min(), Z[m].max(), binwidth)


# Multiprocessing (NumPy backend)

def _host_patches(patches):
    """Detach any PyTorch tensor columns to host NumPy arrays before Pool spawn."""
    if torch is None:
        return patches
    out = []
    for p in patches:
        if isinstance(p, dict) and any(isinstance(v, torch.Tensor) for v in p.values()):
            out.append({
                k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
                for k, v in p.items()
            })
        else:
            out.append(p)
    return out


def _mp_worker(payload):
    patches, centers, axis, kw = payload
    X, Y, Z, lai, w, fid, M = _concat_numpy(
        patches, None, kw["input"], kw["weight_var"], n_footprints=len(centers)
    )
    wave, _ = _batch_numpy(
        X, Y, Z, lai, w, fid, centers[:, 0], centers[:, 1], M,
        input=kw["input"], diameter=kw["diameter"], binwidth=kw["binwidth"],
        k=kw["k"], sd=kw["sd"], VG_ratio=kw["VG_ratio"], axis=axis,
    )
    return wave


def _batch_numpy_mp(patches, centers, n_jobs, axis, kw):
    from multiprocessing import Pool

    M = len(centers)
    if len(patches) != M:
        raise ValueError(
            f"Number of patches ({len(patches)}) must equal len(centers) ({M})"
        )
    if M == 0:
        return np.zeros((0, axis[1] - axis[0] + 1))
    host_patches = _host_patches(patches)
    bounds = np.linspace(0, M, n_jobs + 1).astype(int)
    jobs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            jobs.append((host_patches[a:b], centers[a:b], axis, kw))
    with Pool(processes=len(jobs)) as pool:
        parts = pool.map(_mp_worker, jobs)
    return np.vstack(parts)


# GPU core (PyTorch) — flatten once, sort by fid, chunk over footprints

def _batch_gpu(patches, centers, fid, *, input, diameter, binwidth, k, sd,
               VG_ratio, weight_var, z_range, chunk, device):
    if torch is None:
        raise ImportError("PyTorch required for backend='gpu'. Install: uv pip install torch")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)

    M = len(centers)
    X, Y, Z, lai, w, fid_arr, M = _concat_numpy(
        patches, fid, input, weight_var, n_footprints=M
    )
    order = np.argsort(fid_arr, kind="stable")
    X, Y, Z, fid_arr = X[order], Y[order], Z[order], fid_arr[order]
    if lai is not None:
        lai = lai[order]
    if w is not None:
        w = w[order]

    radius2 = (diameter / 2.0) ** 2
    if z_range is None:
        d2 = (X - centers[fid_arr, 0]) ** 2 + (Y - centers[fid_arr, 1]) ** 2
        m = d2 <= radius2
        if not m.any():
            return np.zeros((M, 1)), np.array([0.0])
        k0, k1, z_bins = _axis(Z[m].min(), Z[m].max(), binwidth)
    else:
        k0, k1, z_bins = _axis(z_range[0], z_range[1], binwidth)
    Zbins = k1 - k0 + 1

    Xc = torch.as_tensor(centers[:, 0], dtype=torch.float64, device=dev)
    Yc = torch.as_tensor(centers[:, 1], dtype=torch.float64, device=dev)
    starts = np.append(np.searchsorted(fid_arr, np.arange(M)), len(fid_arr))

    out = np.zeros((M, Zbins))
    for a in range(0, M, chunk):
        b = min(a + chunk, M)
        p0, p1 = int(starts[a]), int(starts[b])
        if p1 <= p0:
            continue
        sl = slice(p0, p1)
        fg = torch.as_tensor(fid_arr[sl], dtype=torch.int64, device=dev)
        Xt = torch.as_tensor(X[sl], dtype=torch.float64, device=dev)
        Yt = torch.as_tensor(Y[sl], dtype=torch.float64, device=dev)
        Zt = torch.as_tensor(Z[sl], dtype=torch.float64, device=dev)
        dx = Xt - Xc[fg]
        dy = Yt - Yc[fg]
        d2 = dx * dx + dy * dy
        m = d2 <= radius2

        Zc, d2c = Zt[m], d2[m]
        floc = (fg - a)[m]
        if input == "vxf":
            I = torch.exp(-k * torch.as_tensor(lai[sl], dtype=torch.float64, device=dev)[m])
        else:
            I = torch.ones(Zc.shape[0], dtype=torch.float64, device=dev)
        if w is not None:
            I = I * torch.as_tensor(w[sl], dtype=torch.float64, device=dev)[m]
        I = torch.where(Zc == 0, I / VG_ratio, I)
        I = I * torch.exp(-d2c / (2.0 * sd * sd))

        kZ = torch.floor(Zc / binwidth).to(torch.int64) - k0
        inb = (kZ >= 0) & (kZ < Zbins)
        cM = b - a
        flat = floc[inb] * Zbins + kZ[inb]
        acc = torch.zeros(cM * Zbins, dtype=torch.float64, device=dev)
        acc.scatter_add_(0, flat, I[inb])
        wave = acc.reshape(cM, Zbins)
        s = wave.sum(dim=1, keepdim=True)
        out[a:b] = torch.where(s > 0, wave / s, torch.zeros_like(wave)).cpu().numpy()

    return out, z_bins


# Public API

def make_footprint_batch(patches, centers, *, fid=None, input="lid",
                         diameter=25.0, binwidth=1.0, k=0.2, sd=DEFAULT_SD,
                         VG_ratio=2.5, weight_var=None, z_range=None,
                         backend="numpy", n_jobs=1, chunk=10000, device="cuda"):
    """Simulate M GEDI large-footprint waveforms in one batched call.

    Parameters
    ----------
    patches : sequence of clouds, or a single concatenated cloud
        Each cloud is a DataFrame or a dict mapping ``X, Y, Z`` (and ``LAI``
        when ``input="vxf"``) to arrays, Series, or PyTorch tensors (for
        example from ``make_voxelforest_gpu(..., return_tensors=True)``).
        Dict-of-tensor inputs are converted to NumPy arrays during batch
        flattening (not zero-copy). To supply a single concatenated cloud,
        pass it here together with ``fid``.
    centers : array-like, shape (M, 2)
        Per-footprint ``(Xctr, Yctr)`` coordinates.
    fid : array-like of int, optional
        Footprint index in ``[0, M)`` per point when ``patches`` is a single
        concatenated cloud.
    input : {"lid", "vxf"}
        ``"lid"`` uses uniform point intensity ``1.0`` (default, tailored for
        discrete point clouds; note R ``slidaRtools`` defaults to ``"vxf"``);
        ``"vxf"`` uses Beer-Lambert attenuation ``exp(-k * LAI)``.
    diameter : float
        Circular footprint diameter (m).
    binwidth : float
        Vertical bin width (m).
    k : float
        Light extinction coefficient used when ``input="vxf"``.
    sd : float
        Standard deviation (m) of the 2D Gaussian beam weighting.
    VG_ratio : float
        Vegetation-to-ground reflectance ratio applied to ``Z == 0`` returns.
    weight_var : str, optional
        Optional column name multiplying point intensities before ground and
        Gaussian weighting.
    z_range : (zmin, zmax), optional
        Shared height axis bounds. Derived from the data by default; setting
        this explicitly avoids the axis pre-pass on large GPU runs.
    backend : {"numpy", "gpu"}
        Execution backend.
    n_jobs : int
        Worker process count for ``backend="numpy"`` (list input only).
    chunk : int
        Footprints processed per GPU batch when ``backend="gpu"``.
    device : str
        PyTorch device for ``backend="gpu"`` (falls back to CPU when CUDA is
        unavailable).

    Returns
    -------
    waveforms : ndarray, shape (M, Zbins)
        Sum-normalised footprint waveforms (all-zero row when a footprint
        contains no points inside its aperture).
    z_bins : ndarray, shape (Zbins,)
        Lower height edge (m) of each vertical bin, shared across footprints.
    """
    centers = _to_numpy(centers, np.float64)
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("centers must have shape (M, 2)")

    if z_range is not None:
        if len(z_range) != 2 or not (z_range[0] <= z_range[1]):
            raise ValueError(f"z_range must be (zmin, zmax) with zmin <= zmax, got {z_range}")

    if backend == "gpu":
        if chunk <= 0:
            raise ValueError(f"chunk must be positive, got {chunk}")
        return _batch_gpu(
            patches, centers, fid, input=input, diameter=diameter, binwidth=binwidth,
            k=k, sd=sd, VG_ratio=VG_ratio, weight_var=weight_var, z_range=z_range,
            chunk=chunk, device=device,
        )

    if backend != "numpy":
        raise ValueError("backend must be 'numpy' or 'gpu'")

    axis = None
    if z_range is not None:
        axis = _axis(z_range[0], z_range[1], binwidth)

    if n_jobs > 1:
        if fid is not None:
            raise ValueError("n_jobs>1 requires a sequence of patches, not (cloud, fid)")
        if axis is None:
            axis = _global_axis_numpy(patches, None, centers, diameter, binwidth)
        kw = dict(input=input, diameter=diameter, binwidth=binwidth, k=k, sd=sd,
                  VG_ratio=VG_ratio, weight_var=weight_var)
        wave = _batch_numpy_mp(patches, centers, n_jobs, axis, kw)
        return wave, axis[2]

    X, Y, Z, lai, w, fid_arr, M = _concat_numpy(
        patches, fid, input, weight_var, n_footprints=len(centers)
    )
    return _batch_numpy(
        X, Y, Z, lai, w, fid_arr, centers[:, 0], centers[:, 1], M,
        input=input, diameter=diameter, binwidth=binwidth, k=k, sd=sd,
        VG_ratio=VG_ratio, axis=axis,
    )
