"""make_footprint_batch must reproduce the R slidaRtools waveform references.

Validates batched GEDI large-footprint waveforms against the 7 R reference
cases in ``r_reference/r_footprint_profiles.csv``, plus multi-footprint
batching, concatenated ``(cloud, fid)`` handling, empty footprints,
multiprocessing, ``z_range`` / ``weight_var`` / chunking edge cases, CPU/CUDA
consistency, and end-to-end simulation chaining.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lidarsim_gpu import (
    make_footprint_batch,
    make_lidarscan_gpu,
    make_voxelforest_gpu,
)

try:
    import torch

    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_TORCH = False
    HAS_CUDA = False

REF_DIR = Path(__file__).resolve().parent / "r_reference"
PROFILES_PATH = REF_DIR / "r_footprint_profiles.csv"

CASES = [
    {"case": "vxf_default", "src": "vxf", "input": "vxf", "Xctr": 50.0, "Yctr": 50.0},
    {"case": "vxf_k05", "src": "vxf", "input": "vxf", "Xctr": 50.0, "Yctr": 50.0, "k": 0.5},
    {"case": "vxf_d40", "src": "vxf", "input": "vxf", "Xctr": 50.0, "Yctr": 50.0, "diameter": 40.0},
    {"case": "vxf_bw2", "src": "vxf", "input": "vxf", "Xctr": 50.0, "Yctr": 50.0, "binwidth": 2.0},
    {"case": "vxf_offcenter", "src": "vxf", "input": "vxf", "Xctr": 30.0, "Yctr": 70.0},
    {"case": "vxf_vg1", "src": "vxf", "input": "vxf", "Xctr": 50.0, "Yctr": 50.0, "VG_ratio": 1.0},
    {"case": "lid_default", "src": "lid", "input": "lid", "Xctr": 50.0, "Yctr": 50.0},
]


@pytest.fixture(scope="module")
def r_footprint_profiles():
    """R slidaRtools large-footprint waveform reference (7 parameter cases)."""
    return pd.read_csv(PROFILES_PATH)


@pytest.fixture(scope="module")
def r_clouds(r_voxelforest, r_pointcloud):
    """Map source tags ('vxf', 'lid') to R reference fixtures."""
    return {"vxf": r_voxelforest, "lid": r_pointcloud}


def _align_reference(z_bins, ref_case):
    """Align R (z, value) rows onto a shared z_bins axis and verify exact bin set."""
    expected_z = np.sort(ref_case["z"].to_numpy(dtype=np.float64))
    assert len(z_bins) == len(expected_z)
    np.testing.assert_allclose(z_bins, expected_z, rtol=1e-12, atol=1e-12)
    idx = {round(float(z), 6): i for i, z in enumerate(z_bins)}
    out = np.zeros(len(z_bins), dtype=np.float64)
    for z, val in zip(ref_case["z"], ref_case["value"]):
        out[idx[round(float(z), 6)]] = float(val)
    return out


class TestFootprintVsR:
    """Batched footprint waveforms must match R slidaRtools references."""

    @pytest.mark.parametrize("cfg", CASES, ids=[c["case"] for c in CASES])
    def test_matches_r_reference_numpy(self, cfg, r_clouds, r_footprint_profiles):
        kw = {k: v for k, v in cfg.items() if k not in ("case", "src")}
        xc, yc = kw.pop("Xctr"), kw.pop("Yctr")
        wave, z_bins = make_footprint_batch(
            [r_clouds[cfg["src"]]], [[xc, yc]], backend="numpy", **kw
        )
        ref = _align_reference(
            z_bins, r_footprint_profiles[r_footprint_profiles["case"] == cfg["case"]]
        )
        assert wave.shape == (1, len(z_bins))
        np.testing.assert_allclose(wave[0], ref, rtol=1e-12, atol=1e-12)
        assert abs(wave[0].sum() - 1.0) < 1e-12

    @pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
    @pytest.mark.parametrize("cfg", CASES, ids=[c["case"] for c in CASES])
    def test_matches_r_reference_gpu_backend(self, cfg, r_clouds, r_footprint_profiles):
        kw = {k: v for k, v in cfg.items() if k not in ("case", "src")}
        xc, yc = kw.pop("Xctr"), kw.pop("Yctr")
        device = "cuda" if HAS_CUDA else "cpu"
        wave, z_bins = make_footprint_batch(
            [r_clouds[cfg["src"]]], [[xc, yc]], backend="gpu", device=device, **kw
        )
        ref = _align_reference(
            z_bins, r_footprint_profiles[r_footprint_profiles["case"] == cfg["case"]]
        )
        assert wave.shape == (1, len(z_bins))
        np.testing.assert_allclose(wave[0], ref, rtol=1e-12, atol=1e-12)
        assert abs(wave[0].sum() - 1.0) < 1e-12


class TestFootprintBatchBehaviour:
    """Multi-footprint batching, concat+fid, empty footprints, and backend parity."""

    @pytest.mark.parametrize(
        "backend",
        ["numpy", pytest.param("gpu", marks=pytest.mark.skipif(not HAS_TORCH, reason="torch not installed"))],
    )
    def test_multi_footprint_batch_matches_single_calls(self, r_voxelforest, backend):
        rng = np.random.default_rng(7)
        centers = np.column_stack([rng.uniform(20, 80, 12), rng.uniform(20, 80, 12)])
        device = "cuda" if HAS_CUDA else "cpu"
        wave_batch, zb_batch = make_footprint_batch(
            [r_voxelforest] * len(centers),
            centers, input="vxf", backend=backend, device=device,
        )
        assert wave_batch.shape == (len(centers), len(zb_batch))
        idx = {round(float(z), 6): j for j, z in enumerate(zb_batch)}

        for i, (xc, yc) in enumerate(centers):
            single_w, single_zb = make_footprint_batch(
                [r_voxelforest], [[xc, yc]], input="vxf", backend="numpy"
            )
            aligned = np.zeros(len(zb_batch), dtype=np.float64)
            for z, val in zip(single_zb, single_w[0]):
                aligned[idx[round(float(z), 6)]] = val
            np.testing.assert_allclose(wave_batch[i], aligned, rtol=1e-12, atol=1e-14)
            assert abs(wave_batch[i].sum() - 1.0) < 1e-12

    @pytest.mark.parametrize(
        "backend",
        ["numpy", pytest.param("gpu", marks=pytest.mark.skipif(not HAS_TORCH, reason="torch not installed"))],
    )
    def test_concat_fid_equals_list_input(self, r_voxelforest, backend):
        centers = np.array([[50.0, 50.0], [30.0, 70.0], [60.0, 40.0]])
        device = "cuda" if HAS_CUDA else "cpu"
        w_list, zb_list = make_footprint_batch(
            [r_voxelforest, r_voxelforest, r_voxelforest],
            centers, input="vxf", backend=backend, device=device,
        )
        big = pd.concat([r_voxelforest, r_voxelforest, r_voxelforest], ignore_index=True)
        fid = np.repeat([0, 1, 2], len(r_voxelforest))
        w_cat, zb_cat = make_footprint_batch(
            big, centers, fid=fid, input="vxf", backend=backend, device=device,
        )
        np.testing.assert_allclose(zb_list, zb_cat)
        np.testing.assert_allclose(w_list, w_cat, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize(
        "backend",
        ["numpy", pytest.param("gpu", marks=pytest.mark.skipif(not HAS_TORCH, reason="torch not installed"))],
    )
    def test_concat_fid_trailing_and_middle_empty_preserve_row_count(self, r_voxelforest, backend):
        """Concatenated (cloud, fid) keeps len(centers) rows for middle or trailing empty footprints."""
        centers = np.array([[50.0, 50.0], [999.0, 999.0], [30.0, 70.0], [888.0, 888.0]])
        big = pd.concat([r_voxelforest, r_voxelforest], ignore_index=True)
        fid = np.repeat([0, 2], len(r_voxelforest))
        device = "cuda" if HAS_CUDA else "cpu"
        wave, zb = make_footprint_batch(
            big, centers, fid=fid, input="vxf", backend=backend, chunk=2, device=device,
        )
        assert wave.shape == (4, len(zb))
        assert abs(wave[0].sum() - 1.0) < 1e-12
        assert abs(wave[2].sum() - 1.0) < 1e-12
        np.testing.assert_array_equal(wave[1], 0.0)
        np.testing.assert_array_equal(wave[3], 0.0)

    @pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
    def test_unsorted_fid_multi_chunk_gpu_matches_numpy(self, r_voxelforest):
        """Unsorted interleaved fid with chunk < M matches NumPy output."""
        centers = np.array([
            [50.0, 50.0], [30.0, 70.0], [60.0, 40.0], [45.0, 55.0], [70.0, 30.0],
        ])
        sub = r_voxelforest.iloc[::10].reset_index(drop=True)
        big = pd.concat([sub] * len(centers), ignore_index=True)
        fid = np.tile(np.arange(len(centers)), len(sub))
        device = "cuda" if HAS_CUDA else "cpu"

        w_np, zb_np = make_footprint_batch(big, centers, fid=fid, input="vxf", backend="numpy")
        w_gpu, zb_gpu = make_footprint_batch(
            big, centers, fid=fid, input="vxf", backend="gpu", chunk=2, device=device,
        )
        np.testing.assert_allclose(zb_np, zb_gpu)
        np.testing.assert_allclose(w_np, w_gpu, rtol=1e-12, atol=1e-14)

    def test_concat_fid_out_of_range_raises(self, r_voxelforest):
        centers = np.array([[50.0, 50.0], [30.0, 70.0]])
        fid_high = np.full(len(r_voxelforest), 2, dtype=np.int64)
        with pytest.raises(ValueError, match="fid values"):
            make_footprint_batch(r_voxelforest, centers, fid=fid_high, input="vxf")

        fid_neg = np.full(len(r_voxelforest), -1, dtype=np.int64)
        with pytest.raises(ValueError, match="fid values"):
            make_footprint_batch(r_voxelforest, centers, fid=fid_neg, input="vxf")

    @pytest.mark.parametrize(
        "backend",
        ["numpy", pytest.param("gpu", marks=pytest.mark.skipif(not HAS_TORCH, reason="torch not installed"))],
    )
    def test_empty_footprint_returns_zero_row(self, r_voxelforest, backend):
        centers = np.array([[50.0, 50.0], [1e6, 1e6]])
        device = "cuda" if HAS_CUDA else "cpu"
        wave, _ = make_footprint_batch(
            [r_voxelforest, r_voxelforest],
            centers, input="vxf", backend=backend, device=device,
        )
        assert abs(wave[0].sum() - 1.0) < 1e-12
        np.testing.assert_array_equal(wave[1], 0.0)
        assert not np.isnan(wave).any()

    @pytest.mark.parametrize(
        "backend",
        ["numpy", pytest.param("gpu", marks=pytest.mark.skipif(not HAS_TORCH, reason="torch not installed"))],
    )
    def test_zero_footprints_empty_batch(self, backend):
        centers = np.empty((0, 2), dtype=np.float64)
        device = "cuda" if HAS_CUDA else "cpu"
        wave, zb = make_footprint_batch([], centers, backend=backend, device=device)
        assert wave.shape == (0, len(zb))
        assert wave.dtype == np.float64

    @pytest.mark.parametrize(
        "backend",
        ["numpy", pytest.param("gpu", marks=pytest.mark.skipif(not HAS_TORCH, reason="torch not installed"))],
    )
    def test_z_range_excluding_all_points_returns_zero_float64(self, backend):
        cloud = pd.DataFrame({"X": [50.0, 50.0], "Y": [50.0, 50.0], "Z": [0.0, 20.0]})
        centers = np.array([[50.0, 50.0]])
        device = "cuda" if HAS_CUDA else "cpu"
        wave, zb = make_footprint_batch(
            [cloud], centers, input="lid", z_range=(5.0, 8.0), backend=backend, device=device,
        )
        assert wave.shape == (1, len(zb))
        assert wave.dtype == np.float64
        np.testing.assert_array_equal(wave, 0.0)

    def test_explicit_z_range_and_weight_var_parity(self, r_voxelforest):
        sub = r_voxelforest[(r_voxelforest["X"] - 50) ** 2 + (r_voxelforest["Y"] - 50) ** 2 <= 12.5 ** 2].copy()
        sub["W"] = np.linspace(0.5, 1.5, len(sub))
        centers = np.array([[50.0, 50.0], [45.0, 55.0]])
        w_np, zb_np = make_footprint_batch(
            [sub, sub], centers, input="vxf", weight_var="W", z_range=(0.0, 30.0), backend="numpy",
        )
        assert zb_np[0] == 0.0 and zb_np[-1] == 30.0
        if HAS_TORCH:
            device = "cuda" if HAS_CUDA else "cpu"
            w_gpu, zb_gpu = make_footprint_batch(
                [sub, sub], centers, input="vxf", weight_var="W",
                z_range=(0.0, 30.0), backend="gpu", device=device,
            )
            np.testing.assert_allclose(zb_np, zb_gpu)
            np.testing.assert_allclose(w_np, w_gpu, rtol=1e-12, atol=1e-14)

    def test_multiprocessing_matches_serial(self, r_voxelforest):
        centers = np.array([[50.0, 50.0], [30.0, 70.0], [60.0, 40.0], [45.0, 55.0]])
        w_serial, zb_serial = make_footprint_batch(
            [r_voxelforest] * 4, centers, input="vxf", backend="numpy", n_jobs=1,
        )
        w_mp, zb_mp = make_footprint_batch(
            [r_voxelforest] * 4, centers, input="vxf", backend="numpy", n_jobs=2,
        )
        np.testing.assert_allclose(zb_serial, zb_mp)
        np.testing.assert_allclose(w_serial, w_mp, rtol=1e-12, atol=1e-14)

        with pytest.raises(ValueError, match="n_jobs>1"):
            make_footprint_batch(r_voxelforest, centers[:1], fid=np.zeros(len(r_voxelforest), dtype=int), n_jobs=2)

        if HAS_TORCH:
            dev = "cuda" if HAS_CUDA else "cpu"
            tpatch = {
                "X": torch.tensor([50.0, 51.0], device=dev),
                "Y": torch.tensor([50.0, 51.0], device=dev),
                "Z": torch.tensor([0.0, 12.0], device=dev),
            }
            w_t_ser, zb_t_ser = make_footprint_batch([tpatch, tpatch], centers[:2], n_jobs=1)
            w_t_mp, zb_t_mp = make_footprint_batch([tpatch, tpatch], centers[:2], n_jobs=2)
            np.testing.assert_allclose(zb_t_ser, zb_t_mp)
            np.testing.assert_allclose(w_t_ser, w_t_mp, rtol=1e-12, atol=1e-14)

    @pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
    def test_cpu_torch_backend_matches_numpy(self, r_voxelforest):
        rng = np.random.default_rng(11)
        centers = np.column_stack([rng.uniform(20, 80, 10), rng.uniform(20, 80, 10)])
        w_np, zb_np = make_footprint_batch(
            [r_voxelforest] * len(centers), centers, input="vxf", backend="numpy"
        )
        w_cpu_t, zb_cpu_t = make_footprint_batch(
            [r_voxelforest] * len(centers), centers, input="vxf", backend="gpu", device="cpu"
        )
        np.testing.assert_allclose(zb_np, zb_cpu_t)
        np.testing.assert_allclose(w_np, w_cpu_t, rtol=1e-12, atol=1e-14)

    @pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
    def test_cuda_backend_matches_numpy(self, r_voxelforest):
        rng = np.random.default_rng(11)
        centers = np.column_stack([rng.uniform(20, 80, 10), rng.uniform(20, 80, 10)])
        w_np, zb_np = make_footprint_batch(
            [r_voxelforest] * len(centers), centers, input="vxf", backend="numpy"
        )
        w_cuda, zb_cuda = make_footprint_batch(
            [r_voxelforest] * len(centers), centers, input="vxf", backend="gpu", device="cuda"
        )
        np.testing.assert_allclose(zb_np, zb_cuda)
        np.testing.assert_allclose(w_np, w_cuda, rtol=1e-12, atol=1e-14)

    @pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
    def test_end_to_end_voxelforest_scan_and_footprint(self, tree_inventory):
        """End-to-end chain: make_voxelforest_gpu -> make_lidarscan_gpu / make_footprint_batch."""
        centers = np.array([[50.0, 50.0], [30.0, 70.0], [65.0, 35.0]])
        device = "cuda" if HAS_CUDA else "cpu"

        vxf_tensors = make_voxelforest_gpu(
            tree_inventory,
            minx=0, maxx=100, miny=0, maxy=100,
            vxl_per_sqm=4, stems=False, ground=True, lad_value=0.3,
            device=device, return_tensors=True,
        )
        vxf_df = make_voxelforest_gpu(
            tree_inventory,
            minx=0, maxx=100, miny=0, maxy=100,
            vxl_per_sqm=4, stems=False, ground=True, lad_value=0.3,
            device="cpu", return_tensors=False,
        )

        # Voxel forest tensor dict (list + concat fid) -> footprint(input='vxf')
        w_tensor_gpu, zb_tensor_gpu = make_footprint_batch(
            [vxf_tensors] * len(centers),
            centers, input="vxf", backend="gpu", device=device,
        )
        w_df_np, zb_df_np = make_footprint_batch(
            [vxf_df] * len(centers),
            centers, input="vxf", backend="numpy",
        )
        assert w_tensor_gpu.shape == (len(centers), len(zb_tensor_gpu))
        np.testing.assert_allclose(zb_tensor_gpu, zb_df_np)
        np.testing.assert_allclose(w_tensor_gpu, w_df_np, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(w_tensor_gpu.sum(axis=1), np.ones(len(centers)), atol=1e-12)

        # Concatenated tensor-dict (cloud, fid)
        fid_one = np.zeros(len(vxf_tensors["X"]), dtype=np.int64)
        w_cat_t, zb_cat_t = make_footprint_batch(
            vxf_tensors,
            centers[:1],
            fid=fid_one,
            input="vxf",
            z_range=(float(zb_df_np[0]), float(zb_df_np[-1])),
            backend="gpu",
            device=device,
        )
        np.testing.assert_allclose(zb_cat_t, zb_df_np)
        np.testing.assert_allclose(w_cat_t[0], w_df_np[0], rtol=1e-10, atol=1e-12)

        # 3-stage chain: voxelforest -> lidarscan (tensors) -> footprint(input='lid')
        scan_tensors = make_lidarscan_gpu(
            vxf_tensors, P0_AGR=0.2, P0_GR=0.2, k=0.2, device=device, return_tensors=True,
        )
        w_scan_gpu, zb_scan_gpu = make_footprint_batch(
            [scan_tensors] * len(centers),
            centers, input="lid", backend="gpu", device=device,
        )
        w_scan_np, zb_scan_np = make_footprint_batch(
            [scan_tensors] * len(centers),
            centers, input="lid", backend="numpy",
        )
        np.testing.assert_allclose(zb_scan_gpu, zb_scan_np)
        np.testing.assert_allclose(w_scan_gpu, w_scan_np, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(w_scan_gpu.sum(axis=1), np.ones(len(centers)), atol=1e-12)

    def test_input_validation_guards(self):
        cloud = pd.DataFrame({"X": [50.0, 51.0], "Y": [50.0, 51.0], "Z": [10.0, 15.0]})
        centers = np.array([[50.0, 50.0]])

        with pytest.raises(ValueError, match="z_range"):
            make_footprint_batch([cloud], centers, z_range=(10.0, 5.0))

        if HAS_TORCH:
            with pytest.raises(ValueError, match="chunk"):
                make_footprint_batch([cloud], centers, backend="gpu", chunk=0, device="cpu")

        bad_dict = {"X": np.array([50.0, 51.0]), "Y": np.array([50.0]), "Z": np.array([10.0, 15.0])}
        with pytest.raises(ValueError, match="Column 'Y'"):
            make_footprint_batch([bad_dict], centers)

        bad_2d = {"X": np.array([[50.0], [51.0]]), "Y": np.array([50.0, 51.0]), "Z": np.array([10.0, 15.0])}
        with pytest.raises(ValueError, match="1-D"):
            make_footprint_batch([bad_2d], centers)
