"""make_voxelforest_gpu must reproduce the R slidaRtools reference exactly.

Parameters match the reference generation (see r_reference/README.md):
    R calls make_voxelforest(inv, minx=0, maxx=100, miny=0, maxy=100) with
    LAD := 0.3 on canopy voxels and default lad_value = 1 on ground (Z == 0);
    Python uses lad_value=0.3 uniformly (vxl_per_sqm=4, stems=False, ground=True).
"""

import numpy as np
import pandas as pd
import pytest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

pytestmark = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")


@pytest.fixture(scope="session")
def gpu_voxelforest(tree_inventory):
    """GPU voxel forest with the same parameters as the R reference."""
    from lidarsim_gpu import make_voxelforest_gpu

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return make_voxelforest_gpu(
        tree_inventory,
        minx=0, maxx=100, miny=0, maxy=100,
        vxl_per_sqm=4, stems=False, ground=True, lad_value=0.3,
        device=device,
    )


class TestVoxelForestVsR:
    """GPU voxel forest must exactly match the R reference."""

    def test_row_count(self, r_voxelforest, gpu_voxelforest):
        assert len(gpu_voxelforest) == len(r_voxelforest), (
            f"Row count: GPU={len(gpu_voxelforest)}, R={len(r_voxelforest)}"
        )

    def test_ground_voxel_count(self, r_voxelforest, gpu_voxelforest):
        n_r = (r_voxelforest["Z"] == 0).sum()
        n_gpu = (gpu_voxelforest["Z"] == 0).sum()
        assert n_gpu == n_r, f"Ground voxels: GPU={n_gpu}, R={n_r}"

    def test_canopy_voxel_count(self, r_voxelforest, gpu_voxelforest):
        n_r = (r_voxelforest["Z"] > 0).sum()
        n_gpu = (gpu_voxelforest["Z"] > 0).sum()
        assert n_gpu == n_r, f"Canopy voxels: GPU={n_gpu}, R={n_r}"

    def test_z_max(self, r_voxelforest, gpu_voxelforest):
        assert gpu_voxelforest["Z"].max() == r_voxelforest["Z"].max()

    def test_z_mean(self, r_voxelforest, gpu_voxelforest):
        np.testing.assert_allclose(
            gpu_voxelforest["Z"].mean(), r_voxelforest["Z"].mean(), atol=1e-4,
        )

    def test_spatial_jaccard_perfect(self, r_voxelforest, gpu_voxelforest):
        """Every (X, Y, Z) in R must exist in GPU and vice versa."""
        key = ["X", "Y", "Z"]
        merged = pd.merge(
            r_voxelforest[key].drop_duplicates(),
            gpu_voxelforest[key].drop_duplicates(),
            on=key, how="outer", indicator=True,
        )
        jaccard = (merged["_merge"] == "both").sum() / len(merged)
        assert jaccard == 1.0, (
            f"Jaccard={jaccard:.6f}, "
            f"R_only={(merged['_merge'] == 'left_only').sum()}, "
            f"GPU_only={(merged['_merge'] == 'right_only').sum()}"
        )

    def test_lad_values_match(self, r_voxelforest, gpu_voxelforest):
        key = ["X", "Y", "Z"]
        merged = pd.merge(
            r_voxelforest[key + ["LAD"]],
            gpu_voxelforest[key + ["LAD"]],
            on=key, suffixes=("_r", "_gpu"),
        )
        canopy = merged[merged["Z"] > 0]
        np.testing.assert_allclose(
            canopy["LAD_gpu"].values, canopy["LAD_r"].values, atol=1e-6,
            err_msg="Canopy LAD differs between R and GPU",
        )

    def test_z_histogram_exact(self, r_voxelforest, gpu_voxelforest):
        z_max = max(r_voxelforest["Z"].max(), gpu_voxelforest["Z"].max())
        bins = np.arange(0, z_max + 2)
        hist_r, _ = np.histogram(r_voxelforest["Z"], bins=bins)
        hist_gpu, _ = np.histogram(gpu_voxelforest["Z"], bins=bins)
        np.testing.assert_array_equal(hist_gpu, hist_r, err_msg="Z histogram mismatch")

    def test_canopy_lai_matches_r(self, r_voxelforest, gpu_voxelforest):
        """Canopy voxel LAI (Z > 0) must match the R reference."""
        key = ["X", "Y", "Z"]
        merged = pd.merge(
            r_voxelforest[key + ["LAI"]],
            gpu_voxelforest[key + ["LAI"]],
            on=key, suffixes=("_r", "_gpu"),
        )
        canopy = merged[merged["Z"] > 0]
        assert len(canopy) > 0
        np.testing.assert_allclose(
            canopy["LAI_gpu"].values, canopy["LAI_r"].values, rtol=1e-12, atol=1e-10,
        )

    def test_ground_above_canopy_lai_matches_r(self, r_voxelforest, gpu_voxelforest):
        """Ground layer (Z == 0) keeps LAD=lad_value and matches above-canopy LAI."""
        key = ["X", "Y", "Z"]
        merged = pd.merge(
            r_voxelforest[key + ["LAD", "LAI"]],
            gpu_voxelforest[key + ["LAD", "LAI"]],
            on=key, suffixes=("_r", "_gpu"),
        )
        ground = merged[merged["Z"] == 0]
        assert len(ground) > 0
        np.testing.assert_allclose(ground["LAD_gpu"].values, 0.3, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            (ground["LAI_gpu"] - ground["LAD_gpu"]).values,
            (ground["LAI_r"] - ground["LAD_r"]).values,
            rtol=1e-12, atol=1e-10,
        )

    def test_rows_lexicographically_ordered(self, gpu_voxelforest):
        """Output rows must follow strict (X asc, Y asc, Z desc) lexicographic order."""
        x = gpu_voxelforest["X"].to_numpy()
        y = gpu_voxelforest["Y"].to_numpy()
        z = gpu_voxelforest["Z"].to_numpy()
        ordered = (
            (x[:-1] < x[1:])
            | ((x[:-1] == x[1:]) & (y[:-1] < y[1:]))
            | ((x[:-1] == x[1:]) & (y[:-1] == y[1:]) & (z[:-1] > z[1:]))
        )
        assert np.all(ordered)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cpu_cuda_consistency(self, tree_inventory, gpu_voxelforest):
        """CPU and CUDA outputs must match row-for-row across all columns."""
        from lidarsim_gpu import make_voxelforest_gpu

        cpu_vxf = make_voxelforest_gpu(
            tree_inventory,
            minx=0, maxx=100, miny=0, maxy=100,
            vxl_per_sqm=4, stems=False, ground=True, lad_value=0.3,
            device="cpu",
        )
        assert list(cpu_vxf.columns) == list(gpu_voxelforest.columns)
        assert len(cpu_vxf) == len(gpu_voxelforest)
        for col in cpu_vxf.columns:
            np.testing.assert_allclose(
                gpu_voxelforest[col].values,
                cpu_vxf[col].values,
                rtol=1e-12,
                atol=1e-10,
            )

    def test_large_utm_coordinates_ordering_and_lai(self):
        """Large-extent coordinates must keep (X asc, Y asc, Z desc) order and LAI."""
        from lidarsim_gpu import make_voxelforest_gpu

        trees = pd.DataFrame({
            "TreeID": [1, 2, 3, 4, 5],
            "X": [500010.0, 500015.0, 500020.0, 500022.0, 500025.0],
            "Y": [5300020.0, 5300025.0, 5300030.0, 5300018.0, 5300028.0],
            "H": [22.0, 18.0, 16.0, 14.0, 20.0],
            "CD": [6.0, 5.0, 4.0, 4.0, 5.0],
            "CL": [10.0, 8.0, 7.0, 6.0, 9.0],
            "CS": [1, 2, 3, 4, 5],
        })
        cpu_vxf = make_voxelforest_gpu(
            trees, minx=500000, maxx=500030, miny=5300010, maxy=5300040,
            vxl_per_sqm=4, stems=True, ground=True, roots=True, lad_value=0.3, device="cpu",
        )
        expected_lai = cpu_vxf.groupby(["X", "Y"])["LAD"].cumsum().to_numpy()
        np.testing.assert_allclose(cpu_vxf["LAI"].to_numpy(), expected_lai, rtol=1e-12, atol=1e-12)
        expected_df = cpu_vxf.sort_values(["X", "Y", "Z"], ascending=[True, True, False]).reset_index(drop=True)
        pd.testing.assert_frame_equal(cpu_vxf, expected_df)

        if torch.cuda.is_available():
            cuda_vxf = make_voxelforest_gpu(
                trees, minx=500000, maxx=500030, miny=5300010, maxy=5300040,
                vxl_per_sqm=4, stems=True, ground=True, roots=True, lad_value=0.3, device="cuda",
            )
            pd.testing.assert_frame_equal(cuda_vxf, cpu_vxf)

    def test_nonempty_inventory_zero_voxels_ground_false(self):
        """Inventory producing zero canopy voxels with ground=False returns float64 empty output."""
        from lidarsim_gpu import make_voxelforest_gpu

        trees = pd.DataFrame({
            "TreeID": [1],
            "X": [10.0],
            "Y": [10.0],
            "H": [0.5],
            "CD": [0.0],
            "CL": [0.4],
            "CS": [2],
        })
        vdf = make_voxelforest_gpu(
            trees, minx=0, maxx=20, miny=0, maxy=20,
            vxl_per_sqm=1, stems=False, ground=False, lad_value=0.3, device="cpu",
        )
        assert len(vdf) == 0
        assert list(vdf.columns) == ["X", "Y", "Z", "LAD", "LAI"]
        assert all(vdf[col].dtype == np.float64 for col in vdf.columns)

        vt = make_voxelforest_gpu(
            trees, minx=0, maxx=20, miny=0, maxy=20,
            vxl_per_sqm=1, stems=False, ground=False, lad_value=0.3,
            device="cpu", return_tensors=True,
        )
        assert all(t.numel() == 0 and t.dtype == torch.float64 for t in vt.values())
