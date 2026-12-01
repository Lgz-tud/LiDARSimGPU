# Benchmark: run the slidaRtools reference pipeline and export intermediate
# outputs (voxel forest, discrete point cloud, summary stats, and 7-case
# large-footprint waveforms) for Python validation.
#
# Pinned upstream baseline:
#   slidaRtools v0.2.0 (commit 6184a43a4bb7bb8b2c08dce682c2fe92c585de2f)
#   https://github.com/nikoknapp/slidaRtools
#
# Usage (from the repository root, with slidaRtools installed):
#   Rscript benchmark/run_slidartools.R [path/to/Demo_Data_1ha_Traunstein.rda] [outdir]
#
# Environment variables (optional overrides):
#   SLIDARTOOLS_TRAUNSTEIN_RDA  Path to Demo_Data_1ha_Traunstein.rda
#   LIDARSIMGPU_R_OUTDIR        Output directory (default: <repo>/benchmark/r_output)
#
# Committed snapshot mapping:
#   benchmark/r_reference/r_voxelforest.parquet     <- Parquet export of voxelforest.csv
#   benchmark/r_reference/r_pointcloud.parquet      <- Parquet export of sim_pointcloud.csv
#   benchmark/r_reference/r_summary_stats.csv       <- summary_stats.csv
#   benchmark/r_reference/r_footprint_profiles.csv  <- r_footprint_profiles.csv

library(slidaRtools)
library(data.table)

PINNED_SLIDARTOOLS_VERSION <- "0.2.0"
PINNED_SLIDARTOOLS_COMMIT <- "6184a43a4bb7bb8b2c08dce682c2fe92c585de2f"

loaded_ver <- as.character(utils::packageVersion("slidaRtools"))
loaded_sha <- utils::packageDescription("slidaRtools")$RemoteSha
if (!identical(loaded_ver, PINNED_SLIDARTOOLS_VERSION) ||
    (!is.null(loaded_sha) && !is.na(loaded_sha) &&
     !startsWith(loaded_sha, substr(PINNED_SLIDARTOOLS_COMMIT, 1, 8)))) {
  warning(
    sprintf(
      paste0(
        "Reference outputs target slidaRtools %s (commit %s); ",
        "loaded version=%s, RemoteSha=%s."
      ),
      PINNED_SLIDARTOOLS_VERSION, PINNED_SLIDARTOOLS_COMMIT,
      loaded_ver, ifelse(is.null(loaded_sha) || is.na(loaded_sha), "unknown", loaded_sha)
    ),
    call. = FALSE
  )
}

script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = FALSE)))
  }
  getwd()
}

repo_root <- normalizePath(file.path(script_dir(), ".."), mustWork = FALSE)
args <- commandArgs(trailingOnly = TRUE)

resolve_rda_path <- function(cli_arg) {
  if (nzchar(cli_arg)) {
    if (!file.exists(cli_arg)) {
      stop("Explicit argument path does not exist: ", cli_arg)
    }
    return(cli_arg)
  }
  env_rda <- Sys.getenv("SLIDARTOOLS_TRAUNSTEIN_RDA", unset = "")
  if (nzchar(env_rda)) {
    if (!file.exists(env_rda)) {
      stop("SLIDARTOOLS_TRAUNSTEIN_RDA does not exist: ", env_rda)
    }
    return(env_rda)
  }
  candidates <- c(
    system.file("DemoWorkflow/Demo_Data_1ha_Traunstein.rda", package = "slidaRtools"),
    file.path(repo_root, "data", "Demo_Data_1ha_Traunstein.rda")
  )
  candidates <- candidates[nzchar(candidates)]
  for (p in candidates) {
    if (file.exists(p)) {
      return(p)
    }
  }
  stop(
    "Demo_Data_1ha_Traunstein.rda not found. Pass its path as argument 1 ",
    "or set SLIDARTOOLS_TRAUNSTEIN_RDA."
  )
}

rda_path <- resolve_rda_path(if (length(args) >= 1) args[[1]] else "")
outdir <- if (length(args) >= 2 && nzchar(args[[2]])) {
  args[[2]]
} else {
  env_out <- Sys.getenv("LIDARSIMGPU_R_OUTDIR", unset = "")
  if (nzchar(env_out)) env_out else file.path(repo_root, "benchmark", "r_output")
}
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# --- Load demo data ---
load(rda_path)

# --- Prepare tree attributes (same as Demo_Workflow) ---
inv.dt[, D := DBH]
inv.dt[, H := (60 * D) / (0.5 + D)]
inv.dt[, CL := 0.4 * H]
inv.dt[, CD := 15 * D^0.8]
inv.dt[, CS := 4]
inv.dt[, LAD := 0.3]

# Export prepared inventory
fwrite(inv.dt, file.path(outdir, "inv_prepared.csv"))
cat("Inventory exported:", nrow(inv.dt), "trees\n")

# --- Voxel forest (simple version, same parameters) ---
vxf.dt <- make_voxelforest(inv.dt, minx = 0, maxx = 100, miny = 0, maxy = 100)
fwrite(vxf.dt, file.path(outdir, "voxelforest.csv"))
cat("Voxelforest exported:", nrow(vxf.dt), "voxels\n")
cat("  Z range:", range(vxf.dt$Z), "\n")
cat("  Unique X-Y columns:", nrow(unique(vxf.dt[, .(X, Y)])), "\n")

# --- Voxel forest (parallel version) ---
vxf2.dt <- make_voxelforest_parallel(inv.dt, minx = 0, maxx = 100, miny = 0, maxy = 100, res = 50)
fwrite(vxf2.dt, file.path(outdir, "voxelforest_parallel.csv"))
cat("Voxelforest (parallel) exported:", nrow(vxf2.dt), "voxels\n")

# --- LiDAR simulation ---
# make_lidarscan is stochastic; benchmark/r_reference/r_pointcloud.parquet
# (and its lid_default waveform) preserves the committed reference snapshot.
# Seeding here ensures a repeatable local run when regenerating all outputs together.
set.seed(922)
sim.lid.dt <- make_lidarscan(vxf.dt, P0.AGR = 0.2, P0.GR = 0.2, k = 0.2)
fwrite(sim.lid.dt, file.path(outdir, "sim_pointcloud.csv"))
cat("Simulated point cloud exported:", nrow(sim.lid.dt), "points\n")
cat("  Z range:", range(sim.lid.dt$Z), "\n")
cat("  Ground points (Z==0):", sum(sim.lid.dt$Z == 0), "\n")
cat("  Canopy points (Z>0):", sum(sim.lid.dt$Z > 0), "\n")

# --- Summary stats for comparison ---
summary_dt <- data.table(
  metric = c("n_voxels", "n_voxels_ground", "n_voxels_canopy",
             "vxf_z_max", "vxf_z_mean",
             "n_lidar_points", "n_lidar_ground", "n_lidar_canopy",
             "lidar_z_max", "lidar_z_mean"),
  value = c(nrow(vxf.dt), sum(vxf.dt$Z == 0), sum(vxf.dt$Z > 0),
            max(vxf.dt$Z), mean(vxf.dt$Z),
            nrow(sim.lid.dt), sum(sim.lid.dt$Z == 0), sum(sim.lid.dt$Z > 0),
            max(sim.lid.dt$Z), mean(sim.lid.dt$Z))
)
fwrite(summary_dt, file.path(outdir, "summary_stats.csv"))
cat("\nSummary stats:\n")
print(summary_dt)

# --- Large-footprint waveforms (7 cases matching CASES in test_footprint_vs_r.py) ---
run_footprint_case <- function(name, src, input, Xctr, Yctr, diameter = 25,
                               binwidth = 1, k = 0.2, VG.ratio = 2.5) {
  dat <- if (src == "vxf") vxf.dt else sim.lid.dt
  prof <- make_large_footprint_lidar_pulse(
    dat, input = input, Xctr = Xctr, Yctr = Yctr,
    diameter = diameter, binwidth = binwidth, k = k, VG.ratio = VG.ratio
  )
  data.table(case = name, z = as.numeric(names(prof)), value = as.numeric(prof))
}

footprint_dt <- rbindlist(list(
  run_footprint_case("vxf_default",   "vxf", "vxf", 50, 50),
  run_footprint_case("vxf_k05",       "vxf", "vxf", 50, 50, k = 0.5),
  run_footprint_case("vxf_d40",       "vxf", "vxf", 50, 50, diameter = 40),
  run_footprint_case("vxf_bw2",       "vxf", "vxf", 50, 50, binwidth = 2),
  run_footprint_case("vxf_offcenter", "vxf", "vxf", 30, 70),
  run_footprint_case("vxf_vg1",       "vxf", "vxf", 50, 50, VG.ratio = 1),
  run_footprint_case("lid_default",   "lid", "lid", 50, 50)
))
fwrite(footprint_dt, file.path(outdir, "r_footprint_profiles.csv"))
cat("\nLarge-footprint profiles exported:", nrow(footprint_dt), "rows,",
    length(unique(footprint_dt$case)), "cases\n")
print(footprint_dt[, .(n_bins = .N, sum_value = sum(value)), by = case])

cat("\nDone. R output saved to:", outdir, "\n")
