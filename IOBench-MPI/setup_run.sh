#!/bin/bash
# Prepare one MPI benchmark run: create the job's data directory, stripe it on Lustre when that helps,
# and print the environment. SOURCED from `preprocess`, so it must return, never exit.
#
#   source ./setup_run.sh --datadir-root DIR --nprocs N [options]
#
# Every option is set from jobs*.yaml, so a new cluster needs no change here. Exports:
#   BENCH_DIR      the job's data directory, DIR/iobench_mpi_<tag>_<job id>; postprocess removes it.
#                  It is set only once that folder exists, so postprocess cannot remove anything else
#   BENCH_NPROCS   total MPI ranks, for the launcher in jobs*.yaml
#
# Cleanup when a job ends early:
#   - first, ../IO500/clean_datadir.sh removes the folders under DIR of earlier jobs that are no longer
#     running (stopped by the time limit, scancel or a node failure, so their postprocess never ran);
#   - a trap keeps the job shell alive on SIGTERM, so after scancel the command stops and postprocess
#     still removes BENCH_DIR. With `#SBATCH --signal=TERM@120` (configs.yaml) the job steps get SIGTERM
#     two minutes before the time limit, which leaves postprocess time to run.
#
#   --datadir-root DIR   required: directory on the file system under test. For more than one node,
#                        every node must see it
#   --nprocs N           required: total MPI ranks, nodes x ranks per node
#   --format FORMAT      netcdf4 (default), pnetcdf or zarr: the job's format. Used only for striping
#   --layout LAYOUT      single (default) or multi: the job's layout. Used only for striping
#   --fs-tuning MODE     none (default): keep the file system defaults
#                        lustre: when the job writes one shared NetCDF file (single layout, netcdf4 or
#                          pnetcdf), stripe BENCH_DIR over --stripe-count targets; then print the
#                          striping in use. Zarr stores and one-file-per-rank runs hold many files and
#                          keep the default striping
#   --stripe-count N     Lustre stripe count for that shared file; -1 (default) means all targets

unset BENCH_DIR BENCH_NPROCS
_datadir_root=""; _nprocs=""; _fs_tuning="none"; _layout="single"; _format="netcdf4"; _stripe_count="-1"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --datadir-root) _datadir_root="$2"; shift 2 ;;
    --nprocs)       _nprocs="$2"; shift 2 ;;
    --fs-tuning)    _fs_tuning="$2"; shift 2 ;;
    --layout)       _layout="$2"; shift 2 ;;
    --format)       _format="$2"; shift 2 ;;
    --stripe-count) _stripe_count="$2"; shift 2 ;;
    *) echo "setup_run.sh: unknown option $1" >&2; return 1 ;;
  esac
done
[[ -n "$_datadir_root" && -n "$_nprocs" ]] || { echo "setup_run.sh: --datadir-root and --nprocs are required" >&2; return 1; }

mkdir -p "$_datadir_root" || { echo "setup_run.sh: cannot create $_datadir_root" >&2; return 1; }
# Only inside a Slurm job: without Slurm, folders are named after process IDs
[[ -z "$SLURM_JOB_ID" ]] || "$(dirname "${BASH_SOURCE[0]}")/../IO500/clean_datadir.sh" --quiet "$_datadir_root" | sed 's/^/[setup_run] /'
trap 'echo "[setup_run] SIGTERM received: the command stops, postprocess removes the data" >&2' TERM

_bench_dir="$_datadir_root/iobench_mpi_${SBATCHMAN_JOB_TAG}_${SLURM_JOB_ID:-$$}"
mkdir "$_bench_dir" || { echo "setup_run.sh: cannot create $_bench_dir" >&2; return 1; }
export BENCH_NPROCS="$_nprocs"
export BENCH_DIR="$_bench_dir"

case "$_fs_tuning" in
  none) ;;
  lustre)
    if command -v lfs >/dev/null 2>&1; then
      # One shared NetCDF file gains from striping over many OSTs. A Zarr store and the one-file-per-rank
      # layout hold many files, which keep the default layout of the file system.
      if [[ "$_layout" == single && "$_format" != zarr ]]; then
        lfs setstripe -c "$_stripe_count" "$BENCH_DIR" || true
      fi
      echo "[setup_run] striping: $(lfs getstripe -d "$BENCH_DIR" 2>/dev/null | tr -s ' \n' ' ')"
    else
      echo "[setup_run] WARNING: --fs-tuning lustre requested but 'lfs' not found; skipping"
    fi
    ;;
  *) echo "setup_run.sh: unknown --fs-tuning '$_fs_tuning'" >&2; return 1 ;;
esac

echo "[setup_run] nprocs: $BENCH_NPROCS"
echo "[setup_run] nodelist: ${SLURM_JOB_NODELIST:-$(hostname)}"
echo "[setup_run] datadir: $BENCH_DIR"
command -v mpicc >/dev/null 2>&1 && mpicc --showme:version 2>/dev/null | sed 's/^/[setup_run] /'
command -v nc-config >/dev/null 2>&1 && echo "[setup_run] $(nc-config --version)"

unset _datadir_root _nprocs _fs_tuning _layout _format _stripe_count _bench_dir
return 0 2>/dev/null || exit 0
