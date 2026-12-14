#!/bin/bash
# Prepare one Dask benchmark run: create the job's data directory and define the functions that start
# and stop the Dask cluster. SOURCED from `preprocess`, so it must return, never exit.
#
#   source ./setup_run.sh --datadir-root DIR [options]
#   start_dask_cluster WORKERS_PER_NODE
#   ...
#   stop_dask_cluster
#
# Every option is set from jobs*.yaml, so a new cluster needs no change here.
#
#   --datadir-root DIR      required: directory on the file system under test. For more than one node,
#                           every node must see it. The job's data goes to DIR/iobench_dask_<tag>_<job id>,
#                           exported as BENCH_DIR once that folder exists; postprocess removes it
#   --threads N             threads per worker (default 1). Each worker gets the CPUs of one Slurm task,
#                           so raise cpus_per_task in configs.yaml with it
#   --memory-limit SIZE     memory limit per worker, in Dask's syntax such as 6GiB (default 8GiB). Keep it
#                           below the memory Slurm gives one task, so that Dask spills or pauses a worker
#                           before Slurm stops the job
#   --local-directory DIR   node-local folder for the workers' spill files; a job uses
#                           DIR/dask_<job id> (default /tmp/$USER)
#
# Functions:
#   start_dask_cluster N    under Slurm: start a scheduler on this node, then N workers on every node of
#                           the job, and set DASK_SCHEDULER_ARGS="--scheduler-file ..." for the benchmark.
#                           Without Slurm it sets DASK_SCHEDULER_ARGS empty, and the benchmark starts a
#                           LocalCluster itself
#   stop_dask_cluster       stop the workers and the scheduler, then remove the workers' local folders on
#                           every node of the job
#
# Cleanup when a job ends early:
#   - first, ../IO500/clean_datadir.sh removes the folders of earlier jobs that are no longer running
#     (stopped by the time limit, scancel or a node failure), under DIR and in --local-directory;
#   - a trap keeps the job shell alive on SIGTERM, so after scancel the command stops and postprocess
#     still runs. With `#SBATCH --signal=TERM@120` (configs.yaml) the workers get SIGTERM two minutes
#     before the time limit; dask_io_bench.py then stops, because a worker is lost, and postprocess runs.

unset BENCH_DIR
_datadir_root=""
DASK_WORKER_THREADS="1"; DASK_WORKER_MEMORY="8GiB"; DASK_WORKER_DIR="/tmp/$USER"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --datadir-root)    _datadir_root="$2"; shift 2 ;;
    --threads)         DASK_WORKER_THREADS="$2"; shift 2 ;;
    --memory-limit)    DASK_WORKER_MEMORY="$2"; shift 2 ;;
    --local-directory) DASK_WORKER_DIR="$2"; shift 2 ;;
    *) echo "setup_run.sh: unknown option $1" >&2; return 1 ;;
  esac
done
[[ -n "$_datadir_root" ]] || { echo "setup_run.sh: --datadir-root is required" >&2; return 1; }

export HDF5_USE_FILE_LOCKING=FALSE     # file locks are unreliable on NFS
# The Python packages bring their own HDF5 and its compression plugins. A plugin path of another HDF5,
# such as the Spack stack's (inherited when env_disi.sh was sourced before the launch), makes zstd reads
# fail with "NetCDF: HDF error"
if [[ -n "${HDF5_PLUGIN_PATH:-}" ]]; then
  echo "[setup_run] HDF5_PLUGIN_PATH=$HDF5_PLUGIN_PATH unset: the Python packages use their own plugins"
  unset HDF5_PLUGIN_PATH
fi
mkdir -p "$_datadir_root" || { echo "setup_run.sh: cannot create $_datadir_root" >&2; return 1; }
# Only inside a Slurm job: without Slurm, folders are named after process IDs
[[ -z "$SLURM_JOB_ID" ]] || "$(dirname "${BASH_SOURCE[0]}")/../IO500/clean_datadir.sh" --quiet "$_datadir_root" "$DASK_WORKER_DIR" | sed 's/^/[setup_run] /'
trap 'echo "[setup_run] SIGTERM received: the command stops, postprocess removes the data" >&2' TERM

_bench_dir="$_datadir_root/iobench_dask_${SBATCHMAN_JOB_TAG}_${SLURM_JOB_ID:-$$}"
mkdir "$_bench_dir" || { echo "setup_run.sh: cannot create $_bench_dir" >&2; return 1; }
export BENCH_DIR="$_bench_dir"

# Start a scheduler and the workers inside this allocation. Without Slurm the benchmark starts a LocalCluster.
# Each worker gets the CPUs of one Slurm task (`cpus_per_task` in configs.yaml).
start_dask_cluster() {
  local workers_per_node=$1
  DASK_SCHEDULER_ARGS=""
  [[ -n "$SLURM_JOB_ID" ]] || return 0
  local sched="$SBATCHMAN_JOB_DIR/sched.json"
  # Port 0 picks a free port: the default one clashes with any other Dask scheduler on the node
  dask scheduler --scheduler-file "$sched" --port 0 --no-dashboard > "$SBATCHMAN_JOB_DIR/scheduler.log" 2>&1 &
  DASK_SCHEDULER_PID=$!
  for _ in $(seq 1 60); do [[ -s "$sched" ]] && break; sleep 1; done
  if [[ ! -s "$sched" ]]; then
    echo "setup_run.sh: the Dask scheduler did not start, see $SBATCHMAN_JOB_DIR/scheduler.log" >&2
    rm -rf -- "$BENCH_DIR"
    exit 1   # this function runs in the job's shell, after setup_run.sh has returned
  fi
  # --ntasks too: in a job with more tasks than workers (experiment 5 of jobs_pilot.yaml), srun ignores
  # --ntasks-per-node with a warning and starts one worker per task of the job
  srun --ntasks="$(( ${SLURM_NNODES:-1} * workers_per_node ))" --ntasks-per-node="$workers_per_node" \
      --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" \
      dask worker --scheduler-file "$sched" --nthreads "$DASK_WORKER_THREADS" \
      --memory-limit "$DASK_WORKER_MEMORY" --local-directory "$DASK_WORKER_DIR/dask_$SLURM_JOB_ID" --no-dashboard \
      > "$SBATCHMAN_JOB_DIR/workers.log" 2>&1 &
  DASK_WORKERS_PID=$!
  DASK_SCHEDULER_ARGS="--scheduler-file $sched"
}

stop_dask_cluster() {
  [[ -n "$DASK_WORKERS_PID" ]] && kill "$DASK_WORKERS_PID" 2>/dev/null
  [[ -n "$DASK_SCHEDULER_PID" ]] && kill "$DASK_SCHEDULER_PID" 2>/dev/null
  wait 2>/dev/null
  # The workers' local folders, one per node of the job
  if [[ -n "$DASK_WORKERS_PID" && -n "$SLURM_JOB_ID" && "$DASK_WORKER_DIR" == /* ]]; then
    srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=1 --input=none \
        rm -rf -- "$DASK_WORKER_DIR/dask_$SLURM_JOB_ID" 2>/dev/null
  fi
  return 0
}

echo "[setup_run] nodelist: ${SLURM_JOB_NODELIST:-$(hostname)}"
echo "[setup_run] datadir: $BENCH_DIR"
echo "[setup_run] dask workers: $DASK_WORKER_THREADS thread(s), memory limit $DASK_WORKER_MEMORY, local directory $DASK_WORKER_DIR"
python -c "import dask, distributed, xarray, zarr, netCDF4; print('[setup_run] dask', dask.__version__, 'distributed', distributed.__version__, 'xarray', xarray.__version__, 'zarr', zarr.__version__, 'netCDF4', netCDF4.__version__)"

unset _datadir_root _bench_dir
return 0 2>/dev/null || exit 0
