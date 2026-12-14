#!/bin/bash
# Remove the data folders that benchmark jobs left behind: a job stopped by its time limit, by scancel or
# by a node failure does not run its postprocess, so its folder stays. Used by the setup_run.sh scripts of
# IO500, IOBench-MPI and IOBench-Dask at the start of every job, and by hand at the end of a campaign.
#
#   clean_datadir.sh [--dry-run] [--quiet] DIR...
#
# A folder is removed only when all of these hold:
#   - it is directly inside one of the DIRs, is a directory and not a symbolic link, and belongs to you;
#   - its name is <prefix>_<job id>, with <prefix> one of io500_*, ior_*, iobench_mpi_*, iobench_dask_*
#     or dask (the Dask workers' local folders), and a job id made of digits only;
#   - that job is not the current one ($SLURM_JOB_ID) and is not among your jobs listed by squeue;
#   - no process of this node has that number as its ID: runs without Slurm (SbatchMan's `local`
#     scheduler) name their folder after a process ID.
# Without a working squeue nothing is removed. Inside a job ($SLURM_JOB_ID set), squeue must also list
# that job: if it does not, its answer is taken as empty or incomplete, and nothing is removed.
#
#   --dry-run   print what would be removed, remove nothing
#   --quiet     print only what is removed
#
# /scratch and /tmp are local to each node, so at the end of a campaign run it once on every node, e.g.
#   srun -p short -N3 --ntasks-per-node=1 -c1 --gres=gpu:0 -t 00:10:00 ../IO500/clean_datadir.sh \
#        /scratch/$USER/io500_datafiles /scratch/$USER/ior_datafiles /scratch/$USER/iobench_data /tmp/$USER

dry_run=0; quiet=0; dirs=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=1 ;;
    --quiet)   quiet=1 ;;
    -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "clean_datadir.sh: unknown option $arg" >&2; exit 2 ;;
    *) dirs+=("$arg") ;;
  esac
done
[[ ${#dirs[@]} -gt 0 ]] || { echo "clean_datadir.sh: give at least one directory (see --help)" >&2; exit 2; }

host=$(hostname -s)
if ! command -v squeue >/dev/null 2>&1 || ! running=$(squeue --me -h -o %A 2>/dev/null); then
  [[ $quiet == 1 ]] || echo "[clean_datadir] $host: squeue unavailable, nothing removed"
  exit 0
fi
# squeue can exit with status 0 and still list too few jobs; then a running job's folder, possibly on the
# shared /home, would look stale. Inside a job the list must hold at least that job.
if [[ -n "${SLURM_JOB_ID:-}" && " $(echo $running) " != *" $SLURM_JOB_ID "* ]]; then
  [[ $quiet == 1 ]] || echo "[clean_datadir] $host: squeue does not list the current job $SLURM_JOB_ID, so its list is unreliable; nothing removed"
  exit 0
fi
running=" $(echo $running) ${SLURM_JOB_ID:-} "

removed=0
shopt -s nullglob
for dir in "${dirs[@]}"; do
  [[ -d "$dir" ]] || continue
  for folder in "$dir"/io500_*_* "$dir"/ior_*_* "$dir"/iobench_mpi_*_* "$dir"/iobench_dask_*_* "$dir"/dask_*; do
    [[ -d "$folder" && ! -L "$folder" && -O "$folder" ]] || continue
    id="${folder##*_}"
    [[ "$id" =~ ^[0-9]+$ ]] || continue
    [[ "$running" == *" $id "* ]] && continue
    [[ -e "/proc/$id" ]] && continue
    if [[ $dry_run == 1 ]]; then
      echo "[clean_datadir] $host: would remove $folder (job $id is not running)"
    elif rm -rf -- "$folder"; then
      echo "[clean_datadir] $host: removed $folder (job $id is not running)"
    fi
    removed=$((removed + 1))
  done
done
[[ $quiet == 1 || $removed -gt 0 ]] || echo "[clean_datadir] $host: no stale folder in ${dirs[*]}"
exit 0
