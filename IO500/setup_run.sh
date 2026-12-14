#!/bin/bash
# Prepare one IO500 run: create a unique data directory on the file system under test, apply the
# optional tuning, and write the job's io500.ini.
#
# SOURCED from the `preprocess` step of jobs*.yaml, so it must return, never exit. The variables it
# exports reach the `command`, `postprocess` and `check` steps of the same SbatchMan job:
#   IO500_NPROCS   total MPI ranks, for the launcher
#   IO500_DATADIR  the run's data directory, DIR/io500_<tag>_<job id>; postprocess removes it
#   IO500_RESDIR   <job folder>/io500-results, where IO500 writes result.txt and the per-rank CSVs
#   IO500_INI      <job folder>/io500.ini
# It also prints the "[setup_run] nprocs:" and "[setup_run] nodelist:" lines that parser.py reads.
#
# IO500_DATADIR is set only once the job's own folder exists, so the delete guard in postprocess can
# only match that folder, never the data root. Before that, clean_datadir.sh removes the folders of
# earlier jobs that are no longer running (time limit, scancel, node failure), and when data caps are
# given, the run is refused if the free space or the user quota of DIR cannot hold them.
#
#   source ./setup_run.sh --datadir-root DIR --nprocs N [options]
#
# Every option is set from jobs*.yaml. An option left empty keeps the IO500 default of that setting.
#
# Required
#   --datadir-root DIR        directory on the file system under test; every client node must see it
#   --nprocs N                total MPI ranks (nodes x ranks per node); also turns the caps below into
#                             per-rank sizes
#
# Run rules
#   --stonewall SECONDS       minimum length of each write phase. 300 (default) is required for a valid
#                             run; any other value makes IO500 mark the run [INVALID], which is fine
#                             for tests
#   --api API                 I/O interface of the IOR phases: POSIX (default) or MPIIO, among others
#   --fs-tuning MODE          none (default): file system defaults
#                             lustre: stripe the four phase directories, which rule 15 allows: one
#                               target for ior-easy, all targets for ior-hard, data on the metadata
#                               server for the mdtest files
#                             nfs: direct I/O for ior-hard and ior-rnd4K-easy-read. On NFS, unaligned
#                               writes from two or more nodes otherwise read back wrong
#
# Data caps: limits on what all ranks together write, to stay inside a quota. A phase that reaches its
# cap before the stonewall makes the run invalid. The full configuration sets none.
#   --ior-easy-total-gib N    ior-easy data in GiB; sets blockSize, overriding --ior-easy-bs
#   --ior-hard-total-gib N    ior-hard data in GiB; sets segmentCount, overriding --ior-hard-seg
#   --md-easy-total N         mdtest-easy files; sets n, overriding --md-easy-n
#   --md-hard-total N         mdtest-hard files; sets n, overriding --md-hard-n
#
# Per-rank IO500 settings, written as they are to io500.ini
#   --ior-easy-bs SIZE        [ior-easy] blockSize, data per rank in IOR syntax (512m, 9920000m)
#   --ior-easy-ts SIZE        [ior-easy] transferSize (IO500 default 2m)
#   --ior-hard-seg N          [ior-hard] segmentCount, records of 47,008 bytes per rank
#   --md-easy-n N             [mdtest-easy] n, files per rank
#   --md-hard-n N             [mdtest-hard] n, files per rank
#   --find-nproc N            [find] nproc, ranks of the parallel find
#
# Other
#   --drop-caches TRUE|FALSE  drop the page cache between phases; needs passwordless sudo (not on DISI)
#   --gpu-buffers TRUE|FALSE  keep the I/O buffers in GPU memory; IOR must be built with --with-cuda
#   --verbosity N             IO500 log level, 1 (default) to 10

_io500_die() { echo "setup_run.sh: $*" >&2; return 1; }

# Nothing from the environment may reach the delete guard in postprocess
unset IO500_NPROCS IO500_DATADIR IO500_RESDIR IO500_INI

_datadir_root=""; _nprocs=""; _stonewall="300"; _api="POSIX"; _fs_tuning="none"
_ior_easy_bs=""; _ior_easy_ts=""; _ior_hard_seg=""; _md_easy_n=""; _md_hard_n=""
_find_nproc=""; _drop_caches=""; _gpu_buffers=""; _verbosity="1"
_ior_hard_api=""; _rnd4k_api=""; _ior_easy_total=""; _ior_hard_total=""; _md_easy_total=""; _md_hard_total=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datadir-root) _datadir_root="$2"; shift 2 ;;
    --nprocs)       _nprocs="$2"; shift 2 ;;
    --stonewall)    _stonewall="$2"; shift 2 ;;
    --api)          _api="$2"; shift 2 ;;
    --fs-tuning)    _fs_tuning="$2"; shift 2 ;;
    --ior-easy-bs)  _ior_easy_bs="$2"; shift 2 ;;
    --ior-easy-ts)  _ior_easy_ts="$2"; shift 2 ;;
    --ior-hard-seg) _ior_hard_seg="$2"; shift 2 ;;
    --ior-easy-total-gib) _ior_easy_total="$2"; shift 2 ;;
    --ior-hard-total-gib) _ior_hard_total="$2"; shift 2 ;;
    --md-easy-total) _md_easy_total="$2"; shift 2 ;;
    --md-hard-total) _md_hard_total="$2"; shift 2 ;;
    --md-easy-n)    _md_easy_n="$2"; shift 2 ;;
    --md-hard-n)    _md_hard_n="$2"; shift 2 ;;
    --find-nproc)   _find_nproc="$2"; shift 2 ;;
    --drop-caches)  _drop_caches="$2"; shift 2 ;;
    --gpu-buffers)  _gpu_buffers="$2"; shift 2 ;;
    --verbosity)    _verbosity="$2"; shift 2 ;;
    *) _io500_die "unknown option $1" || return 1 ;;
  esac
done

[[ -n "$_datadir_root" ]] || { _io500_die "--datadir-root is required"; return 1; }
[[ -n "$_nprocs" ]]       || { _io500_die "--nprocs is required"; return 1; }
[[ -n "$SBATCHMAN_JOB_DIR" ]] || { _io500_die "SBATCHMAN_JOB_DIR not set (run through sbatchman)"; return 1; }

# Turn the data caps into per-rank IO500 settings. They keep a run inside a quota: ior-easy does not
# stop at rate x stonewall, because stoneWallingWearOut makes every rank catch up with the fastest
# one, and on NFS one rank can write several times more than the others.
if [[ -n "$_ior_easy_total" ]]; then
  _ior_easy_mib=$(( _ior_easy_total * 1024 / _nprocs ))
  _ior_easy_bs="$(( _ior_easy_mib - _ior_easy_mib % 2 ))m"   # a multiple of the 2 MiB transfer size
fi
if [[ -n "$_ior_hard_total" ]]; then
  _ior_hard_seg=$(( _ior_hard_total * 1024 * 1024 * 1024 / (_nprocs * 47008) ))
fi
[[ -z "$_md_easy_total" ]] || _md_easy_n=$(( _md_easy_total / _nprocs ))
[[ -z "$_md_hard_total" ]] || _md_hard_n=$(( _md_hard_total / _nprocs ))

_run_id="${SLURM_JOB_ID:-${PBS_JOBID:-$$}}"

mkdir -p "$_datadir_root" || { _io500_die "cannot create $_datadir_root"; return 1; }
# Only inside a Slurm job: without Slurm, folders are named after process IDs
[[ -z "$SLURM_JOB_ID" ]] || "$(dirname "${BASH_SOURCE[0]}")/clean_datadir.sh" --quiet "$_datadir_root" | sed 's/^/[setup_run] /'

# Free space: what the data caps allow ior-easy and ior-hard to write must fit in both the file system and
# the user quota of DIR. The caps are upper bounds of the IOR data, and all of it stays until the end of the
# run; the mdtest files are not counted. Without caps (the full configuration) it is only printed.
_free_gib=$(df -P -BG "$_datadir_root" 2>/dev/null | awk 'NR == 2 { sub("G", "", $4); print $4 }')
_device=$(df -P "$_datadir_root" 2>/dev/null | awk 'NR == 2 { print $1 }')
if command -v quota >/dev/null 2>&1; then
  # quota -w prints one line per file system: name, KiB used, soft limit, hard limit, ...
  _quota_free_gib=$(quota -w 2>/dev/null | awk -v dev="$_device" \
    '$1 == dev { gsub(/\*/, "", $2); if ($3 > 0) print int(($3 - $2) / 1048576) }')
  [[ -n "$_quota_free_gib" && ( -z "$_free_gib" || "$_quota_free_gib" -lt "$_free_gib" ) ]] && _free_gib="$_quota_free_gib"
fi
_need_gib=$(( ${_ior_easy_total:-0} + ${_ior_hard_total:-0} ))
echo "[setup_run] free space: ${_free_gib:-unknown} GiB in $_datadir_root (quota included); data caps need ${_need_gib} GiB"
if [[ "$_need_gib" -gt 0 && -n "$_free_gib" && "$_free_gib" -lt "$_need_gib" ]]; then
  _io500_die "not enough space in $_datadir_root for the data caps"; return 1
fi

# Data lives on the file system under test; results live inside the SbatchMan job folder,
# so `sbatchman archive/fetch` and the parser find them without extra bookkeeping.
_datadir="$_datadir_root/io500_${SBATCHMAN_JOB_TAG}_${_run_id}"
mkdir "$_datadir" || { _io500_die "cannot create $_datadir"; return 1; }
export IO500_NPROCS="$_nprocs"
export IO500_DATADIR="$_datadir"
export IO500_RESDIR="$SBATCHMAN_JOB_DIR/io500-results"
export IO500_INI="$SBATCHMAN_JOB_DIR/io500.ini"

mkdir -p "$IO500_RESDIR" || { _io500_die "cannot create $IO500_RESDIR"; return 1; }

# ---------------------------------------------------------------------------
# Optional file-system tuning. The IO500 rules allow tuning the four top-level
# phase directories (striping, DoM, ...) but not pre-creating anything below them.
# ---------------------------------------------------------------------------
case "$_fs_tuning" in
  none) ;;
  nfs)
    # NFS clients cache whole pages, so the unaligned records of ior-hard, written from several
    # nodes, overwrite each other and read back wrong. Direct I/O sends each record as it is.
    # The random read also bypasses the cache, so no rank finishes early and forces the others
    # (stoneWallingWearOut) to read the whole data set in 4 KiB pieces.
    _ior_hard_api="POSIX --posix.odirect"
    _rnd4k_api="POSIX --posix.odirect"
    ;;
  lustre)
    if command -v lfs >/dev/null 2>&1; then
      mkdir -p "$IO500_DATADIR"/{ior-easy,ior-hard,mdtest-easy,mdtest-hard}
      lfs setstripe -c 1 "$IO500_DATADIR/ior-easy" || true
      _osts=$(lfs df "$IO500_DATADIR" 2>/dev/null | grep -c OST)
      # Wide (or over-) striping helps the single shared file of ior-hard
      lfs setstripe -C $((_osts * 4)) "$IO500_DATADIR/ior-hard" 2>/dev/null \
        || lfs setstripe -c -1 "$IO500_DATADIR/ior-hard" || true
      # Data-on-MDT for the small mdtest files, when supported
      lfs setstripe -E 64k -L mdt "$IO500_DATADIR/mdtest-easy" 2>/dev/null || true
      lfs setstripe -E 64k -L mdt "$IO500_DATADIR/mdtest-hard" 2>/dev/null || true
      echo "[setup_run] Lustre tuning applied ($_osts OSTs)"
    else
      echo "[setup_run] WARNING: --fs-tuning lustre requested but 'lfs' not found; skipping"
    fi
    ;;
  *) _io500_die "unknown --fs-tuning '$_fs_tuning'"; return 1 ;;
esac

# ---------------------------------------------------------------------------
# Write the .ini (only keys we actually set; everything else keeps IO500 defaults)
# ---------------------------------------------------------------------------
_kv() { [[ -n "$2" ]] && echo "$1 = $2"; return 0; }
{
  echo "[global]"
  echo "datadir = $IO500_DATADIR"
  echo "resultdir = $IO500_RESDIR"
  echo "timestamp-datadir = FALSE"
  echo "timestamp-resultdir = FALSE"
  echo "api = $_api"
  _kv "drop-caches" "$_drop_caches"
  _kv "io-buffers-on-gpu" "$_gpu_buffers"
  echo "verbosity = $_verbosity"
  echo
  echo "[debug]"
  echo "stonewall-time = $_stonewall"
  echo
  echo "[ior-easy]"
  _kv "transferSize" "$_ior_easy_ts"
  _kv "blockSize" "$_ior_easy_bs"
  echo
  echo "[mdtest-easy]"
  _kv "n" "$_md_easy_n"
  echo
  echo "[ior-hard]"
  _kv "segmentCount" "$_ior_hard_seg"
  _kv "API" "$_ior_hard_api"
  echo
  echo "[mdtest-hard]"
  _kv "n" "$_md_hard_n"
  echo
  echo "[find]"
  _kv "nproc" "$_find_nproc"
  echo
  echo "[ior-rnd4K-easy-read]"
  _kv "API" "$_rnd4k_api"
} > "$IO500_INI"

# Context lines picked up by parser.py
echo "[setup_run] nprocs: $IO500_NPROCS"
echo "[setup_run] nodelist: ${SLURM_JOB_NODELIST:-$(hostname)}"
echo "[setup_run] datadir: $IO500_DATADIR"
echo "[setup_run] ini: $IO500_INI"
if [[ "$_stonewall" != "300" ]]; then
  echo "[setup_run] NOTE: stonewall=$_stonewall s -> IO500 will flag this run [INVALID] (fine for testing)"
fi

unset _datadir _free_gib _device _quota_free_gib _need_gib
unset _datadir_root _nprocs _stonewall _api _fs_tuning _ior_easy_bs _ior_easy_ts _ior_hard_seg \
      _md_easy_n _md_hard_n _find_nproc _ior_hard_api _rnd4k_api _ior_easy_total _ior_hard_total _ior_easy_mib _md_easy_total _md_hard_total _drop_caches _gpu_buffers _verbosity _run_id _osts
return 0 2>/dev/null || exit 0
