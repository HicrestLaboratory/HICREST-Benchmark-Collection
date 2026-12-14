# IO500

[IO500](https://io500.org) is the community benchmark for HPC storage. One run executes a
fixed sequence of IOR, mdtest and parallel-find phases against a shared file system and reports
a bandwidth score (GiB/s), a metadata score (kIOPS) and their geometric mean.

In this collection it is the **storage baseline** for the data-analytics I/O benchmarks
(Dask / MPI with Zarr and NetCDF): it tells us the best-case and worst-case I/O the file
system and the interconnect can deliver, so that application I/O can be expressed as a
fraction of that envelope.

| Phase | Tool | Pattern | Score group |
|---|---|---|---|
| ior-easy-write / -read | IOR | file per process, 2 MiB sequential transfers | BW |
| ior-hard-write / -read | IOR | one shared file, 47,008-byte interleaved records | BW |
| mdtest-easy-write / -stat / -delete | mdtest | empty files, one directory per rank | MD |
| mdtest-hard-write / -stat / -read / -delete | mdtest | 3,901-byte files in one shared directory | MD |
| find | pfind | parallel namespace search over the created files | MD |
| extended mode only: find-easy, find-hard, mdworkbench-*, ior-rnd4K-easy-read | | | counted in the extended score (rnd4K not scored) |

`score = sqrt( geomean(BW phases) x geomean(MD phases) )`. Write phases must run for at least
300 s (stonewall) for a run to be valid.

## Files

| File | Purpose |
|---|---|
| `compile.sh` | clones IO500 at a pinned release tag and runs its `prepare.sh` |
| `env_disi.sh` | activates the DISI software stack; source it before building |
| `spack_disi.yaml` | Spack definition of the DISI software stack |
| `check_spack_disi.sh` | read-only status of that build: running, stopped or complete |
| `check_run.sh` | read-only progress of an IO500 job: phases finished, scores, invalid reasons |
| `configs.yaml` | SbatchMan configs per cluster (`leonardo`, `disi`, `local`) |
| `jobs_smoke.yaml` | short functional test (10 s stonewall, small sizes, extended mode) |
| `jobs.yaml` | measurement campaign: node scaling + ranks-per-node sweep (300 s stonewall) |
| `setup_run.sh` | sourced in `preprocess`: cleanup of earlier jobs' folders, free-space check, unique data dir, Lustre tuning, `.ini` generation |
| `clean_datadir.sh` | removes the data folders of jobs that are no longer running; used by the `setup_run.sh` scripts of IO500, `IOBench-MPI` and `IOBench-Dask`, and by hand at the end of a campaign |
| `parser.py` | `parse(job)` for `sbatchman visualize` (tables `io500`, `io500_phases`, `io500_ranks`) |
| `parse_results.py` | offline export to `results/*.csv` and collection-style parquet, with the count of invalid runs; `--help` lists its options |
| `plots.json` | presets for `sbatchman visualize`, one panel per cluster (see [Visualization](#visualization)) |
| `requirements_dask.txt` | Python packages for the Dask benchmark environment |
| `check_parallel_netcdf.c` | checks parallel netCDF-4 and PnetCDF on 2 nodes |
| `check_python_stack.py` | checks Dask + xarray with Zarr and NetCDF |

## Usage

```bash
cd IO500

# 1. Build (login node: prepare.sh needs internet)
source env_disi.sh                                     # DISI
ml gcc/12.2.0 openmpi/4.1.6--gcc--12.2.0-cuda-12.2     # Leonardo example
./compile.sh

# 2. SbatchMan project
sbatchman init
sbatchman set-cluster-name leonardo      # or: disi, local
#    -> edit CHANGE_ME placeholders in configs.yaml / jobs*.yaml first
sbatchman configure -f configs.yaml

# 3. Smoke test, then the real campaign
sbatchman launch -f jobs_smoke.yaml
sbatchman launch -f jobs.yaml --dry-run
sbatchman launch -f jobs.yaml
sbatchman status

# 4. Results
sbatchman visualize                       # interactive, uses parser.py + plots.json
python parse_results.py                   # or export CSV/parquet to results/
```

Each job keeps its IO500 output in `SbatchMan/experiments/<cluster>/<config>/<tag>/<ts>/io500-results/`
(`result.txt`, `result_summary.txt`, per-phase per-rank CSVs). The `check` step marks a job
`CHECK_FAIL` if IO500 never printed its final score. `parse_results.py` keeps invalid runs in the export
(`valid = 0`) and prints how many there are.

**Safety checks in `setup_run.sh`.** A plain `sbatchman launch -f jobs.yaml` needs no extra script:
- It first runs `clean_datadir.sh` on the data root: folders named `io500_*_<job id>` whose job is no longer
  running (time limit, `scancel`, node failure) are removed. It removes nothing when `squeue` fails, or when its list
  lacks the job that runs the script, which shows the list is incomplete.
- With data caps (`fs_caps`), it refuses to start when the free space of the data root, or the user quota there
  (`quota -w`), is smaller than the IOR data the caps allow; all of it stays until the end of the run.
- `IO500_DATADIR` is exported only once the job's own folder exists, so the delete guard in `postprocess` can match
  that folder only, never the data root. The guard text in `jobs.yaml` is unchanged, so SbatchMan still recognises
  the finished campaign; `jobs_smoke.yaml` also tests the folder's name against the job ID.

`/scratch` is local to each node, so at the end of a campaign clean it on every node:

```bash
srun -p short -N3 --ntasks-per-node=1 -c1 --gres=gpu:0 -t 00:10:00 ./clean_datadir.sh /scratch/$USER/io500_datafiles
```

## What to edit

- `configs.yaml`: account, partition, modules, wall time.
- `jobs*.yaml`:
  - `fs` + `datadir_root`: which file system is measured (`$SCRATCH`, `$FAST`, ...).
    It must be shared by all client nodes.
  - `fs_tuning`: `lustre` applies the allowed top-level striping / DoM settings; `nfs` gives `ior-hard`
    direct I/O; `none` leaves defaults.
  - `launcher`: `mpirun -np $IO500_NPROCS` by default; `srun --mpi=pmix -n $IO500_NPROCS` on DISI.
  - `nodes`, `ppn`, `mode` (`standard` | `extended`), `stonewall` (300 = valid).
- Extra `setup_run.sh` flags, added to `preprocess` or `fs_caps` in `jobs*.yaml`. The header of
  `setup_run.sh` describes every one, with its default:

  | Flag | Effect |
  |---|---|
  | `--api MPIIO` | IOR phases through MPI-IO instead of POSIX, closer to parallel NetCDF and HDF5 |
  | `--ior-easy-total-gib N`, `--ior-hard-total-gib N` | cap the data of all ranks together, in GiB |
  | `--md-easy-total N`, `--md-hard-total N` | cap the files of all ranks together |
  | `--ior-easy-bs`, `--ior-hard-seg`, `--md-easy-n`, `--md-hard-n` | the same sizes per rank, for tests |
  | `--gpu-buffers TRUE` | I/O buffers in GPU memory; build with `IOR_EXTRA_CONFIGURE_FLAGS="--with-cuda"` |
  | `--drop-caches TRUE` | drop the page cache between phases; needs passwordless sudo |

  A phase that reaches its cap before the stonewall makes the run invalid.
- `compile.sh` reads `IO500_TAG` (release, default `io500-sc26_v4`) and `IOR_EXTRA_CONFIGURE_FLAGS`.

To add a cluster: add a section to `configs.yaml` with its scheduler, partition, account and MPI module,
then add `per_cluster` values and a `datadir_root` entry for its parallel file system in `jobs*.yaml`.

## Full and limited configurations

The YAML files hold two configurations. `sbatchman set-cluster-name <name>` selects one, and no script
has to be edited to change cluster.

| | FULL: the `default` values, used by `leonardo` | LIMITED: the `disi` values |
|---|---|---|
| Purpose | runs that meet the IO500 submission rules | valid runs on a small cluster, to characterize it |
| Client nodes | 1, 2, 4, 8, 10, 16; the 10-node point is the one a list accepts (rule 14) | 1 and 2; the cluster has 3 |
| Ranks per node | 16; sweep of 4, 16 and 32 on 4 nodes | 4; sweep of 1 to 8 on 1 node, because a job gets 8 CPUs |
| Stonewall | 300 s (rule 4) | 300 s |
| Data limits | none: write phases run until the stonewall | `fs_caps`, to fit the quota and the shared local disk |
| Tuning | Lustre striping of the 4 phase directories (rule 15) | direct I/O for `ior-hard` on NFS |
| Nodes | exclusive | shared with other users |
| Can enter an IO500 list | the 10-node point, with the system description | no |

The header of `jobs.yaml` lists each rule of the [submission rules](https://io500.org/rules/submission)
(version 2.0) next to the setting that meets it, and each DISI limit next to the setting it causes.
`partition` and `fs` have no default, so a cluster without its own values stops with a clear message.

## Visualization

`sbatchman visualize` runs `parser.py` over every job of the project, active and archived, writes
`SbatchMan/data.sqlite` and opens the tabs of `plots.json` at <http://127.0.0.1:8765>. From a
workstation, open a tunnel first: `ssh -L 8765:127.0.0.1:8765 <user>@<login node>`.

| Tab | Shows |
|---|---|
| Score: node scaling | bandwidth score, metadata score and total score against client nodes |
| Score: ranks per node | the same three against ranks per node |
| Bandwidth phases: node scaling, ranks per node | the four IOR phases, one panel each |
| Metadata phases: node scaling, ranks per node | the seven mdtest phases and find, one panel each |
| Per-rank write throughput | MiB/s of each rank in `ior-easy-write` and `ior-hard-write`: slow ranks or nodes |

The presets contain no cluster name or file-system name, so they work for DISI, Leonardo or any
other cluster:

- **One panel per cluster and file system.** Each tab is a data-driven grid over `system` and `fs`.
  Results of several clusters in one project appear side by side, with the same lines and colors.
- **Rows chosen by the parser's columns.** `experiment` comes from the second word of the job tag
  (`nodes` or `ppn`), and only `valid = 1` runs are used. Smoke tests and invalid runs stay out.
- **A job that ran again counts once.** Two jobs with the same `job_key` (cluster, config, tag and
  commands) are the same job, and only the run with the latest `queued_at` is kept.
- **Points are medians.** Each point is the median over the repetitions, with bars from the minimum
  to the maximum.
- **One line per campaign.** `campaign` is the SbatchMan archive that holds the jobs, or `active`
  for jobs not archived. On DISI, `io500_disi_20261109` is the campaign of the reports and `active`
  holds the four repeats of 2026-11-11.

To show several clusters together, put their job folders in one project: copy
`SbatchMan/experiments/<cluster>/` from the other cluster into this project's `SbatchMan/experiments/`,
or configure `sbatchman remotes-config` and use `sbatchman fetch`. A tab supports at most 36 panels,
which is enough for two clusters with one file system each.

## DISI cluster constraints

- The EasyBuild modules (GCC, OpenMPI, HDF5, Python) crash with `Illegal instruction` on `gpu[00-02]`, so
  `spack_disi.yaml` builds the stack, including MPI, with the system GCC. Build it once with
  `spack env create iobench spack_disi.yaml`, `spack env activate iobench` and `spack install`.
  `env_disi.sh` and `check_spack_disi.sh` look for Spack in `$SPACK_ROOT`, or in `$HOME/spack` when that
  variable is not set.
- The Slurm `job_submit` filter rejects jobs that do not set `--nodes`, a task count (`--ntasks` or
  `--ntasks-per-node`), `--cpus-per-task` and `--gres=gpu:N`. SbatchMan turns `gpus: 0` into `--gres=gpu:0`.
- A job without GPUs gets **at most 8 CPUs in total**, so `nodes x ppn` must stay at or below 8.
- The `short`, `medium` and `long` partitions share 3 nodes, with limits of 15 min, 2 h and 2 days.
- `/home` is NFSv3, shared by all nodes, with a 300 GB quota. `/scratch` is local to each node, so it
  only suits 1-node runs. `/data` is not writable.
- There is no passwordless sudo, so `drop-caches` is unavailable.
- The `mpirun` of the Spack Open MPI refuses to run, so DISI jobs start with `srun --mpi=pmix`.
- On `/home`, which is NFS, `ior-hard` through the client cache returns incorrect data from 2 or more
  nodes: clients write whole pages, so unaligned records from different nodes overwrite each other.
  `--fs-tuning nfs` avoids this by giving `ior-hard` and `ior-rnd4K-easy-read` direct I/O
  (`API = POSIX --posix.odirect`). With it, a 2-node, 300 s run on `/home` is valid. In `jobs.yaml`, node
  scaling uses `/home` and the 1-node sweep `/scratch`.
- `/home` sits behind one file server with a 10 Gbit connection shared by all users, so a run there takes
  over an hour of its bandwidth. `fs_caps` in `jobs.yaml` keeps each run within the quota.

## Short characterization runs

A stonewall below 300 s with per-rank data caps fits in `short` and stays small on NFS. IO500 flags these
runs `[INVALID]`, but they are useful for characterization. The caps used so far, as `setup_run.sh` flags:

```
--stonewall 30 --ior-easy-bs 1g --ior-hard-seg 10000 --md-easy-n 10000 --md-hard-n 10000
```

## Things that bite

- **Capacity**: write phases run for >= 300 s, so the data written grows with bandwidth. `ior-easy` can
  write far more than rate x 300 s, because every rank catches up with the fastest one (one uncapped
  2-node run filled a 300 GB quota). Check quotas before large runs and set `fs_caps` in `jobs.yaml`.
- **Client caching**: with 1 node, read/stat phases can be served from the page cache and look
  too fast. Use >= 2 nodes for meaningful read numbers, or enable `drop-caches` if allowed.
- **Validity**: IO500 marks a run `[INVALID]` for any stonewall below 300 s or a write phase that
  finishes before the stonewall (increase sizes). Invalid runs are still parsed (`valid = 0`).
- **Comparability**: only compare runs built from the same IO500 tag (`io500_version` column).
- **10-node point**: `nodes: 10` mirrors the IO500 "10 Client Node" list. Ranked submissions
  additionally need the official submission process and system description.
- **Rank placement**: `io500_ranks.node_index` assumes block placement (`rank // ppn`).
- **Tags**: the presets read the experiment from the second word of the tag. A new experiment needs
  its own word there and its own entry in `EXPERIMENTS` in `parser.py`.
