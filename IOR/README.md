# IOR micro-baseline

[IOR](https://github.com/hpc/ior) measures parallel I/O through a chosen API. Here it runs the POSIX,
MPI-IO, HDF5 and PnetCDF (`NCMPI`) backends at the transfer sizes of the Zarr and NetCDF benchmarks in `../IOBench-MPI/` and `../IOBench-Dask/`.
It bridges IO500's generic POSIX numbers and those application results.

## Files

| File | Purpose |
|---|---|
| `compile.sh` | builds IOR with all backends, at the commit pinned by IO500 `io500-sc26_v4`, with the patch below |
| `patches/ncmpi_read_fixes.patch` | fixes two bugs in IOR's PnetCDF backend; the other backends are unchanged |
| `configs.yaml` | SbatchMan configs per cluster (`leonardo`, `disi`, `local`) |
| `jobs_smoke.yaml` | every valid API and layout, 1 node, 16 MiB per rank |
| `jobs.yaml` | the sweep: API, layout, collective I/O, transfer size, nodes |
| `parser.py` | `parse(job)` for `sbatchman visualize`: table `ior` |
| `parse_results.py` | offline export to `results/ior_<cluster>.csv` and parquet, with the count of rows with `valid = 0` |
| `plots.json` | presets for `sbatchman visualize`, one panel per cluster (see [Visualization](#visualization)) |

`compile.sh` needs `HDF5_DIR` and `PNETCDF_DIR` (set by `../IO500/env_disi.sh` on DISI). It also reads
`IOR_COMMIT` (default: the commit IO500 pins) and `NPROC` (parallel make jobs).

## Usage

```bash
cd IOR

# 1. Build
source ../IO500/env_disi.sh              # DISI
./compile.sh

# 2. SbatchMan project
sbatchman init
sbatchman set-cluster-name disi          # or: leonardo, local
sbatchman configure -f configs.yaml

# 3. Smoke test, then the sweep
sbatchman launch -f jobs_smoke.yaml
sbatchman launch -f jobs.yaml --dry-run
sbatchman launch -f jobs.yaml

# 4. Results
sbatchman visualize
python parse_results.py                  # CSV and parquet in results/; --archived, --cluster NAME
```

The `check` step marks a job `CHECK_FAIL` when `ior.json` has no read result or when IOR reported a data error
(`Incorrect data on read`, from `-R`). IOR's exit code is not used, because it is the error count modulo 256.

## What is run

| Layout | I/O mode | APIs |
|---|---|---|
| file per process (`fpp`) | independent | POSIX, MPIIO, HDF5 |
| one shared file (`shared`) | independent | POSIX, MPIIO, HDF5, NCMPI |
| one shared file (`shared`) | collective | MPIIO, HDF5, NCMPI |

IOR has no file-per-process mode for PnetCDF, and collective I/O needs a shared file.

Each job writes and reads `bs` of data per rank, three times. Reads are shifted to another node (`-C`) to
avoid the page cache, data is synced at close (`-e`), and every value read is checked (`-R`).

## The `ior` table

`parser.py` takes these fields from the `summary` list of `ior.json`, one row per job and operation:

| Column | JSON field |
|---|---|
| `operation` | `operation` (`write` or `read`) |
| `num_tasks`, `tasks_per_node` | `numTasks`, `tasksPerNode` |
| `transfer_bytes`, `block_bytes` | `transferSize`, `blockSize` |
| `repetitions` | `completedRepetitions` |
| `bw_mean_mib_s`, `bw_min_mib_s`, `bw_max_mib_s`, `bw_std_mib_s` | `bwMeanMIB`, `bwMinMIB`, `bwMaxMIB`, `bwStdMIB` |
| `ops_mean_per_s` | `OPsMean` |
| `mean_time_s` | `MeanTime` |

It adds the job variables (`api`, `layout`, `coll`, `ts`, `bs`, `fs`, `nodes`, `ppn`) and these columns:

| Column | Meaning |
|---|---|
| `system` | cluster name |
| `experiment` | `node_scaling`, or `smoke` for the jobs of `jobs_smoke.yaml` |
| `campaign` | the SbatchMan archive that holds the job, or `active` |
| `job_key`, `queued_at` | the job's identity (cluster, config, tag and commands) and its submission time |
| `access` | `file per rank`, `shared, independent` or `shared, collective` |
| `library` | `POSIX`, `MPI-IO`, `HDF5` or `PnetCDF` (IOR's `NCMPI`) |
| `transfer_mib` | transfer size in MiB |
| `bw_mean_gib_s`, `bw_min_gib_s`, `bw_max_gib_s` | the bandwidth columns in GiB/s |
| `data_errors` | `Incorrect data on read` warnings in the job's output |
| `valid` | 1 when the job completed with no data error |

## Visualization

`sbatchman visualize` builds the table from every job of the project, active and archived, and opens
the tabs of `plots.json` at <http://127.0.0.1:8765>:

| Tab | Shows |
|---|---|
| Write bandwidth: node scaling | write GiB/s against nodes; one panel per transfer size and access mode, one line per library |
| Read bandwidth: node scaling | the same for reads |
| Transfer size, largest node count | GiB/s against transfer size, at each cluster's largest node count |
| Smoke test | the bandwidth of the smoke jobs, to check that every library works |

Each point is IOR's mean over the repetitions of a job (`-i 3`), with bars from the slowest to the
fastest repetition. The presets hold no cluster or file-system name:
- **Panels:** one per cluster and file system.
- **Runs used:** only `valid = 1` runs, selected by `experiment`.
- **Re-runs:** a job that ran again with the same `job_key` counts once, with its latest run. This is
  what keeps the PnetCDF runs from before the patch, which were archived and run again, out of the plots.

The IO500 README describes how to show several clusters together.

## Full and limited configurations

The YAML files hold two configurations. `sbatchman set-cluster-name <name>` selects one, and no script
has to be edited to change cluster.

| | FULL: the `default` values, used by `leonardo` | LIMITED: the `disi` values |
|---|---|---|
| Nodes × ranks per node | 1, 2, 4, 8, 16 nodes × 16 | 1 and 2 nodes × 4, because a job gets 8 CPUs |
| File system | a parallel file system, shared-file directory striped on Lustre | `/home` (NFS), the only shared one |
| MPI-IO layer | the default of the MPI library | ROMIO, 7 times faster than OMPIO on NFS |
| Nodes | exclusive | shared with other users |
| Jobs in the sweep | 150 | 60 |

The header of `jobs.yaml` lists the requirements of the sweep next to the settings that meet them.
`partition` and `fs` have no default, so a cluster without its own values stops with a clear message.

## DISI notes

- IOR is built against the Spack stack from `../IO500/env_disi.sh`, and MPI programs start with `srun --mpi=pmix`.
- A job without GPUs gets at most 8 CPUs in total, so the sweep uses 1 and 2 nodes with 4 ranks each.
- The sweep runs on `/home`, the only file system shared by all nodes. It is NFS, which has two consequences:
  - The MPI-IO layer is set to ROMIO (`OMPI_MCA_io=romio321`): for shared-file writes it reached 80 MiB/s,
    against 11 MiB/s for the default OMPIO.
  - Writes that are not page-aligned can return incorrect data when they come from several nodes. `-R` makes
    IOR print `WARNING: Incorrect data on read` in `stdout.log`. IOR's exit code is its error total cut to
    8 bits, so a job with errors used to end `COMPLETED`. Now `check` marks such a job `CHECK_FAIL`;
    `parser.py` counts the warnings in `data_errors`, and the presets leave such jobs out.
