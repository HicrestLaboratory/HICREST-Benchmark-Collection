# I/O benchmark: Dask track

Measures how fast Dask writes and reads a climate-like array in NetCDF and Zarr through xarray, as one file or
store and as many, on one or many nodes. It reports how much of the time goes to Dask itself rather than to I/O.
The MPI-C track, with the same dataset and generator, is in `../IOBench-MPI/`.

## Files

| File | Purpose |
|---|---|
| `dask_io_bench.py` | the benchmark |
| `compile.sh` | creates the Python environment from `../IO500/requirements_dask.txt` |
| `configs.yaml` | SbatchMan configs per cluster; `ppn` is workers per node |
| `setup_run.sh` | sourced in `preprocess`: data directory, cleanup of earlier jobs' folders, starts and stops the Dask cluster |
| `jobs_smoke.yaml` | every format and layout, smallest size, all operations |
| `jobs_pilot.yaml` | every cell and scaling point at 3.95 GiB, one full-size job per cell at two points, and the scheduler-CPU test |
| `jobs.yaml` | the core matrix |
| `jobs_optional.yaml` | the optional set: partial reads, chunk sizes, weak scaling, zstd |
| `parser.py` | `parse(job)` for `sbatchman visualize`: table `dask_io` |
| `parse_results.py` | CSV and parquet export |
| `plots.json` | plot presets |

## Usage

```bash
cd IOBench-Dask
./compile.sh
sbatchman init
sbatchman set-cluster-name disi     # or: leonardo, local
sbatchman configure -f configs.yaml
sbatchman launch -f jobs_smoke.yaml
sbatchman launch -f jobs_pilot.yaml
sbatchman launch -f jobs.yaml --dry-run
sbatchman launch -f jobs.yaml
sbatchman launch -f jobs_optional.yaml -t "dask_partial*"   # the optional set, one experiment at a time
sbatchman visualize
python parse_results.py
```

Run by hand, without SbatchMan, a `LocalCluster` is started:

```bash
python dask_io_bench.py --format zarr --layout single --op write --path /scratch/$USER/test \
    --shape 64,4,90,180 --chunk 8,4,90,180 --workers 4 --verify
```

## Options

`python dask_io_bench.py --help` prints the same reference.

| Option | Meaning | Default |
|---|---|---|
| `--format netcdf\|zarr` | NetCDF-4 files written by xarray, or Zarr version 3 stores | required |
| `--engine netcdf4\|h5netcdf` | library xarray uses for NetCDF | `netcdf4` |
| `--layout single\|multi` | one file or store, or one per group of time steps (`--groups`); a single NetCDF file is written through a lock, one worker at a time | required |
| `--op write\|evict\|read\|read-ts\|read-slice` | create the dataset; drop it from the page cache of every node with a worker; read all of it; read one point of every time step; read one whole time step | required |
| `--shape T,L,Y,X` | size of the array | required |
| `--chunk T,L,Y,X` | chunk shape, which is also the Dask block shape; no larger than the array | required |
| `--compress none\|zstd` | no compression, or zstd level 1 | `none` |
| `--data hash\|smooth` | a generator whose data does not compress, or a compressible one for the zstd cell | `hash` |
| `--path DIR` | directory on the file system under test; repetition *i* uses `DIR/rep<i>`, which must not exist for a write | required |
| `--workers N` | Dask workers in total; the run waits up to 300 s for all of them. If a worker is then lost, restarted or extra, it stops with exit status 3 and prints no result line for the repetition that was running | required |
| `--threads N` | threads per worker, for the `LocalCluster` and the output; with `--scheduler-file` the workers use `setup_run.sh --threads` | `1` |
| `--memory-limit SIZE` | memory limit per worker of the `LocalCluster`; with `--scheduler-file` it comes from `setup_run.sh --memory-limit` | `8GiB` |
| `--nodes N` | number of nodes, for the output | `$SLURM_NNODES`, else 1 |
| `--groups N` | time groups of the multi layout | one per worker |
| `--scheduler-file FILE` | connect to a running scheduler; without it a `LocalCluster` starts on this node | |
| `--report-dir DIR` | save Dask's performance report of each repetition as HTML; needs `bokeh`; writing it is not timed | |
| `--memstore-overhead` | also run the graph against an in-memory Zarr store (`t_memstore`); it holds the whole dataset in worker memory, so only for small datasets | off |
| `--reps N` | repetitions, each in its own directory | `1` |
| `--verify` | after the timed part, compare every value with the generator; exit status 1 on a wrong value | off |

`compile.sh` reads `IOBENCH_VENV` (where to create the environment, default `$HOME/venvs/iobench`; the jobs
activate the same path) and `PYTHON` (interpreter for a new environment, default `python3` from `PATH`). The
pinned packages need Python 3.12 or newer. On DISI the system `python3` is 3.9, so pass another interpreter there,
for example `PYTHON=$HOME/.venv/bin/python ./compile.sh`.

## Timing

The I/O time is defined as in the MPI track, so that the two tracks can be compared:

1. **Warm-up** (`t_warmup`, untimed, once per job). Every worker imports the libraries and writes and reads one chunk
   in the format of the job; then one small graph runs. Without it, the first write of a job carried about 3.5 s
   of start-up.
2. **Scheduling only** (`t_sched`). As many tasks as there are chunks, each returning one number. This is the Dask
   overhead of every operation and format; `overhead_share` = `t_sched / t_compute`.
3. **Generation only** (`t_generate`, writes). The dataset generated and reduced to one number, as a cross-check.
4. **The timed run** (`t_compute`, wall time). A worker plugin adds up, per worker, the time its tasks spend
   executing and the part spent generating data. Per worker, I/O time = task time − generation time; `t_io_max`,
   `t_io_median` and `t_io_min` are taken over the workers, and `imbalance` = max / median. Waiting for a lock counts
   as I/O, as the MPI track counts waiting inside a collective call. It is exact with 1 thread per worker.
5. **Sync** (`t_sync`, writes). The workers close xarray's files, then every file is synced with `fsync`, in
   parallel: the workers of each node share all the files, so each node writes back its own data.

**The headline rate is `bandwidth_e2e_gib_s`** = bytes / (`t_compute` + `t_sync`): the wall time the client sees,
data generation included. The project decided this on 2026-11-14.

`bandwidth_gib_s` = bytes / (`t_io_max` + `t_sync`) stays in the output as a diagnostic of the time spent inside the
write and read calls. It is not a storage rate. While the workers generate the next chunks, the kernel writes the
earlier data back, and that time is in neither `t_io_max` nor `t_sync`. Example: with 32 workers a Zarr store
reported 11.35 GiB/s with a final sync of 0.07 s, while the same cell at 16 workers gave 2.97 GiB/s with a sync of
0.90 s.

**Cold reads.** `--op evict` writes back and drops (`posix_fadvise DONTNEED`) every file of the dataset on every node
with a worker, and reports how much was cached before and after (`cache_before`, `cache_after`, from `mincore`).
Each read reports `cache_resident`, the share still cached when its timed part starts. Opening a NetCDF file with
the `netcdf4` engine brings back a few MiB through the device's readahead, which is the whole of a smoke-test file;
at the campaign size it is below 0.1 %.

## Output

One line per repetition, `[DASK_IO_BENCH] {json}`:

| Field | Meaning |
|---|---|
| `format`, `engine`, `layout`, `op`, `rep`, `nodes`, `workers`, `threads_per_worker`, `shape`, `chunk`, `compress`, `data` | the run |
| `bytes`, `stored_bytes`, `files_created` | bytes written or read; write: total size of the files, and their number |
| `n_tasks` | tasks in the graph of the timed run |
| `t_warmup`, `t_graph`, `t_sched`, `t_generate`, `t_compute`, `t_io_max`, `t_io_median`, `t_io_min`, `t_sync` | seconds, see Timing |
| `t_memstore` | with `--memstore-overhead`, seconds against an in-memory store |
| `bandwidth_e2e_gib_s`, `bandwidth_gib_s` | GiB/s: the headline rate, and the diagnostic of the time inside the write and read calls; see Timing |
| `cache_resident` | read: share of the dataset in the page cache when the timed part starts |
| `verified`, `bad_values` | with `--verify`: true when every value matched, and the count of wrong values |
| `versions` | dask, distributed, xarray, zarr, netCDF4, h5netcdf |
| `files`, `cache_before`, `cache_after`, `t_evict` | evict lines only |

`parser.py` adds the job variables, `overhead_share` (`t_sched / t_compute`), `imbalance` (`t_io_max / t_io_median`),
the versions as `version_<name>`, and these columns: `system` (cluster name), `experiment` (from the second word of
the tag: `ppn_sweep`, `node_scaling`, `pilot`, `smoke`, or for the optional set `partial_reads`, `chunk_size`,
`weak_scaling`, `compression`), `campaign` (the SbatchMan archive that holds the job, or `active`), `job_key` and
`queued_at` (the job's identity and submission time), and `valid` (1 when the job completed and no value read back
was wrong). The bandwidth columns are empty for `read-ts` and `read-slice`, which read too little for a rate, and
for `evict`. A malformed result line is skipped with a warning.

## Visualization

`sbatchman visualize` builds the table `dask_io` from every job of the project, active and archived, and opens
the tabs of `plots.json` at <http://127.0.0.1:8765>:

| Tab | Shows |
|---|---|
| End-to-end rate: workers per node | write and read GiB/s, end to end (`bandwidth_e2e_gib_s`, the headline rate), against workers on one node |
| End-to-end rate: node scaling | the same against nodes |
| I/O-phase rate (diagnostic): workers per node | `bandwidth_gib_s`, the time inside the write and read calls only; not a storage rate (section Timing) |
| Write time per step: node scaling | seconds of building the graph (`t_graph`), writing on the busiest worker (`t_io_max`), the timed run's wall time (`t_compute`), closing and syncing (`t_sync`), and scheduling alone (`t_sched`) |
| Imbalance: node scaling | busiest worker's I/O time over the median worker's |
| Dask overhead: workers per node | `overhead_share` against workers on one node |
| Optional set: write, end-to-end rate; Optional set: read, end-to-end rate | end-to-end GiB/s of each variant of the optional set, one panel per experiment |
| Optional set: partial reads | seconds of `read-ts` and `read-slice` |
| Smoke test: end-to-end rate | end-to-end write and read GiB/s of the smoke jobs, per format and layout |

Lines are colored by format and dashed for the single layout. The presets hold no cluster or file-system name:
- **Panels:** one per cluster and file system.
- **Runs used:** only `valid = 1` rows of the experiment named in the tab.
- **Re-runs:** a job that ran again with the same `job_key` counts once, with its latest run.
- **Points:** each point is the median over the repetitions, with bars from the minimum to the maximum.

Until the campaign has run, the campaign tabs answer "Panel 1 query returned no rows to group"; the Smoke test
tab works as soon as the smoke jobs have run. The IO500 README describes how to show several clusters together.

## Full and limited configurations

The YAML files hold two configurations. `sbatchman set-cluster-name <name>` selects one. Every option of
`setup_run.sh` and of the Dask workers is set in `jobs*.yaml`, so no script has to be edited to change cluster.
Worker counts are powers of 2, as in the MPI track.

| | FULL: the `default` values, used by `leonardo` | LIMITED: the `disi` values |
|---|---|---|
| Single-node sweep | 1, 2, 4, 8, 16, 32 workers | 1 to 8 workers; 16 and 32 through the `_gpu` configs, with 2 and 3 GPUs |
| Node scaling | 1, 2, 4, 8, 16 nodes × 16 workers | 1 and 2 nodes × 4 workers (3 nodes give no power of 2) |
| Worker memory limit | `8GiB` | `6GiB`, below the 7 GiB per CPU a job gets |
| File system | a parallel file system | sweep on `/scratch` pinned to `gpu02`; node scaling on `/home` |
| Jobs: smoke, pilot, campaign, optional | 4, 76, 132, 120 | 4, 64, 96, 120 |

Each campaign job writes, evicts the dataset from the page cache, and reads it back with `--verify`; the steps are
joined with `&&`, so a failed step stops the job. Its `check` requires one write line, one evict line and one
verified read line.

Variables in `jobs*.yaml` that control the Dask cluster, passed to `setup_run.sh` (its header describes
each option) and to the benchmark:

| Variable | Option | Meaning | Default |
|---|---|---|---|
| `dask_threads` | `--threads` | threads per worker; raise `cpus_per_task` in `configs.yaml` with it | `1` |
| `dask_memory_limit` | `--memory-limit` | memory limit per worker; keep it below the memory Slurm gives one task | `8GiB`, `6GiB` on DISI |
| `dask_local_dir` | `--local-directory` | node-local folder for the workers' spill files | `/tmp/$USER` |
| `dask_report` | `--report-dir` | Dask's performance report of each repetition, in the job folder; `""` switches it off | on |

`setup_run.sh` also takes `--datadir-root DIR`, the directory on the file system under test, and defines
`start_dask_cluster N` (a scheduler, then N workers on every node of the job) and `stop_dask_cluster` (stops them,
then removes the workers' local folders on every node of the job).

**Cleanup.** `BENCH_DIR` is set only once the job's own folder exists, and `postprocess` removes only a folder named
after the job's ID. A job stopped by its time limit, by `scancel` or by a node failure would leave its folders, so:
`setup_run.sh` first runs `../IO500/clean_datadir.sh` on the data root and the workers' local directory, which
removes the folders of earlier jobs that are no longer running; a trap keeps the job shell alive on SIGTERM, so
after `scancel` `postprocess` still runs; and `#SBATCH --signal=TERM@120` in `configs.yaml` stops the workers two
minutes before the time limit, after which `dask_io_bench.py` stops because a worker is lost. At the end of a
campaign, clean every node:

```bash
srun -p short -N3 --ntasks-per-node=1 -c1 --gres=gpu:0 -t 00:10:00 ../IO500/clean_datadir.sh /scratch/$USER/iobench_data /tmp/$USER
```

## Things that bite

- **Unreadable multi-file NetCDF.** xarray creates each file in the client process and leaves that handle open while
  the workers append. If it closes later it rewrites the file header with the old end of file, and the file reads
  back only in the same run. The benchmark closes the client's handles before the workers write.
- **Single NetCDF file from many workers.** xarray serializes the writes with a lock. This is a result to measure.
- **Two HDF5 libraries.** The Python packages bring their own HDF5 and compression plugins. With the Spack
  stack's `HDF5_PLUGIN_PATH` in the environment (after `source ../IO500/env_disi.sh`), zstd NetCDF files fail to
  read with `NetCDF: HDF error`. `setup_run.sh` unsets it; unset it too before running by hand.
- **A lost or restarted worker.** Without the watchdog, a run whose worker died waited for it until the time limit.
  A worker that crashes is restarted by its nanny under a new address, so its count comes back while its time
  account and its tasks are lost. The program records the workers' addresses once all have joined. The watchdog
  compares them every 5 s, and they are checked again before every result line. If a worker is missing or new,
  the program prints both lists on stderr, prints no result line for that repetition, and stops with exit status 3.
  `postprocess` then cleans up. The check before the result line also catches a restart shorter than 5 s.
- **Worker crash of 2026-11-13.** In job 1541114 (NetCDF, one file per group, 16 workers), a worker process was killed
  by signal 11 during the timed read; its nanny restarted it 1.1 s later. The count was back to 16 before the
  watchdog's next poll, and the missing worker's time was added as 0.0 after the sort, so `t_io_max` was 0.0 and
  `bandwidth_gib_s` empty; the job still counted as completed and verified. Such a job now fails with exit status 3
  and must be rerun.
- **Cause of that signal 11, fixed on 2026-12-14.** The same crash later stopped 5 of the 6 reads of NetCDF, one file
  per group, with 16 and 32 workers. The program opened the files with `xr.open_mfdataset(..., parallel=True)`,
  which opens each file on a worker. xarray guards HDF5, which is not thread-safe, with a lock that belongs to the
  process that opened the file, so inside one worker the files opened by different workers had different locks.
  When a worker dropped a file, xarray closed it while another thread of the same worker was reading or opening
  another file. The client now opens the files itself, without `parallel=True`: every file carries the client's
  lock, so each worker has one lock for all of them. In a test with 32 workers on one node (32 files, 31.6 GiB), the
  old code crashed in 5 of 5 reads and the new code verified 5 of 5. Results since the watchdog change of
  2026-11-14 stay valid, because a read that loses a worker prints no result line. Opening the 32 files on the
  client took 0.30 to 0.34 s of `t_graph` in that test; `t_graph` is reported but is not part of the rates.
- **Too many workers.** In a job with more Slurm tasks than workers, `srun --ntasks-per-node` alone is ignored
  with a warning, and one worker starts per task. The extra workers take tasks, so the results belong to another
  point. This happened in the first run of experiment 5 of `jobs_pilot.yaml` (2026-11-12). `setup_run.sh` now
  passes `--ntasks` as well, and the program stops with exit status 3 when the number of workers differs from
  `--workers` at the start, or when a worker joins later.
- **DISI CPUs and GPUs.** The submit filter allows 8 CPUs per job without a GPU, and 12 CPUs per GPU with GPUs,
  counting the CPUs of all nodes against the GPUs requested per node. So 16 workers need 2 GPUs and 32 workers 3;
  such jobs wait until that many GPUs are free on `gpu02`, and hold them unused.
- **The scheduler and the client** have no CPU of their own: they share those of the workers. Experiment 5 of
  `jobs_pilot.yaml` measures the effect (4 workers in a 4-CPU and in an 8-CPU job). On 2026-11-12, with 4 spare
  CPUs, writes did not change, reads were 2 to 6 % faster and the scheduling-only run 7 to 11 % shorter.
