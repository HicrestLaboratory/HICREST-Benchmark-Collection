# I/O benchmark: MPI-C track

`mpi_io_bench` writes and reads a climate-like array as NetCDF (netCDF-4 and PnetCDF) and Zarr, as one file or store
or one per rank, and prints machine-readable timings. The Dask track, with the same dataset and generator, is in
`../IOBench-Dask/`.

## Files

| File | Purpose |
|---|---|
| `mpi_io_bench/` | the benchmark source and its `Makefile` |
| `compile.sh` | builds the `zarrs` C library and `build/mpi_io_bench` |
| `configs.yaml` | SbatchMan configs per cluster |
| `setup_run.sh` | sourced in `preprocess`: data directory, cleanup of earlier jobs' folders, Lustre striping, environment printout |
| `jobs_smoke.yaml` | every format and layout, smallest size, all operations |
| `jobs_pilot.yaml` | every cell and scaling point at 3.95 GiB, then one full-size job per cell at two points |
| `jobs.yaml` | the core matrix |
| `jobs_optional.yaml` | the optional set: partial reads, chunk sizes, independent I/O, weak scaling, zstd, spanning chunks, Darshan |
| `parser.py` | `parse(job)` for `sbatchman visualize`: table `mpi_io` |
| `parse_results.py` | CSV and parquet export |
| `plots.json` | plot presets |

## Usage

```bash
cd IOBench-MPI
source ../IO500/env_disi.sh         # DISI
./compile.sh                        # needs a Rust toolchain for zarrs
sbatchman init
sbatchman set-cluster-name disi     # or: leonardo, local
sbatchman configure -f configs.yaml
sbatchman launch -f jobs_smoke.yaml
sbatchman launch -f jobs_pilot.yaml
sbatchman launch -f jobs.yaml --dry-run
sbatchman launch -f jobs.yaml
sbatchman launch -f jobs_optional.yaml -t "mpi_partial*"    # the optional set, one experiment at a time
sbatchman visualize
python parse_results.py
```

## Options

`./build/mpi_io_bench --help` prints the same reference.

| Option | Meaning | Default |
|---|---|---|
| `--format netcdf4\|pnetcdf\|zarr` | netCDF-C on HDF5 through MPI-IO; PnetCDF (CDF-5 files); or a Zarr version 3 store through `zarrs_ffi` | required |
| `--layout single\|multi` | one shared file or store written by all ranks, or one per rank | required |
| `--op write\|evict\|read\|read-ts\|read-slice` | create the dataset; drop it from the page cache of every node of the job; read all of it; read one point of every time step; read one whole time step | required |
| `--path DIR` | directory on the file system under test; repetition *i* uses `DIR/rep<i>` | required |
| `--shape T,L,Y,X` | size of the whole array, fixed as ranks grow (strong scaling); `T` must divide by the ranks | required, or `--per-rank` |
| `--per-rank T,L,Y,X` | size of each rank's part (weak scaling); the array has P·T time steps | |
| `--chunk T,L,Y,X` | chunk shape, no larger than the array | required |
| `--align aligned\|spanning` | chunks stay inside one rank's part, or may cross into the next (netCDF-4 and PnetCDF only) | `aligned` |
| `--collective 1\|0` | collective or independent MPI-IO, for one shared NetCDF file | `1` |
| `--compress none\|zstd` | no compression, or zstd level 1 (not PnetCDF) | `none` |
| `--data hash\|smooth` | a generator whose data does not compress, or a compressible one for the zstd cell | `hash` |
| `--slab-mib N` | write and read each rank's part in slabs of at most N MiB, whole time chunks, with one reused buffer; `0` is one slab | `1024` |
| `--reps N` | repetitions, each in its own directory | `1` |
| `--verify` | after the timed part, compare every value with the generator; exit status 1 on a wrong value | off |

Every number is checked: a zero, negative or non-numeric value, or a chunk larger than the array, stops the program
with a message that names the option.

Rank *r* owns the time steps [r·T/P, (r+1)·T/P). With more than one node, reads are shifted so each rank reads data
written by a rank on another node. Run `--op write` first, then `--op evict` and the read operations on the same
`--path`, `--shape`, `--chunk` and `--layout`.

The generators, identical in both tracks: `hash`, value = ((idx × 2654435761) mod 2³²) >> 8 with idx the position in
the array; `smooth`, value = ((t >> 3)·31 + l·17 + (y >> 4)·7 + (x >> 4)) mod 2¹⁶, in integers, so that C and NumPy
produce the same bits.

| Environment variable | Effect |
|---|---|
| `MPI_IO_HINTS="key=value;key=value"` | MPI-IO hints for every file open |
| `OMPI_MCA_io` | Open MPI's MPI-IO layer, `romio321` or `ompio` |
| `HDF5_USE_FILE_LOCKING` | set to `FALSE` unless already set, because file locks fail on NFS |
| `RAYON_NUM_THREADS` | threads of `zarrs` per rank; set to `1` unless already set |

`compile.sh` needs `PNETCDF_DIR`, `mpicc`, `nc-config` and `cargo`. It also reads `ZARRS_COMMIT` (default: the
`zarrs_ffi` 0.10 release), `NPROC` (parallel make jobs) and `CFLAGS` (default `-O2 -g`).

## Timing

Each operation has three phases, each started after a barrier: open or create (`t_open`), the I/O (`t_io_*`), and
close (`t_close`). A write's close includes an `fsync` by every rank of what it wrote, so the data is durable
before it ends.

The I/O phase runs slab by slab. Per slab, each rank generates its data, the ranks meet at a barrier, only the write
(or read) call is timed, and a second barrier waits for the slowest rank. So generation stays out of `t_io_*`, and
one rank's generation cannot delay another rank's collective call. The memory of a rank is one slab, plus a second
one to verify, whatever the dataset size. Slabs are cut on the chunk grid of the file, so no chunk is written in two
pieces.

- `t_io_max`, `t_io_median`, `t_io_min`: per rank, the sum of its own call times; `imbalance` is max / median.
- `t_io_elapsed`: wall time of the I/O phase, from the barrier before each slab until all ranks finished it.
- `t_generate` (write): per rank, the time spent generating its slabs; the maximum over the ranks.
- `t_total` (write): per rank, the wall time from the barrier before the create until its data is synced, so it holds
  the create, every generation, every barrier wait, every write call, the close and the `fsync`; the maximum over
  the ranks. `t_generate` and `t_total` are `null` for the read operations, which generate nothing.
- `bandwidth_e2e_gib_s` is the headline rate since 2026-11-14, in this track and in the Dask track. For a write it
  is bytes / `t_total`, so it **includes generation**, like the Dask track's rate: while a rank generates its next
  slab, the kernel writes the earlier ones back to storage, so a rate that left generation out would also leave out
  part of the storage work. For a read it is bytes / (`t_open` + `t_io_elapsed` + `t_close`). The verification of
  `--verify` is outside it, for reads and writes alike. A slow create (for example writing fill values) cannot hide
  in it; neither format writes fill values: `nc_def_var_fill(NC_NOFILL)` and `ncmpi_set_fill(NC_NOFILL)`.
- `bandwidth_gib_s` is the rate of the I/O phases alone: bytes / (`t_io_elapsed` + `t_close`) for a write, bytes /
  `t_io_elapsed` for a read.

Write lines printed before 2026-11-14 have no `t_generate` and `t_total`, and their `bandwidth_e2e_gib_s` is bytes /
(`t_open` + `t_io_elapsed` + `t_close`), without generation. Compare them with newer write lines through
`bandwidth_gib_s` only.

**Cold reads.** `--op evict` writes back and drops (`posix_fadvise DONTNEED`) every file of the dataset on every node
of the job, which needs no root. It reports how much of the dataset each node held in its page cache before and
after (`cache_before`, `cache_after`, from `mincore`). Each read reports `cache_resident`, the share still cached
when it starts. Opening a small file can bring back a few MiB through the device's readahead, which shows up there.
The NFS server's own cache cannot be dropped.

## Output

One line per repetition, `[MPI_IO_BENCH] {json}`. The library versions (for Zarr, `zarrs` and `zarrs_ffi`) and the
MPI-IO hints are printed first.

| Field | Meaning |
|---|---|
| `format`, `layout`, `op`, `rep`, `nodes`, `ranks`, `shape`, `chunk`, `align`, `collective`, `compress`, `data` | the run |
| `slab_mib`, `slabs` | slab size asked for, and slabs per rank |
| `bytes` | bytes written or read by all ranks |
| `stored_bytes` | write: total size of the files, smaller than `bytes` when compressed |
| `files_created` | write: files and Zarr chunk objects created |
| `t_open`, `t_io_elapsed`, `t_io_max`, `t_io_min`, `t_io_median`, `t_close` | seconds, see Timing |
| `t_generate`, `t_total` | write: seconds of data generation, and wall time from before the create until the data is synced; `null` for reads |
| `bandwidth_e2e_gib_s` | GiB/s, the headline rate: bytes / `t_total` for a write (generation included), bytes / (`t_open` + `t_io_elapsed` + `t_close`) for a read |
| `bandwidth_gib_s` | GiB/s of the I/O phases alone, see Timing |
| `cache_resident` | read: share of the dataset in the nodes' page cache when the read starts |
| `verified`, `bad_values` | with `--verify`: true when every value matched, and the count of wrong values |
| `files`, `cache_before`, `cache_after`, `t_evict` | evict lines only |

`parser.py` adds the job variables, `imbalance` (`t_io_max / t_io_median`) and these columns: `system` (cluster name),
`experiment` (from the second word of the tag: `ppn_sweep`, `node_scaling`, `pilot`, `smoke`, or for the optional set
`partial_reads`, `chunk_size`, `independent`, `weak_scaling`, `compression`, `spanning`, `darshan`), `campaign` (the
SbatchMan archive that holds the job, or `active`), `job_key` and `queued_at` (the job's identity and submission
time), and `valid` (1 when the job completed and no value read back was wrong). The bandwidth columns are empty for
`read-ts` and `read-slice`, which read too little for a rate, and for `evict`. A malformed result line is skipped
with a warning.

## Visualization

`sbatchman visualize` builds the table `mpi_io` from every job of the project, active and archived, and opens
the tabs of `plots.json` at <http://127.0.0.1:8765>:

| Tab | Shows |
|---|---|
| End-to-end rate: ranks per node | write and read GiB/s, end to end (`bandwidth_e2e_gib_s`, the headline rate), against ranks on one node |
| End-to-end rate: node scaling | the same against nodes |
| I/O-phase rate (diagnostic): ranks per node | `bandwidth_gib_s`, the rate of the I/O phases alone, without generation (section Timing) |
| Write time per phase: node scaling | seconds of create (`t_open`), write (`t_io_elapsed`) and close and sync (`t_close`) |
| Imbalance: node scaling | slowest rank's I/O time over the median rank's |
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
`setup_run.sh` and of the program is set in `jobs*.yaml`, so no script has to be edited to change cluster. Rank
counts are powers of 2, which 2048 time steps divide.

| | FULL: the `default` values, used by `leonardo` | LIMITED: the `disi` values |
|---|---|---|
| Single-node sweep | 1, 2, 4, 8, 16, 32 ranks | 1 to 8 ranks; 16 and 32 through the `_gpu` configs, with 2 and 3 GPUs |
| Node scaling | 1, 2, 4, 8, 16 nodes × 16 ranks | 1 and 2 nodes × 4 ranks (3 nodes give no power of 2) |
| Memory | whole nodes | the default 7 GiB per CPU: a rank holds at most 2 slabs of 1 GiB |
| File system | a parallel file system; one shared NetCDF file striped on Lustre (`stripe_count`) | sweep on `/scratch` pinned to `gpu02`; node scaling on `/home` |
| MPI-IO | the default of the MPI library | ROMIO, with its read data sieving off |
| Jobs: smoke, pilot, campaign, optional | 6, 78, 198, 192 | 6, 60, 144, 192 |

Each campaign job writes, evicts the dataset from the page cache, and reads it back with `--verify`; the steps are
joined with `&&`, so a failed step stops the job. Its `check` requires one write line, one evict line and one
verified read line. The header of `jobs.yaml` lists the requirements of the benchmark design next to the
settings that meet them, and each DISI limit next to the setting it causes.

`setup_run.sh` options, all set from `jobs*.yaml` (its header describes each one):

| Option | Meaning | Default |
|---|---|---|
| `--datadir-root DIR` | directory on the file system under test; the job's data goes to `DIR/iobench_mpi_<tag>_<job id>` | required |
| `--nprocs N` | total MPI ranks, exported as `BENCH_NPROCS` for the launcher | required |
| `--format`, `--layout` | the job's format and layout, used only to decide the striping | `netcdf4`, `single` |
| `--fs-tuning none\|lustre` | `lustre` stripes the directory when the job writes one shared NetCDF file | `none` |
| `--stripe-count N` | Lustre stripe count for that file; `-1` means all storage targets | `-1` |

**Cleanup.** `BENCH_DIR` is set only once the job's own folder exists, and `postprocess` removes only a folder named
after the job's ID. A job stopped by its time limit, by `scancel` or by a node failure would leave its folder, so:
`setup_run.sh` first runs `../IO500/clean_datadir.sh` on the data root, which removes the folders of earlier jobs
that are no longer running; a trap keeps the job shell alive on SIGTERM, so after `scancel` `postprocess` still runs;
and `#SBATCH --signal=TERM@120` in `configs.yaml` stops the job steps two minutes before the time limit. At the end
of a campaign, clean the node-local `/scratch` of every node:

```bash
srun -p short -N3 --ntasks-per-node=1 -c1 --gres=gpu:0 -t 00:10:00 ../IO500/clean_datadir.sh /scratch/$USER/iobench_data
```

## DISI notes

- **MPI-IO.** ROMIO (`OMPI_MCA_io=romio321`) with `MPI_IO_HINTS=romio_ds_read=disable`. On the NFS `/home`, ROMIO
  wrote shared files 7 times faster than OMPIO (measured with IO500), and on 2026-11-12 it read faster on both
  file systems. Its data sieving for reads made one shared netCDF-4 file read at 0.03 GiB/s on `/scratch`, even
  from the page cache; without it the same read ran at 4.2 GiB/s.
- **Compressed netCDF-4** is read with independent I/O: collective reads of zstd-compressed data fail with an HDF
  error (HDF5 1.14.6, netCDF-C 4.10.0, with ROMIO and OMPIO alike). The program prints a note and reports
  `collective: 0` for those reads.
- **Cold reads** from `/home` run at about 0.15 GiB/s from 2 nodes, like IO500's `ior-easy-read` there.
- **Writes to `/scratch` of `gpu02` are bound by its disks**, whose sustained write rate changed within one evening
  (from 1.4–3 GiB/s to about 0.55 GB/s, also on idle disks). Check it with
  `dd if=/dev/zero of=/scratch/$USER/x bs=16M count=256 conv=fsync` before a session, and spread repetitions over
  time. IO500 syncs at close too (IOR's `-e`), so its first `/scratch` write rates (0.8–2.7 GiB/s) belong to
  the earlier state of the disks: measure the baseline again in the same session before comparing.
- Programs start with `srun --mpi=pmix`, because the Spack Open MPI has no working `mpirun`.
- `zarrs` does not sync data at close, so the benchmark syncs the files itself, for every format. It uses `fsync` rather
  than `syncfs`, which would also wait for everything other jobs are writing to the same file system.
- **CPUs and GPUs.** The submit filter allows 8 CPUs per job without a GPU, and 12 CPUs per GPU with GPUs, counting
  the CPUs of all nodes against the GPUs requested per node. So 16 ranks need 2 GPUs and 32 ranks 3; such jobs wait
  until that many GPUs are free on `gpu02`, and hold them unused. The memory request is not enforced at run time.
