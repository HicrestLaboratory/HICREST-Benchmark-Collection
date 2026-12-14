#!/usr/bin/env python3
"""I/O benchmark, Dask track: write and read NetCDF and Zarr through xarray and Dask.

The dataset is one float32 array with dimensions (time, level, lat, lon). Every value comes from a formula
of its position, the same as in the MPI track, so every value read can be checked. Each Dask block is one
chunk; the workers generate the blocks while they write.

Each repetition uses its own directory, <path>/rep<i>. Run --op write first, then --op evict and the read
operations on the same --path, --shape, --chunk, --format and --layout. One line per repetition is
printed: [DASK_IO_BENCH] {json}. The exit status is 1 when --verify finds a wrong value, and 3 when the
workers are no longer the ones that were there at the start (a worker lost, restarted or added); then no
line is printed for the repetition that was running.

Timing, per job and repetition (see README.md, section Timing):
  t_warmup     untimed warm-up, once per job: every worker imports the libraries and writes and reads one
               chunk in the format of the job, then one small graph runs
  t_sched      the same number of chunks as the real run, each task returning one number: the cost of
               scheduling alone, used as the Dask overhead of every operation
  t_generate   writes only: the dataset generated and reduced to one number, as a cross-check
  t_compute    wall time of the real run
  t_io_*       per worker, the time spent in tasks minus the time spent generating data; the maximum,
               median and minimum over the workers. It counts waiting for a lock as I/O, as the MPI
               track counts waiting inside a collective call. Exact with 1 thread per worker
  t_sync       writes only: closing the files on the workers and fsync of every file, in parallel
  bandwidth_e2e_gib_s  bytes / (t_compute + t_sync): the HEADLINE rate, from the wall time the client sees,
                       generation included
  bandwidth_gib_s      bytes / (t_io_max + t_sync): a diagnostic of the time spent inside the write and read
                       calls, not a storage rate. While the workers generate the next chunks, the kernel
                       writes earlier data back, and that time is in neither t_io_max nor t_sync
"""
import argparse
import ctypes
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # file locks are unreliable on NFS

import dask
import dask.array as da
import distributed
import h5netcdf
import netCDF4
import numpy as np
import xarray as xr
import zarr
from distributed import Client, LocalCluster, WorkerPlugin, performance_report

GIB = 1024.0 ** 3
DIMS = ("time", "level", "lat", "lon")
PLUGIN = "iobench-task-timer"


# --------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------

def generate(start, count, shape, smooth=False):
    """The generators, identical in the MPI and Dask tracks, and exact in float32.
    => the approach is deterministic, index-based synthetic data generation using multiplicative hashing

    hash (default): value = ((idx * 2654435761) mod 2^32) >> 8, with idx the position in the array.
    smooth: value = ((t >> 3) * 31 + l * 17 + (y >> 4) * 7 + (x >> 4)) mod 2^16, which compresses.
    """
    _, levels, lats, lons = shape
    t = np.arange(start[0], start[0] + count[0], dtype="u8")[:, None, None, None]
    l = np.arange(start[1], start[1] + count[1], dtype="u8")[None, :, None, None]
    y = np.arange(start[2], start[2] + count[2], dtype="u8")[None, None, :, None]
    x = np.arange(start[3], start[3] + count[3], dtype="u8")[None, None, None, :]
    if smooth:
        return (((t >> 3) * 31 + l * 17 + (y >> 4) * 7 + (x >> 4)) & 0xFFFF).astype("f4")
    index = ((t * levels + l) * lats + y) * lons + x
    return (((index * 2654435761) & 0xFFFFFFFF) >> 8).astype("f4")


def add_generate_time(seconds):
    """Count generation time on the worker that runs the task (nothing outside a worker)."""
    try:
        worker = distributed.get_worker()
    except ValueError:
        return
    plugin = worker.plugins.get(PLUGIN)
    if plugin is not None:
        plugin.add_generate(seconds)


def generate_block(array_shape=None, smooth=False, block_info=None):
    start = time.perf_counter()
    location = block_info[None]["array-location"]
    block = generate([a for a, _ in location], [b - a for a, b in location], array_shape, smooth)
    add_generate_time(time.perf_counter() - start)
    return block


def sum_block(block):
    """Force a block to be read without sending its data to the client."""
    return np.array(block.astype("f8").sum()).reshape((1,) * block.ndim)


def one_number(block_info=None):
    """A task that does no work: the scheduling-only run."""
    return np.ones((1, 1, 1, 1))


def check_block(block, array_shape=None, smooth=False, block_info=None):
    location = block_info[0]["array-location"]
    expected = generate([a for a, _ in location], [b - a for a, b in location], array_shape, smooth)
    return np.array(int(np.count_nonzero(block != expected)), dtype="i8").reshape((1,) * block.ndim)


def generated_array(shape, chunk, smooth):
    return da.map_blocks(generate_block, array_shape=shape, smooth=smooth,
                         chunks=da.core.normalize_chunks(chunk, shape), dtype="f4", meta=np.array((), dtype="f4"))


def generated_dataset(shape, chunk, smooth):
    return xr.Dataset({"v": (DIMS, generated_array(shape, chunk, smooth))})


# --------------------------------------------------------------------------------------------------
# Per-worker time accounting
# --------------------------------------------------------------------------------------------------

class TaskTimer(WorkerPlugin):
    """Adds up, on one worker, the time its tasks spend executing and the part spent generating data."""

    name = PLUGIN

    def setup(self, worker):
        # Created on the worker: a lock cannot be sent from the client
        self.lock = threading.Lock()
        self.started = {}
        self.busy = 0.0
        self.generating = 0.0

    def transition(self, key, start, finish, **kwargs):
        if finish == "executing":
            self.started[key] = time.perf_counter()
        elif start == "executing":
            begun = self.started.pop(key, None)
            if begun is not None:
                self.busy += time.perf_counter() - begun

    def add_generate(self, seconds):
        with self.lock:
            self.generating += seconds

    def take(self):
        """Return (task time, generation time) since the last call, and start again from zero."""
        with self.lock:
            totals = (self.busy, self.generating)
            self.busy = self.generating = 0.0
            return totals


def take_times(dask_worker):
    return dask_worker.plugins[PLUGIN].take()


def worker_io_times(client, workers):
    """I/O time of every worker, its task time minus its generation time, sorted from the smallest."""
    times = client.run(take_times)
    io = [busy - generating for busy, generating in times.values()]
    io += [0.0] * max(0, workers - len(io))   # a worker that ran no task spent no time in I/O
    # Sorted after the padding, so that io[0] is the minimum and io[-1] the maximum in every case
    return sorted(io)


# --------------------------------------------------------------------------------------------------
# Files: sync, page cache, eviction. Each host covers every file, shared among its workers.
# --------------------------------------------------------------------------------------------------

def list_files(directory):
    return sorted(os.path.join(root, name) for root, _, names in os.walk(directory) for name in names)


def host_shares(client, items):
    """(worker, share of items) pairs: the workers of each host split all the items between them."""
    hosts = {}
    for address, info in client.scheduler_info()["workers"].items():
        hosts.setdefault(info["host"], []).append(address)
    return [(address, items[i::len(addresses)])
            for addresses in hosts.values() for i, address in enumerate(sorted(addresses))], len(hosts)


def on_every_host(client, function, items):
    """Run function(share) on the workers, in their task threads; return the results and the host count."""
    shares, hosts = host_shares(client, items)
    futures = [client.submit(function, share, workers=[address], allow_other_workers=False, pure=False)
               for address, share in shares]
    return client.gather(futures), hosts


def fsync_files(paths):
    """Write back this node's data of the files. Only these files: syncfs would also wait for other jobs."""
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return len(paths)


_libc = None


def resident_bytes(fd, size):
    """Bytes of the file held in this node's page cache: mincore over a read-only mapping."""
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(None, use_errno=True)
        _libc.mmap.restype = ctypes.c_void_p
        _libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_long)
        _libc.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        _libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p)
    page = os.sysconf("SC_PAGE_SIZE")
    window = 1 << 30
    pages = 0
    for offset in range(0, size, window):
        length = min(window, size - offset)
        address = _libc.mmap(None, length, 1, 1, fd, offset)   # PROT_READ, MAP_SHARED
        if address in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap failed")
        vector = ctypes.create_string_buffer((length + page - 1) // page)
        try:
            if _libc.mincore(address, length, vector) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
        finally:
            _libc.munmap(address, length)
        pages += sum(b & 1 for b in vector.raw)
    return min(pages * page, size)


def cached_bytes(paths, evict=False):
    """Bytes of these files in this node's page cache, before and (with evict) after dropping them."""
    before = after = 0
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            before += resident_bytes(fd, size)
            if evict:
                os.fdatasync(fd)   # the write already synced; this only makes sure no page is dirty
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                after += resident_bytes(fd, size)
        finally:
            os.close(fd)
    return before, after


def evict_files(paths):
    return cached_bytes(paths, evict=True)


def page_cache(client, paths, evict):
    """Fraction of the files' bytes in the page cache, averaged over the hosts, before and after."""
    total = sum(os.path.getsize(p) for p in paths)
    results, hosts = on_every_host(client, evict_files if evict else cached_bytes, paths)
    before = sum(r[0] for r in results)
    after = sum(r[1] for r in results)
    scale = total * hosts
    return (before / scale, after / scale) if scale else (0.0, 0.0)


def close_cached_files():
    """Close the files xarray keeps open on a worker. Without this, data still buffered there is lost."""
    from xarray.backends.file_manager import FILE_CACHE

    for handle in list(FILE_CACHE.values()):
        handle.close()
    FILE_CACHE.clear()


# --------------------------------------------------------------------------------------------------
# Graphs
# --------------------------------------------------------------------------------------------------

def time_groups(steps, groups):
    edges = [steps * i // groups for i in range(groups + 1)]
    return list(zip(edges[:-1], edges[1:]))


def netcdf_encoding(args, chunk):
    encoding = {"chunksizes": chunk}
    if args.compress == "zstd":
        encoding.update(compression="zstd", complevel=1)
    return {"v": encoding}


def zarr_encoding(args, chunk):
    compressors = None if args.compress == "none" else [zarr.codecs.ZstdCodec(level=1)]
    return {"v": {"chunks": chunk, "compressors": compressors}}


def build_write(args, dataset, directory, shape, chunk):
    groups = time_groups(shape[0], args.groups)
    if args.format == "netcdf":
        encoding = netcdf_encoding(args, chunk)
        if args.layout == "single":
            return dataset.to_netcdf(directory / "data.nc", engine=args.engine, encoding=encoding, compute=False)
        parts = [dataset.isel(time=slice(a, b)) for a, b in groups]
        paths = [directory / f"part_{i:05d}.nc" for i in range(len(parts))]
        return xr.save_mfdataset(parts, paths, engine=args.engine, encoding=encoding, compute=False)

    encoding = zarr_encoding(args, chunk)
    options = dict(mode="w", encoding=encoding, compute=False, consolidated=False, zarr_format=3)
    if args.layout == "single":
        return dataset.to_zarr(directory / "data.zarr", **options)
    delayed = [dataset.isel(time=slice(a, b)).to_zarr(directory / f"part_{i:05d}.zarr", **options)
               for i, (a, b) in enumerate(groups)]
    return dask.delayed(lambda *_: None)(*delayed)


def open_array(args, directory, chunk):
    chunks = dict(zip(DIMS, chunk))
    if args.format == "netcdf":
        if args.layout == "single":
            return xr.open_dataset(directory / "data.nc", engine=args.engine, chunks=chunks)["v"]
        paths = sorted(directory.glob("part_*.nc"))
        # The client opens the files itself, one after the other: no parallel=True. xarray guards HDF5,
        # which is not thread-safe, with a lock that belongs to the process that opened the file. With
        # parallel=True each file was opened on a worker and carried that worker's lock, so inside any one
        # worker the files had different locks, and closing one file could run next to a read of another:
        # the worker then died with signal 11 (5 of 6 jobs with 16 and 32 workers, 2026-11). Opened here,
        # every file carries the client's lock, so each worker has one lock for all of them.
        return xr.open_mfdataset(paths, engine=args.engine, combine="nested", concat_dim="time",
                                 chunks=chunks)["v"]
    if args.layout == "single":
        return xr.open_zarr(directory / "data.zarr", consolidated=False, chunks=chunks)["v"]
    parts = [xr.open_zarr(path, consolidated=False, chunks=chunks)["v"] for path in sorted(directory.glob("part_*.zarr"))]
    return xr.concat(parts, dim="time")


def selection(op, shape):
    """Index of the selection read by each operation, in (time, level, lat, lon) order."""
    steps, levels, lats, lons = shape
    if op == "read-ts":
        return {"level": levels // 2, "lat": lats // 2, "lon": lons // 2}
    if op == "read-slice":
        return {"time": steps // 2}
    return {}


def expected_selection(op, shape, smooth):
    steps, levels, lats, lons = shape
    if op == "read-ts":
        return generate([0, levels // 2, lats // 2, lons // 2], [steps, 1, 1, 1], shape, smooth).ravel()
    return generate([steps // 2, 0, 0, 0], [1, levels, lats, lons], shape, smooth)[0]


def forced_read(array):
    data = array.data
    return data.map_blocks(sum_block, chunks=(1,) * data.ndim, dtype="f8").sum()


def verify_read(op, array, shape, smooth):
    if op == "read":
        data = array.data
        return int(data.map_blocks(check_block, array_shape=shape, smooth=smooth, chunks=(1,) * data.ndim,
                                   dtype="i8").sum().compute())
    return int(np.count_nonzero(array.compute().values != expected_selection(op, shape, smooth)))


def scheduling_only_seconds(numblocks):
    """Run as many tasks as there are chunks, each returning one number, and reduce them."""
    tasks = da.map_blocks(one_number, chunks=tuple((1,) * n for n in numblocks), dtype="f8",
                          meta=np.array((), dtype="f8"))
    start = time.perf_counter()
    tasks.sum().compute()
    return time.perf_counter() - start


def generate_only_seconds(shape, chunk, smooth):
    start = time.perf_counter()
    forced_read(xr.DataArray(generated_array(shape, chunk, smooth), dims=DIMS)).compute()
    return time.perf_counter() - start


def memstore_seconds(args, shape, chunk, op):
    """Optional (--memstore-overhead): the same graph with no real I/O, the data going to a memory store
    or coming from the generator. It holds the whole dataset in worker memory."""
    start = time.perf_counter()
    if op == "write":
        store = zarr.storage.MemoryStore()
        encoding = {"v": {"chunks": chunk, "compressors": None}}
        generated_dataset(shape, chunk, args.data == "smooth").to_zarr(store, mode="w", encoding=encoding,
                                                                      consolidated=False, zarr_format=3)
    else:
        array = xr.DataArray(generated_array(shape, chunk, args.data == "smooth"), dims=DIMS).isel(selection(op, shape))
        forced_read(array).compute()
    return time.perf_counter() - start


# --------------------------------------------------------------------------------------------------
# Warm-up
# --------------------------------------------------------------------------------------------------

def warm_up_worker(directory, file_format, engine, chunk):
    """Import the libraries and write and read one chunk in the format of the job, outside the timing.
    The data is a NumPy array, written with the synchronous scheduler: no Dask lock is involved."""
    import socket

    name = Path(directory) / f"{socket.gethostname()}_{os.getpid()}"
    data = xr.Dataset({"v": (DIMS, np.ones(chunk, dtype="f4"))})
    with dask.config.set(scheduler="synchronous"):
        if file_format == "netcdf":
            path = f"{name}.nc"
            data.to_netcdf(path, engine=engine)
            with xr.open_dataset(path, engine=engine) as back:
                back["v"].values.sum()
        else:
            path = f"{name}.zarr"
            data.to_zarr(path, mode="w", consolidated=False, zarr_format=3)
            xr.open_zarr(path, consolidated=False)["v"].values.sum()
    return True


def warm_up(client, args, chunk):
    directory = Path(args.path) / "warmup"
    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    workers = list(client.scheduler_info()["workers"])
    client.gather([client.submit(warm_up_worker, str(directory), args.format, args.engine, chunk, workers=[address],
                                 allow_other_workers=False, pure=False)
                   for address in workers])
    scheduling_only_seconds((len(workers), 1, 1, 1))   # the first graph of the job also costs extra
    seconds = time.perf_counter() - start
    shutil.rmtree(directory, ignore_errors=True)
    return seconds


def stop_if_workers_changed(client, addresses, seen_by):
    """Stop the program with exit status 3 when the workers' addresses are no longer exactly `addresses`,
    the set recorded at the start. A worker that crashes is restarted by its nanny under a new address
    (setup_run.sh and the LocalCluster give no fixed worker port), so a restart is seen here even when
    the number of workers is right again. Shared by the watchdog and the check before each result line;
    `seen_by` names which of them called, for the message."""
    current = frozenset(client.nthreads())
    if current == addresses:
        return
    missing = ", ".join(sorted(addresses - current)) or "none"
    new = ", ".join(sorted(current - addresses)) or "none"
    print(f"dask_io_bench: the workers changed during the run, seen by {seen_by} (missing: {missing}; new: "
          f"{new}); the run is not valid and no result line is printed for it; stopping", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    # os._exit, not sys.exit: it also works from the watchdog's thread, and it does not wait for the
    # client to close while the cluster is in trouble. The buffers are flushed just above
    os._exit(3)


def watch_workers(client, addresses, interval=5.0):
    """Stop the program when the workers change. A lost worker would otherwise make the run wait for it
    until the time limit, and postprocess would not run; Slurm's --signal stops the workers shortly
    before the time limit. A restarted worker has lost its data and its time account, and an extra
    worker takes tasks, so the results would belong to another run or another scaling point. A restart
    shorter than the interval is caught by the check before the result line."""
    def loop():
        while True:
            time.sleep(interval)
            try:
                stop_if_workers_changed(client, addresses, "the watchdog")
            except Exception:   # the scheduler did not answer this time
                continue

    threading.Thread(target=loop, daemon=True).start()


# --------------------------------------------------------------------------------------------------
# One repetition
# --------------------------------------------------------------------------------------------------

def run_repetition(args, client, addresses, rep, shape, chunk, t_warmup):
    """Run one repetition and print its result line, only if the workers are still `addresses`."""
    directory = Path(args.path) / f"rep{rep}"
    smooth = args.data == "smooth"
    report = Path(args.report_dir) / f"dask_{args.format}_{args.layout}_{args.op}_rep{rep}.html" if args.report_dir else None
    out = {"format": args.format, "engine": args.engine if args.format == "netcdf" else "zarr", "layout": args.layout,
           "op": args.op, "rep": rep, "nodes": args.nodes, "workers": args.workers, "threads_per_worker": args.threads,
           "shape": ",".join(map(str, shape)), "chunk": ",".join(map(str, chunk)), "compress": args.compress,
           "data": args.data}

    if args.op == "evict":
        paths = list_files(directory)
        start = time.perf_counter()
        before, after = page_cache(client, paths, evict=True)
        out.update(files=len(paths), stored_bytes=sum(os.path.getsize(p) for p in paths), cache_before=round(before, 4),
                   cache_after=round(after, 4), t_evict=round(time.perf_counter() - start, 4), verified=None)
        # As for every operation: a result only with the workers of the start
        stop_if_workers_changed(client, addresses, f"the check before the result line of rep {rep}")
        print("[DASK_IO_BENCH] " + json.dumps(out), flush=True)
        return True

    start = time.perf_counter()
    if args.op == "write":
        directory.mkdir(parents=True, exist_ok=False)
        task = build_write(args, generated_dataset(shape, chunk, smooth), directory, shape, chunk)
        # The client created the files; its handle must close before the workers append, or closing
        # it later rewrites the file's header with the old end of file and the data becomes unreadable.
        close_cached_files()
        array = None
        numblocks = generated_array(shape, chunk, smooth).numblocks
    else:
        array = open_array(args, directory, chunk).isel(selection(args.op, shape))
        task = forced_read(array)
        numblocks = array.data.numblocks
    t_graph = time.perf_counter() - start
    n_tasks = len(dict(task.__dask_graph__()))

    t_sched = scheduling_only_seconds(numblocks)
    t_generate = generate_only_seconds(shape, chunk, smooth) if args.op == "write" else None
    cache = None
    if args.op != "write":
        cache = round(page_cache(client, list_files(directory), evict=False)[0], 4)

    worker_io_times(client, args.workers)   # start every worker's account from zero

    def timed_compute():
        begin = time.perf_counter()
        task.compute()
        return time.perf_counter() - begin

    if report:
        with performance_report(filename=str(report)):   # writing the report is not timed
            t_compute = timed_compute()
    else:
        t_compute = timed_compute()
    io = worker_io_times(client, args.workers)

    t_sync = 0.0
    if args.op == "write":
        start = time.perf_counter()
        client.run(close_cached_files)
        on_every_host(client, fsync_files, list_files(directory))
        t_sync = time.perf_counter() - start

    if args.op == "write":
        total = int(np.prod(shape)) * 4
        paths = list_files(directory)
        files, stored = len(paths), sum(os.path.getsize(p) for p in paths)
    else:
        total = int(array.size) * 4
        files, stored = 0, None

    t_memstore = memstore_seconds(args, shape, chunk, args.op) if args.memstore_overhead else None

    verified = None
    if args.verify:
        if args.op == "write":
            bad = verify_read("read", open_array(args, directory, chunk), shape, smooth)
        else:
            bad = verify_read(args.op, array, shape, smooth)
        verified = bad == 0
        out["bad_values"] = bad

    t_io_max, t_io_min = io[-1], io[0]
    t_io_median = float(np.median(io))
    out.update(bytes=total, stored_bytes=stored, files_created=files, n_tasks=n_tasks, t_warmup=round(t_warmup, 4),
               t_graph=round(t_graph, 4), t_sched=round(t_sched, 4),
               t_generate=None if t_generate is None else round(t_generate, 4), t_compute=round(t_compute, 4),
               t_io_max=round(t_io_max, 4), t_io_median=round(t_io_median, 4), t_io_min=round(t_io_min, 4),
               t_sync=round(t_sync, 4), t_memstore=None if t_memstore is None else round(t_memstore, 4),
               bandwidth_gib_s=round(total / GIB / (t_io_max + t_sync), 4) if t_io_max + t_sync > 0 else None,
               bandwidth_e2e_gib_s=round(total / GIB / (t_compute + t_sync), 4), cache_resident=cache,
               verified=verified,
               versions={"dask": dask.__version__, "distributed": distributed.__version__, "xarray": xr.__version__,
                         "zarr": zarr.__version__, "netCDF4": netCDF4.__version__, "h5netcdf": h5netcdf.__version__})
    # A worker restarted during the run lost its time account and its tasks ran twice, so the times above
    # are wrong even though the run finished. Its new address shows it, however short the restart was
    stop_if_workers_changed(client, addresses, f"the check before the result line of rep {rep}")
    print("[DASK_IO_BENCH] " + json.dumps(out), flush=True)
    return verified is not False


def parse_tuple(text):
    try:
        values = tuple(int(v) for v in text.split(","))
    except ValueError:
        values = ()
    if len(values) != 4 or min(values) <= 0:
        raise argparse.ArgumentTypeError("expected 4 positive integers: time,level,lat,lon")
    return values


def positive(text):
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=("netcdf", "zarr"), required=True,
                        help="netcdf: NetCDF-4 files written by xarray; zarr: Zarr version 3 stores")
    parser.add_argument("--engine", choices=("netcdf4", "h5netcdf"), default="netcdf4",
                        help="library xarray uses for NetCDF (netcdf only; default netcdf4)")
    parser.add_argument("--layout", choices=("single", "multi"), required=True,
                        help="single: one file or store; multi: one file or store per group of time steps "
                             "(see --groups). A single NetCDF file is written through a lock, one worker at a time")
    parser.add_argument("--op", choices=("write", "evict", "read", "read-ts", "read-slice"), required=True,
                        help="write: create the dataset; evict: write back and drop the dataset's pages from the "
                             "page cache of every node with a worker, so the next read comes from storage; read: "
                             "read all of it; read-ts: read one point of every time step; read-slice: read one "
                             "whole time step")
    parser.add_argument("--shape", type=parse_tuple, required=True, metavar="T,L,Y,X",
                        help="size of the array: time, level, lat, lon")
    parser.add_argument("--chunk", type=parse_tuple, required=True, metavar="T,L,Y,X",
                        help="chunk shape, which is also the Dask block shape; no larger than the array")
    parser.add_argument("--compress", choices=("none", "zstd"), default="none",
                        help="none (default), or zstd at level 1")
    parser.add_argument("--data", choices=("hash", "smooth"), default="hash",
                        help="hash (default): a generator whose data does not compress; smooth: a compressible "
                             "generator for the zstd cell")
    parser.add_argument("--path", required=True, metavar="DIR",
                        help="directory on the file system under test; repetition i uses DIR/rep<i>, which must "
                             "not exist yet for a write")
    parser.add_argument("--workers", type=positive, required=True, metavar="N",
                        help="number of Dask workers in total; the run waits up to 300 s for all of them to join. "
                             "If a worker is then lost, restarted or extra, it stops with exit status 3 and prints "
                             "no result line for the repetition that was running")
    parser.add_argument("--threads", type=positive, default=1, metavar="N",
                        help="threads per worker (default 1). It sets up the LocalCluster and is reported in the "
                             "output; with --scheduler-file the workers already run with setup_run.sh --threads")
    parser.add_argument("--memory-limit", default="8GiB", metavar="SIZE",
                        help="memory limit per worker of the LocalCluster (default 8GiB); with --scheduler-file "
                             "the limit comes from setup_run.sh --memory-limit")
    parser.add_argument("--nodes", type=positive, default=int(os.environ.get("SLURM_NNODES", 1)), metavar="N",
                        help="number of nodes, reported in the output (default: $SLURM_NNODES, else 1)")
    parser.add_argument("--groups", type=positive, metavar="N",
                        help="time groups of the multi layout, one file or store each (default: one per worker)")
    parser.add_argument("--scheduler-file", metavar="FILE",
                        help="connect to the running Dask scheduler described in FILE (setup_run.sh writes it); "
                             "without it, a LocalCluster of --workers workers is started on this node")
    parser.add_argument("--report-dir", metavar="DIR",
                        help="save Dask's performance report of each repetition in DIR as an HTML page; needs "
                             "bokeh. Writing the report is not part of the timing")
    parser.add_argument("--memstore-overhead", action="store_true",
                        help="also run the same graph against an in-memory Zarr store and report t_memstore. "
                             "It holds the whole dataset in worker memory, so it fits only small datasets")
    parser.add_argument("--reps", type=positive, default=1, metavar="N",
                        help="repetitions, each in its own directory (default 1)")
    parser.add_argument("--verify", action="store_true",
                        help="after the timed part, compare every value with the formula (a write reads its data "
                             "back first); a wrong value makes the exit status 1. A write that verifies leaves "
                             "its data in the page cache, so run --op evict before a timed read")
    args = parser.parse_args()
    if any(c > s for c, s in zip(args.chunk, args.shape)):
        parser.error("--chunk: a chunk dimension is larger than the array")
    args.groups = args.groups or args.workers

    if args.scheduler_file:
        client = Client(scheduler_file=args.scheduler_file)
    else:
        cluster = LocalCluster(n_workers=args.workers, threads_per_worker=args.threads, memory_limit=args.memory_limit,
                               dashboard_address=None)
        client = Client(cluster)
    client.wait_for_workers(args.workers, timeout=300)
    # The run is valid only while the workers are exactly these: recorded once, then checked by the
    # watchdog and before every result line
    addresses = frozenset(client.nthreads())
    if len(addresses) != args.workers:
        print(f"dask_io_bench: {len(addresses)} workers instead of {args.workers}; stopping", file=sys.stderr)
        return 3
    client.register_plugin(TaskTimer(), name=PLUGIN)
    watch_workers(client, addresses)

    t_warmup = warm_up(client, args, args.chunk) if args.op != "evict" else 0.0
    success = all([run_repetition(args, client, addresses, rep, args.shape, args.chunk, t_warmup)
                   for rep in range(args.reps)])
    client.close()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
