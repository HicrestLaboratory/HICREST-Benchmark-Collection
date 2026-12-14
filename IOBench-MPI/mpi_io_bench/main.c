/*
 * mpi_io_bench: the I/O benchmark, MPI-C track.
 * Writes and reads the benchmark dataset as NetCDF (netCDF-4, PnetCDF) and Zarr, as one file or
 * store, or one per rank. Each repetition uses its own directory, <path>/rep<i>: run --op write first,
 * then --op evict and the read operations. One line per repetition is printed: [MPI_IO_BENCH] {json}
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <getopt.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bench.h"

enum op_kind { OP_WRITE, OP_READ, OP_READ_TS, OP_READ_SLICE, OP_EVICT };

typedef struct {
    const backend_t *backend;
    const char *format, *layout, *op_name, *align, *compress, *path, *data, *chunk_text;
    enum op_kind op;
    int multi, collective, zstd, reps, verify, per_rank, smooth;
    long slab_mib;
    size_t shape[4], chunk[4];
} options_t;

static int world_rank, world_size, node_rank, node_ranks, node_count;

void bench_die(const char *what, const char *detail)
{
    fprintf(stderr, "[rank %d] %s: %s\n", world_rank, what, detail);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

static const char HELP[] =
    "usage: mpi_io_bench --format F --layout L --op OP --path DIR\n"
    "                    (--shape T,L,Y,X | --per-rank T,L,Y,X) --chunk T,L,Y,X [options]\n"
    "\n"
    "Writes or reads one float32 array with dimensions (time, level, lat, lon). Every value comes from a\n"
    "formula of its position, so every value read can be checked. Rank r of P owns the time steps\n"
    "[r*T/P, (r+1)*T/P). Each repetition prints one line: [MPI_IO_BENCH] {json}.\n"
    "\n"
    "Required:\n"
    "  --format netcdf4|pnetcdf|zarr  netcdf4: netCDF-C on HDF5, parallel through MPI-IO\n"
    "                                 pnetcdf: PnetCDF, CDF-5 file format\n"
    "                                 zarr: Zarr version 3 store, through the zarrs_ffi library\n"
    "  --layout single|multi          single: one shared file or store, written by all ranks\n"
    "                                 multi: one file or store per rank\n"
    "  --op OPERATION                 write: create the dataset\n"
    "                                 evict: write back and drop the dataset's pages from the page cache\n"
    "                                   of every node of the job, so the next read comes from storage\n"
    "                                 read: read all of it\n"
    "                                 read-ts: read one point of every time step (a time series)\n"
    "                                 read-slice: read one whole time step\n"
    "                                 Run write first; the other operations need the same --path,\n"
    "                                 --shape, --chunk and --layout\n"
    "  --path DIR                     directory on the file system under test; repetition i uses\n"
    "                                 DIR/rep<i>\n"
    "  --shape T,L,Y,X                size of the whole array, kept fixed as ranks grow (strong scaling);\n"
    "                                 T must divide by the number of ranks\n"
    "  --per-rank T,L,Y,X             size of each rank's part instead (weak scaling): the array then has\n"
    "                                 P*T time steps\n"
    "  --chunk T,L,Y,X                chunk shape, no larger than the array; with --align aligned, T must\n"
    "                                 divide the time steps of one rank\n"
    "\n"
    "Options:\n"
    "  --align aligned|spanning       aligned (default): no chunk crosses the boundary between two ranks\n"
    "                                 spanning: chunks may cross it, so two ranks write parts of one\n"
    "                                 chunk (netcdf4 and pnetcdf only)\n"
    "  --collective 1|0               single layout of netcdf4 and pnetcdf: 1 (default) collective\n"
    "                                 MPI-IO, 0 independent MPI-IO\n"
    "  --compress none|zstd           none (default), or zstd at level 1 (netcdf4 and zarr only)\n"
    "  --data hash|smooth             hash (default): a generator whose data does not compress\n"
    "                                 smooth: a compressible generator for the zstd cell\n"
    "  --slab-mib N                   write and read (op write and read) each rank's part in slabs of at\n"
    "                                 most N MiB, rounded down to whole time chunks, with one reused\n"
    "                                 buffer (default 1024). Each slab is generated, then the ranks meet\n"
    "                                 at a barrier and only the write or read call is timed (t_io_*);\n"
    "                                 generation counts in t_generate and t_total. 0 means one slab:\n"
    "                                 the rank's whole part in memory at once\n"
    "  --reps N                       repetitions, each in its own directory (default 1)\n"
    "  --verify                       after the timed part, compare every value with the formula (a write\n"
    "                                 reads its data back first); a wrong value ends the program with\n"
    "                                 exit status 1. A write that verifies leaves its data in the page\n"
    "                                 cache, so run --op evict before a timed read\n"
    "  --help                         print this help\n"
    "\n"
    "Timing, in seconds, in the JSON line (each phase starts after a barrier; maximum over the ranks):\n"
    "  t_open, t_io_elapsed, t_close  create or open; the I/O calls, generation left out; close, which\n"
    "                                 for a write includes an fsync of what each rank wrote\n"
    "  t_generate                     write: time spent generating the data\n"
    "  t_total                        write: wall time from the barrier before the create until the data\n"
    "                                 is synced, generation and barrier waits included\n"
    "                                 Both are null for the read operations, which generate nothing\n"
    "  bandwidth_e2e_gib_s            the headline rate, in GiB/s: bytes / t_total for a write;\n"
    "                                 bytes / (t_open + t_io_elapsed + t_close) for a read, verification\n"
    "                                 left out\n"
    "  bandwidth_gib_s                the I/O phases alone: bytes / (t_io_elapsed + t_close) for a write,\n"
    "                                 bytes / t_io_elapsed for a read\n"
    "\n"
    "Environment:\n"
    "  MPI_IO_HINTS=\"key=value;...\"   MPI-IO hints passed to every file open\n"
    "  OMPI_MCA_io                    Open MPI's MPI-IO layer, for example romio321 or ompio\n"
    "  HDF5_USE_FILE_LOCKING          set to FALSE unless already set: file locks fail on NFS\n"
    "  RAYON_NUM_THREADS              threads of zarrs per rank; set to 1 unless already set\n";

static void usage(int status)
{
    if (world_rank == 0) fputs(HELP, status == 0 ? stdout : stderr);
    MPI_Finalize();
    exit(status);
}

/* Every rank parses the same options, so every rank stops here together. */
static void invalid(const char *option, const char *value, const char *why)
{
    if (world_rank == 0)
        fprintf(stderr, "mpi_io_bench: invalid value '%s' for %s%s%s (see --help)\n", value, option, why ? ": " : "",
                why ? why : "");
    MPI_Finalize();
    exit(2);
}

static long parse_long(const char *text, const char *option, long min)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < min)
        invalid(option, text, min > 0 ? "expected a positive integer" : "expected an integer of at least 0");
    return value;
}

static void parse_tuple(const char *text, size_t out[4], const char *option)
{
    const char *p = text;
    for (int i = 0; i < 4; i++) {
        char *end;
        errno = 0;
        unsigned long long value = strtoull(p, &end, 10);
        if (*p == '-' || *p == '+' || errno != 0 || end == p || value == 0 || *end != (i < 3 ? ',' : '\0'))
            invalid(option, text, "expected 4 positive integers time,level,lat,lon");
        out[i] = (size_t)value;
        p = end + 1;
    }
}

static void parse_options(int argc, char **argv, options_t *o)
{
    static const struct option long_options[] = {
        {"format", 1, 0, 'f'}, {"layout", 1, 0, 'l'}, {"op", 1, 0, 'o'}, {"shape", 1, 0, 's'},
        {"per-rank", 1, 0, 'P'}, {"chunk", 1, 0, 'c'}, {"align", 1, 0, 'a'}, {"collective", 1, 0, 'C'},
        {"compress", 1, 0, 'z'}, {"path", 1, 0, 'p'}, {"reps", 1, 0, 'r'}, {"verify", 0, 0, 'v'},
        {"data", 1, 0, 'd'}, {"slab-mib", 1, 0, 'S'}, {"help", 0, 0, 'h'}, {0, 0, 0, 0}};
    int c, have_shape = 0, have_chunk = 0;

    memset(o, 0, sizeof *o);
    o->align = "aligned";
    o->compress = "none";
    o->data = "hash";
    o->collective = 1;
    o->reps = 1;
    o->slab_mib = 1024;
    while ((c = getopt_long(argc, argv, "", long_options, NULL)) != -1) {
        switch (c) {
        case 'f': o->format = optarg; break;
        case 'l': o->layout = optarg; break;
        case 'o': o->op_name = optarg; break;
        case 's': parse_tuple(optarg, o->shape, "--shape"); have_shape = 1; o->per_rank = 0; break;
        case 'P': parse_tuple(optarg, o->shape, "--per-rank"); have_shape = 1; o->per_rank = 1; break;
        case 'c': parse_tuple(optarg, o->chunk, "--chunk"); have_chunk = 1; o->chunk_text = optarg; break;
        case 'a': o->align = optarg; break;
        case 'C':
            if (strcmp(optarg, "0") != 0 && strcmp(optarg, "1") != 0) invalid("--collective", optarg, "expected 1 or 0");
            o->collective = optarg[0] == '1';
            break;
        case 'z': o->compress = optarg; break;
        case 'p': o->path = optarg; break;
        case 'r': o->reps = (int)parse_long(optarg, "--reps", 1); break;
        case 'v': o->verify = 1; break;
        case 'd': o->data = optarg; break;
        case 'S': o->slab_mib = parse_long(optarg, "--slab-mib", 0); break;
        case 'h': usage(0); break;
        default: usage(2);
        }
    }
    if (optind < argc) invalid("the command line", argv[optind], "unexpected argument");
    if (!o->format || !o->layout || !o->op_name || !o->path || !have_shape || !have_chunk) {
        if (world_rank == 0)
            fputs("mpi_io_bench: --format, --layout, --op, --path, --shape or --per-rank, and --chunk are required\n\n",
                  stderr);
        usage(2);
    }

    if (strcmp(o->format, "netcdf4") == 0) o->backend = &backend_netcdf4;
    else if (strcmp(o->format, "pnetcdf") == 0) o->backend = &backend_pnetcdf;
    else if (strcmp(o->format, "zarr") == 0) o->backend = &backend_zarr;
    else invalid("--format", o->format, "expected netcdf4, pnetcdf or zarr");

    if (strcmp(o->layout, "multi") == 0) o->multi = 1;
    else if (strcmp(o->layout, "single") != 0) invalid("--layout", o->layout, "expected single or multi");

    if (strcmp(o->op_name, "write") == 0) o->op = OP_WRITE;
    else if (strcmp(o->op_name, "read") == 0) o->op = OP_READ;
    else if (strcmp(o->op_name, "read-ts") == 0) o->op = OP_READ_TS;
    else if (strcmp(o->op_name, "read-slice") == 0) o->op = OP_READ_SLICE;
    else if (strcmp(o->op_name, "evict") == 0) o->op = OP_EVICT;
    else invalid("--op", o->op_name, "expected write, evict, read, read-ts or read-slice");

    if (strcmp(o->compress, "zstd") == 0) o->zstd = 1;
    else if (strcmp(o->compress, "none") != 0) invalid("--compress", o->compress, "expected none or zstd");

    if (strcmp(o->data, "smooth") == 0) o->smooth = 1;
    else if (strcmp(o->data, "hash") != 0) invalid("--data", o->data, "expected hash or smooth");

    if (strcmp(o->align, "aligned") != 0 && strcmp(o->align, "spanning") != 0)
        invalid("--align", o->align, "expected aligned or spanning");

    /* Collective reads of zstd-compressed netCDF-4 fail with an HDF error (HDF5 1.14.6, netCDF-C 4.10.0,
     * with ROMIO and OMPIO alike, 2026-11-12), while independent reads work: read such files independently */
    if (o->zstd && o->backend == &backend_netcdf4 && o->op != OP_WRITE && o->op != OP_EVICT && o->collective) {
        o->collective = 0;
        if (world_rank == 0)
            puts("[mpi_io_bench] note: compressed netCDF-4 is read with independent I/O (collective reads fail)");
    }

    if (o->per_rank) o->shape[0] *= (size_t)world_size;
    for (int i = 0; i < 4; i++)
        if (o->chunk[i] > o->shape[i]) invalid("--chunk", o->chunk_text, "a chunk dimension is larger than the array");
    if (o->shape[0] % (size_t)world_size != 0) bench_die("--shape", "the time dimension must divide by the number of ranks");
    size_t per_rank_steps = o->shape[0] / (size_t)world_size;
    int chunks_align = per_rank_steps % o->chunk[0] == 0;
    if (strcmp(o->align, "aligned") == 0 && !chunks_align)
        bench_die("--align aligned", "the time-chunk length must divide the time steps of a rank");
    if (strcmp(o->format, "zarr") == 0 && !chunks_align)
        bench_die("--align spanning", "the Zarr backend writes whole chunks, so chunks cannot span ranks");
}

static size_t first_step(size_t steps, int rank) { return steps * (size_t)rank / (size_t)world_size; }
static size_t slab_values(const slab_t *s) { return s->count[0] * s->count[1] * s->count[2] * s->count[3]; }

/* Fill in the file or store used by rank file_rank. */
static void set_target(target_t *t, const options_t *o, const char *dir, int file_rank)
{
    const char *suffix = strcmp(o->format, "zarr") == 0 ? "zarr" : "nc";

    memcpy(t->chunk, o->chunk, sizeof t->chunk);
    memcpy(t->shape, o->shape, sizeof t->shape);
    t->multi = o->multi;
    t->collective = o->collective;
    t->zstd = o->zstd;
    if (o->multi) {
        t->comm = MPI_COMM_SELF;
        t->shape[0] = first_step(o->shape[0], file_rank + 1) - first_step(o->shape[0], file_rank);
        snprintf(t->path, sizeof t->path, "%s/part_%05d.%s", dir, file_rank, suffix);
    } else {
        t->comm = MPI_COMM_WORLD;
        snprintf(t->path, sizeof t->path, "%s/data.%s", dir, suffix);
    }
}

/* MPI-IO hints come from MPI_IO_HINTS, written as key=value;key=value */
static MPI_Info make_info(void)
{
    MPI_Info info = MPI_INFO_NULL;
    const char *text = getenv("MPI_IO_HINTS");
    if (text && *text) {
        char *copy = strdup(text), *saveptr = NULL;
        MPI_Info_create(&info);
        for (char *pair = strtok_r(copy, ";", &saveptr); pair; pair = strtok_r(NULL, ";", &saveptr)) {
            char *eq = strchr(pair, '=');
            if (!eq) continue;
            *eq = '\0';
            MPI_Info_set(info, pair, eq + 1);
        }
        free(copy);
    }
    return info;
}

static double median(double *values, int n)
{
    for (int i = 1; i < n; i++) {
        double v = values[i];
        int j = i - 1;
        for (; j >= 0 && values[j] > v; j--) values[j + 1] = values[j];
        values[j + 1] = v;
    }
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

static void fsync_path(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) bench_die(path, strerror(errno));
    if (fsync(fd) != 0) bench_die("fsync", strerror(errno));
    close(fd);
}

/*
 * Make what this rank wrote durable. Only its own files are synced: syncfs would also wait for
 * everything else being written to the file system, by other jobs and users.
 */
static void sync_written(const options_t *o, const target_t *t, const slab_t *s)
{
    char path[PATH_LEN + 128];
    size_t first[4], last[4];

    if (strcmp(o->format, "zarr") != 0) {
        /* Every rank syncs, also for one shared file: on a parallel file system each client
         * node holds its own unwritten data, so a sync by rank 0 alone would not cover it. */
        fsync_path(t->path);
        return;
    }
    if (o->multi || world_rank == 0) {
        snprintf(path, sizeof path, "%s/zarr.json", t->path);
        fsync_path(path);
        snprintf(path, sizeof path, "%s/v/zarr.json", t->path);
        fsync_path(path);
    }
    for (int i = 0; i < 4; i++) {
        first[i] = s->start[i] / t->chunk[i];
        last[i] = (s->start[i] + s->count[i] - 1) / t->chunk[i];
    }
    for (size_t a = first[0]; a <= last[0]; a++)
        for (size_t b = first[1]; b <= last[1]; b++)
            for (size_t c = first[2]; c <= last[2]; c++)
                for (size_t d = first[3]; d <= last[3]; d++) {
                    snprintf(path, sizeof path, "%s/v/c/%zu/%zu/%zu/%zu", t->path, a, b, c, d);
                    fsync_path(path);
                }
}

static size_t chunks_in(const size_t shape[4], const size_t chunk[4])
{
    size_t total = 1;
    for (int i = 0; i < 4; i++) total *= (shape[i] + chunk[i] - 1) / chunk[i];
    return total;
}

static size_t count_files(const options_t *o)
{
    if (strcmp(o->format, "zarr") != 0) return o->multi ? (size_t)world_size : 1;
    if (!o->multi) return chunks_in(o->shape, o->chunk) + 2;   /* the group and array metadata */
    size_t total = 0;
    for (int r = 0; r < world_size; r++) {
        size_t local[4] = {first_step(o->shape[0], r + 1) - first_step(o->shape[0], r), o->shape[1], o->shape[2], o->shape[3]};
        total += chunks_in(local, o->chunk) + 2;
    }
    return total;
}

/* ---------------------------------------------------------------------------------------------- */
/* Files of a repetition and their pages in the page cache                                         */
/* ---------------------------------------------------------------------------------------------- */

typedef struct {
    char *paths;     /* NUL-separated */
    uint64_t len, count, bytes;
} file_list_t;

static file_list_t found;

static int add_file(const char *path, const struct stat *st, int type, struct FTW *ftw)
{
    (void)ftw;
    if (type != FTW_F) return 0;
    size_t n = strlen(path) + 1;
    char *grown = realloc(found.paths, found.len + n);
    if (!grown) bench_die("realloc", "cannot grow the file list");
    found.paths = grown;
    memcpy(found.paths + found.len, path, n);
    found.len += n;
    found.count++;
    found.bytes += (uint64_t)st->st_size;
    return 0;
}

/* Rank 0 lists the regular files below dir; with share set, every rank gets the list. */
static file_list_t list_files(const char *dir, int share)
{
    memset(&found, 0, sizeof found);
    if (world_rank == 0 && nftw(dir, add_file, 32, FTW_PHYS) != 0) bench_die("nftw", dir);
    if (share) {
        uint64_t meta[3] = {found.len, found.count, found.bytes};
        MPI_Bcast(meta, 3, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        if (world_rank != 0) {
            found.len = meta[0];
            found.count = meta[1];
            found.bytes = meta[2];
            found.paths = malloc(found.len ? found.len : 1);
            if (!found.paths) bench_die("malloc", "cannot allocate the file list");
        }
        for (uint64_t done = 0; done < found.len;) {
            int part = found.len - done > INT_MAX ? INT_MAX : (int)(found.len - done);
            MPI_Bcast(found.paths + done, part, MPI_CHAR, 0, MPI_COMM_WORLD);
            done += (uint64_t)part;
        }
    }
    return found;
}

/* Bytes of the file held in this node's page cache, from mincore over a read-only mapping. */
static uint64_t resident_bytes(int fd, off_t size)
{
    const off_t window = (off_t)1 << 30;
    const long page = sysconf(_SC_PAGESIZE);
    unsigned char *vec = malloc((size_t)(window / page) + 1);
    uint64_t pages = 0;

    if (!vec) bench_die("malloc", "cannot allocate the mincore vector");
    for (off_t offset = 0; offset < size; offset += window) {
        size_t length = (size_t)(size - offset < window ? size - offset : window);
        void *map = mmap(NULL, length, PROT_READ, MAP_SHARED, fd, offset);
        if (map == MAP_FAILED) bench_die("mmap", strerror(errno));
        if (mincore(map, length, vec) != 0) bench_die("mincore", strerror(errno));
        for (size_t i = 0; i < (length + (size_t)page - 1) / (size_t)page; i++) pages += vec[i] & 1;
        munmap(map, length);
    }
    free(vec);
    uint64_t bytes = pages * (uint64_t)page;
    return bytes < (uint64_t)size ? bytes : (uint64_t)size;
}

/*
 * Fraction of the dataset held in the page cache, averaged over the nodes of the job. The ranks of a
 * node share the files of the list. With evict set, each file is written back and its pages are
 * dropped (posix_fadvise DONTNEED), and *after is measured again.
 */
static void page_cache(const file_list_t *files, int evict, double *before, double *after)
{
    uint64_t mine[2] = {0, 0}, all[2];
    const char *path = files->paths;

    for (uint64_t i = 0; i < files->count; i++, path += strlen(path) + 1) {
        if ((int)(i % (uint64_t)node_ranks) != node_rank) continue;
        struct stat st;
        int fd = open(path, O_RDONLY);
        if (fd < 0 || fstat(fd, &st) != 0) bench_die(path, strerror(errno));
        mine[0] += resident_bytes(fd, st.st_size);
        if (evict) {
            fdatasync(fd);   /* the write already synced; this only makes sure no page is dirty */
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            mine[1] += resident_bytes(fd, st.st_size);
        }
        close(fd);
    }
    MPI_Allreduce(mine, all, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    double total = (double)files->bytes * node_count;
    *before = total > 0 ? (double)all[0] / total : 0.0;
    *after = total > 0 ? (double)all[1] / total : 0.0;
}

/* ---------------------------------------------------------------------------------------------- */
/* Slabs: each rank's part is written or read in pieces of whole time chunks                        */
/* ---------------------------------------------------------------------------------------------- */

typedef struct {
    size_t t0, t1;   /* the rank's time range, in global time */
    size_t origin;   /* global time of the first step of the file: cuts fall on its chunk grid */
    size_t steps;    /* maximum time steps per slab, a multiple of the time-chunk length */
} plan_t;

static size_t slab_steps(const options_t *o)
{
    size_t step_bytes = o->shape[1] * o->shape[2] * o->shape[3] * sizeof(float);
    if (o->slab_mib == 0 || o->op == OP_READ_TS || o->op == OP_READ_SLICE) return o->shape[0] + 1;
    size_t steps = (size_t)o->slab_mib * 1048576u / step_bytes;
    steps -= steps % o->chunk[0];
    return steps < o->chunk[0] ? o->chunk[0] : steps;
}

static size_t next_cut(const plan_t *p, size_t a)
{
    size_t b = p->origin + ((a - p->origin) / p->steps + 1) * p->steps;
    return b < p->t1 ? b : p->t1;
}

static int count_slabs(const plan_t *p)
{
    int n = 0;
    for (size_t a = p->t0; a < p->t1; a = next_cut(p, a)) n++;
    return n;
}

typedef struct {
    double open, io, close;  /* this rank: open or create, its own I/O calls, close and sync */
    double elapsed;          /* wall time of the I/O phase, from the barrier before each slab until all ranks finished it */
    /* Write only, negative (printed as null) for a read: this rank's time in gen_fill, and its wall time
     * from the barrier before the create until its data is synced, which is what a user waits for */
    double generate, total;
    int slabs;
} times_t;

/*
 * The timed I/O of one rank, slab by slab. Per slab: generate it (write), barrier, timed call, barrier;
 * the barrier keeps one rank's generation out of another rank's collective call. Ranks with fewer
 * slabs than others make empty calls when the call is collective. With expected set, each slab read
 * is compared with the generator after its timed part. Generation is timed apart (times->generate):
 * the kernel writes earlier slabs back meanwhile, so the write calls alone leave out storage work.
 */
static void io_slabs(const options_t *o, target_t *target, const slab_t *whole, const plan_t *p, float *buf,
                     float *expected, int writing, times_t *times, long long *bad)
{
    int mine = count_slabs(p), total;
    int collective_call = !o->multi && o->collective && strcmp(o->format, "zarr") != 0;
    size_t a = p->t0;

    MPI_Allreduce(&mine, &total, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    for (int k = 0; k < total; k++) {
        slab_t global = *whole, file;
        int have = k < mine;
        if (have) {
            size_t b = next_cut(p, a);
            global.start[0] = a;
            global.count[0] = b - a;
            a = b;
            file = global;
            file.start[0] -= o->multi ? p->origin : 0;
            if (writing) {
                double generated = MPI_Wtime();
                gen_fill(buf, &global, o->shape, o->smooth);
                times->generate += MPI_Wtime() - generated;
            }
        } else {
            memset(&file, 0, sizeof file);   /* an empty selection */
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();
        if (have || collective_call) {
            if (writing) o->backend->write(target, &file, buf);
            else o->backend->read(target, &file, buf);
        }
        times->io += MPI_Wtime() - start;
        MPI_Barrier(MPI_COMM_WORLD);
        times->elapsed += MPI_Wtime() - start;
        if (have && expected) {
            size_t values = slab_values(&global);
            gen_fill(expected, &global, o->shape, o->smooth);
            for (size_t i = 0; i < values; i++)
                if (buf[i] != expected[i]) (*bad)++;
        }
    }
    times->slabs = total;
}

static float *alloc_values(size_t values, const char *what)
{
    float *buf = malloc((values ? values : 1) * sizeof(float));
    if (!buf) bench_die("malloc", what);
    return buf;
}

/* Values in the largest slab of a plan over the selection whole. */
static size_t slab_capacity(const slab_t *whole, const plan_t *p)
{
    size_t steps = p->t1 - p->t0 < p->steps ? p->t1 - p->t0 : p->steps;
    return steps * whole->count[1] * whole->count[2] * whole->count[3];
}

/* The slab a rank reads, in global coordinates, and the file that holds it in the multi layout. */
static void read_slab(const options_t *o, int source, slab_t *s, int *file_rank)
{
    size_t steps = o->shape[0], levels = o->shape[1], lats = o->shape[2], lons = o->shape[3];
    size_t t0 = first_step(steps, source), t1 = first_step(steps, source + 1);

    *file_rank = source;
    if (o->op == OP_READ) {
        *s = (slab_t){{t0, 0, 0, 0}, {t1 - t0, levels, lats, lons}};
    } else if (o->op == OP_READ_TS) {
        /* One grid point per rank: all time steps of the file or, in the single layout, of the array */
        size_t y = lats * (size_t)source / (size_t)world_size + lats / (2 * (size_t)world_size);
        size_t first = o->multi ? t0 : 0, count = o->multi ? t1 - t0 : steps;
        *s = (slab_t){{first, (size_t)source % levels, y, lons / 2}, {count, 1, 1, 1}};
    } else {
        size_t t = steps / 2;
        size_t y0 = lats * (size_t)source / (size_t)world_size, y1 = lats * ((size_t)source + 1) / (size_t)world_size;
        *s = (slab_t){{t, 0, y0, 0}, {1, levels, y1 - y0, lons}};
        if (o->multi) *file_rank = (int)(t * (size_t)world_size / steps);
    }
}

static times_t run_write(const options_t *o, const char *dir, MPI_Info info, uint64_t *bytes)
{
    target_t target;
    times_t times = {0};
    size_t t0 = first_step(o->shape[0], world_rank), t1 = first_step(o->shape[0], world_rank + 1);
    slab_t whole = {{t0, 0, 0, 0}, {t1 - t0, o->shape[1], o->shape[2], o->shape[3]}};
    slab_t file = whole;
    plan_t plan = {t0, t1, o->multi ? t0 : 0, slab_steps(o)};
    float *buf = alloc_values(slab_capacity(&whole, &plan), "cannot allocate the write buffer");
    double begin, start, end;

    set_target(&target, o, dir, world_rank);
    target.info = info;
    if (o->multi) file.start[0] = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    begin = start = MPI_Wtime();
    o->backend->create(&target);
    times.open = MPI_Wtime() - start;

    io_slabs(o, &target, &whole, &plan, buf, NULL, 1, &times, NULL);

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    o->backend->close(&target);
    sync_written(o, &target, &file);
    end = MPI_Wtime();
    times.close = end - start;
    times.total = end - begin;

    *bytes = slab_values(&whole) * sizeof(float);
    free(buf);
    return times;
}

static times_t run_read(const options_t *o, const char *dir, MPI_Info info, uint64_t *bytes, long long *bad)
{
    target_t target;
    times_t times = {.generate = -1.0, .total = -1.0};   /* a read generates nothing */
    slab_t whole;
    int file_rank;
    /* With more than one node, each rank reads data written by a rank on another node */
    int shift = node_count > 1 ? node_ranks : 0;
    int source = (world_rank + shift) % world_size;
    double start;

    read_slab(o, source, &whole, &file_rank);
    plan_t plan = {whole.start[0], whole.start[0] + whole.count[0], o->multi ? first_step(o->shape[0], file_rank) : 0,
                   slab_steps(o)};
    size_t capacity = slab_capacity(&whole, &plan);
    float *buf = alloc_values(capacity, "cannot allocate the read buffer");
    float *expected = o->verify ? alloc_values(capacity, "cannot allocate the verification buffer") : NULL;
    set_target(&target, o, dir, file_rank);
    target.info = info;

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    o->backend->open_read(&target);
    times.open = MPI_Wtime() - start;

    *bad = 0;
    io_slabs(o, &target, &whole, &plan, buf, expected, 0, &times, bad);

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    o->backend->close(&target);
    times.close = MPI_Wtime() - start;

    *bytes = slab_values(&whole) * sizeof(float);
    free(buf);
    free(expected);
    return times;
}

/* Reread what was written and compare it with the generator; not part of the timed write. */
static long long verify_written(const options_t *o, const char *dir, MPI_Info info)
{
    options_t reader = *o;
    uint64_t bytes;
    long long bad;
    reader.op = OP_READ;
    reader.verify = 1;
    run_read(&reader, dir, info, &bytes, &bad);
    return bad;
}

static void print_header(const options_t *o, int rep)
{
    printf("[MPI_IO_BENCH] {\"format\":\"%s\",\"layout\":\"%s\",\"op\":\"%s\",\"rep\":%d,\"nodes\":%d,\"ranks\":%d,"
           "\"shape\":\"%zu,%zu,%zu,%zu\",\"chunk\":\"%zu,%zu,%zu,%zu\",\"align\":\"%s\",\"collective\":%d,"
           "\"compress\":\"%s\",\"data\":\"%s\",",
           o->format, o->layout, o->op_name, rep, node_count, world_size, o->shape[0], o->shape[1], o->shape[2],
           o->shape[3], o->chunk[0], o->chunk[1], o->chunk[2], o->chunk[3], o->align, o->collective, o->compress,
           o->data);
}

/* A number, or null when it does not apply (negative). */
static const char *number_or_null(char *text, size_t size, double value, const char *format)
{
    if (value < 0) return "null";
    snprintf(text, size, format, value);
    return text;
}

static void report(const options_t *o, int rep, const times_t *t, uint64_t bytes, long long bad, double cache,
                   double stored)
{
    double *all = NULL, open_max, close_max, elapsed_max, generate_max, total_max, io_max = 0.0, io_min = 0.0,
           io_median = 0.0;
    int slabs_max;
    uint64_t total_bytes;
    long long total_bad;

    if (world_rank == 0) all = malloc((size_t)world_size * sizeof(double));
    MPI_Gather(&t->io, 1, MPI_DOUBLE, all, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t->open, &open_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t->close, &close_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t->elapsed, &elapsed_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t->generate, &generate_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t->total, &total_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t->slabs, &slabs_max, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&bytes, &total_bytes, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Allreduce(&bad, &total_bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if (world_rank == 0) {
        char cache_text[32], stored_text[32], generate_text[32], total_text[32];
        io_median = median(all, world_size);
        io_min = all[0];
        io_max = all[world_size - 1];
        /* A write is durable only after the close phase, so it is part of the write's time */
        double seconds = elapsed_max + (o->op == OP_WRITE ? close_max : 0.0);
        /* The headline rate (decided 2026-11-14). A write counts its whole wall time, generation included,
         * like the Dask track: the kernel writes earlier slabs back while the next one is generated, so
         * leaving generation out would also leave out part of the storage work. A read generates nothing,
         * and its verification stays outside, as it does for the write. */
        double end_to_end = o->op == OP_WRITE ? total_max : open_max + elapsed_max + close_max;
        double gib = (double)total_bytes / 1073741824.0;
        print_header(o, rep);
        printf("\"slab_mib\":%ld,\"slabs\":%d,\"bytes\":%llu,\"stored_bytes\":%s,\"files_created\":%zu,"
               "\"t_open\":%.6f,\"t_io_elapsed\":%.6f,\"t_io_max\":%.6f,\"t_io_min\":%.6f,\"t_io_median\":%.6f,"
               "\"t_close\":%.6f,\"t_generate\":%s,\"t_total\":%s,\"bandwidth_gib_s\":%.6f,\"bandwidth_e2e_gib_s\":%.6f,"
               "\"cache_resident\":%s,\"verified\":%s,\"bad_values\":%lld}\n",
               o->slab_mib, slabs_max, (unsigned long long)total_bytes,
               number_or_null(stored_text, sizeof stored_text, stored, "%.0f"),
               o->op == OP_WRITE ? count_files(o) : (size_t)0, open_max, elapsed_max, io_max, io_min, io_median,
               close_max, number_or_null(generate_text, sizeof generate_text, generate_max, "%.6f"),
               number_or_null(total_text, sizeof total_text, total_max, "%.6f"), gib / seconds, gib / end_to_end,
               number_or_null(cache_text, sizeof cache_text, cache, "%.4f"),
               o->verify ? (total_bad == 0 ? "true" : "false") : "null", total_bad);
        fflush(stdout);
        free(all);
    }
    if (total_bad != 0) {
        MPI_Finalize();
        exit(1);
    }
}

/* --op evict: drop the dataset's pages on every node, and report how much was cached before and after. */
static void run_evict(const options_t *o, const char *dir, int rep)
{
    file_list_t files = list_files(dir, 1);
    double before, after, start, seconds, longest;

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    page_cache(&files, 1, &before, &after);
    seconds = MPI_Wtime() - start;
    MPI_Reduce(&seconds, &longest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (world_rank == 0) {
        print_header(o, rep);
        printf("\"files\":%llu,\"stored_bytes\":%llu,\"cache_before\":%.4f,\"cache_after\":%.4f,\"t_evict\":%.6f,"
               "\"verified\":null}\n",
               (unsigned long long)files.count, (unsigned long long)files.bytes, before, after, longest);
        fflush(stdout);
    }
    free(files.paths);
}

static void find_topology(void)
{
    MPI_Comm node_comm, leaders;

    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &node_rank);
    MPI_Comm_size(node_comm, &node_ranks);
    MPI_Comm_split(MPI_COMM_WORLD, node_rank == 0 ? 0 : MPI_UNDEFINED, world_rank, &leaders);
    if (leaders != MPI_COMM_NULL) {
        MPI_Comm_size(leaders, &node_count);
        MPI_Comm_free(&leaders);
    }
    MPI_Bcast(&node_count, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Comm_free(&node_comm);
}

int main(int argc, char **argv)
{
    options_t o;

    setenv("HDF5_USE_FILE_LOCKING", "FALSE", 0); /* file locks are unreliable on NFS */
    setenv("RAYON_NUM_THREADS", "1", 0);         /* zarrs: one thread per MPI rank */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    find_topology();
    parse_options(argc, argv, &o);

    MPI_Info info = make_info();
    if (world_rank == 0) {
        const char *hints = getenv("MPI_IO_HINTS");
        printf("[mpi_io_bench] backend %s, library %s, MPI-IO hints: %s, OMPI_MCA_io: %s\n", o.backend->name,
               o.backend->version(), hints && *hints ? hints : "none", getenv("OMPI_MCA_io") ? getenv("OMPI_MCA_io") : "default");
        fflush(stdout);
    }

    for (int rep = 0; rep < o.reps; rep++) {
        char dir[PATH_LEN];
        uint64_t bytes = 0;
        long long bad = 0;
        double cache = -1.0, stored = -1.0;
        times_t times;

        snprintf(dir, sizeof dir, "%s/rep%d", o.path, rep);
        if (o.op == OP_EVICT) {
            run_evict(&o, dir, rep);
            continue;
        }
        if (o.op == OP_WRITE) {
            if (world_rank == 0) {
                char command[PATH_LEN + 16];
                snprintf(command, sizeof command, "mkdir -p '%s'", dir);
                if (system(command) != 0) bench_die("mkdir", dir);
            }
            MPI_Barrier(MPI_COMM_WORLD);
            times = run_write(&o, dir, info, &bytes);
            if (world_rank == 0) {
                file_list_t files = list_files(dir, 0);
                stored = (double)files.bytes;
                free(files.paths);
            }
            if (o.verify) bad = verify_written(&o, dir, info);
        } else {
            /* Not timed: how much of the dataset the nodes hold in memory when the read starts */
            file_list_t files = list_files(dir, 1);
            double unused;
            page_cache(&files, 0, &cache, &unused);
            free(files.paths);
            times = run_read(&o, dir, info, &bytes, &bad);
        }
        report(&o, rep, &times, bytes, bad, cache, stored);
    }

    if (info != MPI_INFO_NULL) MPI_Info_free(&info);
    MPI_Finalize();
    return 0;
}
