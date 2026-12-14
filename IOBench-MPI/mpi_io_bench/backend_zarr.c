/*
 * Zarr v3 backend through the zarrs C API. The first rank of the communicator creates the store and
 * its metadata, then each rank writes only the chunks it owns, so no locking is needed.
 * The store is a group holding the array "v", the layout xarray reads and writes.
 * Chunks spanning ranks would need read-modify-write across ranks, so they are rejected in main.c.
 */
#include <errno.h>
#include <string.h>
#include <sys/stat.h>

#include "bench.h"
#include "zarrs.h"

static ZarrsStorage storage;
static ZarrsArray array;

static void check(ZarrsResult result, const char *what)
{
    if (result != ZARRS_SUCCESS) bench_die(what, zarrsLastError());
}

static void open_store(target_t *t)
{
    check(zarrsCreateStorageFilesystem(t->path, &storage), "zarrsCreateStorageFilesystem");
    check(zarrsOpenArrayRW(storage, "/v", &array), "zarrsOpenArrayRW");
}

static void zarr_create(target_t *t)
{
    int rank;
    MPI_Comm_rank(t->comm, &rank);
    if (rank == 0) {
        char json[2048];
        ZarrsStorage s;
        ZarrsArray a;
        ZarrsGroup g;
        const char *compressor = t->zstd ? ",{\"name\":\"zstd\",\"configuration\":{\"level\":1,\"checksum\":false}}" : "";

        if (mkdir(t->path, 0777) != 0 && errno != EEXIST) bench_die(t->path, strerror(errno));
        snprintf(json, sizeof json,
                 "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%zu,%zu,%zu,%zu],\"data_type\":\"float32\","
                 "\"chunk_grid\":{\"name\":\"regular\",\"configuration\":{\"chunk_shape\":[%zu,%zu,%zu,%zu]}},"
                 "\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},"
                 "\"fill_value\":0.0,\"codecs\":[{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}}%s],"
                 "\"attributes\":{},\"dimension_names\":[\"time\",\"level\",\"lat\",\"lon\"]}",
                 t->shape[0], t->shape[1], t->shape[2], t->shape[3],
                 t->chunk[0], t->chunk[1], t->chunk[2], t->chunk[3], compressor);
        check(zarrsCreateStorageFilesystem(t->path, &s), "zarrsCreateStorageFilesystem");
        check(zarrsCreateGroupRW(s, "/", "{\"zarr_format\":3,\"node_type\":\"group\",\"attributes\":{}}", &g), "zarrsCreateGroupRW");
        check(zarrsGroupStoreMetadata(g), "zarrsGroupStoreMetadata");
        zarrsDestroyGroup(g);
        check(zarrsCreateArrayRW(s, "/v", json, &a), "zarrsCreateArrayRW");
        check(zarrsArrayStoreMetadata(a), "zarrsArrayStoreMetadata");
        zarrsDestroyArray(a);
        zarrsDestroyStorage(s);
    }
    MPI_Barrier(t->comm);
    open_store(t);
}

static size_t slab_bytes(const slab_t *s)
{
    return s->count[0] * s->count[1] * s->count[2] * s->count[3] * sizeof(float);
}

static void zarr_write(target_t *t, const slab_t *s, const float *buf)
{
    uint64_t start[4], shape[4];
    (void)t;
    for (int i = 0; i < 4; i++) {
        start[i] = s->start[i];
        shape[i] = s->count[i];
    }
    check(zarrsArrayStoreSubset(array, 4, start, shape, slab_bytes(s), (const uint8_t *)buf), "zarrsArrayStoreSubset");
}

static void zarr_read(target_t *t, const slab_t *s, float *buf)
{
    uint64_t start[4], shape[4];
    (void)t;
    for (int i = 0; i < 4; i++) {
        start[i] = s->start[i];
        shape[i] = s->count[i];
    }
    check(zarrsArrayRetrieveSubset(array, 4, start, shape, slab_bytes(s), (uint8_t *)buf), "zarrsArrayRetrieveSubset");
}

static void zarr_close(target_t *t)
{
    (void)t;
    zarrsDestroyArray(array);
    zarrsDestroyStorage(storage);
}

#ifndef ZARRS_FFI_VERSION
#define ZARRS_FFI_VERSION "unknown"
#endif

/* zarrsVersion*() report the zarrs crate; the zarrs_ffi version comes from its Cargo.toml (Makefile) */
static const char *zarr_version(void)
{
    static char text[64];
    snprintf(text, sizeof text, "zarrs %u.%u.%u (zarrs_ffi %s)", zarrsVersionMajor(), zarrsVersionMinor(),
             zarrsVersionPatch(), ZARRS_FFI_VERSION);
    return text;
}

const backend_t backend_zarr = {"zarr", zarr_create, zarr_write, open_store, zarr_read, zarr_close, zarr_version};
