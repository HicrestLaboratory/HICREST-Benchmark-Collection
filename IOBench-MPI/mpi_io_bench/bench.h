/* Shared definitions of mpi_io_bench. */
#ifndef BENCH_H
#define BENCH_H

#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define PATH_LEN 4096

/* One file or store, as seen by the ranks that access it. */
typedef struct {
    MPI_Comm comm;   /* MPI_COMM_WORLD for the single layout, MPI_COMM_SELF for the multi layout */
    MPI_Info info;
    char path[PATH_LEN];
    size_t shape[4]; /* shape of this file or store: time, level, lat, lon */
    size_t chunk[4];
    int multi;
    int collective;
    int zstd;
} target_t;

/* A hyperslab in the coordinates of the file or store. */
typedef struct {
    size_t start[4];
    size_t count[4];
} slab_t;

typedef struct {
    const char *name;
    void (*create)(target_t *t);
    void (*write)(target_t *t, const slab_t *s, const float *buf);
    void (*open_read)(target_t *t);
    void (*read)(target_t *t, const slab_t *s, float *buf);
    void (*close)(target_t *t);
    const char *(*version)(void);
} backend_t;

extern const backend_t backend_netcdf4;
extern const backend_t backend_pnetcdf;
extern const backend_t backend_zarr;

/* Fill buf with the values of slab s, given in global coordinates: the hash generator, or with smooth
 * set, the compressible generator. */
void gen_fill(float *buf, const slab_t *s, const size_t global_shape[4], int smooth);

/* Abort all ranks with a message. */
void bench_die(const char *what, const char *detail);

#endif
