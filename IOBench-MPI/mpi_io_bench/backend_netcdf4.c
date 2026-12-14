/* netCDF-4 backend: one shared file through nc_create_par, or one file per rank through nc_create. */
#include <netcdf.h>
#include <netcdf_filter.h>
#include <netcdf_meta.h>
#include <netcdf_par.h>

#include "bench.h"

static int ncid, varid;

static void check(int status, const char *what)
{
    if (status != NC_NOERR) bench_die(what, nc_strerror(status));
}

static void set_access(const target_t *t)
{
    if (!t->multi)
        check(nc_var_par_access(ncid, varid, t->collective ? NC_COLLECTIVE : NC_INDEPENDENT), "nc_var_par_access");
}

static void nc4_create(target_t *t)
{
    static const char *names[4] = {"time", "level", "lat", "lon"};
    int dims[4];

    if (t->multi)
        check(nc_create(t->path, NC_NETCDF4 | NC_CLOBBER, &ncid), "nc_create");
    else
        check(nc_create_par(t->path, NC_NETCDF4 | NC_CLOBBER, t->comm, t->info, &ncid), "nc_create_par");
    for (int i = 0; i < 4; i++) check(nc_def_dim(ncid, names[i], t->shape[i], &dims[i]), "nc_def_dim");
    check(nc_def_var(ncid, "v", NC_FLOAT, 4, dims, &varid), "nc_def_var");
    check(nc_def_var_chunking(ncid, varid, NC_CHUNKED, t->chunk), "nc_def_var_chunking");
    /* Every value is written, so no fill values: with them, creating the file writes the whole
     * array once, outside the timed write */
    check(nc_def_var_fill(ncid, varid, NC_NOFILL, NULL), "nc_def_var_fill");
    if (t->zstd) {
#if defined(NC_HAS_ZSTD) && NC_HAS_ZSTD
        check(nc_def_var_zstandard(ncid, varid, 1), "nc_def_var_zstandard");
#else
        bench_die("netcdf4", "this netCDF-C was built without zstd");
#endif
    }
    check(nc_enddef(ncid), "nc_enddef");
    set_access(t);
}

static void nc4_write(target_t *t, const slab_t *s, const float *buf)
{
    (void)t;
    check(nc_put_vara_float(ncid, varid, s->start, s->count, buf), "nc_put_vara_float");
}

static void nc4_open_read(target_t *t)
{
    if (t->multi)
        check(nc_open(t->path, NC_NOWRITE, &ncid), "nc_open");
    else
        check(nc_open_par(t->path, NC_NOWRITE, t->comm, t->info, &ncid), "nc_open_par");
    check(nc_inq_varid(ncid, "v", &varid), "nc_inq_varid");
    set_access(t);
}

static void nc4_read(target_t *t, const slab_t *s, float *buf)
{
    (void)t;
    check(nc_get_vara_float(ncid, varid, s->start, s->count, buf), "nc_get_vara_float");
}

static void nc4_close(target_t *t)
{
    (void)t;
    check(nc_close(ncid), "nc_close");
}

static const char *nc4_version(void) { return nc_inq_libvers(); }

const backend_t backend_netcdf4 = {"netcdf4", nc4_create, nc4_write, nc4_open_read, nc4_read, nc4_close, nc4_version};
