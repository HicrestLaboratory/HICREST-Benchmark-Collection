/* PnetCDF backend (classic CDF-5 format). PnetCDF has no chunking or compression. */
#include <pnetcdf.h>

#include "bench.h"

static int ncid, varid;

static void check(int status, const char *what)
{
    if (status != NC_NOERR) bench_die(what, ncmpi_strerror(status));
}

static void to_offsets(const slab_t *s, MPI_Offset start[4], MPI_Offset count[4])
{
    for (int i = 0; i < 4; i++) {
        start[i] = (MPI_Offset)s->start[i];
        count[i] = (MPI_Offset)s->count[i];
    }
}

static void pn_create(target_t *t)
{
    static const char *names[4] = {"time", "level", "lat", "lon"};
    int dims[4];

    if (t->zstd) bench_die("pnetcdf", "PnetCDF has no compression");
    check(ncmpi_create(t->comm, t->path, NC_CLOBBER | NC_64BIT_DATA, t->info, &ncid), "ncmpi_create");
    for (int i = 0; i < 4; i++) check(ncmpi_def_dim(ncid, names[i], (MPI_Offset)t->shape[i], &dims[i]), "ncmpi_def_dim");
    check(ncmpi_def_var(ncid, "v", NC_FLOAT, 4, dims, &varid), "ncmpi_def_var");
    check(ncmpi_set_fill(ncid, NC_NOFILL, NULL), "ncmpi_set_fill");   /* PnetCDF's default, stated as in netcdf4 */
    check(ncmpi_enddef(ncid), "ncmpi_enddef");
    if (!t->collective) check(ncmpi_begin_indep_data(ncid), "ncmpi_begin_indep_data");
}

static void pn_write(target_t *t, const slab_t *s, const float *buf)
{
    MPI_Offset start[4], count[4];
    to_offsets(s, start, count);
    if (t->collective)
        check(ncmpi_put_vara_float_all(ncid, varid, start, count, buf), "ncmpi_put_vara_float_all");
    else
        check(ncmpi_put_vara_float(ncid, varid, start, count, buf), "ncmpi_put_vara_float");
}

static void pn_open_read(target_t *t)
{
    check(ncmpi_open(t->comm, t->path, NC_NOWRITE, t->info, &ncid), "ncmpi_open");
    check(ncmpi_inq_varid(ncid, "v", &varid), "ncmpi_inq_varid");
    if (!t->collective) check(ncmpi_begin_indep_data(ncid), "ncmpi_begin_indep_data");
}

static void pn_read(target_t *t, const slab_t *s, float *buf)
{
    MPI_Offset start[4], count[4];
    to_offsets(s, start, count);
    if (t->collective)
        check(ncmpi_get_vara_float_all(ncid, varid, start, count, buf), "ncmpi_get_vara_float_all");
    else
        check(ncmpi_get_vara_float(ncid, varid, start, count, buf), "ncmpi_get_vara_float");
}

static void pn_close(target_t *t)
{
    if (!t->collective) check(ncmpi_end_indep_data(ncid), "ncmpi_end_indep_data");
    check(ncmpi_close(ncid), "ncmpi_close");
}

static const char *pn_version(void) { return ncmpi_inq_libvers(); }

const backend_t backend_pnetcdf = {"pnetcdf", pn_create, pn_write, pn_open_read, pn_read, pn_close, pn_version};
