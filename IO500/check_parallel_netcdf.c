/*
 * A3 smoke test: every rank writes its slab of a 1-D float variable to one
 * shared file, reads it back and checks the values, once with netCDF-4 and
 * once with PnetCDF. Exits non-zero if any value differs.
 *
 * Usage: srun --mpi=pmix -N 2 --ntasks-per-node=4 --cpus-per-task=1 --gres=gpu:0 ./check_parallel_netcdf <shared dir>
 */
#include <mpi.h>
#include <netcdf.h>
#include <netcdf_par.h>
#include <pnetcdf.h>
#include <stdio.h>
#include <unistd.h>

#define SLAB_LEN 1024
#define PATH_LEN 4096

static void check_nc(int status, const char *call)
{
    if (status != NC_NOERR) {
        fprintf(stderr, "%s: %s\n", call, nc_strerror(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void check_pn(int status, const char *call)
{
    if (status != NC_NOERR) {
        fprintf(stderr, "%s: %s\n", call, ncmpi_strerror(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static float expected_value(int rank, int i)
{
    return (float)(rank * SLAB_LEN + i);
}

static void fill_slab(float *buf, int rank)
{
    for (int i = 0; i < SLAB_LEN; i++)
        buf[i] = expected_value(rank, i);
}

static int count_mismatches(const float *buf, int rank)
{
    int bad = 0;
    for (int i = 0; i < SLAB_LEN; i++)
        if (buf[i] != expected_value(rank, i))
            bad++;
    return bad;
}

static int test_netcdf4(const char *path, int rank, int nprocs)
{
    float out[SLAB_LEN], in[SLAB_LEN];
    size_t start = (size_t)rank * SLAB_LEN, count = SLAB_LEN;
    int ncid, dimid, varid;

    fill_slab(out, rank);
    check_nc(nc_create_par(path, NC_NETCDF4 | NC_CLOBBER, MPI_COMM_WORLD, MPI_INFO_NULL, &ncid),
             "nc_create_par");
    check_nc(nc_def_dim(ncid, "x", (size_t)nprocs * SLAB_LEN, &dimid), "nc_def_dim");
    check_nc(nc_def_var(ncid, "v", NC_FLOAT, 1, &dimid, &varid), "nc_def_var");
    check_nc(nc_enddef(ncid), "nc_enddef");
    check_nc(nc_var_par_access(ncid, varid, NC_COLLECTIVE), "nc_var_par_access");
    check_nc(nc_put_vara_float(ncid, varid, &start, &count, out), "nc_put_vara_float");
    check_nc(nc_close(ncid), "nc_close");

    MPI_Barrier(MPI_COMM_WORLD);

    check_nc(nc_open_par(path, NC_NOWRITE, MPI_COMM_WORLD, MPI_INFO_NULL, &ncid), "nc_open_par");
    check_nc(nc_inq_varid(ncid, "v", &varid), "nc_inq_varid");
    check_nc(nc_var_par_access(ncid, varid, NC_COLLECTIVE), "nc_var_par_access");
    check_nc(nc_get_vara_float(ncid, varid, &start, &count, in), "nc_get_vara_float");
    check_nc(nc_close(ncid), "nc_close");

    return count_mismatches(in, rank);
}

static int test_pnetcdf(const char *path, int rank, int nprocs)
{
    float out[SLAB_LEN], in[SLAB_LEN];
    MPI_Offset start = (MPI_Offset)rank * SLAB_LEN, count = SLAB_LEN;
    int ncid, dimid, varid;

    fill_slab(out, rank);
    check_pn(ncmpi_create(MPI_COMM_WORLD, path, NC_CLOBBER | NC_64BIT_DATA, MPI_INFO_NULL, &ncid),
             "ncmpi_create");
    check_pn(ncmpi_def_dim(ncid, "x", (MPI_Offset)nprocs * SLAB_LEN, &dimid), "ncmpi_def_dim");
    check_pn(ncmpi_def_var(ncid, "v", NC_FLOAT, 1, &dimid, &varid), "ncmpi_def_var");
    check_pn(ncmpi_enddef(ncid), "ncmpi_enddef");
    check_pn(ncmpi_put_vara_float_all(ncid, varid, &start, &count, out), "ncmpi_put_vara_float_all");
    check_pn(ncmpi_close(ncid), "ncmpi_close");

    MPI_Barrier(MPI_COMM_WORLD);

    check_pn(ncmpi_open(MPI_COMM_WORLD, path, NC_NOWRITE, MPI_INFO_NULL, &ncid), "ncmpi_open");
    check_pn(ncmpi_inq_varid(ncid, "v", &varid), "ncmpi_inq_varid");
    check_pn(ncmpi_get_vara_float_all(ncid, varid, &start, &count, in), "ncmpi_get_vara_float_all");
    check_pn(ncmpi_close(ncid), "ncmpi_close");

    return count_mismatches(in, rank);
}

/* Prints the outcome on rank 0, removes the file, and returns the global mismatch count. */
static int finish(const char *name, const char *path, int local_bad, int rank, int nprocs)
{
    int total_bad = 0;

    MPI_Allreduce(&local_bad, &total_bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) {
        if (total_bad == 0)
            printf("par_nc: %s OK (%d ranks)\n", name, nprocs);
        else
            printf("par_nc: %s FAILED (%d values differ)\n", name, total_bad);
        unlink(path);
    }
    return total_bad;
}

int main(int argc, char **argv)
{
    char nc4_path[PATH_LEN], pn_path[PATH_LEN];
    int rank, nprocs, total_bad = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc != 2) {
        if (rank == 0)
            fprintf(stderr, "usage: %s <dir on a shared file system>\n", argv[0]);
        MPI_Finalize();
        return 2;
    }

    snprintf(nc4_path, sizeof nc4_path, "%s/par_nc_netcdf4.nc", argv[1]);
    snprintf(pn_path, sizeof pn_path, "%s/par_nc_pnetcdf.nc", argv[1]);

    total_bad += finish("netCDF-4", nc4_path, test_netcdf4(nc4_path, rank, nprocs), rank, nprocs);
    total_bad += finish("PnetCDF", pn_path, test_pnetcdf(pn_path, rank, nprocs), rank, nprocs);

    MPI_Finalize();
    return total_bad == 0 ? 0 : 1;
}
