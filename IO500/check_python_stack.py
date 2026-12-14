"""A3 smoke test: write a small dask.array to Zarr and NetCDF through xarray, read both back, compare.

Usage: python check_python_stack.py <dir on a shared file system>
"""
import shutil
import sys
import tempfile
from pathlib import Path

import dask.array as da
import numpy as np
import xarray as xr

N_VALUES = 1_000_000


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2

    data = da.arange(N_VALUES, chunks=N_VALUES // 10, dtype="f4")
    dataset = xr.Dataset({"v": (("x",), data)})
    expected = data.compute()

    workdir = Path(tempfile.mkdtemp(prefix="py_check_", dir=sys.argv[1]))
    try:
        zarr_path = workdir / "check.zarr"
        netcdf_path = workdir / "check.nc"
        dataset.to_zarr(zarr_path, mode="w")
        dataset.to_netcdf(netcdf_path)

        with xr.open_zarr(zarr_path) as stored:
            zarr_ok = np.array_equal(stored["v"].values, expected)
        with xr.open_dataset(netcdf_path, chunks={}) as stored:
            netcdf_ok = np.array_equal(stored["v"].values, expected)
    finally:
        shutil.rmtree(workdir)

    print(f"py_check: Zarr {'OK' if zarr_ok else 'FAILED'}")
    print(f"py_check: NetCDF {'OK' if netcdf_ok else 'FAILED'}")
    return 0 if zarr_ok and netcdf_ok else 1


if __name__ == "__main__":
    sys.exit(main())
