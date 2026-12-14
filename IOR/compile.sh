#!/bin/bash
# Build IOR with the POSIX, MPI-IO, HDF5 and PnetCDF backends.
#
# It uses the IOR commit pinned by IO500 io500-sc26_v4, so that both benchmarks run the same code, plus
# patches/ncmpi_read_fixes.patch for two bugs in the PnetCDF backend, which IO500 does not use.
# The result is ./ior-full/install/bin/ior. It needs git, make, autoreconf and mpicc.
#
#   source ../IO500/env_disi.sh       # DISI: sets HDF5_DIR and PNETCDF_DIR
#   ./compile.sh
#
# Environment variables:
#   HDF5_DIR      required: parallel HDF5 built with the MPI in use (include/ and lib/ below it)
#   PNETCDF_DIR   required: PnetCDF built with the MPI in use
#   IOR_COMMIT    IOR commit or tag to build (default: the one IO500 io500-sc26_v4 pins). The patch
#                 must still apply to it
#   NPROC         parallel make jobs (default: all CPUs, from nproc)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common/compile/utils.sh"

IOR_COMMIT="${IOR_COMMIT:-e4e457852b2f1173bb6dc73}"
IOR_DIR="$SCRIPT_DIR/ior-full"

print_header "Building IOR ($IOR_COMMIT)"

check_command git
check_command mpicc
check_command make
check_command autoreconf

if [[ -z "$HDF5_DIR" || -z "$PNETCDF_DIR" ]]; then
    print_error "HDF5_DIR and PNETCDF_DIR must be set (on DISI: source ../IO500/env_disi.sh)"
    exit 1
fi

if [[ ! -d "$IOR_DIR/.git" ]]; then
    print_info "Cloning IOR into $IOR_DIR"
    git clone https://github.com/hpc/ior.git "$IOR_DIR"
fi

cd "$IOR_DIR"
git checkout --quiet -- src/aiori-NCMPI.c      # undo an earlier patch, so this script can run again
git checkout --quiet "$IOR_COMMIT"
git apply "$SCRIPT_DIR/patches/ncmpi_read_fixes.patch"

./bootstrap
./configure --prefix="$IOR_DIR/install" --with-mpiio --with-hdf5 --with-ncmpi \
    CPPFLAGS="-I$HDF5_DIR/include -I$PNETCDF_DIR/include" \
    LDFLAGS="-L$HDF5_DIR/lib -L$PNETCDF_DIR/lib"
make -j"${NPROC:-$(nproc)}"
make install

check_file "$IOR_DIR/install/bin/ior"
print_success "IOR binary: $IOR_DIR/install/bin/ior"
