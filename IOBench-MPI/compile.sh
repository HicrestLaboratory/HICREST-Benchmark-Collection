#!/bin/bash
# Build mpi_io_bench and the zarrs C library it uses for Zarr. The result is ./build/mpi_io_bench.
#
# Needs mpicc, nc-config (netCDF-C built for parallel I/O) and PnetCDF from the software stack, and a
# Rust toolchain (cargo, in $HOME/.cargo/bin or on PATH) to build zarrs_ffi:
#   source ../IO500/env_disi.sh       # DISI: sets PNETCDF_DIR and puts mpicc and nc-config on PATH
#   ./compile.sh
# On DISI, build on a compute node, so the binary matches the nodes that run it:
#   srun -p short -N1 -n1 -c8 --gres=gpu:0 -t 00:14:00 bash -c "source ../IO500/env_disi.sh && NPROC=8 ./compile.sh"
#
# Environment variables:
#   PNETCDF_DIR    required: PnetCDF built with the MPI in use
#   ZARRS_COMMIT   zarrs_ffi commit to build (default: the zarrs_ffi 0.10 release)
#   NPROC          parallel make jobs (default: all CPUs, from nproc)
#   CFLAGS         compiler flags for mpi_io_bench (default -O2 -g)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common/compile/utils.sh"

# Commit of the zarrs_ffi 0.10 release
ZARRS_COMMIT="${ZARRS_COMMIT:-ce141aaa09f850ccb9db461549cd7324f89ff243}"
export ZARRS_DIR="$SCRIPT_DIR/zarrs_ffi"
export PATH="$HOME/.cargo/bin:$PATH"

print_header "Building mpi_io_bench"

check_command git
check_command mpicc
check_command make
check_command nc-config
check_command cargo

if [[ -z "$PNETCDF_DIR" ]]; then
    print_error "PNETCDF_DIR must be set (on DISI: source ../IO500/env_disi.sh)"
    exit 1
fi

if [[ ! -d "$ZARRS_DIR/.git" ]]; then
    print_info "Cloning zarrs_ffi into $ZARRS_DIR"
    git clone https://github.com/zarrs/zarrs_ffi.git "$ZARRS_DIR"
fi
git -C "$ZARRS_DIR" checkout --quiet "$ZARRS_COMMIT"
(cd "$ZARRS_DIR" && cargo build --release --features cbindgen --features zarrs/zstd)

# Always relink, so the binary's library path points to this zarrs_ffi
make -C "$SCRIPT_DIR/mpi_io_bench" clean
make -C "$SCRIPT_DIR/mpi_io_bench" -j"${NPROC:-$(nproc)}"

check_file "$SCRIPT_DIR/build/mpi_io_bench"
print_success "Binary: $SCRIPT_DIR/build/mpi_io_bench"
