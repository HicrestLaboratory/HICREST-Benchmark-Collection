#!/bin/bash
# Build the IO500 benchmark (IOR, mdtest, md-workbench, pfind and the io500 driver) into ./io500.
#
# Run it where the internet is reachable (a login node): prepare.sh clones IOR and pfind from GitHub.
# It needs git, make, autoreconf and the mpicc of the MPI the jobs will use.
#
#   source env_disi.sh                                       # DISI
#   ml gcc/12.2.0 openmpi/4.1.6--gcc--12.2.0-cuda-12.2       # Leonardo, for example
#   ./compile.sh
#
# Environment variables, all optional:
#   IO500_TAG                  IO500 release to build (default io500-sc26_v4). Results are comparable
#                              only between runs built from the same tag
#   IOR_EXTRA_CONFIGURE_FLAGS  extra flags for IOR's configure, for example "--with-cuda", which the
#                              setup_run.sh option --gpu-buffers needs
#   IO500_EXTRA_CFLAGS         extra compiler flags for the io500 driver (read by prepare.sh)
#   IO500_EXTRA_LDFLAGS        extra linker flags for the io500 driver (read by prepare.sh)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common/compile/utils.sh"

# Pin the release used for the current IO500 list. Bump this when a new list opens
# (tags look like io500-isc26, io500-sc26_vN). Results are only comparable within a tag.
IO500_TAG="${IO500_TAG:-io500-sc26_v4}"
IO500_DIR="$SCRIPT_DIR/io500"

print_header "Building IO500 ($IO500_TAG)"

check_command git
check_command mpicc
check_command make
check_command autoreconf

if [[ ! -d "$IO500_DIR/.git" ]]; then
    print_info "Cloning IO500 into $IO500_DIR"
    git clone https://github.com/IO500/io500.git "$IO500_DIR"
fi

cd "$IO500_DIR"
git fetch --tags --quiet
git checkout --quiet "$IO500_TAG"
print_info "IO500 source at $(git describe --tags)"

# prepare.sh downloads the IOR/pfind commits pinned by this IO500 release and builds everything.
# It honours IOR_EXTRA_CONFIGURE_FLAGS, IO500_EXTRA_CFLAGS, IO500_EXTRA_LDFLAGS.
./prepare.sh

check_file "$IO500_DIR/io500"
print_success "IO500 binary: $IO500_DIR/io500"
print_success "Helpers:      $(ls "$IO500_DIR/bin" | tr '\n' ' ')"
