#!/bin/bash
# Create the Python environment of the Dask benchmark from the pinned package list
# ../IO500/requirements_dask.txt, then check that the main packages import. Run it again to update the
# environment after the list changes.
#
#   ./compile.sh
#   IOBENCH_VENV=/path/to/venv PYTHON=/path/to/python3 ./compile.sh
#
# Environment variables:
#   IOBENCH_VENV   where to create the environment (default $HOME/venvs/iobench). The jobs activate
#                  the same path, so export it for sbatchman launch too if you change it
#   PYTHON         interpreter that creates a NEW environment (default: python3 from PATH). It is not
#                  used when the environment already exists. It must be Python 3.12 or newer, which the
#                  pinned packages require, and it must also run on the compute nodes.
#                  On DISI the default does not work: the system python3 is 3.9, and the Python modules
#                  crash on the compute nodes. Pass another interpreter there, for example one installed
#                  with uv:
#                    PYTHON=$HOME/.venv/bin/python ./compile.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common/compile/utils.sh"

VENV="${IOBENCH_VENV:-$HOME/venvs/iobench}"
# No personal path as the default: python3 from PATH, checked below before it is used
PYTHON="${PYTHON:-python3}"

print_header "Python environment for the Dask benchmark: $VENV"

if [[ ! -x "$VENV/bin/python" ]]; then
    check_command "$PYTHON"
    # Stop here with a clear message: with an older Python, pip fails later with "no matching distribution"
    if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
        print_error "$PYTHON is $("$PYTHON" --version 2>&1), but the pinned packages need Python 3.12 or newer."
        print_error "Set PYTHON to a newer interpreter, e.g. PYTHON=/path/to/python3.12 ./compile.sh (see the header of this script)"
        exit 1
    fi
    print_info "Creating $VENV with $("$PYTHON" --version 2>&1)"
    "$PYTHON" -m venv "$VENV"
fi
"$VENV/bin/pip" install -r "$SCRIPT_DIR/../IO500/requirements_dask.txt"
"$VENV/bin/python" -c "import dask, distributed, h5netcdf, netCDF4, xarray, zarr"
print_success "Environment ready: $VENV"
