#!/bin/bash
# Software stack for the I/O benchmarks on DISI, defined in spack_disi.yaml.
# Source this file, do not execute it:
#
#   source env_disi.sh
#
# No EasyBuild modules are used: GCC, OpenMPI, HDF5 and Python from those modules
# crash with "Illegal instruction" on gpu[00-02].

command -v module >/dev/null 2>&1 && module purge

# Where Spack is installed: $SPACK_ROOT when it is set, otherwise $HOME/spack.
# If your Spack is somewhere else, export SPACK_ROOT before sourcing this file AND before
# `sbatchman launch`: the jobs source this file too, and they inherit the variable from the shell that
# launches them. Spack's own setup script exports SPACK_ROOT as well, so a shell that has sourced this
# file once needs nothing more.
_spack_root="${SPACK_ROOT:-$HOME/spack}"
if ! source "$_spack_root/share/spack/setup-env.sh" || ! spack env activate iobench; then
    echo "env_disi.sh: no Spack in $_spack_root (set SPACK_ROOT to its folder), or no Spack environment named iobench in it." >&2
    echo "env_disi.sh: to build the stack, see README.md, section 'DISI cluster constraints'." >&2
    unset _spack_root
    return 1
fi
unset _spack_root

# Programs compiled outside Spack find the libraries and headers through these.
_view="$SPACK_ENV/.spack-env/view"
export LD_LIBRARY_PATH="$_view/lib:$_view/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HDF5_DIR="$_view"
export NETCDF_DIR="$_view"
export PNETCDF_DIR="$_view"
unset _view
