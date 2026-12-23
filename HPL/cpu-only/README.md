# High-Performance LINPACK (CPU-only)

Before running `compile.sh` make sure that you have:
- gcc
- mpicc

To download and compile the official benchmark use `compile.sh`, providing the proper arguments.

For instance:
```bash
# Leonardo
ml gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 openblas/0.3.26--nvhpc--24.5 
./compile.sh x86_64 /leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/nvhpc-24.5/openblas-0.3.26-w3alzpga4fq43or2nu7763np2dpmiipt/lib openblas /leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/nvhpc-24.5/openblas-0.3.26-w3alzpga4fq43or2nu7763np2dpmiipt/include /leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/nvhpc-24.5-torlmnyzcexnrs6pq4cccabv7ehkv3xy/Linux_x86_64/24.5/comm_libs/12.4/hpcx/hpcx-2.19/ompi/lib mpi /leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/nvhpc-24.5-torlmnyzcexnrs6pq4cccabv7ehkv3xy/Linux_x86_64/24.5/comm_libs/12.4/hpcx/hpcx-2.19/ompi/include
```

## Monte Cimone SG2044

The SG2044 workflow compiles HPL on the `peak` compute nodes and builds one
binary for each supported BLAS:

- OpenBLAS: `$HOME/software_env/OpenBLAS/riscv64/RISCV64_ZVL128B/v0.3.34`
- BLIS: `$HOME/software_env/blis/riscv64/rv64iv/2.1`

The compiler expected by [jobs_mc_sg2044.yaml](jobs_mc_sg2044.yaml) is:

```text
$HOME/software_env/llvm-EPI-rvv1/bin/clang
```

The MPI runtime must be selected inside the compute-node batch script:

```bash
module load openmpi-5.0.6
srun --overlap --mpi=pmix --cpu-bind=none ./xhpl_openblas
```

Do not use direct login-node `srun --mpi=pmix` for diagnostics: the verified
compute-node batch environment and the login-node Slurm installation have
different PMIx runtimes.

Update the corresponding entries in
[jobs_mc_sg2044.yaml](jobs_mc_sg2044.yaml) if a different
installed version is required. Missing compiler or BLAS paths cause the
compile job to stop with an error.

From the repository root, configure sbatchman for `mc-SG2044`, then run the
compile and experiment steps in order:

```bash
cd HPL/cpu-only
sbatchman init
sbatchman configure -f configs.yaml
cd ../..
sbatchman campaign HPL/campaign.yaml
```

The campaign installs each BLAS implementation on an SG2044 compute node
before compiling HPL against it. OpenBLAS and BLIS installations run
sequentially to avoid concurrent updates to their shared source directories.
Existing source trees are reused non-interactively.

The experiment matrix uses total MPI ranks:

| Nodes | Cores | MPI ranks | OpenMP threads/rank |
| ---: | ---: | ---: | ---: |
| 1 | 32 | 1 | 32 |
| 1 | 32 | 2 | 16 |
| 1 | 64 | 1 | 64 |
| 1 | 64 | 2 | 32 |
| 2 | 128 | 2 | 64 |

Each case runs with OpenBLAS and BLIS. `OMP_PROC_BIND` is `spread`, and the
BLAS libraries are built with OpenMP multithreading. Each MPI rank receives
`OMP_NUM_THREADS=cpus_per_rank`, so all allocated CPUs are used by BLAS
threads.

The generated `HPL.dat` sweeps `NB=64,128,256,512`, sets `PFACT=2`,
`RFACT=2`, and `BCAST=1`, and sizes the matrix to 70% of the weak-scaling
memory budget:

| Cores | Memory represented | Matrix target |
| ---: | ---: | ---: |
| 32 | 64 GB | ~44.8 GB |
| 64 | 128 GB | ~89.6 GB |
| 128 | 256 GB | ~179.2 GB |

`N` is rounded down to a multiple of 512, making it aligned with every swept
NB value.

For the legacy matrix, launch `sbatchman launch -f jobs.yaml` after compiling the corresponding
`xhpl` binary.
