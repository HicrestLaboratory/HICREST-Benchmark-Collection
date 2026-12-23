# HICREST Custom Graph500

## Upstream Graph500 on Monte Cimone SG2044

The original `jobs.yaml` and `compile.sh` remain the HICREST custom
NetGraph500 workflow. The SG2044 files use upstream Graph500 3.0.1:

- `configs_mc_sg2044.yaml`
- `compile_upstream.yaml`
- `jobs_mc_sg2044.yaml`
- `campaign_mc_sg2044.yaml`

Compile and run from the repository root:

```bash
cd Graph500
sbatchman init
sbatchman set-cluster-name mc-SG2044
sbatchman configure -f configs_mc_sg2044.yaml
cd ..
sbatchman campaign Graph500/campaign_mc_sg2044.yaml
```

The MPI-only upstream implementation uses one MPI rank per core:

| Nodes | Cores/ranks | Memory represented | Scale |
| ---: | ---: | ---: | ---: |
| 1 | 32 | 64 GiB | 27 |
| 1 | 64 | 128 GiB | 28 |
| 2 | 128 | 256 GiB | 29 |

The scale is the largest power-of-two Graph500 problem whose documented
`256 * 2^scale` byte graph size does not exceed 70% of the represented memory.
The actual graph sizes are 32, 64, and 128 GiB respectively.

The build uses the EPI RVV 1.0 Clang toolchain through Open MPI 5.0.6
`mpicc`, with
`-march=rv64gc`, `-mepi`, loop vectorization, and the EPI LLVM optimization
flags. Upstream source is provided by the `graph500-upstream` submodule pinned
at tag `3.0.1`; the existing `NetGraph500` submodule is not used.

Jobs load the MPI module inside the compute-node batch script and launch with:

```bash
module load openmpi-5.0.6
srun --overlap --mpi=pmix ...
```

This is the verified multi-node path on the peak partition. Direct login-node
PMIx launches and Open MPI 4.1.1 are not used.

Before running `compile.sh` make sure that you have:
- cmake
- mpicc

For instance:
```bash
# Leonardo
ml gcc/12.2.0 openmpi/4.1.6--gcc--12.2.0-cuda-12.2 cmake/3.27.9
```