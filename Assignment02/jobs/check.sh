#!/bin/bash -l
#SBATCH --partition=knl
#SBATCH --reservation=knl1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
#SBATCH --job-name=poisson-check
#SBATCH --output=check-%j.out
#SBATCH --error=check-%j.err
set -euo pipefail
module purge
module load oneapi/2022.3.1/ALL
hostname
slurmd -C
mpicxx --version
make -B
export OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1
export I_MPI_PIN=1 I_MPI_PIN_DOMAIN=omp
mpirun -n 1 ./poisson 33
mpirun -n 2 ./poisson 33
mpirun -n 4 ./poisson 33
OMP_NUM_THREADS=2 mpirun -n 2 ./poisson 33
