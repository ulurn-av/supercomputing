#!/bin/bash -l
#SBATCH --partition=knl
#SBATCH --reservation=knl1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
#SBATCH --output=profile-itac-%j.out
#SBATCH --error=profile-itac-%j.err

set -e
module purge
module load oneapi/2022.3.1/ALL

export OMP_NUM_THREADS=1
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=omp
export VT_LOGFILE_FORMAT=SINGLESTF
export VT_LOGFILE_NAME=results/poisson.single.stf

read N EPS < results/parameters.txt

mpirun -trace -n 16 ./poisson "$N" "$EPS"
