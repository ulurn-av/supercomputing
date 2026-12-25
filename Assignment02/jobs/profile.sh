#!/bin/bash -l
#SBATCH --partition=knl
#SBATCH --reservation=knl1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --time=00:30:00
#SBATCH --job-name=poisson-profile
#SBATCH --output=profile-%j.out
#SBATCH --error=profile-%j.err
set -euo pipefail
module purge
module load oneapi/2022.3.1/ALL
# MPE must be installed for and compatible with the loaded MPI implementation.
if ! command -v mpecc >/dev/null 2>&1; then
    echo "MPE compiler wrapper unavailable; check cluster modules or install MPE compatible with Intel MPI."
    exit 1
fi
read -r N EPS < results/parameters.txt
export OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1
export I_MPI_PIN=1 I_MPI_PIN_DOMAIN=omp
# The .cpp extension selects C++; link its standard library explicitly for a C wrapper.
mpecc -mpilog -O3 -std=c++11 -fopenmp main.cpp -lstdc++ -o poisson_profile
mpirun -n 16 ./poisson_profile "$N" "$EPS"
echo "Use Jumpshot to inspect the generated trace."
