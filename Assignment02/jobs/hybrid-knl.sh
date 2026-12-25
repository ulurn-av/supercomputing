#!/bin/bash -l
#SBATCH --partition=knl
#SBATCH --reservation=knl1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
#SBATCH --output=hybrid-knl-%j.out
#SBATCH --error=hybrid-knl-%j.err

set -eo pipefail
module purge
module load oneapi/2022.3.1/ALL

export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=omp
export OMP_DYNAMIC=FALSE

read N EPS < results/parameters.txt
head -n1 results/mpi.csv > results/hybrid_knl.csv

for t in 1 2 4 8 16; do
    p=$((16/t))
    OMP_NUM_THREADS=$t mpirun -n "$p" ./poisson "$N" "$EPS" \
      | awk -F, '$1 ~ /^[0-9]+$/ && NF==14' \
      >> results/hybrid_knl.csv
done

cat results/hybrid_knl.csv
