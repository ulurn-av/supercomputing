#!/bin/bash -l
#SBATCH --partition=knl
#SBATCH --reservation=knl1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --time=01:00:00
#SBATCH --job-name=poisson-mpi
#SBATCH --output=benchmark-%j.out
#SBATCH --error=benchmark-%j.err
set -euo pipefail
module purge
module load oneapi/2022.3.1/ALL
hostname
slurmd -C
mpicxx --version
make -B
mkdir -p results
export OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1
export I_MPI_PIN=1 I_MPI_PIN_DOMAIN=omp

# Adjust N only during calibration, then keep it fixed for all configurations.
N=${N:-256}
EPS=${EPS:-1e-8}
REPEATS=${REPEATS:-1}
while :; do
    mpirun -n 1 ./poisson "$N" "$EPS" | tee results/calibration.csv
    seconds=$(awk -F, '$1 ~ /^[0-9]+$/ {print $11}' results/calibration.csv)
    if [[ -z "$seconds" ]]; then echo "Missing solver time"; exit 1; fi
    if awk -v t="$seconds" 'BEGIN {exit !(t>=30)}'; then break; fi
    N=$((N + 32))
    if ((N > 512)); then echo "Calibration exceeded N=512; adjust manually"; exit 1; fi
done
printf '%s %s\n' "$N" "$EPS" > results/parameters.txt
head -n1 results/calibration.csv > results/mpi.csv
tail -n1 results/calibration.csv >> results/mpi.csv

for ((repeat=1; repeat<=REPEATS; repeat++)); do
    for p in 1 2 4 8 16; do
        if ((repeat == 1 && p == 1)); then continue; fi
        mpirun -n "$p" ./poisson "$N" "$EPS" | tee -a results/mpi_raw.log | awk -F, '$1 ~ /^[0-9]+$/ && NF==14' >> results/mpi.csv
    done
done
cat results/mpi.csv
