#!/bin/bash -l
#SBATCH --partition=knl
#SBATCH --reservation=knl1
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --time=01:00:00
#SBATCH --job-name=poisson-hybrid
#SBATCH --output=hybrid-%j.out
#SBATCH --error=hybrid-%j.err
set -euo pipefail
module purge
module load oneapi/2022.3.1/ALL
scontrol show hostnames "$SLURM_JOB_NODELIST"
slurmd -C
mpicxx --version
make -B
mkdir -p results
read -r N EPS < results/parameters.txt
REPEATS=${REPEATS:-1}
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
export I_MPI_PIN=1 I_MPI_PIN_DOMAIN=omp
# Same allocated core budget (16 per node, 64 total) for all configurations.
# Intel MPI's -ppn controls the number of ranks per node.
head -n1 results/mpi.csv > results/hybrid.csv
for ((repeat=1; repeat<=REPEATS; repeat++)); do
    for t in 1 2 4 8 16; do
        ppn=$((16 / t))
        p=$((4 * ppn))
        export OMP_NUM_THREADS="$t"
        mpirun -n "$p" -ppn "$ppn" ./poisson "$N" "$EPS" | tee -a results/hybrid_raw.log | awk -F, '$1 ~ /^[0-9]+$/ && NF==14' >> results/hybrid.csv
    done
done
cat results/hybrid.csv
# Check actual process placement and thread counts.
awk -F, 'NR>1 && ($7!=4 || $3!=$4 || $8!=$9 || $2*$3!=64 || $8*$3!=16) {print "Unexpected placement:",$0; bad=1} END{exit bad}' results/hybrid.csv
