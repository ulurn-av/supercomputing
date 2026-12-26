#!/bin/bash

set -euo pipefail

mkdir -p results

CSV="results/baseline.csv"

echo "processes,run,jobs,time_s,correctness" > "$CSV"

for processes in 1 2 4; do
    for run in 1 2 3; do

        output=$(mpirun -np "$processes" ./lab4 -1)

        echo "$output"

        jobs=$(echo "$output" | awk '/^Total completed jobs:/ {print $NF}')
        time=$(echo "$output" | awk '/^Total execution time:/ {print $(NF-1)}')
        correctness=$(echo "$output" | awk '/^Correctness:/ {print $NF}')

        echo "$processes,$run,$jobs,$time,$correctness" >> "$CSV"

    done
done
