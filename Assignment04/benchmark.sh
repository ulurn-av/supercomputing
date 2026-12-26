#!/bin/bash

set -euo pipefail

mkdir -p results

CSV="results/threshold.csv"

echo "processes,threshold,run,jobs,transferred,requests,rejected,time_s,correctness" > "$CSV"

for threshold in 0 1 2 4 8; do
    for run in 1 2 3; do

        echo "Threshold=$threshold Run=$run"

        output=$(mpirun -np 4 ./lab4 "$threshold")

        echo "$output"

        jobs=$(echo "$output" | awk '/^Total completed jobs:/ {print $NF}')
        transferred=$(echo "$output" | awk '/^Total transferred jobs:/ {print $NF}')
        requests=$(echo "$output" | awk '/^Total requests:/ {print $NF}')
        rejected=$(echo "$output" | awk '/^Total rejected requests:/ {print $NF}')
        time=$(echo "$output" | awk '/^Total execution time:/ {print $(NF-1)}')
        correctness=$(echo "$output" | awk '/^Correctness:/ {print $NF}')

        echo "4,$threshold,$run,$jobs,$transferred,$requests,$rejected,$time,$correctness" >> "$CSV"

    done
done

echo "Results saved to $CSV"
