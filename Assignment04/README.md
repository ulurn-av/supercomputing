# Assignment 04 — MPI + POSIX Threads

Dynamic workload balancing using MPI, POSIX Threads
and condition variables.

## Implementation

Each MPI process contains three additional threads:

- Worker — executes jobs.
- Fetcher — requests jobs when the local queue is low.
- Responder — handles incoming job requests.

Condition variables are used to avoid busy waiting.

## Build

    make

## Run

Without workload balancing:

    mpirun -np 4 ./lab4 -1

With workload balancing:

    mpirun -np 4 ./lab4 2

The last argument specifies the job request threshold.
A value of -1 disables workload balancing.

## Benchmarks

    make benchmark

Experimental results are stored in results/.

## Results

Four MPI processes, 40 jobs, three runs per configuration.

| Threshold | Mean time, s | Speedup |
|---|---:|---:|
| Disabled | 3.2660 | 1.000 |
| 0 | 2.2352 | 1.461 |
| 1 | 2.2387 | 1.459 |
| 2 | 2.2431 | 1.456 |
| 4 | 2.3085 | 1.415 |
| 8 | 2.3095 | 1.414 |

Maximum measured mean speedup: 1.461x.
Execution time reduction: 31.56%.

All 24 benchmark runs passed the job count verification.

## Environment

- Apple M3 Pro, 11 cores, ARM64
- Apple Clang 21.0.0
- Open MPI 5.0.11
- MPI_THREAD_MULTIPLE
- C++17

## Author

Andrei Voronin
Novosibirsk State University
Faculty of Mechanics and Mathematics
Group 23137
