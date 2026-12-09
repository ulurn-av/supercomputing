# Assignment 00 — Introduction to OpenMP

## Overview

This assignment introduces the fundamental concepts of shared-memory parallel programming using OpenMP.

The implementation includes 19 examples covering parallel execution, synchronization, data-sharing attributes, task-based parallelism, vectorization, and performance optimization.

## Topics

- Parallel regions and thread management
- Shared and private variables
- Parallel loops and reduction
- Barriers and critical sections
- Parallel sections and tasks
- Data races and deadlocks
- SIMD vectorization
- Loop scheduling
- Parallel optimization of the Jacobi method

## Project Structure

- `main.cpp` — implementation of OpenMP examples.
- `example19_heavy.cpp` — computationally intensive modification of Example 19.
- `Makefile` — build configuration.
- `run.py` — automated execution of examples.
- `results.txt` — experimental results.

## Environment

- CPU: Apple M3 Pro (11 cores)
- Architecture: ARM64
- OS: macOS
- Compiler: Apple Clang 21
- OpenMP runtime: LLVM libomp
- Compiler optimization: `-O3`

## Build and Run

Install the OpenMP runtime on macOS:

```bash
brew install libomp
```

Build the project:

```bash
make
```

Check the OpenMP configuration:

```bash
./lab0 0
```

Run an individual example:

```bash
./lab0 19
```

Run all experiments:

```bash
make run
```

## CPU Utilization Experiment

Example 19 was modified by introducing a computationally intensive pure function.

The sequential and parallel implementations processed 100 elements, performing 50 million iterations per element.

| Metric | Sequential | OpenMP |
|---|---:|---:|
| Threads | 1 | 11 |
| CPU utilization (snapshot) | 100.1% | 1040% |
| Execution time, s | 90.1861 | 12.7919 |
| Computed result | 256557123 | 256557123 |

The parallel execution time is the median of two completed runs. The sequential execution time is based on one completed run.

- Speedup: 7.05x
- Parallel efficiency: 64.1%
- Execution time reduction: 85.8%

## Conclusion

The experiments demonstrate the benefits of shared-memory parallelism and the importance of synchronization and workload distribution.

The modified Example 19 achieved a significant speedup while preserving the computational result.

The experiments also illustrate common parallel programming issues, including data races and potential deadlocks.
