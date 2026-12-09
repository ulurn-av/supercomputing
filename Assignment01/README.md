# Assignment 01 — Parallel Ray Tracing with OpenMP

## Overview

This assignment investigates the performance of parallel ray tracing using OpenMP.

The implementation is based on the [Mini-Rt](https://github.com/georgy-schukin/mini-rt) library. The main rendering loop was parallelized to distribute pixel computations across multiple CPU threads.

## Objectives

- Parallelize the sequential ray tracing algorithm.
- Compare OpenMP scheduling strategies.
- Investigate the impact of chunk size.
- Evaluate the `collapse(2)` clause.
- Measure execution time, speedup, and parallel efficiency.
- Verify the correctness of parallel computations.

## Implementation

Two approaches to loop parallelization were implemented:

```cpp
#pragma omp parallel for schedule(runtime)
```

```cpp
#pragma omp parallel for collapse(2) schedule(runtime)
```

The `schedule(runtime)` clause allows scheduling parameters to be changed without recompiling the program.

## Environment

- CPU: Apple M3 Pro (11 cores)
- Architecture: ARM64
- OS: macOS
- Compiler: Apple Clang 21
- OpenMP runtime: LLVM libomp
- Build system: CMake
- Compiler optimization: `-O3`

## Build

Install dependencies:

```bash
brew install cmake libomp
```

Configure and build the project:

```bash
cmake -S src -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLIBOMP_ROOT="$(brew --prefix libomp)"

cmake --build build -j 11
```

## Usage

Run the sequential implementation:

```bash
./build/test/minirt-test 2000 2000 1
```

Run the parallel implementation:

```bash
OMP_NUM_THREADS=11 \
OMP_DYNAMIC=FALSE \
OMP_SCHEDULE=dynamic,100 \
RT_COLLAPSE=1 \
./build/test/minirt-test-omp 2000 2000 1
```

Command-line arguments:

- Image width
- Image height
- Number of samples per pixel

Environment variables:

| Variable | Description |
|---|---|
| `OMP_NUM_THREADS` | Requested number of OpenMP threads |
| `OMP_DYNAMIC` | Dynamic adjustment of the thread team size |
| `OMP_SCHEDULE` | Scheduling strategy and chunk size |
| `RT_COLLAPSE` | Enable or disable loop collapsing |

## Benchmark

Run the automated benchmark:

```bash
python3 benchmark.py
```

Experimental parameters:

- Image resolution: 2000 × 2000
- Samples per pixel: 1
- Thread counts: 1, 2, 4, 8, 11
- Scheduling strategies: static, dynamic, guided
- Explicit chunk sizes: 1, 10, 100
- Loop collapsing: enabled and disabled
- Repetitions per configuration: 3
- Total parallel configurations: 100
- Total parallel measurements: 300

The median execution time was used for performance comparison.

Detailed results are available in [benchmark_results.csv](./benchmark_results.csv).

## Performance Results

| Configuration | Threads | Time, s | Speedup |
|---|---:|---:|---:|
| Sequential | 1 | 1.7250 | 1.00x |
| Static | 4 | 0.6931 | 2.49x |
| Dynamic, chunk 100, collapse | 4 | 0.4311 | 4.00x |
| Dynamic, chunk 1, no collapse | 8 | 0.2800 | 6.16x |
| Dynamic, chunk 10, no collapse | 11 | 0.2407 | 7.17x |
| Dynamic, chunk 100, collapse | 11 | 0.2397 | 7.20x |

Best measured configuration:

- Threads: 11
- Schedule: `dynamic,100`
- Collapse: enabled
- Speedup: 7.20x
- Parallel efficiency: 65.4%

## Rendering Results

### Sequential Implementation

![Sequential rendering](./results/sequential.jpg)

### Parallel Implementation

![Parallel rendering](./results/parallel.jpg)

All 100 tested configurations produced JPEG files identical to the sequential reference, verified using SHA-256 checksums.

## Conclusion

Dynamic scheduling provides effective workload balancing because the computational cost of individual pixels varies depending on ray intersections, reflections, and refractions.

The experiments demonstrate that scheduling strategy, chunk size, and loop collapsing significantly affect rendering performance.

The best measured configuration achieved a speedup of approximately 7.2x on the Apple M3 Pro processor.

## Credits

The original ray tracing library was developed by [Georgy Schukin](https://github.com/georgy-schukin).

This assignment extends Mini-Rt with OpenMP parallelization and automated performance benchmarking.
