# Assignment 03 — CUDA Matrix Multiplication

## Overview

This assignment investigates the performance of square FP32 matrix multiplication on an NVIDIA GPU. A sequential CPU implementation is compared with a naive CUDA kernel, a tiled CUDA kernel using shared memory, and cuBLAS.

## Objectives

- Implement and verify matrix multiplication on the CPU and GPU.
- Investigate the impact of data transfers and allocation overhead.
- Compare naive CUDA, shared-memory tiling, and cuBLAS.
- Evaluate thread block sizes and performance for large matrices.
- Profile CUDA operations using Nsight Systems and Nsight Compute and analyze the results with the Roofline model.

## Environment

- GPU: NVIDIA Tesla T4 (40 SMs, 2560 CUDA cores, compute capability 7.5).
- Platform: Google Colab, Ubuntu 24.04.5 LTS.
- Compilers: CUDA Toolkit 13.0 (nvcc), GCC 13.3.
- Profiling: NVIDIA Nsight Systems and Nsight Compute.
- Optimization: `-O3`; GPU architecture: `sm_75`.

## Implementation

| File | Description |
| --- | --- |
| `src/vector_add.cu` | CUDA environment check |
| `src/matmul_cpu.cpp` | Sequential CPU reference |
| `src/matmul_naive.cu` | Naive CUDA matrix multiplication |
| `src/matmul_naive_end_to_end.cu` | Kernel, transfer and allocation timings |
| `src/matmul_tiled.cu` | Comparison of naive and shared-memory kernels |
| `src/matmul_cublas.cu` | Comparison with cuBLAS SGEMM |
| `src/matmul_blocks.cu` | Block size experiments |
| `src/matmul_large.cu` | Large matrix benchmarks and profiler workloads |

## Build and Usage

The complete experiment is available in [Google Colab](https://colab.research.google.com/drive/1LQfpzKQSBcdu_z_kSn5cNRAeSVvVKgHk). The local copy is [Assignment03_CUDA.ipynb](Assignment03_CUDA.ipynb). Select a GPU runtime and run the cells in order. Some final analysis cells use saved measured data if runtime files are unavailable.

On a Linux machine with an NVIDIA GPU and the CUDA Toolkit:

```bash
cd Assignment03
mkdir -p build
g++ -O3 -std=c++17 src/matmul_cpu.cpp -o build/matmul_cpu
for name in vector_add matmul_naive matmul_naive_end_to_end matmul_tiled matmul_blocks; do
    nvcc -O3 -std=c++17 -arch=sm_75 src/$name.cu -o build/$name
done
for name in matmul_cublas matmul_large; do
    nvcc -O3 -std=c++17 -arch=sm_75 src/$name.cu -lcublas -o build/$name
done
```

Change `sm_75` as appropriate for other GPUs.

```bash
./build/vector_add
./build/matmul_cpu
./build/matmul_naive 1024
./build/matmul_naive_end_to_end
./build/matmul_tiled
./build/matmul_cublas
./build/matmul_blocks
./build/matmul_large 4096 cublas 3
```

The large-matrix benchmark accepts matrix size, method (naive, tiled, cublas), and repetition count. Running it with no arguments executes the complete large-matrix series.

## Performance Results

Median timings from the recorded repeat series; all large-matrix configurations passed sampled reference checks (320 elements per result).

| Matrix size | Naive, ms | Tiled, ms | cuBLAS, ms |
| ---: | ---: | ---: | ---: |
| 1024 | 4.15 | 3.19 | 0.55 |
| 4096 | 221.6 | 148.3 | 18.7 |
| 8192 | 1879.2 | 1241.0 | 317.8 |
| 12288 | 7324.7 | 4469.0 | 1038.0 |

The table shows kernel times, not end-to-end execution times. Results vary between runs in the shared Colab environment.

![Large matrix performance](results/matmul_large_performance.png)

The fastest measured block size in the block-size experiment was 32 × 32 for both custom kernels at the tested sizes. For N = 12288, cuBLAS was about 7.06 times faster than naive CUDA in kernel time and 5.30 times faster when allocation and transfers were included.

## Profiling

- Nsight Systems: kernel durations, memory transfers and CUDA API overhead.
- Nsight Compute: achieved occupancy, DRAM traffic, cache behavior and SM frequency.
- Roofline: comparison of measured FP32 throughput with nominal hardware ceilings.

![Roofline](results/matmul_roofline.png)

The measured cuBLAS performance decreased for N = 8192 relative to N = 4096. During profiling, the SM frequency was also lower. The precise cause of the frequency change was not established.

## Results

The [results directory](results/) contains the recorded CSV datasets, profiler text output, and graphs. The first and repeat large-matrix series are stored separately. The large-matrix performance graph and summary CSV use the repeat series. No new GPU timings were generated during repository packaging.

## References

- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)
- Williams, Waterman, Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures. Communications of the ACM, 2009. DOI: 10.1145/1498765.1498785.
