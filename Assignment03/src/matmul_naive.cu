
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>

using BASE_TYPE = float;

constexpr int BLOCK_SIZE = 16;

// Based on Chapter 6 of Tumakov et al., 2022.
__global__ void matrixMult(
    const BASE_TYPE* A,
    const BASE_TYPE* B,
    BASE_TYPE* C,
    int Acols,
    int Bcols
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int aStart = row * Acols;

    BASE_TYPE result = 0;

    for (int k = 0; k < Acols; ++k)
        result += A[aStart + k] * B[k * Bcols + col];

    C[row * Bcols + col] = result;
}

int toMultiple(int n, int b) {
    return ((n + b - 1) / b) * b;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char** argv) {
    int N = argc > 1 ? std::atoi(argv[1]) : 128;

    if (N <= 0 || N % BLOCK_SIZE != 0) {
        std::cerr << "Matrix size must be a positive multiple of BLOCK_SIZE.\n";
        return 1;
    }

    int Arows = toMultiple(N, BLOCK_SIZE);
    int Acols = toMultiple(N, BLOCK_SIZE);
    int Bcols = toMultiple(N, BLOCK_SIZE);

    size_t Asize = static_cast<size_t>(Arows) * Acols * sizeof(BASE_TYPE);
    size_t Bsize = static_cast<size_t>(Acols) * Bcols * sizeof(BASE_TYPE);
    size_t Csize = static_cast<size_t>(Arows) * Bcols * sizeof(BASE_TYPE);

    std::vector<BASE_TYPE> A(Arows * Acols);
    std::vector<BASE_TYPE> B(Acols * Bcols);
    std::vector<BASE_TYPE> C(Arows * Bcols);

    // Same initialization as in CPU benchmark
    std::mt19937 rng(42);
    std::uniform_real_distribution<BASE_TYPE> dist(-1, 1);

    // Interleaved initialization, matching our square CPU test
    for (size_t i = 0; i < std::max(A.size(), B.size()); ++i) {
        if (i < A.size()) A[i] = dist(rng);
        if (i < B.size()) B[i] = dist(rng);
    }

    BASE_TYPE *d_A, *d_B, *d_C;

    check(cudaMalloc(&d_A, Asize));
    check(cudaMalloc(&d_B, Bsize));
    check(cudaMalloc(&d_C, Csize));

    check(cudaMemcpy(d_A, A.data(), Asize,
                     cudaMemcpyHostToDevice));

    check(cudaMemcpy(d_B, B.data(), Bsize,
                     cudaMemcpyHostToDevice));

    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);

    dim3 blocksPerGrid(
        Bcols / BLOCK_SIZE,
        Arows / BLOCK_SIZE
    );

    // Warm-up
    matrixMult<<<blocksPerGrid, threadsPerBlock>>>(
        d_A, d_B, d_C, Acols, Bcols
    );

    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    // Measure kernel execution time using CUDA Events.
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    std::vector<float> times;

    for (int run = 0; run < 7; ++run) {
        check(cudaEventRecord(start));

        matrixMult<<<blocksPerGrid, threadsPerBlock>>>(
            d_A, d_B, d_C, Acols, Bcols
        );

        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));

        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms);
    }

    std::sort(times.begin(), times.end());
    float kernel_ms = times[times.size() / 2];

    double gflops =
        2.0 * Arows * Acols * Bcols / (kernel_ms * 1e6);

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));

    std::cout << "Kernel median: " << kernel_ms << " ms\n";
    std::cout << "GFLOPS: " << gflops << '\n';

    check(cudaMemcpy(C.data(), d_C, Csize,
                     cudaMemcpyDeviceToHost));

    // CPU reference and verification
    BASE_TYPE max_error = 0;
    bool correct = true;

    for (int i = 0; i < Arows; ++i) {
        for (int j = 0; j < Bcols; ++j) {
            BASE_TYPE sum = 0;

            for (int k = 0; k < Acols; ++k)
                sum += A[i * Acols + k] * B[k * Bcols + j];

            BASE_TYPE value = C[i * Bcols + j];
            BASE_TYPE error = std::fabs(sum - value);
            max_error = std::max(max_error, error);

            if (!std::isfinite(value) ||
                error > 1e-4f * std::max(BASE_TYPE(1), std::fabs(sum)))
                correct = false;
        }
    }

    std::cout << "A: " << Arows << " x " << Acols << '\n';
    std::cout << "B: " << Acols << " x " << Bcols << '\n';

    std::cout << "Grid: "
              << blocksPerGrid.x << " x "
              << blocksPerGrid.y << '\n';

    std::cout << "C[0]: " << C[0] << '\n';
    std::cout << "Max error: " << max_error << '\n';
    std::cout << "Verification: "
              << (correct ? "PASSED" : "FAILED") << '\n';

    check(cudaFree(d_A));
    check(cudaFree(d_B));
    check(cudaFree(d_C));

    return correct ? 0 : 1;
}
