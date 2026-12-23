
#include <iostream>
#include <iomanip>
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

// Chapter 7: same tiling algorithm, square blocks and divisible dimensions.
__global__ void matrixMultTiled(const float* A, const float* B,
                               float* C, int Acols, int Bcols) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * BLOCK_SIZE + ty;
    int col = blockIdx.x * BLOCK_SIZE + tx;

    int aBegin = blockIdx.y * BLOCK_SIZE * Acols;
    int bBegin = blockIdx.x * BLOCK_SIZE;

    __shared__ float aTile[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float bTile[BLOCK_SIZE][BLOCK_SIZE];

    float sum = 0.0f;

    for (int offset = 0; offset < Acols; offset += BLOCK_SIZE) {
        // Each thread loads one element from each input tile.
        aTile[ty][tx] = A[aBegin + ty * Acols + offset + tx];
        bTile[ty][tx] = B[bBegin + (offset + ty) * Bcols + tx];

        // Wait until the entire pair of tiles has been loaded.
        __syncthreads();

        for (int k = 0; k < BLOCK_SIZE; ++k)
            sum += aTile[ty][k] * bTile[k][tx];

        // Finish reading before the next iteration overwrites the tiles.
        __syncthreads();
    }

    C[row * Bcols + col] = sum;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

void matmulCPU(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

double measureKernel(bool tiled, const float* d_A, const float* d_B,
                     float* d_C, int N, dim3 grid, dim3 block,
                     cudaEvent_t start, cudaEvent_t stop) {
    check(cudaEventRecord(start));

    if (tiled)
        matrixMultTiled<<<grid, block>>>(d_A, d_B, d_C, N, N);
    else
        matrixMult<<<grid, block>>>(d_A, d_B, d_C, N, N);

    check(cudaGetLastError());
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));

    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

bool verify(const std::vector<float>& reference,
            const std::vector<float>& result, float& max_error) {
    bool correct = true;
    max_error = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        float err = std::fabs(reference[i] - result[i]);
        max_error = std::max(max_error, err);
        if (!std::isfinite(result[i]) ||
            err > 1e-4f * std::max(1.0f, std::fabs(reference[i])))
            correct = false;
    }
    return correct;
}

bool benchmark(int N) {
    const size_t count = static_cast<size_t>(N) * N;
    const size_t bytes = count * sizeof(float);

    std::vector<float> A(count), B(count), reference(count);
    std::vector<float> C_naive(count), C_tiled(count);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < count; ++i) {
        A[i] = dist(rng);
        B[i] = dist(rng);
    }

    // CPU reference, outside GPU timings.
    matmulCPU(A.data(), B.data(), reference.data(), N);

    float *d_A, *d_B, *d_naive, *d_tiled;
    check(cudaMalloc(&d_A, bytes));
    check(cudaMalloc(&d_B, bytes));
    check(cudaMalloc(&d_naive, bytes));
    check(cudaMalloc(&d_tiled, bytes));

    check(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(N / BLOCK_SIZE, N / BLOCK_SIZE);

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    // Warm up both kernels.
    measureKernel(false, d_A, d_B, d_naive, N, grid, block, start, stop);
    measureKernel(true, d_A, d_B, d_tiled, N, grid, block, start, stop);

    std::vector<double> naive_times, tiled_times;

    // Alternate launch order to reduce systematic timing bias.
    for (int r = 0; r < 7; ++r) {
        if (r % 2 == 0) {
            naive_times.push_back(measureKernel(false, d_A, d_B, d_naive,
                                                N, grid, block, start, stop));
            tiled_times.push_back(measureKernel(true, d_A, d_B, d_tiled,
                                                N, grid, block, start, stop));
        } else {
            tiled_times.push_back(measureKernel(true, d_A, d_B, d_tiled,
                                                N, grid, block, start, stop));
            naive_times.push_back(measureKernel(false, d_A, d_B, d_naive,
                                                N, grid, block, start, stop));
        }
    }

    check(cudaMemcpy(C_naive.data(), d_naive, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(C_tiled.data(), d_tiled, bytes, cudaMemcpyDeviceToHost));

    float error_naive, error_tiled;
    bool ok_naive = verify(reference, C_naive, error_naive);
    bool ok_tiled = verify(reference, C_tiled, error_tiled);

    double naive_ms = median(naive_times);
    double tiled_ms = median(tiled_times);
    double operations = 2.0 * N * N * N;

    std::cout << N << ',' << BLOCK_SIZE << ','
              << naive_ms << ',' << tiled_ms << ','
              << operations / (naive_ms * 1e6) << ','
              << operations / (tiled_ms * 1e6) << ','
              << naive_ms / tiled_ms << ','
              << error_naive << ',' << error_tiled << ','
              << ok_naive << ',' << ok_tiled << '\n';

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(d_A));
    check(cudaFree(d_B));
    check(cudaFree(d_naive));
    check(cudaFree(d_tiled));

    return ok_naive && ok_tiled;
}

int main() {
    check(cudaSetDevice(0));
    std::cout << std::setprecision(9);
    std::cout << "N,block,naive_ms,tiled_ms,naive_gflops,tiled_gflops,"
                 "speedup_tiled,max_error_naive,max_error_tiled,"
                 "verified_naive,verified_tiled\n";

    for (int N : {128, 256, 512, 1024}) {
        if (!benchmark(N)) {
            std::cerr << "Verification failed at N=" << N << '\n';
            return 1;
        }
    }
    return 0;
}
