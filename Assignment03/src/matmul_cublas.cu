
#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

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

// Check status returned by the cuBLAS library.
void checkBlas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cuBLAS error: " << static_cast<int>(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

void multiplyCuBLAS(cublasHandle_t handle, const float* d_A,
                    const float* d_B, float* d_C, int N) {
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Row-major buffers are interpreted as transposed column-major matrices.
    // (A * B)^T = B^T * A^T, so the order of the input pointers is reversed.
    checkBlas(cublasSgemm(handle,
                         CUBLAS_OP_N, CUBLAS_OP_N,
                         N, N, N,
                         &alpha,
                         d_B, N,
                         d_A, N,
                         &beta,
                         d_C, N));
}

// Method 0: naive; 1: tiled; 2: cuBLAS.
double measureKernel(int method, cublasHandle_t handle,
                     const float* d_A, const float* d_B,
                     float* d_C, int N, dim3 grid, dim3 block,
                     cudaEvent_t start, cudaEvent_t stop) {
    check(cudaEventRecord(start));

    if (method == 0)
        matrixMult<<<grid, block>>>(d_A, d_B, d_C, N, N);
    else if (method == 1)
        matrixMultTiled<<<grid, block>>>(d_A, d_B, d_C, N, N);
    else
        multiplyCuBLAS(handle, d_A, d_B, d_C, N);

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

bool benchmark(int N, cublasHandle_t handle) {
    const size_t count = static_cast<size_t>(N) * N;
    const size_t bytes = count * sizeof(float);

    std::vector<float> A(count), B(count), reference(count);
    std::vector<float> results[3];
    for (auto& result : results)
        result.resize(count);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < count; ++i) {
        A[i] = dist(rng);
        B[i] = dist(rng);
    }

    matmulCPU(A.data(), B.data(), reference.data(), N);

    float *d_A, *d_B, *d_C[3];
    check(cudaMalloc(&d_A, bytes));
    check(cudaMalloc(&d_B, bytes));
    for (int method = 0; method < 3; ++method)
        check(cudaMalloc(&d_C[method], bytes));

    check(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(N / BLOCK_SIZE, N / BLOCK_SIZE);

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    // Warm up each implementation.
    for (int method = 0; method < 3; ++method)
        measureKernel(method, handle, d_A, d_B, d_C[method], N,
                      grid, block, start, stop);

    std::vector<double> times[3];

    // Rotate the method order; each method is measured seven times.
    for (int r = 0; r < 7; ++r) {
        for (int j = 0; j < 3; ++j) {
            int method = (r + j) % 3;
            times[method].push_back(
                measureKernel(method, handle, d_A, d_B, d_C[method], N,
                              grid, block, start, stop));
        }
    }

    double ms[3];
    float errors[3];
    bool correct[3];

    for (int method = 0; method < 3; ++method) {
        check(cudaMemcpy(results[method].data(), d_C[method], bytes,
                         cudaMemcpyDeviceToHost));
        ms[method] = median(times[method]);
        correct[method] = verify(reference, results[method], errors[method]);
    }

    double operations = 2.0 * N * N * N;
    std::cout << N << ',' << BLOCK_SIZE;
    for (int method = 0; method < 3; ++method)
        std::cout << ',' << ms[method];
    for (int method = 0; method < 3; ++method)
        std::cout << ',' << operations / (ms[method] * 1e6);

    std::cout << ',' << ms[0] / ms[2] << ',' << ms[1] / ms[2];
    for (float error : errors)
        std::cout << ',' << error;
    for (bool ok : correct)
        std::cout << ',' << ok;
    std::cout << '\n';

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(d_A));
    check(cudaFree(d_B));
    for (int method = 0; method < 3; ++method)
        check(cudaFree(d_C[method]));

    return correct[0] && correct[1] && correct[2];
}

int main() {
    check(cudaSetDevice(0));

    cublasHandle_t handle;
    checkBlas(cublasCreate(&handle));
    checkBlas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    checkBlas(cublasSetStream(handle, 0));

    std::cout << std::setprecision(9);
    std::cout << "N,block,naive_ms,tiled_ms,cublas_ms,"
                 "naive_gflops,tiled_gflops,cublas_gflops,"
                 "speedup_cublas_vs_naive,speedup_cublas_vs_tiled,"
                 "max_error_naive,max_error_tiled,max_error_cublas,"
                 "verified_naive,verified_tiled,verified_cublas\n";

    for (int N : {128, 256, 512, 1024}) {
        if (!benchmark(N, handle)) {
            std::cerr << "Verification failed at N=" << N << '\n';
            checkBlas(cublasDestroy(handle));
            return 1;
        }
    }

    checkBlas(cublasDestroy(handle));
    return 0;
}
