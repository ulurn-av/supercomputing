
#include <iostream>
#include <chrono>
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

// CUDA error handling
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - start
    ).count();
}

double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void matmulCPU(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}

// Copies, kernel and result transfer. Device memory is preallocated.
void gpuPipeline(const float* A, const float* B, float* C,
                 float* d_A, float* d_B, float* d_C,
                 int N, size_t bytes, dim3 grid, dim3 block) {
    check(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_B, B, bytes, cudaMemcpyHostToDevice));

    matrixMult<<<grid, block>>>(d_A, d_B, d_C, N, N);
    check(cudaGetLastError());

    // Synchronous D2H copy waits for the result in the default stream.
    check(cudaMemcpy(C, d_C, bytes, cudaMemcpyDeviceToHost));
}

bool benchmark(int N) {
    constexpr int repeats = 7;

    size_t count = static_cast<size_t>(N) * N;
    size_t bytes = count * sizeof(float);

    std::vector<float> A(count), B(count), C_cpu(count), C_gpu(count);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < count; ++i) {
        A[i] = dist(rng);
        B[i] = dist(rng);
    }

    // CPU warm-up and benchmark.
    matmulCPU(A.data(), B.data(), C_cpu.data(), N);
    std::vector<double> cpu_times;
    for (int r = 0; r < repeats; ++r) {
        auto start = Clock::now();
        matmulCPU(A.data(), B.data(), C_cpu.data(), N);
        cpu_times.push_back(elapsed_ms(start));
    }

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(N / BLOCK_SIZE, N / BLOCK_SIZE);

    float *d_A, *d_B, *d_C;
    check(cudaMalloc(&d_A, bytes));
    check(cudaMalloc(&d_B, bytes));
    check(cudaMalloc(&d_C, bytes));

    // Warm up the GPU before collecting timings.
    gpuPipeline(A.data(), B.data(), C_gpu.data(),
                d_A, d_B, d_C, N, bytes, grid, block);

    cudaEvent_t start_event, stop_event;
    check(cudaEventCreate(&start_event));
    check(cudaEventCreate(&stop_event));

    std::vector<double> h2d_times, kernel_times, d2h_times, e2e_times;
    std::vector<double> full_times;

    // Measure phases separately.
    for (int r = 0; r < repeats; ++r) {
        auto start = Clock::now();

        check(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaDeviceSynchronize());

        h2d_times.push_back(elapsed_ms(start));

        check(cudaEventRecord(start_event));
        matrixMult<<<grid, block>>>(d_A, d_B, d_C, N, N);
        check(cudaGetLastError());
        check(cudaEventRecord(stop_event));
        check(cudaEventSynchronize(stop_event));

        float kernel_ms = 0;
        check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event));
        kernel_times.push_back(kernel_ms);

        start = Clock::now();
        check(cudaMemcpy(C_gpu.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        d2h_times.push_back(elapsed_ms(start));
    }

    // End-to-end, preallocated device buffers.
    for (int r = 0; r < repeats; ++r) {
        auto start = Clock::now();
        gpuPipeline(A.data(), B.data(), C_gpu.data(),
                    d_A, d_B, d_C, N, bytes, grid, block);
        e2e_times.push_back(elapsed_ms(start));
    }

    check(cudaEventDestroy(start_event));
    check(cudaEventDestroy(stop_event));
    check(cudaFree(d_A));
    check(cudaFree(d_B));
    check(cudaFree(d_C));

    // Full GPU operation, including allocation and deallocation.
    // The CUDA context has already been initialized.
    for (int r = 0; r < repeats; ++r) {
        auto start = Clock::now();

        check(cudaMalloc(&d_A, bytes));
        check(cudaMalloc(&d_B, bytes));
        check(cudaMalloc(&d_C, bytes));

        gpuPipeline(A.data(), B.data(), C_gpu.data(),
                    d_A, d_B, d_C, N, bytes, grid, block);

        check(cudaFree(d_A));
        check(cudaFree(d_B));
        check(cudaFree(d_C));

        full_times.push_back(elapsed_ms(start));
    }

    float max_error = 0.0f;
    bool correct = true;
    for (size_t i = 0; i < count; ++i) {
        float err = std::fabs(C_cpu[i] - C_gpu[i]);
        max_error = std::max(max_error, err);
        if (!std::isfinite(C_gpu[i]) ||
            err > 1e-4f * std::max(1.0f, std::fabs(C_cpu[i])))
            correct = false;
    }

    const double cpu = median(cpu_times);
    const double h2d = median(h2d_times);
    const double kernel = median(kernel_times);
    const double d2h = median(d2h_times);
    const double e2e = median(e2e_times);
    const double full = median(full_times);

    std::cout << N << ',' << BLOCK_SIZE << ','
              << cpu << ',' << h2d << ',' << kernel << ',' << d2h << ','
              << e2e << ',' << full << ','
              << cpu / kernel << ',' << cpu / e2e << ',' << cpu / full << ','
              << 2.0 * N * N * N / (kernel * 1e6) << ','
              << max_error << ',' << correct << '\n';

    return correct;
}

int main() {
    check(cudaSetDevice(0));

    std::cout << std::setprecision(9);
    std::cout << "N,block,cpu_ms,h2d_ms,kernel_ms,d2h_ms,"
                 "gpu_e2e_ms,gpu_full_ms,speedup_kernel,speedup_e2e,"
                 "speedup_full,gflops_kernel,max_error,verified\n";

    for (int N : {16, 32, 48, 64, 96, 128, 256, 512, 1024}) {
        if (!benchmark(N)) {
            std::cerr << "Verification failed at N=" << N << '\n';
            return 1;
        }
    }
    return 0;
}
