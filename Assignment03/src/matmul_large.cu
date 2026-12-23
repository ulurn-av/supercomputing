
#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <chrono>
#include <string>

using BASE_TYPE = float;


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
template<int BLOCK_SIZE>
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


constexpr int B = 32;
using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

const char* methodName(int method) {
    const char* names[] = {"naive", "tiled", "cublas"};
    return names[method];
}

void launchMethod(int method, cublasHandle_t handle,
                  const float* d_A, const float* d_B, float* d_C, int N) {
    dim3 block(B, B);
    dim3 grid(N / B, N / B);
    if (method == 0)
        matrixMult<<<grid, block>>>(d_A, d_B, d_C, N, N);
    else if (method == 1)
        matrixMultTiled<B><<<grid, block>>>(d_A, d_B, d_C, N, N);
    else
        multiplyCuBLAS(handle, d_A, d_B, d_C, N);
    check(cudaGetLastError());
}

struct Timing {
    double alloc_ms, h2d_ms, kernel_ms, kernel_host_ms, d2h_ms;
    double free_ms, e2e_ms, full_ms;
};

Timing trial(int method, cublasHandle_t handle, int N,
             const std::vector<float>& A, const std::vector<float>& Bmat,
             std::vector<float>& C, cudaEvent_t start, cudaEvent_t stop) {
    const size_t bytes = A.size() * sizeof(float);
    float *d_A, *d_B, *d_C;
    Timing t{};

    // Whole warmed-up multiplication transaction, including device allocation.
    auto fullStart = Clock::now();
    check(cudaMalloc(&d_A, bytes));
    check(cudaMalloc(&d_B, bytes));
    check(cudaMalloc(&d_C, bytes));

    auto h2dStart = Clock::now();
    t.alloc_ms = elapsedMs(fullStart, h2dStart);
    check(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_B, Bmat.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());

    auto kernelStart = Clock::now();
    t.h2d_ms = elapsedMs(h2dStart, kernelStart);
    check(cudaEventRecord(start));
    launchMethod(method, handle, d_A, d_B, d_C, N);
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float kernelMs = 0.0f;
    check(cudaEventElapsedTime(&kernelMs, start, stop));
    t.kernel_ms = kernelMs;

    auto d2hStart = Clock::now();
    t.kernel_host_ms = elapsedMs(kernelStart, d2hStart);
    check(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
    check(cudaDeviceSynchronize());

    auto freeStart = Clock::now();
    t.d2h_ms = elapsedMs(d2hStart, freeStart);
    t.e2e_ms = elapsedMs(h2dStart, freeStart);

    check(cudaFree(d_A));
    check(cudaFree(d_B));
    check(cudaFree(d_C));

    auto fullStop = Clock::now();
    t.free_ms = elapsedMs(freeStart, fullStop);
    t.full_ms = elapsedMs(fullStart, fullStop);
    return t;
}

double referenceAt(const std::vector<float>& A,
                   const std::vector<float>& Bmat, int N, size_t index) {
    int row = index / N;
    int col = index % N;
    double sum = 0.0;
    for (int k = 0; k < N; ++k)
        sum += static_cast<double>(A[row * N + k]) * Bmat[k * N + col];
    return sum;
}

bool benchmark(int N, const std::vector<int>& methods, int repeats,
               cublasHandle_t handle, cudaEvent_t start, cudaEvent_t stop) {
    const size_t count = static_cast<size_t>(N) * N;
    const size_t bytes = count * sizeof(float);

    size_t freeBytes = 0, totalBytes = 0;
    check(cudaMemGetInfo(&freeBytes, &totalBytes));
    if (3 * bytes >= freeBytes) {
        std::cerr << "Not enough device memory at N=" << N << '\n';
        return false;
    }

    std::cerr << "N=" << N << ", three matrices: "
              << 3.0 * bytes / (1024.0 * 1024.0) << " MiB per host/device\n";
    std::vector<float> A(count), Bmat(count), C(count);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < count; ++i) {
        A[i] = dist(rng);
        Bmat[i] = dist(rng);
    }

    std::vector<size_t> indices;
    for (int row : {0, 7, 8, 15, 16, 31, 32, N-1})
        for (int col : {0, 7, 8, 15, 16, 31, 32, N-1})
            if (row < N && col < N)
                indices.push_back(static_cast<size_t>(row) * N + col);

    std::mt19937 sampleRng(2026);
    std::uniform_int_distribution<size_t> pick(0, count-1);
    for (int i = 0; i < 256; ++i)
        indices.push_back(pick(sampleRng));
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());

    std::vector<double> reference(indices.size());
    for (size_t i = 0; i < indices.size(); ++i)
        reference[i] = referenceAt(A, Bmat, N, indices[i]);

    // Warm up each selected method; exclude initialization from timing.
    for (int method : methods)
        trial(method, handle, N, A, Bmat, C, start, stop);

    for (int r = 0; r < repeats; ++r) {
        for (size_t j = 0; j < methods.size(); ++j) {
            int method = methods[(r + j) % methods.size()];
            Timing t = trial(method, handle, N, A, Bmat, C, start, stop);

            // Verification outside all reported times.
            bool correct = true;
            double maxError = 0.0;
            for (size_t i = 0; i < indices.size(); ++i) {
                double actual = C[indices[i]];
                double expected = reference[i];
                double err = std::fabs(actual - expected);
                maxError = std::max(maxError, err);
                if (!std::isfinite(actual) ||
                    err > 5e-4 + 1e-4 * std::fabs(expected))
                    correct = false;
            }

            std::cout << N << ',' << methodName(method) << ','
                      << (method == 2 ? 0 : B) << ',' << r+1
                      << ',' << t.alloc_ms << ',' << t.h2d_ms
                      << ',' << t.kernel_ms << ',' << t.kernel_host_ms
                      << ',' << t.d2h_ms << ',' << t.free_ms
                      << ',' << t.e2e_ms << ',' << t.full_ms
                      << ',' << 2.0*N*N*N / (t.kernel_ms*1e6)
                      << ',' << maxError << ',' << indices.size()
                      << ',' << correct << std::endl;
            if (!correct) return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    // Default sweep; optional: ./matmul_large N naive|tiled|cublas|all repeats
    std::vector<int> sizes = {1024, 4096, 8192, 12288};
    std::vector<int> methods = {0, 1, 2};
    int repeats = 3;
    if (argc > 4) return 1;
    if (argc >= 2) {
        int N = std::atoi(argv[1]);
        if (N < 32 || N % B != 0 || N > 16384) {
            std::cerr << "N must be a multiple of 32, from 32 to 16384\n";
            return 1;
        }
        sizes = {N};
    }
    if (argc >= 3) {
        std::string name = argv[2];
        if (name == "naive") methods = {0};
        else if (name == "tiled") methods = {1};
        else if (name == "cublas") methods = {2};
        else if (name != "all") return 1;
    }
    if (argc >= 4) {
        repeats = std::atoi(argv[3]);
        if (repeats < 1) return 1;
    }

    check(cudaSetDevice(0));
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::cerr << "GPU: " << prop.name << ", CC "
              << prop.major << '.' << prop.minor << '\n';

    cublasHandle_t handle;
    checkBlas(cublasCreate(&handle));
    checkBlas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    checkBlas(cublasSetStream(handle, 0));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    std::cout << std::setprecision(9);
    std::cout << "N,method,block,repeat,alloc_ms,h2d_ms,kernel_ms,kernel_host_ms,"
                 "d2h_ms,free_ms,e2e_ms,full_ms,gflops,max_error,checked_elements,verified\n";
    bool correct = true;
    for (int N : sizes) {
        if (!benchmark(N, methods, repeats, handle, start, stop)) {
            correct = false;
            break;
        }
    }

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    checkBlas(cublasDestroy(handle));
    return correct ? 0 : 1;
}
