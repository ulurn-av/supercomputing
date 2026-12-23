
#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>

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


struct Config {
    int blockSize;
    bool tiled;
};

void launch(Config cfg, const float* d_A, const float* d_B,
            float* d_C, int N) {
    int B = cfg.blockSize;
    dim3 block(B, B);
    dim3 grid(N / B, N / B);

    if (!cfg.tiled)
        matrixMult<<<grid, block>>>(d_A, d_B, d_C, N, N);
    else if (B == 8)
        matrixMultTiled<8><<<grid, block>>>(d_A, d_B, d_C, N, N);
    else if (B == 16)
        matrixMultTiled<16><<<grid, block>>>(d_A, d_B, d_C, N, N);
    else if (B == 32)
        matrixMultTiled<32><<<grid, block>>>(d_A, d_B, d_C, N, N);

    check(cudaGetLastError());
}

double measure(Config cfg, const float* d_A, const float* d_B,
               float* d_C, int N, cudaEvent_t start, cudaEvent_t stop) {
    check(cudaEventRecord(start));
    launch(cfg, d_A, d_B, d_C, N);
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));

    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

// Check every output element for small matrices; for larger ones,
// check a deterministic sample against a double-precision CPU dot product.
double referenceAt(const std::vector<float>& A,
                   const std::vector<float>& B, int N, size_t index) {
    int row = index / N;
    int col = index % N;
    double sum = 0.0;
    for (int k = 0; k < N; ++k)
        sum += static_cast<double>(A[row * N + k]) * B[k * N + col];
    return sum;
}

bool benchmark(int N) {
    const Config configs[] = {{8, false}, {16, false}, {32, false},
                              {8, true},  {16, true},  {32, true}};
    constexpr int CONFIG_COUNT = 6;
    constexpr int REPEATS = 5;

    const size_t count = static_cast<size_t>(N) * N;
    const size_t bytes = count * sizeof(float);
    std::vector<float> A(count), B(count), result(count);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < count; ++i) {
        A[i] = dist(rng);
        B[i] = dist(rng);
    }

    std::vector<size_t> indices;
    if (N <= 1024) {
        indices.resize(count);
        for (size_t i = 0; i < count; ++i)
            indices[i] = i;
    } else {
        // Include corners, tile boundaries, and reproducible random entries.
        for (int row : {0, 7, 8, 15, 16, 31, 32, N - 1})
            for (int col : {0, 7, 8, 15, 16, 31, 32, N - 1})
                indices.push_back(static_cast<size_t>(row) * N + col);

        std::mt19937 sampleRng(2026);
        std::uniform_int_distribution<size_t> pick(0, count - 1);
        for (int i = 0; i < 256; ++i)
            indices.push_back(pick(sampleRng));
        std::sort(indices.begin(), indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    }

    std::vector<double> reference(indices.size());
    for (size_t i = 0; i < indices.size(); ++i)
        reference[i] = referenceAt(A, B, N, indices[i]);

    float *d_A, *d_B, *d_C;
    check(cudaMalloc(&d_A, bytes));
    check(cudaMalloc(&d_B, bytes));
    check(cudaMalloc(&d_C, bytes));
    check(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    // Warm up all six configurations.
    for (Config cfg : configs)
        measure(cfg, d_A, d_B, d_C, N, start, stop);

    std::vector<double> times[CONFIG_COUNT];
    // Rotate the order to reduce systematic timing bias.
    for (int r = 0; r < REPEATS; ++r)
        for (int j = 0; j < CONFIG_COUNT; ++j) {
            int q = (r + j) % CONFIG_COUNT;
            times[q].push_back(measure(configs[q], d_A, d_B, d_C, N, start, stop));
        }

    bool allCorrect = true;
    for (int i = 0; i < CONFIG_COUNT; ++i) {
        Config cfg = configs[i];

        // Re-run outside timing to obtain and verify this configuration's result.
        launch(cfg, d_A, d_B, d_C, N);
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(result.data(), d_C, bytes, cudaMemcpyDeviceToHost));

        double maxError = 0.0;
        bool correct = true;
        for (size_t j = 0; j < indices.size(); ++j) {
            double actual = result[indices[j]];
            double expected = reference[j];
            double error = std::fabs(actual - expected);
            maxError = std::max(maxError, error);
            if (!std::isfinite(actual) ||
                error > 5e-4 + 1e-4 * std::fabs(expected))
                correct = false;
        }
        allCorrect = allCorrect && correct;

        int Bsize = cfg.blockSize;
        int gridSide = N / Bsize;
        double ms = median(times[i]);
        double gflops = 2.0 * N * N * N / (ms * 1e6);
        size_t sharedBytes = cfg.tiled ? 2 * Bsize * Bsize * sizeof(float) : 0;
        std::cout << N << ',' << (cfg.tiled ? "tiled" : "naive")
                  << ',' << Bsize << ',' << Bsize * Bsize
                  << ',' << gridSide << ',' << gridSide
                  << ',' << gridSide * gridSide
                  << ',' << sharedBytes << ',' << ms << ',' << gflops
                  << ',' << maxError << ',' << indices.size()
                  << ',' << correct << '\n';
    }

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(d_A));
    check(cudaFree(d_B));
    check(cudaFree(d_C));
    return allCorrect;
}

int main() {
    check(cudaSetDevice(0));
    std::cout << std::setprecision(9);
    std::cout << "N,method,block,threads_per_block,grid_x,grid_y,total_blocks,"
                 "shared_bytes,kernel_ms,gflops,max_error,checked_elements,verified\n";
    for (int N : {256, 1024, 4096}) {
        if (!benchmark(N)) {
            std::cerr << "Verification failed at N=" << N << '\n';
            return 1;
        }
    }
    return 0;
}
