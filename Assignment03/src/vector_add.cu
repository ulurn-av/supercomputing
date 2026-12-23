
#include <iostream>
#include <cstdlib>
#include <cuda_runtime.h>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << "\n";
        std::exit(1);
    }
}

__global__ void vectorAdd(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    const int N = 1000;
    const size_t bytes = N * sizeof(float);

    // 1. Host memory
    float A[N], B[N], C[N];

    for (int i = 0; i < N; i++) {
        A[i] = i;
        B[i] = 2 * i;
    }

    // 2. Device memory
    float *d_A, *d_B, *d_C;

    check(cudaMalloc(&d_A, bytes));
    check(cudaMalloc(&d_B, bytes));
    check(cudaMalloc(&d_C, bytes));

    // 3. Host -> Device
    check(cudaMemcpy(d_A, A, bytes,
                     cudaMemcpyHostToDevice));

    check(cudaMemcpy(d_B, B, bytes,
                     cudaMemcpyHostToDevice));

    // 4. Kernel launch configuration
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    // 5. Kernel launch
    vectorAdd<<<gridSize, blockSize>>>(
        d_A, d_B, d_C, N
    );

    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    // 6. Device -> Host
    check(cudaMemcpy(C, d_C, bytes,
                     cudaMemcpyDeviceToHost));

    // 7. Verification
    bool correct = true;

    for (int i = 0; i < N; i++) {
        if (C[i] != A[i] + B[i]) {
            correct = false;
            break;
        }
    }

    std::cout << "Blocks: " << gridSize << "\n";
    std::cout << "Threads per block: " << blockSize << "\n";
    std::cout << "Total threads: "
              << gridSize * blockSize << "\n";

    std::cout << "First 10 elements: ";

    for (int i = 0; i < 10; i++) {
        std::cout << C[i] << " ";
    }

    std::cout << "\nVerification: "
              << (correct ? "PASSED" : "FAILED")
              << "\n";

    // 8. Free device memory
    check(cudaFree(d_A));
    check(cudaFree(d_B));
    check(cudaFree(d_C));

    return correct ? 0 : 1;
}