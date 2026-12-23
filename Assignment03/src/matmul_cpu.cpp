
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <algorithm>

void matmul_cpu(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {

            float sum = 0.0f;

            for (int k = 0; k < N; k++) {
                sum += A[i * N + k]
                     * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

int main() {

    for (int N : {128, 256, 512, 1024}) {

        std::vector<float> A(N * N);
        std::vector<float> B(N * N);
        std::vector<float> C(N * N);

        // Reproducible random input
        std::mt19937 rng(42);
        std::uniform_real_distribution<float>
            dist(-1.0f, 1.0f);

        for (int i = 0; i < N * N; i++) {
            A[i] = dist(rng);
            B[i] = dist(rng);
        }

        // Warm-up
        matmul_cpu(A.data(), B.data(), C.data(), N);

        std::vector<double> times;

        for (int run = 0; run < 3; run++) {

            auto start =
                std::chrono::steady_clock::now();

            matmul_cpu(A.data(), B.data(), C.data(), N);

            auto end =
                std::chrono::steady_clock::now();

            double ms =
                std::chrono::duration<double, std::milli>(
                    end - start
                ).count();

            times.push_back(ms);
        }

        std::sort(times.begin(), times.end());

        double median_ms = times[1];

        double gflops =
            2.0 * N * N * N / (median_ms * 1e6);

        std::cout << "N = " << N
                  << ", median = " << median_ms << " ms"
                  << ", GFLOPS = " << gflops
                  << ", C[0] = " << C[0]
                  << "\n";
    }

    return 0;
}