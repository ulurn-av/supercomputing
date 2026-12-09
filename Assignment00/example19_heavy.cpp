#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

// Pure function: no shared mutable state; same input => same output.
int f(int value, std::uint64_t steps) {
    double x = 0.1 + value * 0.001;
    for (std::uint64_t k = 0; k < steps; ++k)
        x = std::sin(x) + 0.1 + value * 0.00001;
    return static_cast<int>(x * 1000000);
}

int main(int argc, char** argv) {
    const std::uint64_t steps = argc > 1 ? std::stoull(argv[1]) : 10000000;
    const int n = argc > 2 ? std::stoi(argv[2]) : 100;
    if (n < 1 || n > 100 || steps == 0) return 1;
    int a[100], b[100];
    for (int i = 0; i < n; ++i) b[i] = i;
    int threads = 1;
#ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
#endif
    const auto start = std::chrono::steady_clock::now();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        a[i] = f(b[i], steps);
        b[i] = 2 * a[i];
    }
    long long result = 0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:result)
#endif
    for (int i = 0; i < n; ++i) result += a[i] + b[i];
    const auto end = std::chrono::steady_clock::now();
    std::cout << "threads=" << threads << " steps=" << steps
              << " n=" << n << " result=" << result
              << " elapsed_s=" << std::chrono::duration<double>(end-start).count()
              << '\n';
}
