#ifndef BENCHMARK_HPP
#define BENCHMARK_HPP

#include "baseline.hpp"
#include "matrix.hpp"
#include "simd.hpp"

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace simdmat {

using Clock = std::chrono::steady_clock;

template <typename Function>
inline double time_ms(Function&& function, int repeats = 1) {
    const auto start = Clock::now();
    for (int i = 0; i < repeats; ++i) {
        function();
    }
    const auto stop = Clock::now();
    const std::chrono::duration<double, std::milli> elapsed = stop - start;
    return elapsed.count() / static_cast<double>(repeats);
}

inline void run_correctness_tests() {
    const std::vector<std::size_t> sizes = {1, 2, 7, 8, 15, 31, 64};

    std::cout << "Correctness checks\n";
    for (std::size_t n : sizes) {
        Matrix A = make_random_matrix(n, n, static_cast<unsigned>(1000 + n));
        Matrix B = make_random_matrix(n, n, static_cast<unsigned>(2000 + n));
        Matrix baseline(n, n);
        Matrix optimized(n, n);

        matmul_baseline(A, B, baseline);
        matmul_simd(A, B, optimized);

        const float max_error = max_abs_difference(baseline, optimized);
        const float tolerance = tolerance_for(n);
        const bool pass = max_error <= tolerance;

        std::cout << "N=" << std::setw(4) << n
                  << " max_error=" << std::setw(12) << max_error
                  << " tolerance=" << std::setw(12) << tolerance
                  << " [" << (pass ? "PASS" : "FAIL") << "]\n";

        if (!pass) {
            throw std::runtime_error("SIMD result did not match baseline");
        }
    }
}

inline void run_benchmarks() {
    const std::vector<std::size_t> sizes = {128, 256, 512, 1024};

    std::cout << "\nBenchmark backend: " << simd_backend_name() << "\n";
    std::cout << "Times are best-effort wall-clock measurements on this machine.\n";
    std::cout << std::fixed << std::setprecision(3);

    for (std::size_t n : sizes) {
        Matrix A = make_random_matrix(n, n, static_cast<unsigned>(3000 + n));
        Matrix B = make_random_matrix(n, n, static_cast<unsigned>(4000 + n));
        Matrix baseline(n, n);
        Matrix optimized(n, n);

        matmul_baseline(A, B, baseline);
        matmul_simd(A, B, optimized);

        const float max_error = max_abs_difference(baseline, optimized);
        const int repeats = (n <= 256) ? 3 : 1;

        const double baseline_ms = time_ms([&]() {
            matmul_baseline(A, B, baseline);
        }, repeats);

        const double optimized_ms = time_ms([&]() {
            matmul_simd(A, B, optimized);
        }, repeats);

        const double speedup = baseline_ms / optimized_ms;
        const double gflops = (2.0 * static_cast<double>(n) *
                              static_cast<double>(n) *
                              static_cast<double>(n)) /
                             (optimized_ms * 1.0e6);

        std::cout << "N=" << std::setw(4) << n
                  << " baseline=" << std::setw(10) << baseline_ms << " ms"
                  << " simd=" << std::setw(10) << optimized_ms << " ms"
                  << " speedup=" << std::setw(7) << speedup << "x"
                  << " simd_gflops=" << std::setw(9) << gflops
                  << " max_error=" << max_error << '\n';
    }
}

}  // namespace simdmat

#endif  // BENCHMARK_HPP
