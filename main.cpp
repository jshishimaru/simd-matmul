#include "benchmark.hpp"

#include <exception>
#include <iostream>

int main() {
    try {
        simdmat::run_correctness_tests();
        simdmat::run_benchmarks();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
