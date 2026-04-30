#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <random>
#include <vector>

using Matrix = std::vector<float>;

float& at(Matrix& M, int n, int row, int col) {
    return M[row * n + col];
}

float at(const Matrix& M, int n, int row, int col) {
    return M[row * n + col];
}

Matrix random_matrix(int n, unsigned seed) {
    Matrix M(n * n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float& x : M) {
        x = dist(rng);
    }
    return M;
}

void multiply_baseline(const Matrix& A, const Matrix& B, Matrix& C, int n) {
    std::fill(C.begin(), C.end(), 0.0f);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                at(C, n, i, j) += at(A, n, i, k) * at(B, n, k, j);
            }
        }
    }
}

void multiply_simd(const Matrix& A, const Matrix& B, Matrix& C, int n) {
    std::fill(C.begin(), C.end(), 0.0f);

#if defined(__AVX2__) && defined(__FMA__)
    const int simd_width = 8;
    const int vector_end = n - (n % simd_width);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < vector_end; j += simd_width) {
            __m256 sum = _mm256_setzero_ps();

            for (int k = 0; k < n; ++k) {
                __m256 a = _mm256_set1_ps(at(A, n, i, k));
                __m256 b = _mm256_loadu_ps(&B[k * n + j]);
                sum = _mm256_fmadd_ps(a, b, sum);
            }

            _mm256_storeu_ps(&C[i * n + j], sum);
        }

        for (int j = vector_end; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                at(C, n, i, j) += at(A, n, i, k) * at(B, n, k, j);
            }
        }
    }
#else
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            float a = at(A, n, i, k);
            for (int j = 0; j < n; ++j) {
                at(C, n, i, j) += a * at(B, n, k, j);
            }
        }
    }
#endif
}

float max_error(const Matrix& A, const Matrix& B) {
    float error = 0.0f;
    for (std::size_t i = 0; i < A.size(); ++i) {
        error = std::max(error, std::fabs(A[i] - B[i]));
    }
    return error;
}

template <typename Function>
double time_ms(Function function) {
    auto start = std::chrono::steady_clock::now();
    function();
    auto finish = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

void test_correctness() {
    int sizes[] = {1, 2, 7, 8, 15, 31, 64};

    std::cout << "Correctness tests\n";
    for (int n : sizes) {
        Matrix A = random_matrix(n, 10 + n);
        Matrix B = random_matrix(n, 20 + n);
        Matrix C1(n * n), C2(n * n);

        multiply_baseline(A, B, C1, n);
        multiply_simd(A, B, C2, n);

        float err = max_error(C1, C2);
        std::cout << "N=" << std::setw(4) << n
                  << " max_error=" << err
                  << (err <= 1e-3f * n ? " PASS" : " FAIL") << '\n';
    }
}

void benchmark() {
    int sizes[] = {128, 256, 512, 1024};

#if defined(__AVX2__) && defined(__FMA__)
    std::cout << "\nBackend: AVX2/FMA\n";
#else
    std::cout << "\nBackend: scalar fallback\n";
#endif

    std::cout << std::fixed << std::setprecision(3);
    for (int n : sizes) {
        Matrix A = random_matrix(n, 100 + n);
        Matrix B = random_matrix(n, 200 + n);
        Matrix C1(n * n), C2(n * n);

        double base_ms = time_ms([&] { multiply_baseline(A, B, C1, n); });
        double simd_ms = time_ms([&] { multiply_simd(A, B, C2, n); });

        std::cout << "N=" << std::setw(4) << n
                  << " baseline=" << std::setw(9) << base_ms << " ms"
                  << " simd=" << std::setw(9) << simd_ms << " ms"
                  << " speedup=" << std::setw(6) << base_ms / simd_ms << "x"
                  << " max_error=" << max_error(C1, C2) << '\n';
    }
}

int main() {
    test_correctness();
    benchmark();
    return 0;
}
