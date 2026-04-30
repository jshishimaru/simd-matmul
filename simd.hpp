#ifndef SIMD_HPP
#define SIMD_HPP

#include "baseline.hpp"
#include "matrix.hpp"

#include <cstddef>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace simdmat {

inline void matmul_cache_friendly_scalar(const Matrix& A, const Matrix& B, Matrix& C) {
    ensure_multipliable(A, B, C);
    C.fill_zero();

    const std::size_t m = A.rows();
    const std::size_t n = B.cols();
    const std::size_t k_dim = A.cols();

    for (std::size_t i = 0; i < m; ++i) {
        float* c_row = C.data() + i * n;
        for (std::size_t k = 0; k < k_dim; ++k) {
            const float a_value = A(i, k);
            const float* b_row = B.data() + k * n;
            for (std::size_t j = 0; j < n; ++j) {
                c_row[j] += a_value * b_row[j];
            }
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)

inline void matmul_simd_avx2_fma(const Matrix& A, const Matrix& B, Matrix& C) {
    ensure_multipliable(A, B, C);
    C.fill_zero();

    const std::size_t m = A.rows();
    const std::size_t n = B.cols();
    const std::size_t k_dim = A.cols();
    const std::size_t vector_end = n - (n % 8);

    std::size_t i = 0;
    for (; i + 3 < m; i += 4) {
        for (std::size_t j = 0; j < vector_end; j += 8) {
            __m256 c0 = _mm256_setzero_ps();
            __m256 c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps();
            __m256 c3 = _mm256_setzero_ps();

            for (std::size_t k = 0; k < k_dim; ++k) {
                const float* b_ptr = B.data() + k * n + j;
                const __m256 b_vec = _mm256_loadu_ps(b_ptr);

                const __m256 a0 = _mm256_set1_ps(A(i + 0, k));
                const __m256 a1 = _mm256_set1_ps(A(i + 1, k));
                const __m256 a2 = _mm256_set1_ps(A(i + 2, k));
                const __m256 a3 = _mm256_set1_ps(A(i + 3, k));

                c0 = _mm256_fmadd_ps(a0, b_vec, c0);
                c1 = _mm256_fmadd_ps(a1, b_vec, c1);
                c2 = _mm256_fmadd_ps(a2, b_vec, c2);
                c3 = _mm256_fmadd_ps(a3, b_vec, c3);
            }

            _mm256_storeu_ps(C.data() + (i + 0) * n + j, c0);
            _mm256_storeu_ps(C.data() + (i + 1) * n + j, c1);
            _mm256_storeu_ps(C.data() + (i + 2) * n + j, c2);
            _mm256_storeu_ps(C.data() + (i + 3) * n + j, c3);
        }

        for (std::size_t row = i; row < i + 4; ++row) {
            for (std::size_t j = vector_end; j < n; ++j) {
                float sum = 0.0f;
                for (std::size_t k = 0; k < k_dim; ++k) {
                    sum += A(row, k) * B(k, j);
                }
                C(row, j) = sum;
            }
        }
    }

    for (; i < m; ++i) {
        for (std::size_t j = 0; j < vector_end; j += 8) {
            __m256 c0 = _mm256_setzero_ps();

            for (std::size_t k = 0; k < k_dim; ++k) {
                const __m256 a0 = _mm256_set1_ps(A(i, k));
                const __m256 b_vec = _mm256_loadu_ps(B.data() + k * n + j);
                c0 = _mm256_fmadd_ps(a0, b_vec, c0);
            }

            _mm256_storeu_ps(C.data() + i * n + j, c0);
        }

        for (std::size_t j = vector_end; j < n; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < k_dim; ++k) {
                sum += A(i, k) * B(k, j);
            }
            C(i, j) = sum;
        }
    }
}

#endif

inline void matmul_simd(const Matrix& A, const Matrix& B, Matrix& C) {
#if defined(__AVX2__) && defined(__FMA__)
    matmul_simd_avx2_fma(A, B, C);
#else
    matmul_cache_friendly_scalar(A, B, C);
#endif
}

inline const char* simd_backend_name() {
#if defined(__AVX2__) && defined(__FMA__)
    return "AVX2/FMA";
#else
    return "scalar cache-friendly fallback";
#endif
}

}  // namespace simdmat

#endif  // SIMD_HPP
