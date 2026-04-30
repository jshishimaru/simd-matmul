#ifndef BASELINE_HPP
#define BASELINE_HPP

#include "matrix.hpp"

namespace simdmat {

inline void matmul_baseline(const Matrix& A, const Matrix& B, Matrix& C) {
    ensure_multipliable(A, B, C);
    C.fill_zero();

    const std::size_t m = A.rows();
    const std::size_t n = B.cols();
    const std::size_t k_dim = A.cols();

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < k_dim; ++k) {
                C(i, j) += A(i, k) * B(k, j);
            }
        }
    }
}

}  // namespace simdmat

#endif  // BASELINE_HPP
