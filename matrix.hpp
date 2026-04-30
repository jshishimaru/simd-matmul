#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace simdmat {

inline void* aligned_malloc_bytes(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) {
        return nullptr;
    }

#if defined(_WIN32)
    void* ptr = _aligned_malloc(bytes, alignment);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, bytes) != 0) {
        throw std::bad_alloc();
    }
    return ptr;
#endif
}

inline void aligned_free_bytes(void* ptr) noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

template <typename T, std::size_t Alignment>
class AlignedAllocator {
public:
    using value_type = T;

    AlignedAllocator() noexcept = default;

    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(aligned_malloc_bytes(n * sizeof(T), Alignment));
    }

    void deallocate(T* p, std::size_t) noexcept {
        aligned_free_bytes(p);
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };
};

template <typename T1, std::size_t A1, typename T2, std::size_t A2>
inline bool operator==(const AlignedAllocator<T1, A1>&,
                       const AlignedAllocator<T2, A2>&) noexcept {
    return A1 == A2;
}

template <typename T1, std::size_t A1, typename T2, std::size_t A2>
inline bool operator!=(const AlignedAllocator<T1, A1>& lhs,
                       const AlignedAllocator<T2, A2>& rhs) noexcept {
    return !(lhs == rhs);
}

class Matrix {
public:
    Matrix() = default;

    Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), values_(rows * cols, 0.0f) {}

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t size() const noexcept { return values_.size(); }

    float* data() noexcept { return values_.data(); }
    const float* data() const noexcept { return values_.data(); }

    float& operator()(std::size_t row, std::size_t col) noexcept {
        return values_[row * cols_ + col];
    }

    const float& operator()(std::size_t row, std::size_t col) const noexcept {
        return values_[row * cols_ + col];
    }

    void fill_zero() {
        std::fill(values_.begin(), values_.end(), 0.0f);
    }

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<float, AlignedAllocator<float, 32>> values_;
};

inline void ensure_multipliable(const Matrix& A, const Matrix& B, const Matrix& C) {
    if (A.cols() != B.rows() || C.rows() != A.rows() || C.cols() != B.cols()) {
        throw std::invalid_argument("matrix dimensions do not satisfy C = A * B");
    }
}

inline Matrix make_random_matrix(std::size_t rows,
                                 std::size_t cols,
                                 unsigned seed,
                                 float low = -1.0f,
                                 float high = 1.0f) {
    Matrix matrix(rows, cols);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(low, high);

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            matrix(i, j) = dist(rng);
        }
    }

    return matrix;
}

inline float max_abs_difference(const Matrix& A, const Matrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw std::invalid_argument("cannot compare matrices with different shapes");
    }

    float max_error = 0.0f;
    for (std::size_t i = 0; i < A.size(); ++i) {
        max_error = std::max(max_error, std::fabs(A.data()[i] - B.data()[i]));
    }
    return max_error;
}

inline float tolerance_for(std::size_t shared_dimension) {
    return 1.0e-3f * std::max<std::size_t>(1, shared_dimension);
}

inline void print_matrix(const Matrix& matrix, const std::string& name) {
    std::cout << name << " (" << matrix.rows() << "x" << matrix.cols() << ")\n";
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        for (std::size_t j = 0; j < matrix.cols(); ++j) {
            std::cout << std::setw(10) << matrix(i, j) << ' ';
        }
        std::cout << '\n';
    }
}

}  // namespace simdmat

#endif  // MATRIX_HPP
