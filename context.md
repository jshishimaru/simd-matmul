# SIMD Matrix Multiplication Context

## Goal

This project compares two single-precision square matrix multiplication implementations:

1. `multiply_baseline`: a simple triple-loop baseline.
2. `multiply_simd`: an optimized SIMD version using AVX2/FMA intrinsics when the compiler enables them.

The whole implementation is intentionally kept in one file:

```text
your_code.cpp
```

This keeps the project easy to read and matches the required compilation command:

```bash
g++ -O3 -march=native your_code.cpp -o run
```

On Windows PowerShell with MinGW GCC:

```powershell
g++ -O3 -march=native your_code.cpp -o run.exe
.\run.exe
```

## References

The implementation was guided by these materials:

- Baseline repo: https://github.com/hananabilabd/SIMD-Matrix-Multiplication
- Goto and van de Geijn GEMM paper: https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf
- SIMD/register blocking tutorial: https://gist.github.com/nadavrot/5b35d44e8ba3dd718e595e40184d03f0
- Intel intrinsics teaching repo: https://github.com/satishphd/Teaching-Intel-Intrinsics-for-SIMD-Parallelism

The code is original and does not copy the reference implementation. The references mainly inform the loop order, vector loads, broadcasts, and fused multiply-add usage.

## Data Representation

Matrices are stored as one-dimensional `std::vector<float>` arrays in row-major order:

```cpp
using Matrix = std::vector<float>;
```

Element `(row, col)` is stored at:

```cpp
row * n + col
```

The helper functions:

```cpp
float& at(Matrix& M, int n, int row, int col);
float at(const Matrix& M, int n, int row, int col);
```

make indexing easier to read without introducing a full matrix class.

## Baseline Implementation

The baseline function is:

```cpp
void multiply_baseline(const Matrix& A, const Matrix& B, Matrix& C, int n);
```

It uses the direct textbook loop order:

```text
for i
  for j
    for k
      C[i,j] += A[i,k] * B[k,j]
```

This is intentionally simple. It is also not cache-friendly for row-major matrices because it reads down columns of `B`.

## SIMD Implementation

The optimized function is:

```cpp
void multiply_simd(const Matrix& A, const Matrix& B, Matrix& C, int n);
```

When compiled with AVX2 and FMA support, it uses:

- `_mm256_set1_ps` to broadcast one scalar from `A`.
- `_mm256_loadu_ps` to load 8 contiguous floats from a row of `B`.
- `_mm256_fmadd_ps` to multiply and add in one instruction.
- `_mm256_storeu_ps` to write 8 output values to `C`.

The SIMD loop computes 8 columns of one output row at a time:

```text
C[i, j : j+7] += A[i,k] * B[k, j : j+7]
```

This is faster than the baseline because each SIMD instruction updates 8 floats at once, and `B[k, j : j+7]` is loaded contiguously from memory.

If the matrix size is not divisible by 8, the remaining columns are handled by a small scalar cleanup loop.

If AVX2/FMA is not available, the code falls back to a scalar but cache-friendly `i/k/j` loop. This fallback still compiles, but the intended optimized path is AVX2/FMA.

## Correctness Tests

The program tests these sizes:

```text
1, 2, 7, 8, 15, 31, 64
```

These include:

- Tiny matrices.
- Sizes smaller than the AVX vector width.
- Sizes exactly equal to the AVX vector width.
- Odd sizes that require scalar tail handling.

The output includes the maximum absolute error between baseline and SIMD results:

```text
N=  31 max_error=... PASS
```

The tolerance is:

```text
1e-3 * n
```

This allows small floating-point differences caused by FMA rounding while still catching indexing or tail bugs.

## Benchmark

The program benchmarks:

```text
128, 256, 512, 1024
```

For each size, it prints:

- Baseline time.
- SIMD time.
- Speedup.
- Maximum absolute error.

Example output format:

```text
N= 512 baseline=  123.456 ms simd=   45.678 ms speedup= 2.703x max_error=0.000031
```

Expected speedup depends on CPU, compiler, and background load. On an AVX2/FMA CPU, the SIMD version should usually be noticeably faster than the direct baseline, especially for larger matrices.

## Notes

- The project uses only the C++ standard library and x86 intrinsics from `<immintrin.h>`.
- It does not use BLAS, Eigen, OpenMP, or external dependencies.
- The code favors readability over a fully tuned BLAS-style implementation.
- More advanced optimizations could add cache blocking, packing, multithreading, or AVX-512 support, but those are intentionally left out to keep the project concise.

