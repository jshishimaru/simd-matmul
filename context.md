# SIMD Matrix Multiplication Context

## Project Goal

This project implements and benchmarks single-precision matrix multiplication in C++:

1. A straightforward baseline implementation.
2. A SIMD-optimized implementation using AVX2/FMA intrinsics when available.
3. Correctness checks across small, odd, and SIMD-boundary matrix sizes.
4. Benchmark runs for larger square matrices.

The expected compilation command is:

```bash
g++ -O3 -march=native your_code.cpp -o run
```

The main entry point is `your_code.cpp`. It includes the other project headers, so the required command compiles the whole project as one translation unit.

## Reference Material Used

### Baseline GitHub Repository

Reference: https://github.com/hananabilabd/SIMD-Matrix-Multiplication

The baseline repository is a compact teaching-style implementation of matrix multiplication with x86 SSE intrinsics. It includes single-precision, double-precision, and integer examples, plus a direct unoptimized triple-loop multiplication. This project uses that repository as a conceptual baseline only:

- The baseline function here remains a direct triple-loop matrix multiplication.
- The optimized implementation is written independently.
- The optimized implementation targets AVX2/FMA rather than the original repository's SSE-style approach.

### Goto and van de Geijn GEMM Paper

Reference: https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf

The paper explains why high-performance GEMM implementations are organized around memory hierarchy, packing, blocking, and small inner kernels. This project does not attempt to recreate a full BLAS-level GEMM with packing and architecture-specific tuning. Instead, it adopts the most relevant ideas for a compact assignment-sized implementation:

- Make the hot loop operate on contiguous memory where possible.
- Reuse loaded data across multiple arithmetic operations.
- Keep several partial sums in registers.
- Separate the simple baseline from the optimized kernel so speedups are visible.

### High-Performance Matrix Multiplication Tutorial

Reference: https://gist.github.com/nadavrot/5b35d44e8ba3dd718e595e40184d03f0

This tutorial motivates the specific loop transformation used here. A naive `i/j/k` GEMM repeatedly walks down columns of matrix `B`, which is inefficient for row-major storage. The optimized approach computes several columns of `C` at once:

- Load 8 contiguous floats from one row of `B`.
- Broadcast one scalar from `A`.
- Use fused multiply-add to update 8 results in `C`.

The tutorial also discusses register blocking. This project uses a small 4-row by 8-column register block so each loaded `B` vector contributes to four independent rows of `C`.

### Intel Intrinsics Teaching Repository

Reference: https://github.com/satishphd/Teaching-Intel-Intrinsics-for-SIMD-Parallelism

This repository provides teaching examples for Intel intrinsics, including AVX loads, stores, arithmetic, and alignment. This project follows the same broad intrinsics model:

- Use explicit intrinsic types such as `__m256`.
- Use `_mm256_set1_ps` for broadcast.
- Use `_mm256_loadu_ps` and `_mm256_storeu_ps` for vector memory access.
- Use `_mm256_fmadd_ps` when AVX2 and FMA are available.

## File Layout

### `your_code.cpp`

Contains `main()`. It runs:

1. `run_correctness_tests()`
2. `run_benchmarks()`

It catches exceptions and returns nonzero on failure.

### `matrix.hpp`

Defines the shared matrix infrastructure:

- `Matrix`: a row-major float matrix.
- `AlignedAllocator`: a 32-byte aligned allocator used by `Matrix`.
- `make_random_matrix()`: deterministic random matrix generation.
- `max_abs_difference()`: correctness comparison helper.
- `tolerance_for()`: size-scaled float tolerance.

The alignment is primarily useful for SIMD-friendly storage. The optimized kernel uses unaligned AVX loads/stores (`loadu`/`storeu`) because row starts are aligned but arbitrary column offsets and matrix widths may not always preserve 32-byte alignment.

### `baseline.hpp`

Defines:

```cpp
void matmul_baseline(const Matrix& A, const Matrix& B, Matrix& C);
```

This function computes `C = A * B` using the direct row-major triple-loop shape:

```cpp
for i
  for j
    for k
      C[i,j] += A[i,k] * B[k,j]
```

This intentionally retains the poor column-stride access pattern for `B`, matching the kind of baseline used in many introductory SIMD matrix multiplication examples.

### `simd.hpp`

Defines:

```cpp
void matmul_simd(const Matrix& A, const Matrix& B, Matrix& C);
```

When compiled with AVX2 and FMA support, this dispatches to:

```cpp
void matmul_simd_avx2_fma(const Matrix& A, const Matrix& B, Matrix& C);
```

Otherwise, it falls back to:

```cpp
void matmul_cache_friendly_scalar(const Matrix& A, const Matrix& B, Matrix& C);
```

The fallback is still scalar, but it uses the better `i/k/j` loop order so that `B` is read contiguously. This keeps the program portable even if it is compiled without AVX2/FMA.

### `benchmark.hpp`

Defines:

- `run_correctness_tests()`
- `run_benchmarks()`
- `time_ms()`

Correctness sizes:

```text
1, 2, 7, 8, 15, 31, 64
```

Benchmark sizes:

```text
128, 256, 512, 1024
```

The program prints baseline time, optimized time, speedup, approximate optimized GFLOP/s, and maximum absolute error.

## SIMD Kernel Design

The AVX2/FMA path computes four rows and eight columns of `C` at a time.

For a block beginning at row `i` and column `j`, it keeps four vector accumulators:

```cpp
__m256 c0;
__m256 c1;
__m256 c2;
__m256 c3;
```

Each accumulator corresponds to one row of `C` and 8 consecutive columns:

```text
C[i + 0, j : j + 7]
C[i + 1, j : j + 7]
C[i + 2, j : j + 7]
C[i + 3, j : j + 7]
```

For each `k`:

1. Load 8 contiguous floats from `B[k, j : j + 7]`.
2. Broadcast `A[i + r, k]` for each of the four rows.
3. Use FMA to update all four accumulators.

Conceptually:

```cpp
b_vec = B[k, j : j + 7]
c0 += broadcast(A[i + 0, k]) * b_vec
c1 += broadcast(A[i + 1, k]) * b_vec
c2 += broadcast(A[i + 2, k]) * b_vec
c3 += broadcast(A[i + 3, k]) * b_vec
```

This improves over the baseline in two ways:

- It avoids the expensive column walk through `B`.
- It reuses each loaded `B` vector for four rows of `C`.

Tail handling is included:

- Columns not divisible by 8 are computed with scalar cleanup.
- Rows not divisible by 4 are computed with a one-row AVX2 path plus scalar tail columns.

## Correctness Policy

Floating-point results can differ slightly between baseline and SIMD because FMA performs multiplication and addition as one operation with a different rounding sequence. The program accepts a max absolute error up to:

```text
1e-3 * max(1, shared_dimension)
```

For the default matrix sizes and random values in `[-1, 1]`, this tolerance is intentionally loose enough to allow valid FMA differences while still catching broken indexing, missing tails, and incorrect accumulation.

## Benchmark Methodology

The program benchmarks square matrices of size:

```text
128, 256, 512, 1024
```

For each size:

1. Generate deterministic random matrices.
2. Run baseline and SIMD once before timing.
3. Compare correctness.
4. Time baseline and SIMD.
5. Print speedup and approximate optimized GFLOP/s.

For sizes up to 256, the benchmark repeats each multiplication three times and averages the result. Larger sizes run once because the cubic cost is already high.

The output shape is:

```text
N= 512 baseline=   ... ms simd=   ... ms speedup=  ...x simd_gflops=   ... max_error=...
```

## Expected Performance

A reasonable AVX2/FMA machine should show a clear speedup over the direct baseline, especially for larger matrices. The target categories are:

- Satisfactory: 1.2x to 1.5x
- Good: 1.5x to 2x
- Excellent: above 2x

Actual speedup depends on compiler version, CPU frequency behavior, memory bandwidth, background load, and whether `-march=native` enables AVX2/FMA.

The local machine discovered during planning was:

```text
AMD Ryzen 7 5800HS with Radeon Graphics
```

That CPU class supports AVX2 and FMA, so the intended backend is AVX2/FMA when compiled with a suitable GCC toolchain.

## Build and Run

From the project directory:

```bash
g++ -O3 -march=native your_code.cpp -o run
./run
```

On Windows PowerShell with MinGW/MSYS2 GCC:

```powershell
g++ -O3 -march=native your_code.cpp -o run.exe
.\run.exe
```

If `g++` is not found, install a GCC-compatible C++ compiler such as MSYS2 MinGW-w64 GCC, add it to `PATH`, and rerun the commands.

## Current Verification Note

At implementation time in this workspace, `g++`, `clang++`, and MSVC `cl` were not available on `PATH`, so compilation could not be executed locally. The source is written for GCC/Clang-style x86 intrinsics and the required assignment command.

## Limitations and Future Improvements

This project is intentionally compact. It does not implement:

- Matrix packing.
- Multi-level cache blocking.
- Multithreading.
- Runtime CPU dispatch.
- AVX-512 kernels.
- Double-precision or integer GEMM paths.

Those features would be natural next steps for a production-grade GEMM, but they would make the assignment much larger and less focused on the requested baseline-vs-SIMD comparison.

