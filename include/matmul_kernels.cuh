#pragma once

// Launchers for all matrix multiplication kernels.
//
// Every launcher computes C (M x N) = A (M x K) * B (K x N) with row-major
// matrices in device memory. Launchers only enqueue work: they do not
// synchronize and do not check for errors (the caller does both).

void launch_matmul_naive(const float *A, const float *B, float *C, int M, int N, int K);

// Same algorithm with threadIdx.x mapped to rows instead of columns.
// Kept as a controlled experiment on global memory coalescing.
void launch_matmul_naive_uncoalesced(const float *A, const float *B, float *C, int M, int N, int K);

// Shared-memory tiling with T x T blocks. T = 32 is the largest possible size
// with one thread per element of C (1024 threads per block).
void launch_matmul_tiled_16(const float *A, const float *B, float *C, int M, int N, int K);
void launch_matmul_tiled_32(const float *A, const float *B, float *C, int M, int N, int K);

// Shared-memory tiling plus register tiling: each thread of a 16 x 16 block
// computes R x R elements of C (tile of C: 32 x 32 for R = 2, 64 x 64 for R = 4).
void launch_matmul_reg_2x2(const float *A, const float *B, float *C, int M, int N, int K);
void launch_matmul_reg_4x4(const float *A, const float *B, float *C, int M, int N, int K);