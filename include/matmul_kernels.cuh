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