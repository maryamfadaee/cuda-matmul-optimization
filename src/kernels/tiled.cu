#include "matmul_kernels.cuh"

namespace
{

    unsigned int ceil_div(int a, int b)
    {
        return static_cast<unsigned int>((a + b - 1) / b);
    }

    // Shared-memory tiling: a T x T block computes one T x T tile of C.
    //
    // K is processed in steps of T. In each step the block cooperatively loads one
    // T x T tile of A and one of B into shared memory (one element of each per
    // thread), then every thread does T multiply-adds from shared memory.
    //
    // Global loads per thread: about 2K / T, instead of 2K in the naive kernel.
    //
    // Threads outside C must not return early: they still load elements their
    // neighbours need, and every thread of the block has to reach each barrier.
    template <int T>
    __global__ void matmul_tiled_kernel(const float *A, const float *B, float *C,
                                        int M, int N, int K)
    {
        __shared__ float As[T][T];
        __shared__ float Bs[T][T];

        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        const int row = blockIdx.y * T + ty;
        const int col = blockIdx.x * T + tx;

        float sum = 0.0f;
        for (int kt = 0; kt < K; kt += T)
        {
            // Elements outside A or B become zero, so the loop below always runs
            // exactly T times and needs no bounds checks.
            const int a_col = kt + tx;
            const int b_row = kt + ty;
            As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
            Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
            __syncthreads(); // tiles complete before anyone reads them

            for (int k = 0; k < T; ++k)
            {
                sum += As[ty][k] * Bs[k][tx];
            }
            __syncthreads(); // everyone done before the tiles are overwritten
        }

        if (row < M && col < N)
        {
            C[row * N + col] = sum;
        }
    }

    template <int T>
    void launch_tiled(const float *A, const float *B, float *C, int M, int N, int K)
    {
        const dim3 block(T, T);
        const dim3 grid(ceil_div(N, T), ceil_div(M, T)); // x covers columns
        matmul_tiled_kernel<T><<<grid, block>>>(A, B, C, M, N, K);
    }

} // namespace

void launch_matmul_tiled_16(const float *A, const float *B, float *C, int M, int N, int K)
{
    launch_tiled<16>(A, B, C, M, N, K);
}

void launch_matmul_tiled_32(const float *A, const float *B, float *C, int M, int N, int K)
{
    launch_tiled<32>(A, B, C, M, N, K);
}