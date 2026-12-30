#include "matmul_kernels.cuh"

namespace
{

    constexpr int kP = 16; // block is kP x kP threads; K is processed in steps of kP

    unsigned int ceil_div(int a, int b)
    {
        return static_cast<unsigned int>((a + b - 1) / b);
    }

    // Shared-memory tiling plus register tiling: every thread computes R x R
    // elements of C, so a 16 x 16 block covers a (16R) x (16R) tile of C.
    //
    // For each k a thread reads R values of A and R values of B from shared memory
    // and does R * R multiply-adds, so each value read is used R times. nvcc merges
    // four reads of A into one 128-bit load: 1.25 / R shared loads per multiply-add.
    //
    // The elements of one thread are kP apart (rows ty + i*kP, columns tx + j*kP),
    // not adjacent. Neighbouring threads therefore touch neighbouring elements,
    // which keeps global accesses coalesced and the shared-memory reads in the
    // compute loop free of bank conflicts.
    //
    // The loops over i and j must be fully unrolled: otherwise sum[][] is indexed
    // dynamically and the compiler places it in (slow) local memory.
    template <int R>
    __global__ void matmul_regtiled_kernel(const float *A, const float *B, float *C,
                                           int M, int N, int K)
    {
        constexpr int T = R * kP;
        __shared__ float As[T][kP];
        __shared__ float Bs[kP][T];

        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        const int row0 = blockIdx.y * T + ty;
        const int col0 = blockIdx.x * T + tx;

        float sum[R][R];
#pragma unroll
        for (int i = 0; i < R; ++i)
        {
#pragma unroll
            for (int j = 0; j < R; ++j)
            {
                sum[i][j] = 0.0f;
            }
        }

        for (int kt = 0; kt < K; kt += kP)
        {
            // Load R elements of each tile; elements outside A or B become zero.
            const int a_col = kt + tx;
            const int b_row = kt + ty;
#pragma unroll
            for (int r = 0; r < R; ++r)
            {
                const int row = row0 + r * kP;
                const int col = col0 + r * kP;
                As[ty + r * kP][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
                Bs[ty][tx + r * kP] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
            }
            __syncthreads(); // tiles complete before anyone reads them

#pragma unroll
            for (int k = 0; k < kP; ++k)
            {
                float a[R];
                float b[R];
#pragma unroll
                for (int r = 0; r < R; ++r)
                {
                    a[r] = As[ty + r * kP][k];
                    b[r] = Bs[k][tx + r * kP];
                }
#pragma unroll
                for (int i = 0; i < R; ++i)
                {
#pragma unroll
                    for (int j = 0; j < R; ++j)
                    {
                        sum[i][j] += a[i] * b[j];
                    }
                }
            }
            __syncthreads(); // everyone done before the tiles are overwritten
        }

#pragma unroll
        for (int i = 0; i < R; ++i)
        {
#pragma unroll
            for (int j = 0; j < R; ++j)
            {
                const int row = row0 + i * kP;
                const int col = col0 + j * kP;
                if (row < M && col < N)
                {
                    C[row * N + col] = sum[i][j];
                }
            }
        }
    }

    template <int R>
    void launch_regtiled(const float *A, const float *B, float *C, int M, int N, int K)
    {
        const dim3 block(kP, kP);
        const dim3 grid(ceil_div(N, R * kP), ceil_div(M, R * kP)); // x covers columns
        matmul_regtiled_kernel<R><<<grid, block>>>(A, B, C, M, N, K);
    }

} // namespace

void launch_matmul_reg_2x2(const float *A, const float *B, float *C, int M, int N, int K)
{
    launch_regtiled<2>(A, B, C, M, N, K);
}

void launch_matmul_reg_4x4(const float *A, const float *B, float *C, int M, int N, int K)
{
    launch_regtiled<4>(A, B, C, M, N, K);
}