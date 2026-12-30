// Measures the hardware ceilings used in the roofline plot: DRAM read bandwidth,
// DRAM copy bandwidth and peak FP32 multiply-add throughput.
//
// Usage: peak_test <output.csv>

#include <algorithm>
#include <cstdio>
#include <vector>

#include "cuda_check.h"

namespace
{

    constexpr int kBlock = 256; // threads per block
    constexpr int kWarmup = 3;
    constexpr int kReps = 10;

    // 128 MB per array: far larger than the 1 MB L2 cache, so reads come from DRAM.
    constexpr int kElems = 8 * 1024 * 1024; // float4 elements
    constexpr int kReadThreads = 64 * 1024;
    constexpr int kReadsPerThread = kElems / kReadThreads;

    constexpr int kFmaThreads = 96 * kBlock;
    constexpr int kFmaOuter = 1024;
    constexpr int kFmaInner = 64;
    constexpr int kFmaChains = 4; // independent chains per thread

    // Every thread sums elements that are kReadThreads apart, so neighbouring threads
    // read neighbouring elements (coalesced). The sum is stored to keep the reads alive;
    // that is one float per thread, 0.2% of the traffic.
    __global__ void read_kernel(const float4 *src, float *out)
    {
        const int id = blockIdx.x * blockDim.x + threadIdx.x;
        float sum = 0.0f;
        for (int i = 0; i < kReadsPerThread; ++i)
        {
            const float4 v = src[id + i * kReadThreads];
            sum += v.x + v.y + v.z + v.w;
        }
        out[id] = sum;
    }

    __global__ void copy_kernel(const float4 *src, float4 *dst)
    {
        const int id = blockIdx.x * blockDim.x + threadIdx.x;
        dst[id] = src[id];
    }

    // x = x * a + b on registers only. a and b are run-time arguments, so the compiler
    // cannot precompute the result. With a = 0.5 and b = 1 every chain converges to 2.
    __global__ void fma_kernel(float *out, float a, float b)
    {
        const int id = blockIdx.x * blockDim.x + threadIdx.x;
        float x0 = id * 1e-6f, x1 = x0 + 1.0f, x2 = x0 + 2.0f, x3 = x0 + 3.0f;
        for (int i = 0; i < kFmaOuter; ++i)
        {
#pragma unroll
            for (int j = 0; j < kFmaInner; ++j)
            {
                x0 = x0 * a + b;
                x1 = x1 * a + b;
                x2 = x2 * a + b;
                x3 = x3 * a + b;
            }
        }
        out[id] = x0 + x1 + x2 + x3;
    }

    // Median GPU time in ms over kReps launches, after kWarmup untimed ones.
    template <typename Launch>
    double median_ms(Launch launch)
    {
        for (int i = 0; i < kWarmup; ++i)
        {
            launch();
            CUDA_CHECK_LAUNCH();
        }
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        std::vector<float> times;
        for (int i = 0; i < kReps; ++i)
        {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventRecord(start));
            launch();
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            times.push_back(ms);
        }
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        std::sort(times.begin(), times.end());
        return 0.5 * (times[(kReps - 1) / 2] + times[kReps / 2]);
    }

    // True if all `count` floats in device memory equal `expected`.
    bool all_equal(const float *d_data, size_t count, float expected)
    {
        std::vector<float> h(count);
        CUDA_CHECK(cudaMemcpy(h.data(), d_data, count * sizeof(float), cudaMemcpyDeviceToHost));
        return std::all_of(h.begin(), h.end(), [=](float v)
                           { return v == expected; });
    }

} // namespace

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        std::fprintf(stderr, "Usage: %s <output.csv>\n", argv[0]);
        return 2;
    }

    const size_t bytes = static_cast<size_t>(kElems) * sizeof(float4);
    float4 *d_src = nullptr;
    float4 *d_dst = nullptr;
    float *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, std::max(kReadThreads, kFmaThreads) * sizeof(float)));

    const std::vector<float> ones(static_cast<size_t>(kElems) * 4, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_src, ones.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dst, 0, bytes));

    const double read_ms = median_ms([=]
                                     { read_kernel<<<kReadThreads / kBlock, kBlock>>>(d_src, d_out); });
    bool ok = all_equal(d_out, kReadThreads, 4.0f * kReadsPerThread);

    const double copy_ms = median_ms([=]
                                     { copy_kernel<<<kElems / kBlock, kBlock>>>(d_src, d_dst); });
    ok = all_equal(reinterpret_cast<const float *>(d_dst), ones.size(), 1.0f) && ok;

    const double fma_ms = median_ms([=]
                                    { fma_kernel<<<kFmaThreads / kBlock, kBlock>>>(d_out, 0.5f, 1.0f); });
    ok = all_equal(d_out, kFmaThreads, 2.0f * kFmaChains) && ok;

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_out));
    if (!ok)
    {
        std::fprintf(stderr, "ERROR: a kernel produced wrong results; nothing written\n");
        return 1;
    }

    // bytes / ms / 1e6 = GB/s (decimal, like the 14.4 GB/s specification)
    const double read_gbps = bytes / (read_ms * 1.0e6);
    const double copy_gbps = 2.0 * bytes / (copy_ms * 1.0e6);
    const double fma_flop = 2.0 * kFmaThreads * kFmaOuter * kFmaInner * kFmaChains;
    const double fma_gflops = fma_flop / (fma_ms * 1.0e6);

    std::printf("DRAM read : %7.2f GB/s   (%.3f ms)\n", read_gbps, read_ms);
    std::printf("DRAM copy : %7.2f GB/s   (%.3f ms, read + write bytes)\n", copy_gbps, copy_ms);
    std::printf("FP32 FMA  : %7.1f GFLOP/s (%.3f ms)\n", fma_gflops, fma_ms);

    std::FILE *f = std::fopen(argv[1], "w");
    if (f == nullptr)
    {
        std::fprintf(stderr, "ERROR: cannot write %s\n", argv[1]);
        return 2;
    }
    std::fprintf(f, "quantity,value\nread_gbps,%.3f\ncopy_gbps,%.3f\nfma_gflops,%.2f\n",
                 read_gbps, copy_gbps, fma_gflops);
    std::fclose(f);
    std::printf("Wrote %s\n", argv[1]);
    return 0;
}