#ifndef PCIE_TRANSFER_H
#define PCIE_TRANSFER_H

#include <hip/hip_runtime.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cstdlib>

#define HIP_CHECK(call)                                                                 \
    do {                                                                                \
        hipError_t err = call;                                                          \
        if (err != hipSuccess) {                                                        \
            std::cerr << "Erreur HIP : " << hipGetErrorString(err)                      \
                      << " à la ligne " << __LINE__ << std::endl;                       \
            std::exit(EXIT_FAILURE);                                                    \
        }                                                                               \
    } while (0)

__global__ void computeKernel(const float* in, float* out, int nChunk, int iters)
{
    int idx = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    if (idx < nChunk)
    {
        float x = in[idx];
        for (int k = 0; k < iters; ++k)
        {
            x = sinf(x * 1.001f) + 0.5f;
        }
        out[idx] = x;
    }
}

inline bool verifyCPU(const float* h_in, const float* h_out, int N, int iters)
{
    // Vérification sur un échantillon réparti sur tous les tronçons pour rester rapide
    for (int i = 0; i < N; i += 257)
    {
        float x = h_in[i];
        for (int k = 0; k < iters; ++k)
        {
            x = std::sin(x * 1.001f) + 0.5f;
        }
        if (std::fabs(x - h_out[i]) > 1e-4f)
        {
            std::cerr << "Erreur validation à i=" << i << " : CPU=" << x << " vs GPU=" << h_out[i] << std::endl;
            return false;
        }
    }
    return true;
}

template <typename Func>
float measureTotalMs(int nWarmup, int nRuns, Func&& op)
{
    if (nRuns <= 0)
    {
        std::cerr << "Erreur : nRuns doit etre strictement positif." << std::endl;
        std::exit(EXIT_FAILURE);
    }   
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    for (int i = 0; i < nWarmup; ++i) op();
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipEventRecord(start, 0));
    for (int i = 0; i < nRuns; ++i) op();
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));

    float total_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&total_ms, start, stop));

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    return total_ms / static_cast<float>(nRuns);
}

#endif
