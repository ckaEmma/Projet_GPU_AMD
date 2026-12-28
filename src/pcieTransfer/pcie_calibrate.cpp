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

template <typename Func>
float measureUs(int nWarmup, int nRuns, Func&& op)
{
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
    return (total_ms * 1000.0f) / static_cast<float>(nRuns);
}

int main()
{
    const int N = 16777216;          // 64 Mo au total
    const int M = 16;                // 16 tronçons
    const int nChunk = N / M;        // 1 048 576 flottants = 4 Mo par tronçon
    const size_t chunkBytes = nChunk * sizeof(float);
    const int nWarmup = 20;
    const int nRuns = 200;

    std::vector<float> h_page_in(nChunk, 1.0f);
    std::vector<float> h_page_out(nChunk, 0.0f);

    float *h_pin_in = nullptr, *h_pin_out = nullptr;
    HIP_CHECK(hipHostMalloc(&h_pin_in, chunkBytes));
    HIP_CHECK(hipHostMalloc(&h_pin_out, chunkBytes));
    for (int i = 0; i < nChunk; ++i) { h_pin_in[i] = 1.0f; h_pin_out[i] = 0.0f; }

    float *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_in, chunkBytes));
    HIP_CHECK(hipMalloc(&d_out, chunkBytes));

    // 1. Mesure PCIe par tronçon de 4 Mo (paginable vs pinned, H2D et D2H séparés)
    float t_h2d_page = measureUs(nWarmup, nRuns, [&]() {
        HIP_CHECK(hipMemcpy(d_in, h_page_in.data(), chunkBytes, hipMemcpyHostToDevice));
    });
    float t_d2h_page = measureUs(nWarmup, nRuns, [&]() {
        HIP_CHECK(hipMemcpy(h_page_out.data(), d_out, chunkBytes, hipMemcpyDeviceToHost));
    });

    float t_h2d_pin = measureUs(nWarmup, nRuns, [&]() {
        HIP_CHECK(hipMemcpy(d_in, h_pin_in, chunkBytes, hipMemcpyHostToDevice));
    });
    float t_d2h_pin = measureUs(nWarmup, nRuns, [&]() {
        HIP_CHECK(hipMemcpy(h_pin_out, d_out, chunkBytes, hipMemcpyDeviceToHost));
    });

    float t_pcie_pin_chunk = t_h2d_pin + t_d2h_pin;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== CALIBRAGE PAR TRONCON (4 Mo, M=16, moyenne sur " << nRuns << " runs) ===" << std::endl;
    std::cout << "Paginable (1 troncon) : H2D = " << t_h2d_page << " us | D2H = " << t_d2h_page
              << " us | Total 16 troncons = " << (M * (t_h2d_page + t_d2h_page) / 1000.0f) << " ms" << std::endl;
    std::cout << "Pinned    (1 troncon) : H2D = " << t_h2d_pin << " us | D2H = " << t_d2h_pin
              << " us | Total 16 troncons = " << (M * t_pcie_pin_chunk / 1000.0f) << " ms" << std::endl;

    // 2. Balayage de T_kernel par tronçon pour couvrir r << 1 jusqu'a r >> 1
    int threadsPerBlock = 256;
    int blocksPerGrid = (nChunk + threadsPerBlock - 1) / threadsPerBlock;

    std::cout << "\n=== BALAYAGE KERNEL PAR TRONCON (nChunk = " << nChunk << ") ===" << std::endl;
    std::cout << "iters | T_kernel (us) | r = T_kern / T_PCIe_pin | Gain theorique 1-moteur G(r)" << std::endl;
    for (int iters : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512})
    {
        float t_kern = measureUs(nWarmup, nRuns, [&]() {
            hipLaunchKernelGGL(computeKernel, dim3(blocksPerGrid), dim3(threadsPerBlock), 0, 0, d_in, d_out, nChunk, iters);
        });
        HIP_CHECK(hipGetLastError());

        float r = t_kern / t_pcie_pin_chunk;
        float g_pred = 1.0f + std::min(r, 1.0f / r);
        std::cout << std::setw(5) << iters << " | "
                  << std::setw(13) << t_kern << " | "
                  << std::setw(23) << r << " | "
                  << std::setw(26) << g_pred << std::endl;
    }

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipHostFree(h_pin_in));
    HIP_CHECK(hipHostFree(h_pin_out));
    return 0;
}
