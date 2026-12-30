#include "pcieTransfer.h"

int main(int argc, char** argv)
{
    constexpr int N = 16777216; // 64 Mo
    constexpr int M = 16;       // 16 tronçons de 4 Mo
    static_assert(N % M == 0, "N doit être divisible par M");
    constexpr int nChunk = N / M;
    constexpr int S = 4;        // 4 streams HIP
    constexpr size_t bytes = static_cast<size_t>(N) * sizeof(float);
    constexpr size_t chunkBytes = static_cast<size_t>(nChunk) * sizeof(float);

    int nRuns = (argc > 1) ? std::atoi(argv[1]) : 50;
    if (nRuns <= 0)
    {
        std::cerr << "Usage : " << argv[0] << " [nRuns > 0] [iters]" << std::endl;
        return EXIT_FAILURE;
    }
    int singleIters = (argc > 2) ? std::atoi(argv[2]) : -1;


    float *h_in = nullptr, *h_out = nullptr;
    HIP_CHECK(hipHostMalloc(&h_in, bytes));
    HIP_CHECK(hipHostMalloc(&h_out, bytes));
    for (int i = 0; i < N; ++i) { h_in[i] = static_cast<float>(i % 100) * 0.01f; h_out[i] = 0.0f; }

    float *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_in, bytes));
    HIP_CHECK(hipMalloc(&d_out, bytes));

    hipStream_t streams[S];
    for (int s = 0; s < S; ++s) HIP_CHECK(hipStreamCreate(&streams[s]));

    int threadsPerBlock = 256;
    int blocksPerGrid = (nChunk + threadsPerBlock - 1) / threadsPerBlock;

    std::vector<int> sweep = (singleIters > 0) ? std::vector<int>{singleIters}
                                               : std::vector<int>{8, 16, 32, 64, 96, 128, 256, 512};

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== PCIE_ASYNC_OPT (Pinned + " << S << " Streams Asynchrones, M=" << M << ", runs=" << nRuns << ") ===" << std::endl;
    for (int iters : sweep)
    {
        float t_ms = measureTotalMs(5, nRuns, [&]() {
            for (int c = 0; c < M; ++c)
            {
                int s = c % S;
                size_t offset = static_cast<size_t>(c) * nChunk;
                HIP_CHECK(hipMemcpyAsync(d_in + offset, h_in + offset, chunkBytes, hipMemcpyHostToDevice, streams[s]));
                hipLaunchKernelGGL(computeKernel, dim3(blocksPerGrid), dim3(threadsPerBlock), 0, streams[s],
                                   d_in + offset, d_out + offset, nChunk, iters);
                HIP_CHECK(hipMemcpyAsync(h_out + offset, d_out + offset, chunkBytes, hipMemcpyDeviceToHost, streams[s]));
            }
            HIP_CHECK(hipDeviceSynchronize());
        });
        HIP_CHECK(hipGetLastError());
        bool ok = verifyCPU(h_in, h_out, N, iters);
        std::cout << "iters = " << std::setw(3) << iters << " | T_total = " << std::setw(7) << t_ms
                  << " ms | Validation : " << (ok ? "PASS" : "FAIL") << std::endl;
    }

    for (int s = 0; s < S; ++s) HIP_CHECK(hipStreamDestroy(streams[s]));
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipHostFree(h_in));
    HIP_CHECK(hipHostFree(h_out));
    return 0;
}
