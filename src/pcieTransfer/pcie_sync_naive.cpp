#include "pcieTransfer.h"

int main(int argc, char** argv)
{
    constexpr int N = 16777216; // 64 Mo
    constexpr int M = 16;       // 16 tronçons de 4 Mo
    static_assert(N % M == 0, "N doit être divisible par M");
    constexpr int nChunk = N / M;
    constexpr size_t bytes = static_cast<size_t>(N) * sizeof(float);
    constexpr size_t chunkBytes = static_cast<size_t>(nChunk) * sizeof(float);

    int nRuns = (argc > 1) ? std::atoi(argv[1]) : 50;
    if (nRuns <= 0)
    {
        std::cerr << "Usage : " << argv[0] << " [nRuns > 0] [iters]" << std::endl;
        return EXIT_FAILURE;
    }
    int singleIters = (argc > 2) ? std::atoi(argv[2]) : -1;


    std::vector<float> h_in(N);
    std::vector<float> h_out(N, 0.0f);
    for (int i = 0; i < N; ++i) h_in[i] = static_cast<float>(i % 100) * 0.01f;

    float *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_in, bytes));
    HIP_CHECK(hipMalloc(&d_out, bytes));

    int threadsPerBlock = 256;
    int blocksPerGrid = (nChunk + threadsPerBlock - 1) / threadsPerBlock;

    std::vector<int> sweep = (singleIters > 0) ? std::vector<int>{singleIters}
                                               : std::vector<int>{8, 16, 32, 64, 96, 128, 256, 512};

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== PCIE_SYNC_NAIVE (Paginable + Synchrone, M=" << M << ", runs=" << nRuns << ") ===" << std::endl;
    for (int iters : sweep)
    {
        float t_ms = measureTotalMs(5, nRuns, [&]() {
            for (int c = 0; c < M; ++c)
            {
                size_t offset = static_cast<size_t>(c) * nChunk;
                HIP_CHECK(hipMemcpy(d_in + offset, h_in.data() + offset, chunkBytes, hipMemcpyHostToDevice));
                hipLaunchKernelGGL(computeKernel, dim3(blocksPerGrid), dim3(threadsPerBlock), 0, 0,
                                   d_in + offset, d_out + offset, nChunk, iters);
                HIP_CHECK(hipMemcpy(h_out.data() + offset, d_out + offset, chunkBytes, hipMemcpyDeviceToHost));
            }
        });
        HIP_CHECK(hipGetLastError());
        bool ok = verifyCPU(h_in.data(), h_out.data(), N, iters);
        std::cout << "iters = " << std::setw(3) << iters << " | T_total = " << std::setw(7) << t_ms
                  << " ms | Validation : " << (ok ? "PASS" : "FAIL") << std::endl;
    }

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    return 0;
}
