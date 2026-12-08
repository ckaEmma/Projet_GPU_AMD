#pragma once

#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>

#define HIP_CHECK(call)                                                     \
    do {                                                                    \
        hipError_t err = call;                                              \
        if (err != hipSuccess) {                                            \
            std::cerr << "Erreur HIP : " << hipGetErrorString(err)          \
                      << " (" << __FILE__ << ":" << __LINE__ << ")\n";      \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)

template <typename KernelLauncher>
float measureKernelUs(int nRuns, KernelLauncher&& launch)
{
    // 1. Warm-up (10 lancements à vide)
    for (int w = 0; w < 10; ++w)
    {
        launch();
    }
    HIP_CHECK(hipDeviceSynchronize());

    // 2. Mesure matérielle via événements HIP
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    HIP_CHECK(hipEventRecord(start, 0));
    for (int r = 0; r < nRuns; ++r)
    {
        launch();
    }
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));

    float total_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&total_ms, start, stop));

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    return (total_ms * 1000.0f) / nRuns;
}