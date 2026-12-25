#include <cstddef>
#include <iostream>
#include <string>
#include <vector>
#include "copy2d.h"

#ifdef USE_KOKKOS
#include <Kokkos_Core.hpp>
#endif

void copy2d_cpu(float* src_matrix, float* dst_matrix, size_t M, size_t N) {
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            size_t index = i * N + j;
            dst_matrix[index] = src_matrix[index];
        }
    }
}

int main(int argc, char* argv[]) {
#ifdef USE_KOKKOS
    Kokkos::ScopeGuard kokkos_guard(argc, argv);
#endif

    size_t M = 0;
    size_t N = 0;
    std::string variant = "hip_v1_baseline";

    if (argc > 1) {
        M = std::stoull(argv[1]);
        N = (argc > 2) ? std::stoull(argv[2]) : M;
    }

    if (argc > 3) {
        variant = argv[3];
    }

    if (M == 0 || N == 0) {
        std::cerr << "Usage: <M> <N> <Variant>\n"
                  << "HIP Variants: hip_v1_baseline | hip_v2_uncoalesced | hip_v3_vec4\n"
                  << "OpenMP Variants: omp_v1_strided | omp_v2_collapse | omp_v3_data\n"
                  << "Kokkos Variants: kokkos_v1_baseline | kokkos_v2_uncoalesced | kokkos_v3_flat\n"
                  << "rocBLAS Variant: rocblas\n"
                  << "Notice: M and N must be positive.\n";
        return 1;
    }

    const size_t size = M * N;

    std::vector<float> src_matrix(size);
    std::vector<float> dst_matrix(size);
    std::vector<float> dst_gpu(size, -1.0f);

    for (size_t i = 0; i < size; i++) {
        src_matrix[i] = static_cast<float>(i % 999983);
    }

    copy2d_cpu(src_matrix.data(), dst_matrix.data(), M, N);
    std::cout << " CPU Copy done!\n";

    bool executed = false;

#ifdef USE_HIP
    if (variant == "hip_v1_baseline") {
        copy2d_hip_v1_baseline(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    } else if (variant == "hip_v2_uncoalesced") {
        copy2d_hip_v2_uncoalesced(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    } else if (variant == "hip_v3_vec4") {
        copy2d_hip_v3_vec4(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    }
#endif

#ifdef USE_OMP
    if (variant == "omp_v1_strided") {
        copy2d_omp_v1_strided(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    } else if (variant == "omp_v2_collapse") {
        copy2d_omp_v2_collapse(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    } else if (variant == "omp_v3_data") {
        copy2d_omp_v3_data(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    }
#endif

#ifdef USE_KOKKOS
    if (variant == "kokkos_v1_baseline") {
        copy2d_kokkos_v1_baseline(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    } else if (variant == "kokkos_v2_uncoalesced") {
        copy2d_kokkos_v2_uncoalesced(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    } else if (variant == "kokkos_v3_flat") {
        copy2d_kokkos_v3_flat(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    }
#endif

#ifdef USE_ROCBLAS
    if (variant == "rocblas") {
        copy2d_rocblas(src_matrix.data(), dst_gpu.data(), M, N);
        executed = true;
    }
#endif

    if (!executed) {
        std::cerr << "Error: Unknown variant " << variant << "\n";
        return 1;
    }

    for (size_t k = 0; k < size; k++) {
        if (dst_matrix[k] != dst_gpu[k]) {
            std::cerr << "Error to index " << k << " : CPU = " << dst_matrix[k]
                      << " vs GPU = " << dst_gpu[k] << "\n";
            return 1;
        }
    }

    std::cout << " GPU Copy [" << variant << "] done !\n";
    return 0;
}