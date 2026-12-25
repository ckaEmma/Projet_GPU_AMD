#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include "copy2d.h"

#define CHECK_HIP(call) hip_check((call), __FILE__, __LINE__)
static inline void hip_check(hipError_t call, const char* file, int line) {
    if (call != hipSuccess) {
        std::cerr << "HIP Error (" << hipGetErrorString(call) << ") in "
                  << file << ", at " << line << "\n";
        std::exit(EXIT_FAILURE);
    }
}

#define CHECK_ROCBLAS(call) do {                                                \
    rocblas_status st = (call);                                                 \
    if (st != rocblas_status_success) {                                         \
        std::cerr << "rocBLAS Error (status=" << st << ") in " << __FILE__      \
                  << " at line " << __LINE__ << std::endl;                      \
        std::exit(EXIT_FAILURE);                                                \
    }                                                                           \
} while (0)

void copy2d_rocblas(float* src_matrix, float* dst_matrix, size_t M, size_t N) {
    const size_t total = M * N;
    const size_t bytes = total * sizeof(float);

    if (total > static_cast<size_t>(std::numeric_limits<rocblas_int>::max())) {
        std::cerr << "rocBLAS Error: matrix size exceeds rocblas_int limit." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    float* d_src = nullptr;
    float* d_dst = nullptr;
    CHECK_HIP(hipMalloc(&d_src, bytes));
    CHECK_HIP(hipMalloc(&d_dst, bytes));
    CHECK_HIP(hipMemcpy(d_src, src_matrix, bytes, hipMemcpyHostToDevice));

    rocblas_handle handle;
    CHECK_ROCBLAS(rocblas_create_handle(&handle));

    CHECK_ROCBLAS(rocblas_scopy(handle, static_cast<rocblas_int>(total), d_src, 1, d_dst, 1));
    CHECK_HIP(hipDeviceSynchronize());

    CHECK_ROCBLAS(rocblas_destroy_handle(handle));
    CHECK_HIP(hipMemcpy(dst_matrix, d_dst, bytes, hipMemcpyDeviceToHost));
    CHECK_HIP(hipFree(d_src));
    CHECK_HIP(hipFree(d_dst));
}