#include "hip/hip_runtime.h"
#include <iostream>
#include <cstdlib>
#include <cstddef>
#include "convolution2d.h"


void conv2d_cpu(float* src_matrix, float* filter, float* dst_matrix, size_t M, size_t N, size_t R) {
    size_t r = R / 2;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (size_t u = -r; u <= r; ++u) {
                for (size_t v = -r; v <= r; ++v) {
                    size_t cur_i = u + i;
                    size_t cur_j = v + j;
                    if (cur_i >= 0 && cur_i < M && cur_j >= 0 && cur_j < N) {
                        sum += src_matrix[cur_i * N + cur_j] * filter[(u + r) * R + (v + r)];
                    }
                }
            }
            dst_matrix[i * N + j] = sum;
        }
    }
}

#define HIP_CHECK(call) hip_check(call, __FILE__, __LINE__)
static inline void hip_check(hipError_t call, const char *file, int line){
    if (call != hipSuccess){
        std::cerr << "HIP Error (" << hipGetErrorString(call) << ") in " << file << ", at" << line << "\n";
        exit(EXIT_FAILURE);
    }
}    
   

__global__ void conv2d_kernel(float* d_src, float* filter, float* d_dst, size_t M, size_t N, size_t R){
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if(row < M && col < N){
        size_t index = row * N + col;
        size_t r = R / 2;
        float sum = 0.0f;

            for (size_t u = -r; u <= r; ++u) {
                for (size_t v = -r; v <= r; ++v) {
                    size_t cur_i = u + row;
                    size_t cur_j = v + col;
                    if (cur_i >= 0 && cur_i < M && cur_j >= 0 && cur_j < N) {
                        sum += d_src[cur_i * N + cur_j] * filter[(u + r) * R + (v + r)];
                    }
                }
            }
            d_dst[index] = sum;
    }
}


void conv2d_hip(float* src_matrix, float* filter, float* dst_matrix, size_t M, size_t N, size_t R){
    size_t m_bytes = static_cast<size_t>(M) * N * sizeof(float); 
    size_t f_bytes = static_cast<size_t>(R) * R * sizeof(float);

    float* d_src = nullptr;
    float* d_filter = nullptr;
    float* d_dst = nullptr;

    HIP_CHECK(hipMalloc(&d_src, m_bytes));
    HIP_CHECK(hipMalloc(&d_filter, m_bytes));
    HIP_CHECK(hipMalloc(&d_dst, m_bytes));

    HIP_CHECK(hipMemcpy(d_src, src_matrix, m_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_filter, filter, f_bytes, hipMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    conv2d_kernel<<<grid, block>>>(d_src, d_filter, d_dst, M, N, R);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(dst_matrix, d_dst, m_bytes, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_filter));
    HIP_CHECK(hipFree(d_dst));

}
