#include "hip/hip_runtime.h"
#include <iostream>
#include <cstdlib>
#include <cstddef>
#include "copy2d.h"

void copy2d_cpu(float* src_matrix, float* dst_matrix, size_t M, size_t N){
    for(size_t i = 0; i < M; i++){
        for(size_t j = 0; j < N; j++){
            size_t index = i * N + j;
            dst_matrix[index] = src_matrix[index];
        }
    }

}

#define HIP_CHECK(call) hip_check(call, __FILE__, __LINE__)
static inline void hip_check(hipError_t call, const char *file, int line){
    if (call != hipSuccess){
        std::cerr << "HIP Error (" << hipGetErrorString(call) << ") in " << file << ", at " << line << "\n";
        exit(EXIT_FAILURE);
    }
}    
        
                                                                                                

__global__ void copy2d_kernel(float* d_src, float* d_dst, size_t M, size_t N){
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if(col < N && row < M) {
        size_t index = row * N + col;
        d_dst[index] = d_src[index];
    }
    

}

void copy2d_hip(float* src_matrix, float* dst_matrix, size_t M, size_t N){
    size_t bytes = M * N * sizeof(float);

    float* d_src = nullptr;
    float* d_dst = nullptr;

    HIP_CHECK(hipMalloc(&d_src, bytes));
    HIP_CHECK(hipMalloc(&d_dst, bytes));

    HIP_CHECK(hipMemcpy(d_src, src_matrix, bytes, hipMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y); //???

    copy2d_kernel<<<grid, block>>>(d_src, d_dst, M, N);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(dst_matrix, d_dst, bytes, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
}