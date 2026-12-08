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
        
                                                                                                
//Version de référence : chaque thread copie un seul float
__global__ void copy2d_kernel_baseline(float* d_src, float* d_dst, size_t M, size_t N){
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if(col < N && row < M) {
        size_t index = row * N + col;
        d_dst[index] = d_src[index];
    }
    

}

//Version non coalescée : inversion des axes row et col 
//Les threads voisins d'un meme wavefront accèdent à des lignes différentes (pas de N), ce qui fragmente la transaction mémoire.
__global__ void copy2d_kernel_uncoalesced(float* d_src, float* d_dst, size_t M, size_t N){
    size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    size_t col = blockIdx.y * blockDim.y + threadIdx.y;

    if(col < N && row < M){
        size_t index = row * N + col;
        d_dst[index] = d_src[index];
    }
}

//Version vectorisée : chaque thread copie 4 floats contigus d'un coup via float4 (instructions 128 bits)
//Cette approche permet de réduire le nombre de threads en largeur et de requetes mémoire, avec repli scalaire si N n'est pas multiple de 4.
__global__ void copy2d_kernel_vec4(float* __restrict__ d_src, float* __restrict__ d_dst, size_t M, size_t N){
    size_t col4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if( row >= M) return;

    if(col4 + 3 <N && (N % 4 == 0)) {
        float4* src4 = reinterpret_cast<float4*>(d_src + row * N + col4);
        float4* dst4 = reinterpret_cast<float4*>(d_dst + row * N + col4);
        *dst4 = *src4;
    } else {
        for (size_t k = 0; k < 4 && (col4 + k) < N; ++k){
            d_dst[row * N + col4 + k] = d_src[row * N + col4 + k];
        }
    }
    
}



void copy2d_hip_v1_baseline(float* src_matrix, float* dst_matrix, size_t M, size_t N){
    size_t bytes = M * N * sizeof(float);

    float* d_src = nullptr;
    float* d_dst = nullptr;

    HIP_CHECK(hipMalloc(&d_src, bytes));
    HIP_CHECK(hipMalloc(&d_dst, bytes));

    HIP_CHECK(hipMemcpy(d_src, src_matrix, bytes, hipMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y); 

    copy2d_kernel_baseline<<<grid, block>>>(d_src, d_dst, M, N);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(dst_matrix, d_dst, bytes, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
}

void copy2d_hip_v2_uncoalesced(float* src_matrix, float* dst_matrix, size_t M, size_t N){
    size_t bytes = M * N * sizeof(float);

    float* d_src = nullptr;
    float* d_dst = nullptr;

    HIP_CHECK(hipMalloc(&d_src, bytes));
    HIP_CHECK(hipMalloc(&d_dst, bytes));

    HIP_CHECK(hipMemcpy(d_src, src_matrix, bytes, hipMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y); 

    copy2d_kernel_uncoalesced<<<grid, block>>>(d_src, d_dst, M, N);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(dst_matrix, d_dst, bytes, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
}

void copy2d_hip_v3_vec4(float* src_matrix, float* dst_matrix, size_t M, size_t N) {
    size_t bytes = M * N * sizeof(float);
    float *d_src = nullptr;
    float *d_dst = nullptr;

    HIP_CHECK(hipMalloc(&d_src, bytes));
    HIP_CHECK(hipMalloc(&d_dst, bytes));
    HIP_CHECK(hipMemcpy(d_src, src_matrix, bytes, hipMemcpyHostToDevice));

    dim3 block(16,16); 
    size_t n_vec = (N + 3) / 4;
    dim3 grid((n_vec + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    copy2d_kernel_vec4<<<grid, block>>>(d_src, d_dst, M, N);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(dst_matrix, d_dst, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
}