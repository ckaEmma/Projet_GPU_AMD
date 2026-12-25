#ifndef COPY2D_H 
#define COPY2D_H

#include <cstddef>
//Référence séquentielle CPU
void copy2d_cpu(float* src_matrix, float* dst_matrix, size_t M, size_t N);

//Variantes HIP
void copy2d_hip_v1_baseline(float* src_matrix, float* dst_matrix, size_t M, size_t N);
void copy2d_hip_v2_uncoalesced(float* src_matrix, float* dst_matrix, size_t M, size_t N);
void copy2d_hip_v3_vec4(float* src_matrix, float* dst_matrix, size_t M, size_t N);

//Variantes OpenMP
void copy2d_omp_v1_strided(float* src_matrix, float* dst_matrix, size_t M, size_t N);
void copy2d_omp_v2_collapse(float* src_matrix, float* dst_matrix, size_t M, size_t N);
void copy2d_omp_v3_data(float* src_matrix, float* dst_matrix, size_t M, size_t N);

//Variantes Kokkos
void copy2d_kokkos_v1_baseline(float* src_matrix, float* dst_matrix, size_t M, size_t N);
void copy2d_kokkos_v2_uncoalesced(float* src_matrix, float* dst_matrix, size_t M, size_t N);
void copy2d_kokkos_v3_flat(float* src_matrix, float* dst_matrix, size_t M, size_t N);

//Variantes RocBLAS
void copy2d_rocblas(float* src_matrix, float* dst_matrix, size_t M, size_t N);

#endif

