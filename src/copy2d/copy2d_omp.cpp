#include <cstddef>
#include "copy2d.h"


//Parallélisation uniquement sur la boucle externe
void copy2d_omp_v1_strided(float* src_matrix, float* dst_matrix, size_t M, size_t N){
    size_t total = M * N;

    #pragma omp target teams distribute parallel for map(to: src_matrix[0:total]) map(from: dst_matrix[0:total])
    for(size_t i = 0; i < M; i++){
        for(size_t j = 0; j < N; j++){
            dst_matrix[i * N + j] = src_matrix[i * N + j];
        }
    }

}

//Less deux boucles sont fusionnées :: Les threads voisins d'in wavefront lisent des j contigus (accès coallescés)
void copy2d_omp_v2_collapse(float* src_matrix, float* dst_matrix, size_t M, size_t N){
    size_t total = M * N;
    
    #pragma omp target teams distribute parallel for collapse(2) map(to: src_matrix[0:total]) map(from: dst_matrix[0:total])
    for(size_t i = 0; i < M; i++){
        for(size_t j = 0; j < N; j++){
            dst_matrix[i * N + j] = src_matrix[i * N + j];
        }
    }

}

//Séparation explicite des alloctions/transferts H2D-D2H de l'exécution du noyau 
void copy2d_omp_v3_data(float* src_matrix, float* dst_matrix, size_t M, size_t N){
    size_t total = M * N;
    
    #pragma omp target enter data map(to: src_matrix[0:total]) map(alloc: dst_matrix[0:total])
    #pragma omp target teams distribute parallel for collapse(2) 
    for(size_t i = 0; i < M; i++){
        for(size_t j = 0; j < N; j++){
            dst_matrix[i * N + j] = src_matrix[i * N + j];
        }
    }

    #pragma omp target exit data map(from: dst_matrix[0:total]) map(delete: src_matrix[0:total])

}