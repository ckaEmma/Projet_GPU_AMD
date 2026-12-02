#include "SpMV.h"
#include "hip/hip_runtime.h"
#include <iostream>
#include <cstdlib>
#include <ctime>


void spmv_csr_cpu(const CSRMatrix& A, const std::vector<float>& x, std::vector<float>& y){
    for (size_t i = 0; i < A.M; i++){
        float sum = 0.0f;
        size_t start = A.row_ptr[i];
        size_t end = A.row_ptr[i+1];

        for (size_t k = start; k < end; k++){
            sum += A.values[k] * x[A.col_idx[k]];
        }

        y[i] = sum;
    }
}

void regular_random_spmv(CSRMatrix& A, size_t nnz_per_row){
    if (nnz_per_row > A.N){
        nnz_per_row = A.N;
    }
    
    A.nnz = A.M * nnz_per_row;
    A.row_ptr.resize(A.M + 1);
    A.col_idx.resize(A.nnz);
    A.values.resize(A.nnz);
    A.row_ptr[0] = 0;
    for(size_t i = 0; i < A.M; i++){
        float sum = 0.0f;
        size_t start = A.row_ptr[i];
        size_t end = start + nnz_per_row;
        
        for(size_t j = 0; j < nnz_per_row - 1; j++){
            size_t step = A.N / nnz_per_row;
            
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
      
