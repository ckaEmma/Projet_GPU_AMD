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

#define HIP_CHECK(call) hip_check(call, __FILE__, __LINE__)
static inline void hip_check(hipError_t call, const char *file, int line){
    if (call != hipSuccess){
        std::cerr << "HIP Error (" << hipGetErrorString(call) << ") in " << file << ", at" << line << "\n";
        exit(EXIT_FAILURE);
    }
}    
      
