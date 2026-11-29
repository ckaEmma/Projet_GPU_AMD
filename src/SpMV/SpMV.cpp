#include "SpMV.h"
#include "hip/hip_runtime.h"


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