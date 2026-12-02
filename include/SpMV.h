#ifndef SPMV_H_
#define SPMV_H_

#include <vector>
#include <cstddef>

struct CSRMatrix{
    size_t M =0;
    size_t N = 0;
    size_t nnz = 0;
    std::vector<float> values;
    std::vector<size_t> col_idx;
    std::vector<size_t> row_ptr;
};

void spmv_csr_cpu(const CSRMatrix& A, const std::vector<float>& x, std::vector<float>& y);




#endif