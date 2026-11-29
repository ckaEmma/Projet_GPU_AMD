#include "SpMV.h"
#include <iostream>

int main(int argc, char* argv[]){
    CSRMatrix A;
    A.M = 4;
    A.N = 4;
    A.nnz = 6;
    A.values = {10.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    A.col_idx = {0, 3, 1, 2, 0, 3};
    A.row_ptr = {0, 2, 2, 4, 6};

    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> y(A.M, 0.0f);

    if (argc > 1) {
        A.M = std::stoull(argv[1]);
        A.N = (argc > 2) ? std::stoull(argv[2]) : A.M ;
    }

    if(A.M == 0 || A.N == 0){
        std::cerr <<"Error : M and N must be positive. \n";
        return 1;
    }

    spmv_csr_cpu(A, x, y);
    std::cout << "CPU Copy Done! \n";

    return 0;
}