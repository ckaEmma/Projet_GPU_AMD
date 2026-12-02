#include <vector>
#include <iostream>
#include <string>
#include <cmath>
#include "copy2d.h"

int main(int argc, char* argv[]){
    size_t M = 0;
    size_t N = 0;

    if (argc > 1) {
        M = std::stoull(argv[1]);
        N = (argc > 2) ? std::stoull(argv[2]) : M ;
    }

    if(M == 0 || N == 0){
        std::cerr <<"Error : M and N must be positive. \n";
        return 1;
    }

    const size_t size = M * N;

    std::vector<float> src_matrix(size);
    std::vector<float> dst_matrix(size);
    std::vector<float> dst_gpu(size, -1.0f);


    for(size_t i = 0; i < size; i++){
       src_matrix[i] = static_cast<float>(i % 999983);
    
    }

    copy2d_cpu(src_matrix.data(), dst_matrix.data(), M, N); 
    std::cout << " CPU Copy done!\n";

    copy2d_hip(src_matrix.data(), dst_gpu.data(), M, N);

    for(size_t k = 0; k < size; k++){
        if(dst_matrix[k] != dst_gpu[k]) {
            std::cerr << "Error to index " << k << " : CPU = " << dst_matrix[k] << " vs GPU = " << dst_gpu[k] << "\n";
            return 1;
        }
    }
        
    std::cout << " GPU Copy done!\n";
        
        
       

    return 0;
}