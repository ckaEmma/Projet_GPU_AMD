#include <vector>
#include <iostream>
#include <string>
#include <cmath>
#include <cstddef>
#include "convolution2d.h"

int main(int argc, char* argv[]){

    size_t M = 5;
    size_t N = 5;
    size_t R = 3;

    if (argc > 1) {
        M = std::stoull(argv[1]);
        N = (argc > 2) ? std::stoull(argv[2]) : M ;
    }

    if(M == 0 || N == 0){
        std::cerr <<"Error : M and N must be positive. \n";
        return 1;
    }

    size_t size = M * N;

    std::vector<float> src_matrix(size, 100.0f);

    std::vector<float> filter = {0.0f, -1.0f, 0.0f, -1.0f, 5.0f, -1.0f, 0.0f, -1.0f, 0.0f};

    std::vector<float> dst_matrix(size, 0.0f);
    std::vector<float> dst_gpu(size, 0.0f);

    conv2d_cpu(src_matrix.data(), filter.data(), dst_matrix.data(), M, N, R);
    std::cout << " CPU Copy done!\n";

    conv2d_hip(src_matrix.data(), filter.data(), dst_gpu.data(), M, N, R);

    bool valid = true;
        for(size_t k = 0; k < size; k++){
            if(std::abs(dst_matrix[k] - dst_gpu[k]) > 1e-5f){
                std::cerr << "Error to index " << k << " : CPU = " << dst_matrix[k] << "vs GPU = " << dst_gpu[k] << "\n";
                valid = false;
                return 1;
            }
        }
        if (valid){
            std::cout << " GPU Copy done!\n";
        }

    return 0;
}
