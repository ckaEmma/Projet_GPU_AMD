#include <vector>
#include <iostream>
#include <string>
#include <cmath>
#include <time.h>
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
    std::vector<float> dst_gpu(size);

    srand(time(NULL));

    for(size_t i = 0; i < M; i++){
        for(size_t j = 0; j < N; j++){
            src_matrix[i * N + j] = (float)rand() / RAND_MAX;
        }
    }

    copy2d_cpu(src_matrix.data(), dst_matrix.data(), M, N); 
    std::cout << " CPU Copy done!\n";

    copy2d_hip(src_matrix.data(), dst_gpu.data(), M, N);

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