#include <vector>
#include <iostream>
#include <string>
#include <cmath>
#include "copy2d.h"

int main(int argc, char* argv[]){
    size_t M = 0;
    size_t N = 0;
    std::string variant = "hip_v1_baseline";

    if (argc > 1) {
        M = std::stoull(argv[1]);
        N = (argc > 2) ? std::stoull(argv[2]) : M ;
    }

    if (argc > 3) {
        variant = argv[3];
    }

    if(M == 0 || N == 0){
        std::cerr << "Usage: " << "M N Variant \n"
                  << "Variants: hip_v1_baseline | hip_v2_uncoalesced | hip_v3_vec4 \n"
                  <<"Notice : M and N must be positive. \n";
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


    if (variant == "hip_v1_baseline") {
        copy2d_hip_v1_baseline(src_matrix.data(), dst_gpu.data(), M, N);
    } else if (variant == "hip_v2_uncoalesced") {
        copy2d_hip_v2_uncoalesced(src_matrix.data(), dst_gpu.data(), M, N);
    } 
    else if(variant == "hip_v3_vec4") {
        copy2d_hip_v3_vec4(src_matrix.data(), dst_gpu.data(), M, N);
    } else {
        std::cerr << "Error: Unknown variant " << variant << "\n";
        return 1;
    }

    for(size_t k = 0; k < size; k++){
        if(dst_matrix[k] != dst_gpu[k]) {
            std::cerr << "Error to index " << k << " : CPU = " << dst_matrix[k] << " vs GPU = " << dst_gpu[k] << "\n";
            return 1;
        }
    }
        
    std::cout << " GPU Copy [" << variant << "] done !\n";
        
        
       

    return 0;
}