#include<hip/hip_runtime.h>
#include<iostream>
#include<cmath>
#include<vector>

#define HIP_CHECK(call)\
do{\
    hipError_t err = call;\
    if(err != hipSuccess)\
    {\
        std::cerr << " Erreur HIP ( "<< hipGetErrorString(err) << " ) ligne "<< __LINE__<< std::endl;\
        exit(EXIT_FAILURE);\
    }\
}while(0)


__global__ void polyDivergentKernel(const float* in, float* out, int N)
{
    int idx = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;

    if(idx < N)
    { 
        float x = in[idx];

    if(idx % 2 == 0)
    {
        for(int k = 0; k < 32; ++k)
        {
            x = x * 1.001f + 0.5f;
        }
    }else
    {
        for(int k = 0; k < 32; ++k)
        {
            x = x * 0.999f - 0.5f;
        }
    }

    out[idx] = x;
    }
}


bool verifyCPU(const std::vector<float>& in, const std::vector<float>& gpu_out, int N)
{
    for(int i = 0; i < N; ++i)
    {


    
        float x = in[i];
    
        if(i % 2 == 0)
        {
            for(int k = 0; k < 32; ++k)
            {
                x = x * 1.001f + 0.5f;
            }
    
        }
        else
        {
            for(int k = 0; k < 32; ++k)
            {
                x = x * 0.999f - 0.5f;
            }
        }
    
        if(std::fabs(x - gpu_out[i]) > 1e-4f)
        {
            std::cerr << " Erreur à l'indice "<< i << " : attendu "<< x << " , reçu "<< gpu_out[i] << std::endl; 
        
            return false;
        }

    }    
        return true;

    

}

int main()
{
    const int N = 262144;// soit 2^18 éléments

    const size_t bytes = N * sizeof(float);

    //Allocation de mémoire et initialisation sur CPU
    std::vector<float> h_in(N, 1.0f);
    std::vector<float> h_out(N, 0.0f);

    //Allocation sur la mémoire du GPU

    float *d_in = nullptr, *d_out = nullptr;

    HIP_CHECK(hipMalloc(&d_in, bytes));
    HIP_CHECK(hipMalloc(&d_out, bytes));

    //Transfert CPU vers GPU
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), bytes, hipMemcpyHostToDevice));


    //Configuration de la grille
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock -1) / threadsPerBlock;

    hipLaunchKernelGGL(polyDivergentKernel, dim3(blocksPerGrid), dim3(threadsPerBlock), 0, 0, d_in, d_out, N);

    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out.data(), d_out, bytes, hipMemcpyDeviceToHost));


    if(verifyCPU(h_in, h_out, N))
    {
        std::cout<< " Validation : PASS ( N " << N << " ) "<< std::endl;
    }else
    {
        std::cout<< " Validation : FAIL " << std::endl;
    }

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));

    return 0;

}