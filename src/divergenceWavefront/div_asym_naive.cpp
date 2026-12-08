#include "divergenceWavefront.h"

__global__ void asymDivergentKernel(const float*  in, const float* out, int N)
{
    int idx = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;

    if(idx < N)
    {
        float x = in[idx];

        if(idx % 2 == 0)
        {
            for(int i = 0; i < 32; ++i)
            {
                x = sinf(x*1.001f + 0.5f);
            }
        }
        else
        {
            for(int i = 0; i < 32; ++i)
            {
                x = sqrtf(x*0.999f + 0.5f)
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
                x = std::sin(x*1.001f + 0.5f)
            }
        }
        else
        {
            for(int k = 0; k < 32; ++k)
            {
                x = std::sqrt(x*0.999f + 0.5f)
            }
        }
        
        if(std::fabs(x - gpu_out[i]) > 1e-4f)
        {
            std::cout << " Erreur à l'indice : "<< i << " : attendu "<< x << ", reçu "<< "gpu_out[i]" << std::endl;
            
            return false;
        }
    }
    return true;
}

int main(int ardc, char** argv)
{
    const int N = 262144;
    const size_t bytes = N * sizeof(float);
    int nRuns = (argc > 1) ? : std::atoi(argv[1]) : 1;

    std::vector<float> h_in(N, 1.0f);
    std::vector<float> h_out(N, 0.0f);

    float *d_in = nullptr, *d_out = nullptr;

    HIP_CHECK(hipMalloc(&d_in, bytes));
    HIP_CHECK(hipMalloc(&d_out, bytes));
    
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), bytes, hipMemcpyHostToDevice));

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    float arg_us = measureKernelUs(nRuns, [&](){hipLaunchkernelGGL(asymDivergentKernel, dim3(blocksPerGrid), dim3(threadsPerBlock), 0, 0, d_in, d_out, N);});
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipMemcpy(h_out.data(), d_out, bytes, hipMemcpyDeviceToHost));

    std::cout << " Temps moyen kernel GPU ( " << nRuns << " runs ) : " << arg_us << " us "<< std::endl;

    if(verifyCPU)
    {
        std::cout << "Validation : PASS (N = " << N << ")" << std::endl;
    }
    else
    {
        std::cout << "Validation : FAIL" << std::endl;
    }

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    
    return 0;
}