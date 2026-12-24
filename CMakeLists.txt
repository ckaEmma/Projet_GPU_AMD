cmake_minimum_required(VERSION 3.21)

set(CMAKE_HIP_ARCHITECTURES gfx90a)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
    find_program(AMDCLANGXX amdclang++ HINTS /opt/rocm/bin /opt/rocm/lib/llvm/bin)
    if(AMDCLANGXX)
        set(CMAKE_CXX_COMPILER ${AMDCLANGXX})
    endif()
endif()

project(Projet_GPU_AMD LANGUAGES CXX HIP)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)


set_source_files_properties(src/copy2d/copy2d_hip.cpp PROPERTIES LANGUAGE HIP)

add_executable(Copy2d_hip.exe 
    src/copy2d/copy2d_hip.cpp 
    src/copy2d/main-copy2d.cpp 
)
target_include_directories(Copy2d_hip.exe PRIVATE include)
target_compile_definitions(Copy2d_hip.exe PRIVATE USE_HIP)


set_source_files_properties(src/convolution2d/convolution2d.cpp PROPERTIES LANGUAGE HIP)

add_executable(Conv2d.exe
    src/convolution2d/main-convolution2d.cpp
    src/convolution2d/convolution2d.cpp
)
target_include_directories(Conv2d.exe PRIVATE include)

set_source_files_properties(src/SpMV/SpMV.cpp PROPERTIES LANGUAGE HIP)

#find_package(OpenMP REQUIRED)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_executable(Copy2d_omp.exe 
        src/copy2d/copy2d_omp.cpp 
        src/copy2d/main-copy2d.cpp
    )
    target_include_directories(Copy2d_omp.exe PRIVATE include)
    target_compile_definitions(Copy2d_omp.exe PRIVATE USE_OMP)
    target_compile_options(Copy2d_omp.exe PRIVATE -fopenmp --offload-arch=${GPU_ARCH})
    target_link_options(Copy2d_omp.exe PRIVATE -fopenmp --offload-arch=${GPU_ARCH})
else()
    message(WARNING "Copy2d_omp.exe ignoré : amdclang++ introuvable (compilateur : ${CMAKE_CXX_COMPILER})")
endif()