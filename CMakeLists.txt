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

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_executable(Copy2d_omp.exe 
        src/copy2d/copy2d_omp.cpp 
        src/copy2d/main-copy2d.cpp
    )
    target_include_directories(Copy2d_omp.exe PRIVATE include)
    target_compile_definitions(Copy2d_omp.exe PRIVATE USE_OMP)
    target_compile_options(Copy2d_omp.exe PRIVATE -fopenmp --offload-arch=${CMAKE_HIP_ARCHITECTURES})
    target_link_options(Copy2d_omp.exe PRIVATE -fopenmp --offload-arch=${CMAKE_HIP_ARCHITECTURES})
else()
    message(WARNING "Copy2d_omp.exe ignoré : amdclang++ introuvable (compilateur : ${CMAKE_CXX_COMPILER})")
endif()

foreach(_prefix "$ENV{HOME}/.local/kokkos" "/opt/rocm")
    if(EXISTS "${_prefix}")
        list(APPEND CMAKE_PREFIX_PATH "${_prefix}")
    endif()
endforeach()

find_package(Kokkos CONFIG QUIET)
if(Kokkos_FOUND)
    add_executable(Copy2d_kokkos.exe
        src/copy2d/main-copy2d.cpp
        src/copy2d/copy2d_kokkos.cpp
    )
    target_include_directories(Copy2d_kokkos.exe PRIVATE include)
    target_compile_definitions(Copy2d_kokkos.exe PRIVATE USE_KOKKOS)
    target_link_libraries(Copy2d_kokkos.exe PRIVATE Kokkos::kokkos)
else()
    message(STATUS "Copy2d_kokkos.exe ignoré : Kokkos non trouvé")
endif()

find_package(rocblas CONFIG QUIET HINTS /opt/rocm/lib/cmake/rocblas /opt/rocm)
if(rocblas_FOUND)
    set_source_files_properties(src/copy2d/copy2d_rocblas.cpp PROPERTIES LANGUAGE HIP)
    add_executable(Copy2d_rocblas.exe
        src/copy2d/main-copy2d.cpp
        src/copy2d/copy2d_rocblas.cpp
    )
    target_include_directories(Copy2d_rocblas.exe PRIVATE include)
    target_compile_definitions(Copy2d_rocblas.exe PRIVATE USE_ROCBLAS)
    target_link_libraries(Copy2d_rocblas.exe PRIVATE roc::rocblas)
else()
    message(STATUS "Copy2d_rocblas.exe ignoré : rocBLAS non trouvé")
endif()