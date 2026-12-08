cmake_minimum_required(VERSION 3.21)

set(CMAKE_HIP_ARCHITECTURES gfx90a)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

project(Projet_GPU_AMD LANGUAGES CXX HIP)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)


set_source_files_properties(src/copy2d/copy2d_hip.cpp PROPERTIES LANGUAGE HIP)

add_executable(Copy2d_hip.exe 
    src/copy2d/copy2d_hip.cpp 
    src/copy2d/main-copy2d.cpp 
)
target_include_directories(Copy2d_hip.exe PRIVATE include)


set_source_files_properties(src/convolution2d/convolution2d.cpp PROPERTIES LANGUAGE HIP)

add_executable(Conv2d.exe
    src/convolution2d/main-convolution2d.cpp
    src/convolution2d/convolution2d.cpp
)
target_include_directories(Conv2d.exe PRIVATE include)

set_source_files_properties(src/SpMV/SpMV.cpp PROPERTIES LANGUAGE HIP)

add_executable(SpMV.exe
    src/SpMV/main-SpMV.cpp
    src/SpMV/SpMV.cpp
)
target_include_directories(SpMV.exe PRIVATE include)