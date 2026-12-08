cmake_minimum_required(VERSION 3.18)
project(FastCollisionCUDA LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

add_library(FastCollisionCUDA SHARED
    src/collision_mesh.cpp
    src/st_knn.cu
    src/bvh8.cu
    src/grid_hash.cu
    src/fast_collision_engine.cu
    $<$<BOOL:${WIN32}>:src/fast_collision_cuda.def>
)

target_include_directories(FastCollisionCUDA PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(FastCollisionCUDA PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(FastCollisionCUDA PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2>
)
set_target_properties(FastCollisionCUDA PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
)

target_link_libraries(FastCollisionCUDA PUBLIC CUDA::cudart)

add_executable(fcd-bench-cuda
    bench/main.cpp
    src/collision_mesh.cpp
)
target_include_directories(fcd-bench-cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/bench
)
target_link_libraries(fcd-bench-cuda PRIVATE FastCollisionCUDA)
target_compile_options(fcd-bench-cuda PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3>
    $<$<CXX_COMPILER_ID:MSVC>:/O2>
)
