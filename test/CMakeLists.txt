cmake_minimum_required(VERSION 3.0 FATAL_ERROR)
project(custom_ops)

set(CMAKE_PREFIX_PATH "/home/bozhan/libraries/libtorch")
set(CUFILE_LIBRARY "/usr/local/cuda/lib64/libcufile.so")

find_package(Torch REQUIRED)

add_executable(mscomp mscomp.cu)

target_link_libraries(mscomp ${TORCH_LIBRARIES})
target_link_libraries(mscomp ${CUFILE_LIBRARY})

set_property(TARGET mscomp PROPERTY CXX_STANDARD 17)