cmake_minimum_required(VERSION 3.0 FATAL_ERROR)
project(custom_ops)

set(CMAKE_PREFIX_PATH "/home/bozhan/libraries/libtorch")
# set(CMAKE_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=0")

find_package(Torch REQUIRED)

add_executable(mscomp mscomp.cu)

target_link_libraries(mscomp "${TORCH_LIBRARIES}")

# set(CMAKE_CXX_FLAGS "-L/usr/local/cuda/lib64 -lcufile")

set_property(TARGET mscomp PROPERTY CXX_STANDARD 17)