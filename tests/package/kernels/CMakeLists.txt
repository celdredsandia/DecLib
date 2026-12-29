# A stand-alone project that links generated kernels ahead of time with
# declib_add_kernels() of the DecLib package (test declib_package_kernels,
# see run_kernels.cmake). Without DECLIB_KERNEL_DIR it builds the program
# that collects them.
cmake_minimum_required(VERSION 3.24)
project(DecLibKernelsConsumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(DecLib 0.1 REQUIRED)

add_executable(kernels_demo main.cpp)
target_link_libraries(kernels_demo PRIVATE DecLib::declib)
# The function of cube.hpp, whose code the kernels contain.
declib_embed_kernel_headers(kernels_demo NAMESPACE consumer OUTPUT consumer_kernels.hpp HEADERS cube.hpp)
if(DECLIB_KERNEL_DIR)
  declib_add_kernels(kernels_demo ${DECLIB_KERNEL_DIR})
endif()
