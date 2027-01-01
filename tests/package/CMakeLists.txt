# A stand-alone project that uses DecLib++ through find_package(DecLib).
# The test declib_package_* configures, builds and runs it against an
# installed DecLib++ and against the build tree (see run_consumer.cmake).
cmake_minimum_required(VERSION 3.24)
project(DecLibConsumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(DecLib 0.1 REQUIRED)

add_executable(consumer ${DECLIB_EXAMPLE_SOURCE})
target_link_libraries(consumer PRIVATE DecLib::declib)

# The text of a kernel header, for a declib::KernelFunction.
add_library(consumer_kernels STATIC kernel_function.cpp)
target_link_libraries(consumer_kernels PRIVATE DecLib::declib)
declib_embed_kernel_headers(consumer_kernels NAMESPACE consumer OUTPUT consumer_kernels.hpp HEADERS kernels/cube.hpp)
target_link_libraries(consumer PRIVATE consumer_kernels)
