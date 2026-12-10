# Stand-alone build of the fusion baseline against a DecLib++ build tree
# (see run_baseline.sh).
cmake_minimum_required(VERSION 3.24)
project(DecLibStencilDslStudy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(DecLib 0.1 REQUIRED)

add_executable(fusion_baseline fusion_baseline.cpp)
target_link_libraries(fusion_baseline PRIVATE DecLib::declib)
