# Benchmark programs (not tests): see docs/user-guide/performance-portability.rst.
add_executable(hodge_star_benchmark hodge_star_benchmark.cpp)
target_link_libraries(hodge_star_benchmark PRIVATE DecLib::declib)
