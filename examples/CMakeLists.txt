foreach(example quickstart advection mixed_poisson curvilinear_mixed_poisson mgd_cross_paired_poisson collocation_maxwell
        trisk_shallow_water hydrostatic_balance inverse_coefficient limited_transport)
  add_executable(${example} ${example}.cpp)
  target_link_libraries(${example} PRIVATE DecLib::declib)
  if(DECLIB_BUILD_TESTS)
    add_test(NAME example_${example} COMMAND ${example})
    set_tests_properties(example_${example} PROPERTIES ENVIRONMENT
                         "OMP_NUM_THREADS=1;DECLIB_KERNEL_CACHE=${CMAKE_BINARY_DIR}/tests/kernel-cache;DECLIB_KERNEL_FLAGS=${DECLIB_TEST_KERNEL_FLAGS}")
  endif()
endforeach()
