# Use an installed GoogleTest when there is one, otherwise fetch it.
find_package(GTest 1.11 QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(declib_tests
  main.cpp
  test_forms.cpp
  test_de_rham.cpp
  test_covariant.cpp
  test_boundary_operators.cpp
  test_topology.cpp
  test_exterior_derivative.cpp
  test_hodge_star.cpp
  test_galerkin_star.cpp
  test_mgd_star.cpp
  test_mgd_cross.cpp
  test_mgd_boundary.cpp
  test_mgd_fast_paths.cpp
  test_collocation_star.cpp
  test_collocation_metric.cpp
  test_collocation_boundary.cpp
  test_collocation_dual.cpp
  test_discrete_geometric_star.cpp
  test_metric_averaged_star.cpp
  test_tensor_material.cpp
  test_orthogonal_maps.cpp
  test_orthogonal_high_order.cpp
  test_curved_boundary_star.cpp
  test_curvilinear_extrusion.cpp
  test_block_stencils.cpp
  test_block_limiters.cpp
  test_block_weights.cpp
  test_limited_blocks.cpp
  test_exact_jacobians.cpp
  test_exact_jacobians_blocks.cpp
  test_indicator_space.cpp
  test_reconstructions.cpp
  test_centered_orders.cpp
  test_teno.cpp
  test_adaptive_order.cpp
  test_slope_limiters.cpp
  test_bvd.cpp
  test_geometry.cpp
  test_mapped_geometry.cpp
  test_operators.cpp
  test_convergence.cpp
  test_interior.cpp
  test_limiter.cpp
  test_volume_carrier.cpp
  test_zero_form_bounds.cpp
  test_lie_bundles.cpp
  test_inflow.cpp
  test_wedge.cpp
  test_adjoint_cup.cpp
    test_trisk.cpp
    test_trisk_q.cpp
    test_trisk_closure.cpp
    test_trisk_bounds.cpp
    test_trisk_open.cpp
    test_trisk_kinetic.cpp
    test_whitney_cup.cpp
  test_boundary.cpp
  test_nonlinear.cpp
  test_advection.cpp
  test_checkpoint.cpp
  test_proxy.cpp
  test_weighted_mass.cpp
  test_contract.cpp
  test_data_parts.cpp
  test_well_balanced.cpp
  test_reference_limiters.cpp
  test_mapped_references.cpp
  test_reference_jacobians.cpp
  test_block_reference_limiters.cpp
  test_material.cpp
  test_material_star.cpp
  test_global_space.cpp
  test_pointwise.cpp
  test_valuewise.cpp
  test_skew.cpp
  test_composed.cpp
  test_composed_functional.cpp
  test_boundary_nodes.cpp
  test_graph_derivatives.cpp
  test_differentiability.cpp
  test_frozen_extrusion.cpp
  test_lie_lowering.cpp
  test_density_velocity_node.cpp
  test_velocity_derivative.cpp
  test_schemes.cpp
  test_multi.cpp
  test_solvers.cpp
  test_end_to_end_gradients.cpp
  test_eigen_solver.cpp
  test_natural_conditions.cpp
  test_natural_load.cpp
  test_sbp_star.cpp
  test_ir.cpp
  test_kernels.cpp
  test_stencil_operator.cpp
  test_flux_limiter.cpp
  test_lie_flux_limiter.cpp
  test_wall_flux.cpp
  test_cut_cell_references.cpp
  test_adjoint_fiber_reference.cpp
  test_limited_flux.cpp
  test_shared_budget.cpp
)
target_link_libraries(declib_tests PRIVATE DecLib::declib GTest::gtest)
declib_embed_kernel_headers(declib_tests NAMESPACE test_kernels OUTPUT test_kernel_headers.hpp
  HEADERS kernels/cubic_root.hpp CHECK)
# test_checkpoint.cpp checks the internal DMStag-to-DMDA copies.
target_include_directories(declib_tests PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_BINARY_DIR}/generated)
# test_ir.cpp reads its golden files from the source tree.
target_compile_definitions(declib_tests PRIVATE DECLIB_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# Convergence study of the interior product and Lie derivative (not a test).
add_executable(declib_interior_convergence interior_convergence.cpp)
target_link_libraries(declib_interior_convergence PRIVATE DecLib::declib GTest::gtest)

# Comparison study of the extrusion reconstructions on 1D grids (not a test).
add_executable(declib_extrusion_study extrusion_study.cpp)
target_link_libraries(declib_extrusion_study PRIVATE DecLib::declib GTest::gtest)

# Study of reference states on shallow water over bathymetry (not a test).
add_executable(declib_well_balanced_study well_balanced_study.cpp)
target_link_libraries(declib_well_balanced_study PRIVATE DecLib::declib GTest::gtest)

# Extra flags for mpiexec, e.g. --oversubscribe on small machines.
set(DECLIB_MPIEXEC_PREFLAGS "" CACHE STRING "Flags passed to mpiexec before the test executable")
separate_arguments(_declib_preflags UNIX_COMMAND "${DECLIB_MPIEXEC_PREFLAGS}")
# Each GoogleTest suite on 1, 2 and 4 ranks is its own CTest entry
# (declib_tests_np<N>/<Suite>), so `ctest -j 4` runs suites side by side.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MpiGTestSuites.cmake)
# The suites that compile the most kernels take most of the test time (hours with a
# cold cache), so they run as GoogleTest shards, those with the longest tests
# one test at a time. Composed operators
# evaluate node by node in the tests unless a test asks for compiled kernels
# (compiling every graph the suites build would take hours with a cold cache);
# -DDECLIB_TEST_KERNELS=compiled runs them compiled (the weekly CI run); the
# 2- and 4-rank entries of a suite then wait for the 1-rank one, whose kernels
# they reuse from the kernel cache. The kernels are compiled with
# DECLIB_TEST_KERNEL_OPTIMIZATION (-O0) to keep that short.
set(_declib_rank_order "")
if(DECLIB_TEST_KERNELS STREQUAL "compiled")
  set(_declib_rank_order DEPEND_ON_FIRST_RANK)
endif()
add_mpi_gtest_suites(declib_tests PREFIX declib_tests RANKS 1 2 4 PREFLAGS ${_declib_preflags}
                     ENVIRONMENT "OMP_NUM_THREADS=1" "OMP_PROC_BIND=false" "PETSC_OPTIONS=-declib_kernels ${DECLIB_TEST_KERNELS} -declib_kernels_max_source ${DECLIB_TEST_KERNEL_SOURCE} -declib_kernels_index ${DECLIB_TEST_KERNEL_INDEX}"
                                 "DECLIB_KERNEL_CACHE=${CMAKE_CURRENT_BINARY_DIR}/kernel-cache"
                                 "DECLIB_KERNEL_FLAGS=${DECLIB_TEST_KERNEL_FLAGS}" "DECLIB_TEST_SWEEP=${DECLIB_TEST_SWEEP}" LABELS unit
                     SHARDS Contract=130 SinglePass=8 FrozenExtrusion=33 AdaptiveOrder=4 Reconstructions=4 IR=3
                            InteriorProduct=6 Bvd=2 GraphDerivatives=4 LieDerivative=4 SlopeLimiters=7 Teno=2
                            WellBalanced=15 BlockReferenceLimiters=5 BlockWeights=9 BlockLimiters=3
                            ExactJacobiansBlocks=8 ${_declib_rank_order})

# Operators are written as statements that run generated kernels: no source loops over field entries
# by hand outside the allowlist cmake/host-loop-allowlist.txt, which states a reason for each file.
add_test(NAME no-host-loops
         COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
                 -P ${PROJECT_SOURCE_DIR}/cmake/check_host_loops.cmake)
# Every public operator class has a contract test (cmake/operator-tests.txt).
add_test(NAME operators-have-contract-tests
         COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
                 -P ${PROJECT_SOURCE_DIR}/cmake/check_operator_tests.cmake)
set_tests_properties(no-host-loops operators-have-contract-tests PROPERTIES LABELS lint)

# find_package(DecLib) from a separate project, against an install prefix and
# against this build tree. Each builds and runs examples/quickstart.cpp.
foreach(mode install build)
  add_test(NAME declib_package_${mode}
           COMMAND ${CMAKE_COMMAND}
                   -DMODE=${mode}
                   -DDECLIB_BINARY=${PROJECT_BINARY_DIR}
                   -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/package
                   -DEXAMPLE=${PROJECT_SOURCE_DIR}/examples/quickstart.cpp
                   -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/package_${mode}
                   -DCXX_COMPILER=${CMAKE_CXX_COMPILER}
                   -DGENERATOR=${CMAKE_GENERATOR}
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/package/run_consumer.cmake)
  set_tests_properties(declib_package_${mode} PROPERTIES
                       ENVIRONMENT "OMP_NUM_THREADS=1" RUN_SERIAL TRUE LABELS package)
endforeach()

# Generated kernels collected by a separate program and linked into it with
# declib_add_kernels(), then used with no compiler (tests/package/kernels).
add_test(NAME declib_package_kernels
         COMMAND ${CMAKE_COMMAND}
                 -DDECLIB_BINARY=${PROJECT_BINARY_DIR}
                 -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/package/kernels
                 -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/package_kernels
                 -DCXX_COMPILER=${CMAKE_CXX_COMPILER}
                 -DGENERATOR=${CMAKE_GENERATOR}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/package/kernels/run_kernels.cmake)
set_tests_properties(declib_package_kernels PROPERTIES
                     ENVIRONMENT "OMP_NUM_THREADS=1" RUN_SERIAL TRUE LABELS package)
