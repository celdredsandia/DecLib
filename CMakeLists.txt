cmake_minimum_required(VERSION 3.24)
project(DecLibPP VERSION 0.1.0 LANGUAGES C CXX)

option(DECLIB_BUILD_LIBRARY "Build the C++ library (needs PETSc configured with Kokkos)" ON)
option(DECLIB_BUILD_TESTS "Build the C++ test suite" ON)
option(DECLIB_BUILD_EXAMPLES "Build the examples" ON)
option(DECLIB_BUILD_BENCHMARKS "Build the benchmark programs" ON)
option(DECLIB_BUILD_PYTHON "Build the pybind11 extension declib._core" OFF)
option(DECLIB_BUILD_DOCS "Build the Sphinx/Doxygen documentation" OFF)
set(DECLIB_KERNELS "" CACHE STRING
    "Directories of collected generated kernels to link into declib._core (see cmake/DecLibKernels.cmake)")
set(DECLIB_ENABLE_HDF5 AUTO CACHE STRING
    "HDF5 checkpointing (CheckpointFile): AUTO uses it when PETSc has HDF5, ON requires it, OFF disables it")
set_property(CACHE DECLIB_ENABLE_HDF5 PROPERTY STRINGS AUTO ON OFF)
set(DECLIB_ENABLE_SLEPC AUTO CACHE STRING
    "SLEPc eigensolvers (EigenSolver): AUTO uses SLEPc when pkg-config finds it, ON requires it, OFF disables it")
set_property(CACHE DECLIB_ENABLE_SLEPC PROPERTY STRINGS AUTO ON OFF)
set(DECLIB_KERNEL_TARGET auto CACHE STRING
    "What generated kernels are written for: auto (the backend of Kokkos) or device (as for a device, also on a host backend: a check of that code without a device)")
set_property(CACHE DECLIB_KERNEL_TARGET PROPERTY STRINGS auto device)
if(NOT DECLIB_KERNEL_TARGET MATCHES "^(auto|device)$")
  message(FATAL_ERROR "DECLIB_KERNEL_TARGET must be auto or device, not '${DECLIB_KERNEL_TARGET}'")
endif()
set(DECLIB_TEST_KERNELS pernode CACHE STRING
    "Default evaluation of composed operators in the test suites: pernode (node by node) or compiled (generated kernels)")
set_property(CACHE DECLIB_TEST_KERNELS PROPERTY STRINGS pernode compiled)
if(NOT DECLIB_TEST_KERNELS MATCHES "^(pernode|compiled)$")
  message(FATAL_ERROR "DECLIB_TEST_KERNELS must be pernode or compiled, not '${DECLIB_TEST_KERNELS}'")
endif()

set(DECLIB_TEST_SWEEP "full" CACHE STRING
    "How much of the contract sweeps the C++ tests run: full (every combination), reduced (every 7th) or a whole number m (every m-th); CI's pushes to pull requests run reduced")
if(NOT DECLIB_TEST_SWEEP MATCHES "^(full|reduced|[1-9][0-9]*)$")
  message(FATAL_ERROR "DECLIB_TEST_SWEEP must be full, reduced or a whole number, not '${DECLIB_TEST_SWEEP}'")
endif()

set(DECLIB_TEST_KERNEL_OPTIMIZATION "-O0" CACHE STRING
    "Optimization of the kernels the tests compile at run time, in place of the library's -O3 (which compiles up to ten times longer)")

set(DECLIB_TEST_KERNEL_SOURCE "20000000" CACHE STRING
    "Longest kernel source, in bytes, that the tests compile (0: any); the host evaluator runs the statements of longer ones")

set(DECLIB_TEST_KERNEL_INDEX on CACHE STRING
    "The index of the kernel cache in the tests (-declib_kernels_index): on, off, or verify, which checks every entry it uses")
set_property(CACHE DECLIB_TEST_KERNEL_INDEX PROPERTY STRINGS on off verify)

if(DECLIB_BUILD_LIBRARY)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)

  # PETSc is found through pkg-config: point PKG_CONFIG_PATH at
  # $PETSC_DIR/lib/pkgconfig. Kokkos comes from the same installation
  # (Kokkos_DIR=$PETSC_DIR/lib/cmake/Kokkos) when PETSc downloaded it.
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(PETSc REQUIRED IMPORTED_TARGET PETSc)
  find_package(Kokkos REQUIRED)
  find_package(MPI REQUIRED COMPONENTS C CXX)

  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_INCLUDES ${PETSc_INCLUDE_DIRS})
  check_cxx_source_compiles([=[
    #include <petscsys.h>
    #if defined(PETSC_USE_COMPLEX) || !defined(PETSC_HAVE_KOKKOS)
    #error unsupported
    #endif
    int main() { return 0; }
  ]=] DECLIB_PETSC_OK)
  unset(CMAKE_REQUIRED_INCLUDES)
  if(NOT DECLIB_PETSC_OK)
    message(FATAL_ERROR "DecLib++ needs PETSc configured with real scalars and Kokkos (--with-kokkos)")
  endif()

  # HDF5 checkpointing needs a PETSc configured with HDF5 (--download-hdf5).
  set(DECLIB_HAVE_HDF5 OFF)
  if(NOT DECLIB_ENABLE_HDF5 STREQUAL "OFF")
    set(CMAKE_REQUIRED_INCLUDES ${PETSc_INCLUDE_DIRS})
    check_cxx_source_compiles([=[
      #include <petscsys.h>
      #if !defined(PETSC_HAVE_HDF5)
      #error no HDF5
      #endif
      int main() { return 0; }
    ]=] DECLIB_PETSC_HAS_HDF5)
    unset(CMAKE_REQUIRED_INCLUDES)
    if(DECLIB_PETSC_HAS_HDF5)
      # The checkpoint code calls the HDF5 C API for array attributes and
      # listings, so link the HDF5 that PETSc was built with.
      find_library(DECLIB_HDF5_LIBRARY NAMES hdf5 HINTS ${PETSc_LIBRARY_DIRS} NO_DEFAULT_PATH)
      if(NOT DECLIB_HDF5_LIBRARY)
        find_library(DECLIB_HDF5_LIBRARY NAMES hdf5)
      endif()
      if(DECLIB_HDF5_LIBRARY)
        set(DECLIB_HAVE_HDF5 ON)
      endif()
    endif()
    if(DECLIB_ENABLE_HDF5 STREQUAL "ON" AND NOT DECLIB_HAVE_HDF5)
      message(FATAL_ERROR "DECLIB_ENABLE_HDF5=ON, but PETSc was configured without HDF5 (--download-hdf5)")
    endif()
  endif()
  message(STATUS "DecLib++ HDF5 checkpointing: ${DECLIB_HAVE_HDF5}")

  # SLEPc for EigenSolver, through pkg-config like PETSc (PETSc's
  # --download-slepc installs slepc.pc next to petsc.pc). It is linked by
  # path, so that consumers of a static DecLib++ need no SLEPc target.
  set(DECLIB_HAVE_SLEPC OFF)
  if(NOT DECLIB_ENABLE_SLEPC STREQUAL "OFF")
    pkg_check_modules(SLEPc QUIET SLEPc)
    if(SLEPc_FOUND)
      find_library(DECLIB_SLEPC_LIBRARY NAMES slepc HINTS ${SLEPc_LIBRARY_DIRS} NO_DEFAULT_PATH)
      if(DECLIB_SLEPC_LIBRARY)
        set(DECLIB_HAVE_SLEPC ON)
      endif()
    endif()
    if(DECLIB_ENABLE_SLEPC STREQUAL "ON" AND NOT DECLIB_HAVE_SLEPC)
      message(FATAL_ERROR "DECLIB_ENABLE_SLEPC=ON, but pkg-config found no SLEPc; configure PETSc with "
                          "--download-slepc or add SLEPc's lib/pkgconfig to PKG_CONFIG_PATH")
    endif()
  endif()
  message(STATUS "DecLib++ SLEPc eigensolvers: ${DECLIB_HAVE_SLEPC}")

  add_library(declib
    src/core.cpp
    src/detail/coloring.cpp
    src/detail/petsc.cpp
    src/forms/form.cpp
    src/forms/boundary_grid.cpp
    src/forms/boundary_space.cpp
    src/forms/global_space.cpp
    src/forms/form_space.cpp
    src/forms/multi_form.cpp
    src/geometry/connection.cpp
    src/geometry/material.cpp
    src/io/checkpoint.cpp
    src/io/hdf5_util.cpp
    src/io/stag_dmda.cpp
    src/manifold/discrete_manifold.cpp
    src/operators/bilinear_operator.cpp
    src/operators/boundary.cpp
    src/operators/boundary_exterior_derivative.cpp
    src/operators/density_velocity.cpp
    src/operators/derived.cpp
    src/operators/skew.cpp
    src/operators/essential.cpp
    src/operators/exterior_derivative.cpp
    src/operators/hodge_star.cpp
    src/operators/material_star.cpp
    src/operators/interior_product.cpp
    src/operators/linear_operator.cpp
    src/operators/nonlinear_operator.cpp
    src/operators/pairing.cpp
    src/operators/proxy.cpp
    src/operators/own_statements.cpp
    src/operators/exterior_channel.cpp
    src/operators/extrusion_statements.cpp
    src/operators/statement_node.cpp
    src/operators/stencil.cpp
    src/operators/flux_limiter.cpp
    src/operators/ratio_limiter.cpp
    src/operators/flux_velocity.cpp
    src/operators/wall_flux.cpp
    src/operators/cut_cell_closure.cpp
    src/operators/cut_cell_limits.cpp
    src/operators/pointwise.cpp
    src/operators/point_function.cpp
    src/operators/checks.cpp
    src/operators/composed.cpp
    src/ir/program.cpp
    src/ir/lower.cpp
    src/ir/evaluate.cpp
    src/ir/host_calls.cpp
    src/ir/emit.cpp
    src/ir/fingerprint.cpp
    src/ir/formulas.cpp
    src/ir/known.cpp
    src/ir/group.cpp
    src/ir/member_data.cpp
    src/ir/derivative.cpp
    src/ir/assemble.cpp
    src/ir/matrix.cpp
    src/ir/compile.cpp
    src/operators/composed_functional.cpp
    src/operators/collocation_chain.cpp
    src/operators/frozen_apply.cpp
    src/operators/node_helpers.cpp
    src/operators/frozen_extrusion.cpp
    src/operators/boundary_nodes.cpp
    src/operators/multi_operator.cpp
    src/operators/velocity_gradient.cpp
    src/operators/trace.cpp
    src/operators/trisk.cpp
    src/operators/trisk_q.cpp
    src/operators/trisk_closure.cpp
    src/operators/trisk_open.cpp
    src/operators/data_sites.cpp
    src/operators/wedge.cpp
    src/operators/weighted_mass.cpp
    src/solvers/common.cpp
    src/solvers/linear_solver.cpp
    src/solvers/nonlinear_solver.cpp
    src/solvers/eigen_solver.cpp
    src/stag/boundary.cpp
    src/stag/cup.cpp
    src/stag/form_space.cpp
    src/stag/interior.cpp
    src/stag/block_tables.cpp
    src/stag/layout.cpp
    src/stag/stencil.cpp
    src/stag/hodge_high_order.cpp
    src/stag/galerkin.cpp
    src/stag/collocation.cpp
    src/stag/cross_pairing.cpp
    src/stag/tensor_solve.cpp
    src/stag/discrete_geometric.cpp
    src/stag/metric_averaged.cpp
    src/stag/boundary_star.cpp
    src/stag/topology.cpp
    src/stag/trisk.cpp
    src/stag/analytic_geometry.cpp
    src/stag/grid_mapped_geometry.cpp
    src/stag/polynomial_geometry.cpp
    src/stag/rectilinear_geometry.cpp
  )
  add_library(DecLib::declib ALIAS declib)
  target_include_directories(declib
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(declib PUBLIC PkgConfig::PETSc Kokkos::kokkos MPI::MPI_CXX)
  target_compile_options(declib PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wno-unused-parameter>)
  # Run-time compilation of generated kernels (src/ir/compile.cpp): the
  # compiler and flags that build them, recorded here. Kernels for the host
  # are plain C++ (the library runs their loops); those for a device include
  # Kokkos and link the core library the process has loaded, so they need
  # Kokkos as a shared library.
  target_link_libraries(declib PRIVATE ${CMAKE_DL_LIBS})
  set(_declib_kernel_cxx "${CMAKE_CXX_COMPILER}")
  if(Kokkos_CXX_COMPILER)
    set(_declib_kernel_cxx "${Kokkos_CXX_COMPILER}")
  endif()
  set(_declib_kernel_flags "-std=c++20 -O3 -DNDEBUG -fPIC -shared")
  set(_declib_kernel_native "")
  # Which kernels the library writes: rows of loops for the host, or Kokkos functors for a device.
  set(_declib_device_kernels OFF)
  if(DECLIB_KERNEL_TARGET STREQUAL "device" OR Kokkos_DEVICES MATCHES "CUDA|HIP|SYCL|OPENMPTARGET|OPENACC")
    set(_declib_device_kernels ON)
  endif()
  if(NOT _declib_device_kernels)
    # Kernels for the host vectorize: no operation of a kernel traps or sets
    # errno, the reductions over a row may be summed in any order, and two
    # passes of GCC that keep a loop from vectorizing are off: -ftree-pre
    # carries a read at i + 1 to the next point, -fthread-jumps joins the
    # branches of consecutive selects. The code is for the host that compiles
    # it (the kernel cache tells hosts apart, src/ir/compile.cpp).
    include(CheckCXXCompilerFlag)
    foreach(_flag -fno-trapping-math -fno-math-errno -fopenmp-simd -fno-tree-pre -fno-thread-jumps)
      string(MAKE_C_IDENTIFIER "DECLIB_HAVE${_flag}" _have)
      check_cxx_compiler_flag(${_flag} ${_have})
      if(${_have})
        string(APPEND _declib_kernel_flags " ${_flag}")
      endif()
    endforeach()
    check_cxx_compiler_flag(-march=native DECLIB_HAVE_march_native)
    if(DECLIB_HAVE_march_native)
      set(_declib_kernel_native " -march=native")
    endif()
  endif()
  set(_declib_kernel_libs "")
  set(_declib_kernel_available 1)
  if(_declib_device_kernels)
    if(Kokkos_ENABLE_OPENMP)
      find_package(OpenMP COMPONENTS CXX)
      if(OpenMP_CXX_FOUND)
        string(APPEND _declib_kernel_flags " ${OpenMP_CXX_FLAGS}")
      endif()
    endif()
    get_target_property(_declib_kokkos_inc Kokkos::kokkoscore INTERFACE_INCLUDE_DIRECTORIES)
    foreach(_dir IN LISTS _declib_kokkos_inc)
      if(_dir)
        string(APPEND _declib_kernel_flags " -I${_dir}")
      endif()
    endforeach()
    get_target_property(_declib_kokkos_type Kokkos::kokkoscore TYPE)
    if(_declib_kokkos_type STREQUAL "SHARED_LIBRARY")
      # After the source on the command line: linkers that default to
      # --as-needed drop a library named before the objects that use it.
      set(_declib_kernel_libs "$<TARGET_FILE:Kokkos::kokkoscore> -Wl,-rpath,$<TARGET_FILE_DIR:Kokkos::kokkoscore>")
    else()
      set(_declib_kernel_available 0)
    endif()
  endif()
  # What CTest passes as DECLIB_KERNEL_FLAGS (tests/, python/, examples/): no
  # instruction set, so that the kernels CI saves run on every runner.
  string(REPLACE "-O3" "${DECLIB_TEST_KERNEL_OPTIMIZATION}" DECLIB_TEST_KERNEL_FLAGS "${_declib_kernel_flags}")
  string(APPEND _declib_kernel_flags "${_declib_kernel_native}")
  file(GENERATE OUTPUT ${PROJECT_BINARY_DIR}/generated/ir/build_config.hpp CONTENT
"// Generated by CMake: the build of run-time compiled kernels (src/ir/compile.cpp).
#pragma once
#define DECLIB_KERNEL_CXX \"${_declib_kernel_cxx}\"
#define DECLIB_KERNEL_FLAGS \"${_declib_kernel_flags}\"
#define DECLIB_KERNEL_LIBS \"${_declib_kernel_libs}\"
#define DECLIB_KERNEL_AVAILABLE ${_declib_kernel_available}
#define DECLIB_DEVICE_KERNELS $<BOOL:${_declib_device_kernels}>
")
  target_include_directories(declib PRIVATE ${PROJECT_BINARY_DIR}/generated)
  # The files that decide what the kernels of a program look like, by which the
  # kernel cache knows whether its index still holds (src/ir/fingerprint.hpp).
  file(GLOB _declib_emitter CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/ir/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ir/*.hpp)
  list(APPEND _declib_emitter ${CMAKE_CURRENT_SOURCE_DIR}/include/declib/operators/pointwise.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/stag/layout.cpp ${CMAKE_CURRENT_SOURCE_DIR}/include/declib/kernel/config.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/declib/kernel/dual.hpp ${CMAKE_CURRENT_SOURCE_DIR}/include/declib/kernel/call.hpp)
  string(REPLACE ";" "|" _declib_emitter_files "${_declib_emitter}")
  set(_declib_digest ${PROJECT_BINARY_DIR}/generated/ir/emitter_digest.hpp)
  add_custom_command(OUTPUT ${_declib_digest}
    COMMAND ${CMAKE_COMMAND} "-DFILES=${_declib_emitter_files}" -DOUTPUT=${_declib_digest}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/emitter_digest.cmake
    DEPENDS ${_declib_emitter} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/emitter_digest.cmake
    VERBATIM)
  target_sources(declib PRIVATE ${_declib_digest})
  if(DECLIB_HAVE_HDF5)
    target_compile_definitions(declib PRIVATE DECLIB_HAVE_HDF5=1)
    target_link_libraries(declib PRIVATE ${DECLIB_HDF5_LIBRARY})
  endif()
  if(DECLIB_HAVE_SLEPC)
    target_compile_definitions(declib PRIVATE DECLIB_HAVE_SLEPC=1)
    target_include_directories(declib PRIVATE ${SLEPc_INCLUDE_DIRS})
    target_link_libraries(declib PRIVATE ${DECLIB_SLEPC_LIBRARY})
  endif()

  # Installation and the CMake package: find_package(DecLib) gives
  # DecLib::declib, from an install prefix or from this build tree.
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  install(TARGETS declib EXPORT DecLibTargets)
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

  pkg_get_variable(DECLIB_PETSC_PREFIX PETSc prefix)
  set(DECLIB_KOKKOS_DIR "${Kokkos_DIR}")
  set(DECLIB_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/DecLib")
  configure_package_config_file(cmake/DecLibConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/DecLibConfig.cmake
    INSTALL_DESTINATION ${DECLIB_CMAKE_INSTALL_DIR})
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/DecLibConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
  install(EXPORT DecLibTargets NAMESPACE DecLib:: DESTINATION ${DECLIB_CMAKE_INSTALL_DIR})
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/DecLibConfig.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/DecLibConfigVersion.cmake
                cmake/DecLibKernels.cmake
                cmake/embed_kernel_headers.cmake
          DESTINATION ${DECLIB_CMAKE_INSTALL_DIR})
  # declib_add_kernels() and declib_embed_kernel_headers(), for this build tree's package and its own targets.
  configure_file(cmake/DecLibKernels.cmake ${CMAKE_CURRENT_BINARY_DIR}/DecLibKernels.cmake COPYONLY)
  configure_file(cmake/embed_kernel_headers.cmake ${CMAKE_CURRENT_BINARY_DIR}/embed_kernel_headers.cmake COPYONLY)
  include(cmake/DecLibKernels.cmake)
  # The headers that the code of point functions uses (src/ir/emit.cpp).
  set(_declib_kernel_headers include/declib/kernel/config.hpp include/declib/kernel/dual.hpp
    include/declib/kernel/call.hpp)
  declib_embed_kernel_headers(declib NAMESPACE declib::kernel_text OUTPUT declib_kernel_headers.hpp
    HEADERS ${_declib_kernel_headers} CHECK)
  export(EXPORT DecLibTargets NAMESPACE DecLib::
         FILE ${CMAKE_CURRENT_BINARY_DIR}/DecLibTargets.cmake)

  if(DECLIB_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
  endif()

  if(DECLIB_BUILD_EXAMPLES)
    add_subdirectory(examples)
  endif()

  if(DECLIB_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
  endif()

  if(DECLIB_BUILD_PYTHON)
    add_subdirectory(python)
  endif()
endif()

if(DECLIB_BUILD_DOCS)
  add_subdirectory(docs)
endif()
