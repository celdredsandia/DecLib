# Build and run tests/package against DecLib++, as a project outside this tree.
#
# Variables (passed with -D):
#   MODE           install: install DecLib++ to a prefix and use that
#                  build:   use the build tree through DecLib_DIR
#   DECLIB_BINARY  DecLib++ build directory
#   SOURCE_DIR     tests/package
#   EXAMPLE        C++ source file of the consumer program
#   WORK_DIR       scratch directory for the prefix and the consumer build
#   CXX_COMPILER   C++ compiler of the DecLib++ build
#   GENERATOR      CMake generator of the DecLib++ build
#
# PKG_CONFIG_PATH and Kokkos_DIR are cleared, so the package configuration
# has to find PETSc and Kokkos by itself.

function(run)
  execute_process(COMMAND ${ARGV} RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    string(REPLACE ";" " " cmd "${ARGV}")
    message(FATAL_ERROR "failed (${rc}): ${cmd}")
  endif()
endfunction()

set(ENV{PKG_CONFIG_PATH} "")
unset(ENV{Kokkos_DIR})
file(REMOVE_RECURSE "${WORK_DIR}")

if(MODE STREQUAL "install")
  run(${CMAKE_COMMAND} --install "${DECLIB_BINARY}" --prefix "${WORK_DIR}/prefix")
  set(locate "-DCMAKE_PREFIX_PATH=${WORK_DIR}/prefix")
elseif(MODE STREQUAL "build")
  set(locate "-DDecLib_DIR=${DECLIB_BINARY}")
else()
  message(FATAL_ERROR "MODE must be install or build, not '${MODE}'")
endif()

run(${CMAKE_COMMAND} -S "${SOURCE_DIR}" -B "${WORK_DIR}/build" -G "${GENERATOR}"
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}"
    "-DDECLIB_EXAMPLE_SOURCE=${EXAMPLE}" ${locate})
run(${CMAKE_COMMAND} --build "${WORK_DIR}/build")
run("${WORK_DIR}/build/consumer")
