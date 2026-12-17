# Kernels linked ahead of time, as an application outside this tree does it:
#
# 1. build tests/package/kernels against the build tree and run it with
#    DECLIB_KERNEL_COLLECT and a compiler that always fails: it evaluates
#    node by node and collects the source of its kernels;
# 2. configure it again with DECLIB_KERNEL_DIR, which adds the collected
#    sources with declib_add_kernels(), build and run it with the failing
#    compiler and an empty cache: the kernels must come linked.
#
# Variables (passed with -D): DECLIB_BINARY, SOURCE_DIR, WORK_DIR,
# CXX_COMPILER, GENERATOR (as in run_consumer.cmake).

function(run)
  execute_process(COMMAND ${ARGV} RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    string(REPLACE ";" " " cmd "${ARGV}")
    message(FATAL_ERROR "failed (${rc}): ${cmd}")
  endif()
endfunction()

file(REMOVE_RECURSE "${WORK_DIR}")
set(ENV{DECLIB_KERNEL_CXX} "false")
set(ENV{DECLIB_KERNEL_CACHE} "${WORK_DIR}/cache")

run(${CMAKE_COMMAND} -S "${SOURCE_DIR}" -B "${WORK_DIR}/build" -G "${GENERATOR}"
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}" "-DDecLib_DIR=${DECLIB_BINARY}")
run(${CMAKE_COMMAND} --build "${WORK_DIR}/build")
set(ENV{DECLIB_KERNEL_COLLECT} "${WORK_DIR}/kernels")
run("${WORK_DIR}/build/kernels_demo" collect)
unset(ENV{DECLIB_KERNEL_COLLECT})
file(GLOB collected "${WORK_DIR}/kernels/declib_linked_*.cpp")
list(LENGTH collected n)
if(NOT n EQUAL 1)
  message(FATAL_ERROR "expected one collected kernel source in ${WORK_DIR}/kernels, found ${n}")
endif()

run(${CMAKE_COMMAND} -S "${SOURCE_DIR}" -B "${WORK_DIR}/build" "-DDECLIB_KERNEL_DIR=${WORK_DIR}/kernels")
run(${CMAKE_COMMAND} --build "${WORK_DIR}/build")
file(REMOVE_RECURSE "${WORK_DIR}/cache")
run("${WORK_DIR}/build/kernels_demo" linked)
