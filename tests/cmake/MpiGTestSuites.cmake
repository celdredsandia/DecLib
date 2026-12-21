# add_mpi_gtest_suites(<target> PREFIX <name> RANKS <n>... [PREFLAGS <flag>...] [POSTFLAGS <flag>...]
#                      [ENVIRONMENT <var=value>...] [LABELS <label>...] [SHARDS <suite>=<n>...]
#                      [DEPEND_ON_FIRST_RANK])
#
# Register every GoogleTest suite of <target> as its own CTest entry for each
# rank count (<name>_np<N>/<suite>, PROCESSORS <N>), so that `ctest -j N`
# runs independent suites side by side. The suites are listed after each link
# of <target> (like gtest_discover_tests, but per suite and under mpiexec):
# a new suite needs no CMake change. Each entry runs in its own working
# directory, so suites that write files do not collide. SHARDS splits a long
# suite into <n> entries (<name>_np<N>/<suite>/<i>of<n>), one GoogleTest
# shard each, so that its tests also run side by side. DEPEND_ON_FIRST_RANK
# makes each entry depend on the same suite (and shard) on the first rank
# count, so that the first rank count runs first when both run: with compiled
# evaluation the others then find its kernels in the kernel cache.
set(_mpi_gtest_suites_script "${CMAKE_CURRENT_LIST_DIR}/list_gtest_suites.cmake")

function(add_mpi_gtest_suites target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "DEPEND_ON_FIRST_RANK" "PREFIX" "RANKS;PREFLAGS;POSTFLAGS;ENVIRONMENT;LABELS;SHARDS")
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${arg_PREFIX}_suites.cmake")
  set(include_file "${CMAKE_CURRENT_BINARY_DIR}/${arg_PREFIX}_include.cmake")
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND ${CMAKE_COMMAND}
            -DEXECUTABLE=$<TARGET_FILE:${target}>
            -DOUTPUT=${out}
            -DPREFIX=${arg_PREFIX}
            "-DRANKS=${arg_RANKS}"
            -DMPIEXEC=${MPIEXEC_EXECUTABLE}
            -DNUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
            "-DPREFLAGS=${arg_PREFLAGS}"
            "-DPOSTFLAGS=${arg_POSTFLAGS}"
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/suites
            "-DENVIRONMENT=${arg_ENVIRONMENT}"
            "-DLABELS=${arg_LABELS}"
            "-DSHARDS=${arg_SHARDS}"
            -DDEPEND_ON_FIRST_RANK=${arg_DEPEND_ON_FIRST_RANK}
            -P ${_mpi_gtest_suites_script}
    COMMENT "Listing the GoogleTest suites of ${target}"
    VERBATIM)
  # Before the first build there is no list yet: one entry that says so.
  file(WRITE "${include_file}"
    "if(EXISTS [==[${out}]==])\n"
    "  include([==[${out}]==])\n"
    "else()\n"
    "  add_test([==[${arg_PREFIX}_NOT_BUILT]==] [==[${arg_PREFIX}_NOT_BUILT]==])\n"
    "endif()\n")
  set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${include_file}")
endfunction()
