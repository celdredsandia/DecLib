# Fails if a library source loops over the entries of a field by hand (Kokkos::parallel_*,
# VecGetArray and its variants, VecGetKokkosView) outside the allowlist
# cmake/host-loop-allowlist.txt, or on another number of lines than stated there.
# Run as: cmake -DSOURCE_DIR=<DecLib++ source tree> -P cmake/check_host_loops.cmake
if(NOT SOURCE_DIR)
  message(FATAL_ERROR "check_host_loops: pass -DSOURCE_DIR=<source tree>")
endif()

set(_categories storage setup io data solver function kernel)
set(_failures "")

file(STRINGS "${SOURCE_DIR}/cmake/host-loop-allowlist.txt" _entries REGEX "^[^#].*")
set(_allowed_files "")
foreach(_entry IN LISTS _entries)
  string(REGEX MATCH "^([^ ]+) +([0-9]+) +([a-z]+) +(.+)$" _m "${_entry}")
  if(NOT _m)
    string(APPEND _failures "\n  allowlist line without path, count, category and reason: ${_entry}")
    continue()
  endif()
  set(_path "${CMAKE_MATCH_1}")
  set(_count "${CMAKE_MATCH_2}")
  list(FIND _categories "${CMAKE_MATCH_3}" _i)
  if(_i EQUAL -1)
    string(APPEND _failures "\n  ${_path}: unknown category '${CMAKE_MATCH_3}' in the allowlist")
  endif()
  list(FIND _allowed_files "${_path}" _i)
  if(_i EQUAL -1)
    list(APPEND _allowed_files "${_path}")
    set(_allowed_${_path} 0)
  endif()
  # A file may have several lines, one for each kind of loop; their counts add up.
  math(EXPR _allowed_${_path} "${_allowed_${_path}} + ${_count}")
endforeach()

file(GLOB_RECURSE _sources RELATIVE "${SOURCE_DIR}" "${SOURCE_DIR}/src/*.cpp" "${SOURCE_DIR}/src/*.hpp"
     "${SOURCE_DIR}/include/*.hpp")
set(_seen "")
foreach(_src IN LISTS _sources)
  if(_src MATCHES "^src/ir/")
    continue() # runs the generated statements
  endif()
  # Lines of comments do not count.
  file(STRINGS "${SOURCE_DIR}/${_src}" _hits
       REGEX "^ *([^ /*].*)?(Kokkos::parallel_|VecGetArray|VecGetKokkosView)")
  list(LENGTH _hits _n)
  if(_n EQUAL 0)
    continue()
  endif()
  list(APPEND _seen "${_src}")
  list(FIND _allowed_files "${_src}" _i)
  if(_i EQUAL -1)
    string(APPEND _failures "\n  ${_src}: ${_n} line(s) loop over field entries by hand; "
                            "write the operator as statements (LinearOperator::lower) or a StencilOperator")
  elseif(NOT _n EQUAL _allowed_${_src})
    string(APPEND _failures
                  "\n  ${_src}: ${_n} line(s) loop over field entries by hand, the allowlist says ${_allowed_${_src}}")
  endif()
endforeach()
foreach(_path IN LISTS _allowed_files)
  list(FIND _seen "${_path}" _i)
  if(_i EQUAL -1)
    string(APPEND _failures "\n  ${_path}: in the allowlist, but has no such loop any more")
  endif()
endforeach()

if(_failures)
  message(FATAL_ERROR "Hand-written loops over fields (see cmake/host-loop-allowlist.txt):${_failures}")
endif()
message(STATUS "check_host_loops: no hand-written loops outside the allowlist")
