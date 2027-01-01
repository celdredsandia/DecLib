# declib_add_kernels(<target> <directory>...)
#
# Links the generated kernels collected in each <directory> into <target>,
# so that composed operators with compiled evaluation find them without
# compiling at run time. Collect them by running the application once with
# DECLIB_KERNEL_COLLECT=<directory> (or the PETSc option
# -declib_kernels_collect <directory>): every compiled composed operator
# writes the source of its kernels there as declib_linked_<hash>.cpp.
#
# <target> must link DecLib::declib and be an executable or a shared library
# (in a static library the linker would drop the kernels, which nothing
# references: they register themselves when the program starts). The
# directories are read when CMake configures; CMake reconfigures when files
# are added to or removed from them. A kernel whose operator has changed
# since it was collected is not used: that operator compiles at run time.
function(declib_add_kernels target)
  if(NOT TARGET ${target})
    message(FATAL_ERROR "declib_add_kernels: ${target} is not a target")
  endif()
  foreach(dir IN LISTS ARGN)
    get_filename_component(dir "${dir}" ABSOLUTE)
    file(GLOB sources CONFIGURE_DEPENDS "${dir}/declib_linked_*.cpp")
    if(NOT sources)
      message(WARNING "declib_add_kernels: no collected kernels (declib_linked_*.cpp) in ${dir}")
    endif()
    target_sources(${target} PRIVATE ${sources})
  endforeach()
endfunction()

# declib_embed_kernel_headers(<target> NAMESPACE <namespace> OUTPUT <file>
#                             HEADERS <header>... [CHECK])
#
# Gives <target> the generated header <file> (`#include "<file>"`) with the
# text of each <header>, for the code that generated kernels contain
# (declib::PointCode::headers, declib::KernelFunction):
# `<namespace>::<name>_header()` for <name>.hpp. The build writes it again
# when a header changes. A header includes others of the list and those of
# declib/kernel only; its `#include` lines are left out of the text. CHECK
# adds the CTest test kernel-headers/<namespace>, which compiles each header
# without exceptions, run-time types and the standard library: what it
# accepts allocates nothing, throws nothing and calls no host function.
set(_declib_embed_script "${CMAKE_CURRENT_LIST_DIR}/embed_kernel_headers.cmake")
function(declib_embed_kernel_headers target)
  cmake_parse_arguments(_e "CHECK" "NAMESPACE;OUTPUT" "HEADERS" ${ARGN})
  if(NOT TARGET ${target} OR NOT _e_NAMESPACE OR NOT _e_OUTPUT OR NOT _e_HEADERS)
    message(FATAL_ERROR "declib_embed_kernel_headers: needs a target, NAMESPACE, OUTPUT and HEADERS")
  endif()
  set(files "")
  foreach(header IN LISTS _e_HEADERS)
    get_filename_component(header "${header}" ABSOLUTE)
    list(APPEND files "${header}")
  endforeach()
  string(REPLACE ";" "|" list "${files}")
  set(dir "${CMAKE_CURRENT_BINARY_DIR}/kernel-headers")
  add_custom_command(OUTPUT "${dir}/${_e_OUTPUT}"
    COMMAND ${CMAKE_COMMAND} "-DFILES=${list}" "-DNAMESPACE=${_e_NAMESPACE}" "-DOUTPUT=${dir}/${_e_OUTPUT}"
      -P "${_declib_embed_script}"
    DEPENDS ${files} "${_declib_embed_script}"
    VERBATIM)
  target_sources(${target} PRIVATE "${dir}/${_e_OUTPUT}")
  target_include_directories(${target} PRIVATE "${dir}")
  if(_e_CHECK)
    add_test(NAME "kernel-headers/${_e_NAMESPACE}"
      COMMAND ${CMAKE_CXX_COMPILER} -std=c++20 -fsyntax-only -fno-exceptions -fno-rtti -DDECLIB_KERNEL_CHECK
        "-I$<JOIN:$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>,;-I>" -x c++ ${files}
      COMMAND_EXPAND_LISTS)
    set_tests_properties("kernel-headers/${_e_NAMESPACE}" PROPERTIES LABELS lint)
  endif()
endfunction()
