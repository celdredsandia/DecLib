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
