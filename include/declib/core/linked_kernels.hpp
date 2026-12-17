/**
 * @file linked_kernels.hpp
 * @brief Registration of generated kernels linked into an application ahead of time.
 *
 * Composed operators with compiled evaluation (`ComposedOptions` with `Evaluation` `Compiled`)
 * look their generated kernels up first among the kernels linked into the
 * application, then in the kernel cache on disk, and compile them only when
 * neither has them. An application gets linked kernels in two steps:
 *
 * 1. run it once with the environment variable `DECLIB_KERNEL_COLLECT` (or
 *    the PETSc option `-declib_kernels_collect`) set to a directory: every
 *    compiled operator writes the source of its kernels there, as
 *    `declib_linked_<hash>.cpp`, also when it cannot compile them;
 * 2. add the collected sources to the application's target with the CMake
 *    function `declib_add_kernels(<target> <directory>)` of the DecLib
 *    package, and build it again.
 *
 * The collected sources register their kernels with
 * declib::register_linked_kernels() when the program starts. Applications
 * do not call it themselves.
 */
#pragma once

namespace declib {

/// @brief One generated kernel: its name in the program and its entry point.
struct LinkedKernel {
    const char* name;                        ///< `declib_step_<step>` or `declib_group_<group>`
    void (*function)(const void* arguments); ///< The kernel; its argument is the interface block of the library.
};

/**
 * @brief Registers the kernels of one lowered program under `key`.
 *
 * Called by the static initializers of collected kernel sources. The key is
 * a hash of the kernels' code, so a program whose operators changed is not
 * found and compiles at run time as before. Registrations with another
 * interface version (`abi`) are kept but never used, so a stale collection
 * cannot run with a library it does not match.
 *
 * @return true (the value initializes the registering variable).
 */
bool register_linked_kernels(const char* key, int abi, const LinkedKernel* kernels, int count) noexcept;

} // namespace declib
