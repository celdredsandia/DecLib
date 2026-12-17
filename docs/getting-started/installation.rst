Installation
============

Requirements
------------

========================  ==================  ===============================
Dependency                Version             Notes
========================  ==================  ===============================
C++ compiler              C++20               GCC 11+, Clang 14+, NVCC 12+
CMake                     3.24
PETSc                     3.22 or later       Built with MPI, Kokkos and
                                              real scalars (other builds are
                                              rejected at configure time)
Kokkos                    4.4                 Usually downloaded by PETSc;
                                              any backend
Python *(optional)*       3.10                For the Python bindings
petsc4py *(optional)*     matches PETSc
pybind11 *(optional)*     2.12                Builds the ``declib._core``
                                              extension
GoogleTest *(optional)*   1.11                Used if installed, otherwise
                                              downloaded
========================  ==================  ===============================

Building PETSc
--------------

DecLib++ needs PETSc configured with Kokkos. Letting PETSc download Kokkos and
Kokkos Kernels keeps the versions consistent:

.. code-block:: bash

   ./configure --prefix=$HOME/petsc \
       --with-cc=mpicc --with-cxx=mpicxx --with-fc=0 \
       --with-debugging=0 --with-openmp=1 \
       --with-kokkos=1 --download-kokkos=1 --download-kokkos-kernels=1 \
       --download-hdf5=1 --download-slepc=1 \
       --with-petsc4py=1        # optional, for the Python bindings
   make && make install

HDF5 is optional: without it DecLib++ builds and runs, but
:cpp:class:`declib::CheckpointFile` (saving and loading meshes and forms, see
:doc:`../user-guide/checkpointing`) throws when opened. SLEPc is optional
too: without it :cpp:class:`declib::EigenSolver` (see
:ref:`eigenvalue-problems`) throws. ``--download-mumps=1
--download-scalapack=1`` (which need ``--with-fc``) give the eigensolver's
default factorization; without MUMPS it uses PETSc's LU. Add
``--with-cuda=1`` or ``--with-hip=1`` for GPUs. Do not pass
``--with-cxx-dialect=20``: PETSc 3.22 builds Kokkos as C++17, which is
compatible with DecLib++ compiled as C++20. Building petsc4py 3.22 needs
Cython older than 3.1.

Building DecLib++
-----------------

PETSc is found with ``pkg-config`` and Kokkos with its CMake package:

.. code-block:: bash

   export PKG_CONFIG_PATH=$HOME/petsc/lib/pkgconfig
   export Kokkos_DIR=$HOME/petsc/lib/cmake/Kokkos
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc
   cmake --build build -j
   ctest --test-dir build -j 4 --output-on-failure

CMake options:

.. list-table::
   :header-rows: 1
   :widths: 35 10 55

   * - Option
     - Default
     - Effect
   * - ``DECLIB_BUILD_LIBRARY``
     - ON
     - The C++ library; OFF builds the documentation only
   * - ``DECLIB_BUILD_TESTS``
     - ON
     - C++ tests, run on 1, 2 and 4 MPI ranks
   * - ``DECLIB_BUILD_EXAMPLES``
     - ON
     - Programs in ``examples/``
   * - ``DECLIB_BUILD_PYTHON``
     - OFF
     - The extension ``declib._core``
   * - ``DECLIB_BUILD_DOCS``
     - OFF
     - This documentation
   * - ``DECLIB_ENABLE_HDF5``
     - AUTO
     - ``CheckpointFile``: AUTO uses HDF5 when PETSc has it, ON fails the
       configuration without it, OFF leaves it out
   * - ``DECLIB_ENABLE_SLEPC``
     - AUTO
     - ``EigenSolver``: AUTO uses SLEPc when ``pkg-config`` finds it (PETSc's
       ``--download-slepc`` installs it next to PETSc), ON fails the
       configuration without it, OFF leaves it out
   * - ``DECLIB_MPIEXEC_PREFLAGS``
     - empty
     - Extra ``mpiexec`` flags for the tests, e.g. ``--oversubscribe``

Installing and using DecLib++ from another project
--------------------------------------------------

``cmake --install`` copies the library, the headers and a CMake package
configuration to a prefix:

.. code-block:: bash

   cmake --install build --prefix $HOME/declib

Another CMake project then finds it with ``find_package``:

.. code-block:: cmake

   find_package(DecLib 0.1 REQUIRED)
   target_link_libraries(my_app PRIVATE DecLib::declib)

.. code-block:: bash

   cmake -S . -B build -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_PREFIX_PATH=$HOME/declib

``DecLib::declib`` brings its dependencies with it: PETSc, Kokkos and MPI
are looked up where DecLib++ found them when it was built, so
``PKG_CONFIG_PATH`` and ``Kokkos_DIR`` are not needed. Set them, or
``CMAKE_PREFIX_PATH``, to point at a different installation. During
development, ``-DDecLib_DIR=/path/to/DecLib/build`` uses a build tree
without installing it. The package is versioned; ``find_package(DecLib 0.1)``
accepts any 0.1.x.

The tests ``declib_package_install`` and ``declib_package_build`` check this:
they build ``examples/quickstart.cpp`` as a separate project against an
installed copy and against the build tree (``ctest -L package``).

Python bindings
---------------

Configure with ``-DDECLIB_BUILD_PYTHON=ON`` and the Python interpreter that
has petsc4py and pybind11 (``-DPython_EXECUTABLE=...``). The extension is
written next to the package sources, so the package works in place:

.. code-block:: bash

   export PYTHONPATH=$PWD/python:$HOME/petsc/lib   # petsc4py from --with-petsc4py
   python -c "import declib"
   python -m pytest python/tests

Building this documentation
---------------------------

See :doc:`/developer/writing-docs`.
