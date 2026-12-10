Performance portability (Kokkos)
================================

Form values live in PETSc ``Vec`` objects of type ``VECKOKKOS``; kernels access
them through Kokkos views (``VecGetKokkosView``), so the same operator code
runs on the Serial, OpenMP, CUDA, HIP and SYCL backends. Virtual dispatch
happens once per operator application, never inside a kernel.

Every :cpp:class:`declib::LinearOperator` can present itself to PETSc either
matrix-free (:cpp:func:`declib::LinearOperator::shell`) or assembled
(:cpp:func:`declib::LinearOperator::assemble`, ``MATAIJKOKKOS`` by default,
built on device with ``MatSetValuesCOO``).

Benchmarks
----------

The program ``benchmarks/hodge_star_benchmark`` (built with the library;
switch it off with ``-DDECLIB_BUILD_BENCHMARKS=OFF``) times one Hodge star:
the time to build it, to apply it, to build the opposite direction and to
apply that. It prints one line per run::

    OMP_NUM_THREADS=1 ./benchmarks/hodge_star_benchmark -dim 2 -N 128 -k 1 -order 4

Options: ``-dim`` (1, 2 or 3; PETSc option names ignore case, so the
dimension is not ``-n``), ``-N`` cells per axis, ``-k`` form degree,
``-order``, ``-scheme`` (``galerkin``, ``highorder`` or ``diagonal``),
``-variant`` (``mass`` or ``cross`` for the Galerkin star), ``-geom``
(``rect`` for a rectilinear box, ``wavy`` for the smooth non-orthogonal map
:math:`x = \xi + 0.05 \prod_a \sin(2\pi\xi_a)`), ``-periodic``,
``-mf 1`` (``HodgeOptions::matrix_free``, with ghost layers ``order + 1``
wide) and ``-reps``. Time a release build (``-DCMAKE_BUILD_TYPE=Release``).

Galerkin (Whitney and MGD) stars on the host
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Galerkin stars take these fast paths (see :doc:`linear-operators` for
the stars themselves):

* The mass matrix is summed per row (one entry per nonzero) rather than
  per cell pair.
* On a rectilinear grid without a material, the rows are tensor products
  of 1D band matrices; only cells with natural data at walls are
  integrated.
* On mapped grids, the cell integrals are sum-factorized axis by axis.
* With the default ``inverse_solver``, the inverse of the mass matrix
  (rectilinear grids without a material) and the cross pairing of the
  cross-paired star (every geometry) are solved exactly, one 1D band LU
  per grid line. Along an axis split between ranks, the ranks of each
  grid line swap their pieces with one all-to-all before the line solves
  and one after. Elsewhere, and whenever an ``inverse_solver`` option is
  set, the solves are Krylov solves.

Times on one core (Xeon, 2.1 GHz), straight primal 1-forms, before these
paths and after; "inverse" is the star from the dual side, which solves
with the mass matrix:

.. list-table:: 2D, 128 x 128 cells (33 024 dofs)
   :header-rows: 1

   * - Star
     - Build
     - Apply
     - Inverse build
     - Inverse apply
   * - Whitney (order 2)
     - 0.049 s / 0.024 s
     - 0.1 ms / 0.2 ms
     - 0.093 s / 0.000 s
     - 0.6 ms / 1.3 ms
   * - MGD Mass, order 4
     - 1.49 s / 0.20 s
     - 0.8 ms / 1.0 ms
     - 2.66 s / 0.001 s
     - 21.7 ms / 2.1 ms
   * - MGD Mass, order 6
     - 9.21 s / 0.52 s
     - 2.8 ms / 3.0 ms
     - 19.2 s / 0.002 s
     - 80.6 ms / 2.0 ms
   * - MGD CrossPaired, order 4
     - 2.32 s / 0.32 s
     - 48.6 ms / 3.4 ms
     - 3.67 s / 0.18 s
     - 22.7 ms / 3.4 ms
   * - MGD Mass, order 4, wavy map
     - 3.40 s / 0.93 s
     - 2.3 ms / 1.7 ms
     - 6.38 s / 0.94 s
     - 52.0 ms / 53.3 ms

.. list-table:: 3D, 16 x 16 x 16 cells
   :header-rows: 1

   * - Star
     - Build
     - Inverse build
     - Inverse apply
   * - MGD Mass, order 4, 1-forms
     - 11.4 s / 0.40 s
     - 23.3 s / 0.000 s
     - 61 ms / 1.1 ms
   * - MGD Mass, order 6, 0-forms
     - 64.4 s / 0.40 s
     - (not timed) / 0.001 s
     - 190 ms / 0.5 ms
   * - MGD CrossPaired, order 4, 1-forms
     - 13.7 s / 1.05 s
     - (not timed) / 0.45 s
     - (not timed) / 4.3 ms
   * - MGD Mass, order 4, 1-forms, wavy map
     - 42.5 s / 3.96 s
     - (not timed) / 4.18 s
     - (not timed) / 289 ms

The exact solves cost a fixed number of operations per dof (at order 2
the CG solve on the tridiagonal Whitney matrix is a little faster). On
mapped grids the inverse of the mass matrix is still a CG solve with
Jacobi preconditioning.

Galerkin cell integrals as Kokkos kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On mapped grids and with materials the sum-factorized cell integrals run
in a Kokkos kernel (one team per cell). The metric and material factors
are evaluated on the host per quadrature point, since geometries and
materials are host callbacks, then copied to the kernel. Cells are
coloured so that no two cells of a launch add to the same matrix row: the
kernel needs no atomics, and writes the local matrix of a cell row by row.
Only cells with natural data at walls (functions that are not dofs) are
still integrated on the host, and only for those columns.

``HodgeOptions::matrix_free`` (off by default, see :doc:`linear-operators`)
keeps the factors per point and applies the mass matrix by the same
sum-factorized integration instead of storing it. The assembled order-6
mass matrix of 3D 1-forms holds about 3 300 nonzeros per row, so the
matrix-free star builds much faster; but its application costs more flops
than the sparse product, and its inverse is a CG solve on the matrix-free
operator. Times for straight primal 1-forms on the ``wavy`` map, Release
build (Xeon, 2.1 GHz), assembled / matrix-free:

.. list-table:: Wavy map, 1 OpenMP thread / 4 OpenMP threads
   :header-rows: 1

   * - Star
     - Threads
     - Build
     - Apply
     - Inverse apply
   * - 2D 128 x 128, order 6
     - 1
     - 3.9 s / 0.82 s
     - 12 ms / 55 ms
     - 0.46 s / 2.5 s
   * - 2D 128 x 128, order 6
     - 4
     - 2.0 s / 0.68 s
     - 3.6 ms / 30 ms
     - 0.08 s / 1.3 s
   * - 3D 16 x 16 x 16, order 4
     - 1
     - 4.7 s / 1.5 s
     - 13 ms / 79 ms
     - 0.51 s / 3.1 s
   * - 3D 16 x 16 x 16, order 4
     - 4
     - 2.9 s / 1.5 s
     - 3.1 ms / 36 ms
     - 0.09 s / 1.5 s
   * - 3D 16 x 16 x 16, order 6
     - 1
     - 27 s / 3.0 s
     - 50 ms / 0.19-0.26 s
     - 3.7 s / 21-25 s
   * - 3D 16 x 16 x 16, order 6
     - 4
     - 13 s / 3.3 s
     - 13 ms / 94 ms
     - 1.2 s / 8.6 s

Before the kernel (host loop, 1 thread) the 3D builds took 4.6 s (order 4)
and 39 s (order 6) on the same machine. Building the assembled order-6
matrix is limited by memory traffic (about 480 MB of COO entries at
:math:`16^3`), so it gains from threads less than the flops suggest; the
matrix-free build is dominated by the host evaluation of the metric
factors and does not gain from threads. Pick ``matrix_free`` when memory
is short or the star is applied only a few times per build (a geometry
that changes every step); keep the default otherwise.

Exact solves on several ranks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On a grid split between ranks, the exact tensor-product solves swap
pencils along each split axis: the ranks of one grid line send each other
their pieces (``MPI_Alltoallv`` in a communicator per grid line), solve
whole lines for a share of the transverse points, and send the results
back. Times on 4 ranks (one core each, Release build, straight primal
1-forms), exact / Krylov (``-krylov 1``: CG or GMRES with Jacobi):

.. list-table:: 4 MPI ranks
   :header-rows: 1

   * - Star
     - Inverse build
     - Inverse apply
     - Apply
   * - MGD Mass, order 4, 2D 128 x 128
     - 1 ms / 37 ms
     - 0.7 ms / 8.5 ms
     -
   * - MGD Mass, order 6, 2D 128 x 128
     - 4 ms / 128 ms
     - 1.3 ms / 36 ms
     -
   * - MGD Mass, order 4, 3D 24 x 24 x 24
     - 2 ms / 422 ms
     - 1.5 ms / 96 ms
     -
   * - MGD CrossPaired, order 4, 2D 128 x 128, wavy map
     - 0.27 s / 0.42 s
     - 21 ms / 26 ms
     - 1.4 ms / 16 ms

For the cross-paired star on the map, the forward direction solves with
the cross pairing :math:`P` (exact), the inverse direction with the mass
matrix of the map (CG with Jacobi either way).

.. todo:: Add a table of tested backends and device timings.
