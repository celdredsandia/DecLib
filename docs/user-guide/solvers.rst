Linear and nonlinear problems
=============================

DecLib++ separates *what* to solve from *how*. A
:cpp:class:`declib::LinearProblem` holds the data of :math:`A x = b`: the
operator, the right-hand side, an optional operator to precondition with,
null spaces and a Schur complement preconditioner. A
:cpp:class:`declib::LinearSolver` holds one PETSc ``KSP`` and solves problems
with it. Several solvers can share a problem, and a solver can be given a new
problem; both are cheap to keep for the length of a run.

.. contents::
   :local:
   :depth: 1

Problems and solvers
--------------------

A problem is built from

* a :cpp:class:`declib::LinearOperator` and a :cpp:class:`declib::Form`;
* a :cpp:class:`declib::MultiOperator` and a :cpp:class:`declib::MultiForm`
  (a block system, see :ref:`block-systems`);
* a :cpp:class:`declib::ComposedOperator` whose structure is linear or
  affine, with a form (one argument and one output) or a multi-form of its
  outputs. The constant part of an affine operator moves to the right-hand
  side.

The right-hand side is copied; :cpp:func:`declib::LinearProblem::rhs` gives
it back for changes between solves. The solution lives in the domain of
:math:`A` and the right-hand side in its range, which must have the same size.

.. code-block:: cpp

   OpPtr L = hodge_laplacian(V0);
   auto problem = LinearProblem::create(L, f);
   problem->set_null_space(NullSpace::constants(V0));

   LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "poisson_", .rtol = 1e-10});
   solver.set_problem(problem);
   Form u = V0->zeros();
   SolveResult r = solver.solve(u);       // r.iterations, r.residual_norm, ...

.. code-block:: python

   problem = dl.LinearProblem(dl.hodge_laplacian(V0), f)
   problem.set_null_space(dl.NullSpace.constants(V0))

   solver = dl.LinearSolver(prefix="poisson_", rtol=1e-10)
   solver.problem = problem
   u = V0.zeros()
   result = solver.solve(u)              # result.iterations, result.residual_norm, ...
   solver.ksp                            # the petsc4py.PETSc.KSP

``solve(x)`` uses the problem's right-hand side and ``solve(b, x)`` (Python:
``solve(x, b)``) another one. The ``KSP`` is configured with
``KSPSetFromOptions`` under the prefix, so ``-poisson_ksp_type``,
``-poisson_pc_type``, ``-poisson_ksp_monitor`` and ``-poisson_ksp_view`` work
as for any PETSc solver, and :cpp:func:`declib::LinearSolver::ksp` gives the
``KSP`` itself. :cpp:struct:`declib::LinearSolverOptions` sets the
tolerances, the iteration limit, the matrix type, whether to start from the
values of ``x`` and whether a diverged solve throws (the default) or is
reported in the :cpp:struct:`declib::SolveResult`.

The matrix is assembled when the problem is set. It is assembled again,
and the preconditioner rebuilt, only when the operator's
:cpp:func:`declib::LinearOperator::cache_key` changes, which happens when a
form the operator holds by reference (a frozen argument of ``fix_left`` or a
Jacobian point) changes. Composite operators (sums, products, transposes)
report the keys of their operands, so a solver for
:math:`L + \star\, (w \wedge \cdot)` follows changes of :math:`w`.

With ``matrix_free``, the operator's shell is ``Amat`` and the preconditioner
operator (:cpp:func:`declib::LinearProblem::set_preconditioner`), assembled, is
``Pmat``; without one the ``KSP`` runs unpreconditioned. Operators written in
Python (subclasses of :py:class:`declib.operators.LinearOperator` with only
``apply`` and ``apply_transpose``) can be solved this way.

:cpp:func:`declib::inverse` is a :cpp:class:`declib::LinearSolver` inside an
operator: exact for diagonal operators, a ``KSP`` solve otherwise.

Explicit time stepping
----------------------

:cpp:func:`declib::LinearProblem::identity` is the problem :math:`x = b`. With
the default :cpp:enumerator:`declib::SolverStrategy::Auto`, the solver copies
the right-hand side into the solution and sets the essential values, without a
``KSP``; a problem whose operator is diagonal (a diagonal Hodge star or mass
matrix) is solved by a pointwise division. An explicit method then has the
same loop as an implicit one: each stage writes its update into
``problem.rhs`` and solves.

.. code-block:: python

   problem = dl.LinearProblem.identity(V)      # or dl.LinearProblem(dl.mass(V), b)
   solver = dl.LinearSolver()
   solver.problem = problem
   b = problem.rhs

   b.fill(0.0).axpy(1.0, q).axpy(-dt, L(q))    # forward Euler stage
   solver.solve(q_next)                        # no KSP: a copy

``examples/explicit_advection.py`` advects a density, a twisted 2-form, with
the WENO5 :py:class:`~declib.operators.LieDerivative` and SSP-RK3 this way;
the total mass is conserved to round-off (relative change below
:math:`10^{-14}` after 100 steps), because :math:`L_X \rho = d\, i_X \rho` is
exact. DecLib++ provides the spatial operators and the solves; time
integrators belong to the application.

Boundary conditions
-------------------

Boundary conditions come from the spaces and forms, as they do for the
operators (:doc:`boundary-conditions`):

* **Essential conditions** of the domain spaces
  (:cpp:func:`declib::FormSpace::with_essential`) are imposed by elimination,
  as :cpp:func:`declib::apply_essential` does: the constrained rows and
  columns of the matrix are replaced by the identity, which keeps a symmetric
  matrix symmetric, and their values are moved to the right-hand side. After
  the solve the prescribed values hold exactly. With ``matrix_free`` the shell
  is masked the same way.
* **Natural boundary data** and exterior values are read from the solution
  form passed to ``solve``. The matrix holds the linear part of :math:`A`; the
  solver subtracts the rest, :math:`A(\mathrm{lift})`, from the right-hand
  side, so the lift of :doc:`boundary-conditions` is automatic. A Poisson
  problem for dual 0-forms with natural data converges at second order (rates
  1.98, 2.00 and 2.00 in 1, 2 and 3 dimensions).

.. code-block:: python

   u = V.zeros()
   u.set_boundary_values(dl.BoundaryRegion.all(), g)   # natural data
   solver.solve(u)                                     # u keeps g, solves L u = f

The identity and diagonal paths read no natural data, as identity and
diagonal operators do not.

Null spaces
-----------

A singular operator needs its kernel: :cpp:func:`declib::LinearProblem::set_null_space`
attaches a :cpp:class:`declib::NullSpace` to the matrix (``MatSetNullSpace``),
so the Krylov method removes it from the iterates.
:cpp:func:`declib::NullSpace::constants` gives the constants (ones on 0-forms,
cell measures on :math:`n`-forms), the kernel of the Hodge Laplacian on
0-forms or :math:`n`-forms of a periodic grid, and
:cpp:func:`declib::NullSpace::from_forms` the span of any forms (harmonic
forms, for instance). The vectors are orthonormalized.

A non-symmetric singular operator also needs the kernel of its transpose
(``MatSetTransposeNullSpace``), which the solver removes from the right-hand
side so that the system is consistent. The Hodge Laplacian of 0-forms,
:math:`\star^{-1} d^T \star d`, is not symmetric; the kernel of its transpose
is :math:`\star 1`, the dual cell measures:

.. code-block:: python

   t = V0.zeros()
   t.vec.setArray(dl.HodgeStar(V0)(dl.pointwise.constant(V0, 1.0)).vec.getArray(readonly=True))
   problem.set_null_space(dl.NullSpace.constants(V0), dl.NullSpace.from_forms([t]))

The quickstart solves the periodic Poisson problem with the constants alone,
which is enough for a consistent right-hand side.

.. _block-systems:

Block systems and field splits
------------------------------

A problem on a :cpp:class:`declib::MultiOperator` assembles a ``MATNEST`` and
preconditions it with ``PCFIELDSPLIT``, one split per component, named after
the components of the domain :cpp:class:`declib::MultiFormSpace`. The splits
are configured by name: ``-fieldsplit_sigma_pc_type``,
``-fieldsplit_u_ksp_type``, and ``-pc_fieldsplit_type schur`` for a Schur
complement factorization of a two-component system.
``-<prefix>declib_mat_type aijkokkos`` (or the ``mat_type`` option) assembles
one monolithic matrix instead, for direct solvers or algebraic multigrid on
the whole system.

:cpp:func:`declib::LinearProblem::set_schur_preconditioner` gives the
operator assembled to precondition the Schur complement
(``PC_FIELDSPLIT_SCHUR_PRE_USER``). For the mixed Poisson problem,

.. math::

   \begin{pmatrix} \star_{n-1} & d^\dagger \star_n \\ \star_n d & 0 \end{pmatrix}
   \begin{pmatrix} \sigma \\ u \end{pmatrix} =
   \begin{pmatrix} 0 \\ \star_n f \end{pmatrix},

with the diagonal star, the exact Schur complement
:math:`S = -A_{10} A_{00}^{-1} A_{01}` assembles through the operator algebra,
and the full factorization converges in one outer iteration:

.. code-block:: cpp

   auto W = MultiFormSpace::create({Vs, d->range()}, {"sigma", "u"});
   MultiOpPtr A = MultiOperator::create({{s0, d->pairing_adjoint() * s1}, {s1 * d, nullptr}}, W);
   auto problem = LinearProblem::create(A, b);
   problem->set_schur_preconditioner(-1.0 * (A->block(1, 0) * inverse(A->block(0, 0)) * A->block(0, 1)));
   LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "mixed_", .rtol = 1e-8});
   solver.set_problem(problem);   // with -mixed_pc_fieldsplit_type schur -mixed_pc_fieldsplit_schur_fact_type full

.. code-block:: python

   W = dl.MultiFormSpace([Vs, d.range], ["sigma", "u"])
   A = dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]], W)
   problem = dl.LinearProblem(A, b)
   problem.set_schur_preconditioner(-1.0 * (A.block(1, 0) @ dl.inverse(A.block(0, 0)) @ A.block(0, 1)))
   solver = dl.LinearSolver(prefix="mixed_", rtol=1e-8)
   solver.problem = problem

``examples/mixed_poisson.cpp`` and ``examples/mixed_poisson.py`` solve
:math:`-\Delta u = f` on the unit square this way, with :math:`u = 0` on the
boundary as natural data; the error of :math:`u` converges at second order
(rate 1.99 from 16 × 16 to 32 × 32) with one outer iteration on each grid.
The mixed formulation needs the chain to be exact on the complex that hosts
it: with :math:`\sigma` and :math:`u` on the primal complex, :math:`d` maps
the :math:`(n-1)`-forms onto the :math:`n`-forms, and the block system is
non-singular.

Zero diagonal blocks (the lower right block above) are stored as explicit
zero diagonals in the ``MATNEST``, so the field split can form the Schur
complement on the device.
