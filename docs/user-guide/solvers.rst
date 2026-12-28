Linear, nonlinear and eigenvalue problems
=========================================

DecLib++ separates *what* to solve from *how*. A
:cpp:class:`declib::LinearProblem` holds the data of :math:`A x = b`: the
operator, the right-hand side, an optional operator to precondition with,
null spaces and a Schur complement preconditioner. A
:cpp:class:`declib::LinearSolver` holds one PETSc ``KSP`` and solves problems
with it. Several solvers can share a problem, and a solver can be given a new
problem; both are cheap to keep for the length of a run. Nonlinear systems
work the same way, with :cpp:class:`declib::NonlinearProblem` and
:cpp:class:`declib::NonlinearSolver` on a PETSc ``SNES`` (see
:ref:`nonlinear-problems`), and eigenvalue problems with
:cpp:class:`declib::EigenProblem` and :cpp:class:`declib::EigenSolver` on a
SLEPc ``EPS`` (see :ref:`eigenvalue-problems`).

.. contents::
   :local:
   :depth: 1

Problems and solvers
--------------------

A problem is built from

* a :cpp:class:`declib::LinearOperator` and a :cpp:class:`declib::Form`;
* a :cpp:class:`declib::MultiOperator` and a :cpp:class:`declib::MultiForm`
  (a block system, see :ref:`block-systems`). Both are linear operators
  (see :ref:`one-kind-of-linear-operator`): an ``OpPtr`` that holds a block
  operator gives a block system, an operator on forms takes a
  one-component multi-form, and a one-by-one block operator takes a form;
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

The matrix is assembled when the problem is set. It is refilled in place
(:cpp:func:`declib::LinearOperator::assemble_into`), with the essential
conditions eliminated again, and the preconditioner rebuilt, only when the
operator's :cpp:func:`declib::LinearOperator::cache_key` changes, which
happens when a form the operator holds by reference (a frozen argument of
``fix_left`` or a Jacobian point) changes. Composite operators (sums,
products, transposes) report the keys of their operands, so a solver for
:math:`L + \star\, (w \wedge \cdot)` follows changes of :math:`w`. The
``KSP`` keeps the same ``Mat``, and the products inside the operator keep
the symbolic phase of their matrix products (``MAT_REUSE_MATRIX``): only the
numeric phase is redone while the factors' sparsity patterns stay the same
(:cpp:func:`declib::LinearOperator::symbolic_products` counts the symbolic
phases).

With ``matrix_free``, the operator's shell is ``Amat`` and the preconditioner
operator (:cpp:func:`declib::LinearProblem::set_preconditioner`), assembled, is
``Pmat``; without one the ``KSP`` runs unpreconditioned. Operators written in
Python (subclasses of :py:class:`declib.operators.LinearOperator` with only
``apply`` and ``apply_transpose``) can be solved this way.

An operator that already approximates :math:`A^{-1}` is given with
:cpp:func:`declib::LinearProblem::set_approximate_inverse` (Python
:py:meth:`declib.solvers.LinearProblem.set_approximate_inverse`) instead: it
is applied as the preconditioner and never assembled, so it can be a solve
itself. :cpp:func:`declib::HodgeStar::mass_approximate_inverse` is one for the
Galerkin mass matrices, also with essential walls.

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
* **Natural conditions** of the domain spaces
  (:cpp:func:`declib::FormSpace::with_natural`) declare such data on the
  space: the solver writes their ``value`` into the lift and into the
  solution (:cpp:func:`declib::set_natural_values`), and the Hodge
  Laplacian of an expression adds the data of intermediate forms as the
  constant part of an affine composed operator, which the solver also moves
  to the right-hand side (see :doc:`boundary-conditions`).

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

A singular block system has a singular Schur complement. For a two-component
problem preconditioned with a Schur factorization, the solver gives the Schur
complement and its preconditioner matrix the second components of the null
space and transpose null space vectors: if :math:`(a, b)` is in the kernel
and :math:`A_{00}` is nonsingular, then :math:`a = -A_{00}^{-1} A_{01} b` and
:math:`S b = 0`. The inner solve of the Schur complement then converges, with
algebraic multigrid too, for the mixed Hodge Laplacian on a periodic grid,
whose kernel is :math:`(0, h)` for the harmonic forms :math:`h`.

Transposed solves
-----------------

:cpp:func:`declib::LinearSolver::solve_transpose` solves :math:`A^T x = b`
with the problem's matrix and preconditioner, for adjoint problems and
sensitivities, on single forms and block systems alike. With essential
conditions it solves the transpose of the eliminated system: the constrained
values of :math:`b` are ignored and those of :math:`x` are zero, so the
transposed solve is the adjoint of the solution map,
:math:`\langle S b_1, b_2 \rangle = \langle b_1, S^T b_2 \rangle` for
homogeneous conditions. The null spaces exchange roles: the transpose null
space is removed from the iterates and the null space from the right-hand
side.

.. code-block:: python

   solver.solve(x, b1)              # x = S b1
   solver.solve_transpose(y, b2)    # y = S^T b2: x . b2 == b1 . y

On PETSc 3.26 and later the transposed solve reuses the factorization of
the forward solve (``KSPSolveTranspose``). For Kokkos matrices (the default
type) and block systems it solves with the assembled transpose and its own
preconditioner instead, built when first needed and rebuilt when the
operator changes: PETSc's transposed triangular solves of a refactored
Kokkos factorization corrupt memory, and PETSc 3.22 cannot apply a block
Jacobi transpose on Kokkos vectors. See :ref:`solved-problems` for adjoints
of solved problems.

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
(``PC_FIELDSPLIT_SCHUR_PRE_USER``); setting one makes the field split a Schur
factorization (``-pc_fieldsplit_type schur``), which options can still
change. The essential conditions of the second component are eliminated from
it, and it is refilled when its ``cache_key()`` changes.
:cpp:func:`declib::schur_complement` builds the exact Schur complement
:math:`A_{11} - A_{10} A_{00}^{-1} A_{01}` of a two-by-two block operator
whose block :math:`A_{00}` is diagonal. For the mixed Poisson problem,

.. math::

   \begin{pmatrix} \star_{n-1} & d^\dagger \star_n \\ \star_n d & 0 \end{pmatrix}
   \begin{pmatrix} \sigma \\ u \end{pmatrix} =
   \begin{pmatrix} 0 \\ -\star_n f \end{pmatrix},

with the diagonal star, the exact Schur complement
:math:`S = -A_{10} A_{00}^{-1} A_{01}` assembles through the operator algebra,
and the full factorization converges in one outer iteration:

.. code-block:: cpp

   auto W = MultiFormSpace::create({Vs, d->range()}, {"sigma", "u"});
   MultiOpPtr A = MultiOperator::create({{s0, d->pairing_adjoint() * s1}, {s1 * d, nullptr}}, W);
   auto problem = LinearProblem::create(A, b);
   problem->set_schur_preconditioner(schur_complement(A));
   LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "mixed_", .rtol = 1e-8});
   solver.set_problem(problem);   // with -mixed_pc_fieldsplit_schur_fact_type full

.. code-block:: python

   W = dl.MultiFormSpace([Vs, d.range], ["sigma", "u"])
   A = dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]], W)
   problem = dl.LinearProblem(A, b)
   problem.set_schur_preconditioner(dl.schur_complement(A))
   solver = dl.LinearSolver(prefix="mixed_", rtol=1e-8)
   solver.problem = problem

``examples/mixed_poisson.cpp`` and ``examples/mixed_poisson.py`` solve
:math:`-\Delta u = f` on the unit square this way, with :math:`u = 0` on the
boundary as natural data (the right-hand side :math:`-\star_n f`: with
:math:`d^\dagger \star_n u = \star_{n-1} \delta u` the second row reads
:math:`d \delta u = -f`). The cell averages of :math:`u` converge at second
order (its cell integrals at rate 3.99 from 16 × 16 to 32 × 32) with one
outer iteration on each grid.
The mixed formulation needs the chain to be exact on the complex that hosts
it: with :math:`\sigma` and :math:`u` on the primal complex, :math:`d` maps
the :math:`(n-1)`-forms onto the :math:`n`-forms, and the block system is
non-singular.

Zero diagonal blocks (the lower right block above) are stored as explicit
zero diagonals in the ``MATNEST``, so the field split can form the Schur
complement on the device.

.. _mixed-forms-curvilinear:

Mixed forms with a non-diagonal star
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On a non-orthogonal grid the Hodge star is a sparse matrix in one direction
and its inverse, a dense operator applied by an inner Krylov solve, in the
other (:ref:`galerkin-hodge-star`, :ref:`discrete-geometric-hodge-star`,
:ref:`metric-averaged-hodge-star`; ``HodgeOptions::sparse_from`` picks the
sparse direction). The eliminated operators
:cpp:func:`declib::codifferential` and :cpp:func:`declib::hodge_laplacian`
then contain the dense direction: they still work, matrix free, but cannot
be assembled for a preconditioner. The mixed form keeps every block sparse.
With the default ``sparse_from`` the stars of primal forms are the sparse
direction, so with :math:`\sigma` and :math:`u` on the primal complex the
block system above has the sparse star :math:`\star_{n-1}` of the primal
:math:`(n-1)`-forms as :math:`A_{00}` and the diagonal star of the
:math:`n`-forms in the other blocks.

The exact Schur complement :math:`-A_{10} A_{00}^{-1} A_{01}` is now dense,
so :cpp:func:`declib::schur_complement` refuses it. PETSc's ``selfp`` Schur
preconditioner (``-pc_fieldsplit_schur_precondition selfp``) replaces
:math:`A_{00}` by its diagonal, the lumped star, and assembles the sparse
approximation :math:`-A_{10}\, \mathrm{diag}(A_{00})^{-1} A_{01}`, a
discrete Laplacian that algebraic multigrid handles. The stored star is
:math:`D M`, a symmetric positive definite mass matrix :math:`M` times the
pairing signs :math:`D = \mathrm{diag}(\pm 1)`, so the split of
:math:`\sigma` uses GMRES (or CG on :math:`M`), with Jacobi, which
converges in a number of iterations independent of the grid (the mass
matrix is well conditioned). The default options of the example:

.. code-block:: text

   -cmixed_ksp_type fgmres
   -cmixed_pc_type fieldsplit
   -cmixed_pc_fieldsplit_type schur
   -cmixed_pc_fieldsplit_schur_fact_type full
   -cmixed_pc_fieldsplit_schur_precondition selfp
   -cmixed_fieldsplit_sigma_ksp_type gmres
   -cmixed_fieldsplit_sigma_pc_type jacobi
   -cmixed_fieldsplit_u_ksp_type gmres
   -cmixed_fieldsplit_u_pc_type gamg

.. code-block:: cpp

   auto geom = stag::AnalyticGeometry<2>::create(topo, {.map = wavy});   // non-orthogonal
   auto M = DiscreteManifold::create(topo, geom);
   const HodgeOptions scheme = HodgeOptions::metric_averaged();
   auto Vs = M->space(1, Orientation::Straight);
   OpPtr d = ExteriorDerivative::create(Vs);
   OpPtr s0 = HodgeStar::create(Vs, scheme), s1 = HodgeStar::create(d->range(), scheme);
   auto W = MultiFormSpace::create({Vs, d->range()}, {"sigma", "u"});
   MultiOpPtr A = MultiOperator::create({{s0, d->pairing_adjoint() * s1}, {s1 * d, nullptr}}, W);
   LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "cmixed_", .rtol = 1e-8});
   solver.set_problem(LinearProblem::create(A, b));   // options as above

.. code-block:: python

   M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, wavy))
   scheme = dl.HodgeOptions.metric_averaged()
   Vs = M.space(1, dl.Orientation.STRAIGHT)
   d = dl.ExteriorDerivative(Vs)
   s0, s1 = dl.HodgeStar(Vs, scheme), dl.HodgeStar(d.range, scheme)
   W = dl.MultiFormSpace([Vs, d.range], ["sigma", "u"])
   A = dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]], W)
   solver = dl.LinearSolver(prefix="cmixed_", rtol=1e-8)
   solver.problem = dl.LinearProblem(A, b)

``examples/curvilinear_mixed_poisson.cpp`` and
``examples/curvilinear_mixed_poisson.py`` solve :math:`-\Delta u = f` on the
image of the unit square under
:math:`x = \hat x + 0.05 \sin(2\pi \hat x_1) \sin(2\pi \hat x_2)\,(1, 1)`,
which keeps the boundary and curves the interior grid lines. The cell
averages of :math:`u` converge at second order (its cell integrals at rate
3.98 from 16 × 16 to 32 × 32), the
full factorization takes one outer iteration, the Schur solve 10 and 12
iterations, and each inner solve with :math:`\star_{n-1}` 13 to 15 Jacobi
iterations on both grids. The Galerkin and discrete geometric stars work
the same way.

With the cross-paired MGD star (:ref:`mgd-cross-paired-star`) no direction
is sparse: :math:`\star = P^{-T} D M` with the metric on the primal side.
Multiplying each row of the mixed system by :math:`P^T` turns every block
sparse, because :math:`P^T \star = D M` is the star's ``mass()`` and the
cross pairing commutes with :math:`d`; the result is the finite element
system of the MGD complex,

.. math::

   \begin{pmatrix} D M_{n-1} & d^\dagger D M_n \\ D M_n d & 0 \end{pmatrix}
   \begin{pmatrix} \sigma \\ u \end{pmatrix} =
   \begin{pmatrix} 0 \\ -D M_n f \end{pmatrix}.

The cross-paired star then moves the solution to the dual complex as cell
integrals. ``examples/mgd_cross_paired_poisson.cpp`` and
``examples/mgd_cross_paired_poisson.py`` do this at order 4 on the curved
map above: the cell averages of :math:`u` converge at rate 2.75 (the 2-form
basis has degree 2 per axis) and :math:`\star u`, the potential at the cell
centres, at 4.1, where the ``Mass`` star's basis-weighted integrals stay
first order in max norm. The Schur complement uses GMRES preconditioned by
LU of the ``selfp`` approximation (about 20 iterations), and the
:math:`\sigma` split LU.

.. code-block:: cpp

   const HodgeOptions cross = HodgeOptions::mgd(4, GalerkinVariant::CrossPaired);
   auto s0 = std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(Vs, cross));
   auto s1 = std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(d->range(), cross));
   const OpPtr M1 = s0->mass(), M2 = s1->mass();   // P^T s0, P^T s1: sparse
   MultiOpPtr A = MultiOperator::create({{M1, d->pairing_adjoint() * M2}, {M2 * d, nullptr}}, W);
   // ... solve for x, then u at the cell centres:
   Form uc = (*s1)(x[1]);

.. code-block:: python

   cross = dl.HodgeOptions.mgd(4, dl.GalerkinVariant.CROSS_PAIRED)
   s0, s1 = dl.HodgeStar(Vs, cross), dl.HodgeStar(d.range, cross)
   M1, M2 = s0.mass(), s1.mass()
   A = dl.MultiOperator([[M1, d.pairing_adjoint() @ M2], [M2 @ d, None]], W)
   uc = s1(x["u"])

The cross-paired collocation star (:ref:`collocation-hodge-star`) has the
same structure, :math:`\star = s\,P^{-T} M` with the pairing of the
deconvolutions, so the same block system with its ``mass()`` blocks
applies (``HodgeOptions::collocation(order)`` in place of the MGD options),
on periodic axes and with walls.

**Eigenproblems.** The spectrum of the Hodge Laplacian
:math:`\delta d = \pm \star^{-1} d^T \star d` needs no inverse either: it
is the generalized problem :math:`d^T S\, d\, x = \lambda\, M x` with the
sparse symmetric positive definite mass matrices :math:`S = D_S \star_{k+1}`
and :math:`M = D_M \star_k` of the sparse direction: each assembled star
with its rows multiplied by the signs of its diagonal entries (the pairing
signs), which :cpp:class:`declib::EigenSolver` solves with sparse matrices
only (see :ref:`eigenvalue-problems`).

Nested field splits
~~~~~~~~~~~~~~~~~~~

With more than two components, the ``field_splits`` option
(:cpp:member:`declib::LinearSolverOptions::field_splits`) groups them: each
group is one outer split, named after its components joined by ``_``, and a
group of several components is split again inside, one split per component.
For a Stokes system with a tracer, ``{{"u", "p"}, {"c"}}`` gives the outer
splits ``u_p`` and ``c``, and the inner splits are configured under
``-fieldsplit_u_p_fieldsplit_u_`` and ``-fieldsplit_u_p_fieldsplit_p_``, so
the velocity–pressure block can use a Schur factorization of its own
(``-fieldsplit_u_p_pc_fieldsplit_type schur``) inside an additive or
multiplicative outer split. Every component belongs to exactly one group.

.. code-block:: python

   solver = dl.LinearSolver(prefix="stokes_", field_splits=[["u", "p"], ["c"]])

.. _nonlinear-problems:

Nonlinear problems
------------------

A :cpp:class:`declib::NonlinearProblem` is the residual equation

.. math::

   R(x) = \sigma S x + \tau F(x) - b = 0,

where :math:`F` is a :cpp:class:`declib::ComposedOperator` (one or several
arguments and outputs), a :cpp:class:`declib::NonlinearOperator` on forms or
multi-forms (also one given by its action, :ref:`multi-form-residuals`) or a
:cpp:class:`declib::LinearOperator`, and :math:`S` is the identity unless
:cpp:func:`declib::NonlinearProblem::set_shift_operator` gives a mass matrix
or another linear operator. It starts with :math:`\sigma = 0`,
:math:`\tau = 1`. The coefficients and the right-hand side change between
solves, so one problem and one solver serve every step of an implicit time
integrator: backward Euler for :math:`\partial_t u = -F(u)` solves
:math:`Y + h F(Y) = u^n` (:math:`\sigma = 1`, :math:`\tau = h`,
:math:`b = u^n`), and an implicit Runge–Kutta stage of
:math:`M \partial_t u = G(u)` solves :math:`M Y - h a_{ii} G(Y) = r`.

A :cpp:class:`declib::NonlinearSolver` holds one ``SNES``, configured with
``SNESSetFromOptions`` under its prefix, so ``-snes_type``, line searches,
``-snes_monitor``, ``-snes_lag_jacobian``, ``-snes_mf_operator`` and
``-snes_test_jacobian`` work; ``snes()`` and ``ksp()`` give the PETSc
objects. ``solve(x)`` starts from :math:`x` and overwrites it with the
solution.

.. code-block:: cpp

   const Expr u = Expr::argument(V, "u");
   auto F = ComposedOperator::create((*hodge_laplacian(V))(u) + u * u * u, {u});
   auto problem = NonlinearProblem::create(F, f);          // -lap u + u^3 = f
   NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = "poisson_", .rtol = 1e-12});
   solver.set_problem(problem);
   Form x = V->zeros();
   NonlinearSolveResult r = solver.solve(x);               // r.iterations, r.linear_iterations, ...

   problem->set_coefficients(1, h);                        // backward Euler: Y + h F(Y) = u^n
   problem->rhs()[0] = un.copy();
   solver.solve(Y);

.. code-block:: python

   u = dl.Expr.argument(V, "u")
   F = dl.ComposedOperator(dl.hodge_laplacian(V)(u) + u * u * u, [u])
   problem = dl.NonlinearProblem(F, f)
   solver = dl.NonlinearSolver(prefix="poisson_", rtol=1e-12)
   solver.problem = problem
   x = V.zeros()
   result = solver.solve(x)              # result.iterations, result.linear_iterations, ...
   solver.snes                           # the petsc4py.PETSc.SNES

``set_problem()`` assembles the first Jacobian matrices at the zero state;
every solve then refills them at its iterates. When the Jacobian is not
defined at zero (a logarithm of the state, a division by a density), give a
state where it is: ``solver.set_problem(problem, x0)`` in C++ (a ``Form`` or
``MultiForm`` of the domain) and ``solver.set_problem(problem, x0)`` in
Python.

Python subclasses of :py:class:`~declib.operators.NonlinearOperator` and
:py:class:`~declib.operators.LinearOperator` can be the operator; they are
called back from C++ for every residual and Jacobian.

Jacobians
~~~~~~~~~

The Jacobian is :math:`\sigma S + \tau\, DF(x)`, exact or approximate as
:cpp:func:`declib::ComposedOperator::jacobian` builds it. The
:cpp:enum:`declib::JacobianMode` chooses the matrices the ``SNES`` gets:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Mode
     - ``Amat`` (Newton operator)
     - ``Pmat`` (preconditioner)
   * - ``Exact``
     - exact Jacobian, assembled
     - the same matrix
   * - ``ExactMatrixFree``
     - exact Jacobian, matrix-free
     - approximate Jacobian, assembled
   * - ``FiniteDifference``
     - finite differences of the residual (``MatCreateSNESMF``)
     - approximate Jacobian, assembled
   * - ``Piecewise``
     - exact Jacobian where there is one, else the derivative of the active
       branch (:cpp:enumerator:`declib::Linearization::Piecewise`), assembled
     - the same matrix
   * - ``Approximate``
     - approximate Jacobian, assembled
     - the same matrix

The default, ``Auto``, is ``Exact`` when every node of :math:`F` has an exact
derivative and ``FiniteDifference`` otherwise: Jacobian-free Newton–Krylov
preconditioned with the approximate Jacobian, which keeps Newton's
convergence for WENO advection without differentiating the WENO weights.
``Approximate`` is a Picard iteration there (a graph still linearizes
exactly every node that has an exact derivative, unless that derivative is
dense once assembled). The WENO5 preset has the exact
Jacobian (the chain rule through its domain-mean epsilon), but that
Jacobian couples every cell (``has_dense_jacobian``): ``Auto`` resolves to
``ExactMatrixFree`` there, Newton with the exact Jacobian applied
matrix-free and the sparse Picard Jacobian (frozen weights and epsilon) as
preconditioner. In a backward Euler step of its advection at a CFL number
of about 1 it takes Newton's 4 or 5 steps where the frozen weights alone
take 8 or 13. ``Exact`` and ``Piecewise`` assemble the dense matrix, which
is only affordable on small grids.
``Piecewise`` is Newton's method for residuals that are smooth between
kinks (WENO-Z, limiters, upwind sides): the derivative of the branch
active at the iterate, assembled, so that it can be factored. It refuses
graphs with a node that has no such derivative (block stencils on grids
with walls, with an epsilon scaled by the domain mean or a limiter that
reads a reference state) with a ``TypeError``. In a backward Euler step of WENO5-Z
advection at a CFL number of 2 (``benchmarks/derivative_benchmark -part
newton``, see :ref:`cost-of-derivatives`), it takes about half the steps of
Picard and less time than Picard or Jacobian-free Newton–Krylov; for a
limiter, whose frozen-coefficient Picard operator is already the derivative
of the active branch, the two coincide. At a kink a line search can stall,
and full steps (``-snes_linesearch_type basic``) can cycle: which works
better depends on the problem. A residual that jumps (TENO's sharp cutoff
switches stencils discontinuously) stalls every method at the size of its
jumps.
:cpp:func:`declib::NonlinearProblem::set_preconditioner` replaces the
assembled ``Pmat`` of every mode by a fixed linear operator.

The Jacobian operators are built once per problem at an internal point,
which each Jacobian evaluation moves to the Newton iterate before refilling
the assembled matrices in place. The Jacobian reads :math:`\sigma` and
:math:`\tau` when it is applied or assembled, so changing them between solves
(a new step size) refills the same matrices; only making :math:`\sigma` zero
or nonzero, a new shift operator or a new mode rebuilds them at the next
solve.
A refill can change the sparsity of a matrix in place (an upwind side or a
limiter branch that switched); the solvers then make the preconditioner,
and those of its inner solvers (field splits, redundant, block Jacobi), redo
their symbolic phase, since PETSc's nonzero state of the matrix may not tell
the change.

:cpp:func:`declib::NonlinearProblem::set_preconditioner_builder` gives a
preconditioner operator that follows the Newton iterate: the builder is
called once with the solver's linearization point and returns an operator
holding it by reference, such as a Picard operator with coefficients frozen
at the iterate or the Jacobian of a simpler model; it is assembled as
``Pmat`` and refilled at every Newton step. For Jacobian-free Newton–Krylov
on :math:`-\Delta u + u^3 = f`:

.. code-block:: python

   problem.jacobian_mode = dl.JacobianMode.FINITE_DIFFERENCE
   cube = dl.PointwiseMap.power(V, 3)
   problem.set_preconditioner_builder(lambda x: L + cube.jacobian(x))   # L + 3 diag(x^2)

.. _multi-form-residuals:

Operators on forms and multi-forms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A :cpp:class:`declib::NonlinearOperator` takes forms or multi-forms, as
the problems and solvers do. An operator on forms (the library's
``LieDerivative``, ``PointwiseMap``, ``KineticEnergy`` and subclasses that
override the form methods) is the one-component case of the multi-form
interface: ``domains()``, ``ranges()``, ``apply``, ``jacobian`` and
``approximate_jacobian`` on :cpp:class:`declib::MultiForm` objects wrap its
form methods. An operator on multi-forms (a subclass that overrides the
multi-form methods) is a map
:math:`G : V_0 \times \dots \times V_{m-1} \to W_0 \times \dots \times W_{k-1}`
whose linearizations are :cpp:class:`declib::MultiOperator` objects; with
one component it takes forms too.

:cpp:func:`declib::NonlinearOperator::from_functions` builds one from
functions, on forms or on multi-forms, for the residuals that are not
expressions of the library's operators: the tendency of a model assembled
in an application, the stacked stage equations of an implicit Runge–Kutta
method. Its linearizations, at a point held by reference, are optional:

- the exact Jacobian (``has_exact_jacobian()``); the default mode is then
  ``Exact``;
- an approximate linearization (a Picard operator, frozen coefficients);
  the default mode is then ``FiniteDifference``, assembling it as ``Pmat``;
- neither (``has_approximate_jacobian()`` is false): ``FiniteDifference``
  with no preconditioner matrix, so the ``KSP`` gets ``PCNONE``
  (Jacobian-free Newton–Krylov). A preconditioner operator or builder set
  on the problem is still assembled as ``Pmat``.

:cpp:func:`declib::NonlinearOperator::from_composed` gives a
:cpp:class:`declib::ComposedOperator` as an operator on multi-forms: a
nonlinear problem built from a composed operator holds it this way.

.. code-block:: cpp

   auto G = NonlinearOperator::from_functions(
       W, W,
       [&](const MultiForm& x, MultiForm& y) { model.tendency(x, y); },
       [&](const MultiForm& x) { return model.linearization(x); });    // optional
   auto problem = NonlinearProblem::create(G, un);
   problem->set_coefficients(1, -h * a_ii);                            // Y - h a_ii G(Y) = r

A :cpp:class:`declib::LinearProblem` takes an operator whose declared
:cpp:func:`declib::NonlinearOperator::structure` is ``Linear`` or
``Affine`` and that has an exact Jacobian, with a form or multi-form
right-hand side: the Jacobian is the matrix, and for an affine map
:math:`G(0)` moves to the right-hand side, as for an affine composed
operator.

.. code-block:: python

   G = dl.NonlinearOperator.from_functions(W, W, lambda x, y: model.tendency(x, y),
                                           jacobian=lambda x: model.linearization(x))
   problem = dl.NonlinearProblem(G, un)

``check_jacobian`` on multi-forms gives the Taylor remainders of either
linearization: they fall by about 4 per halving of the step for the
derivative and by about 2 for a first-order approximation.

Boundary conditions in nonlinear problems
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Essential conditions of the domain spaces hold the prescribed values: the
solution starts from them, the residual of a constrained value :math:`i` is
:math:`x_i - g_i`, and the assembled Jacobians have the rows and columns of
the identity there (as :cpp:func:`declib::apply_essential` makes them), so
Newton keeps the values fixed and a symmetric Jacobian stays symmetric. The
natural boundary data and exterior values of the solution form passed to
``solve`` are read by every residual evaluation, so a Poisson problem with
natural data solved as a nonlinear problem converges at second order and
agrees with the linear solve.

Block systems
~~~~~~~~~~~~~

A composed operator with several arguments and outputs gives a block system
on multi-forms. Its Jacobian is a ``MATNEST`` and the ``KSP`` of the ``SNES``
uses ``PCFIELDSPLIT`` with splits named after the components, as for linear
block systems (:ref:`block-systems`), with the same ``field_splits`` groups
(:cpp:member:`declib::NonlinearSolverOptions::field_splits`).

:cpp:func:`declib::NonlinearProblem::set_schur_preconditioner` takes a
builder of the Schur complement preconditioner of a two-component system:
it is called once with the Jacobian operator the solver assembles as
``Pmat``, which follows the iterate, and the operator it returns is
assembled and refilled at every Newton step. :cpp:func:`declib::schur_complement`
is such a builder; with it, a nonlinear mixed problem whose first diagonal
block is a diagonal star takes one or two outer Krylov iterations per Newton
step.

.. code-block:: cpp

   problem->set_schur_preconditioner(schur_complement);

Safeguarded Anderson iteration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a residual :math:`F(x) = x - G(x)` of a fixed-point map :math:`G` (a
limited sweep, a Picard step), ``NonlinearSolverOptions::anderson`` with a
positive ``depth`` replaces the ``SNES`` type by type-II Anderson mixing of
the plain steps :math:`x - \beta F(x)` over the last ``depth`` differences,
in the least-squares norm of diagonal ``weights``. Its step check
``admissible`` sees each mixed iterate before the residual is evaluated
there and may reject it, which puts the plain step in its place
(:cpp:member:`declib::NonlinearSolveResult::rejected_steps` counts them):
a map whose outputs stay in a domain (positive densities, an entropy bound)
is never evaluated outside it. ``delay`` runs plain steps first, and
``finish_with_update`` returns the plain step of the last iterate, an output
of the map. PETSc's ``SNESANDERSON`` has no such hook (it uses no line
search, and ``SNESSetUpdate`` cannot change its iterate), so the iteration
runs on a ``SNESSHELL``: the convergence test and ``-snes_monitor`` apply,
``-snes_type`` does not, and no Jacobian is built.

.. code-block:: cpp

   NonlinearSolverOptions o{.rtol = 1e-10, .max_it = 200};
   o.anderson = {.depth = 3, .delay = 2, .finish_with_update = true, .weights = w,
                 .admissible = [&](const MultiForm& x) { return in_bounds(x); }};
   NonlinearSolver solver(PETSC_COMM_WORLD, o);

Examples
~~~~~~~~

``examples/nonlinear_poisson.py`` solves :math:`-\Delta u + u^3 = f` with
essential conditions by Newton's method: five iterations, with the residual
norm falling as :math:`10^{-2} \to 10^{-6} \to 10^{-11}` at the end, and a
second-order error (rate 2.00). ``examples/advection.cpp`` runs the
energy-conserving implicit midpoint method by solving the stage equation
:math:`Y + \tfrac{\Delta t}{2} A Y = q^n` with a ``NonlinearProblem`` built
from the linear operator :math:`A` (:math:`\sigma = 1`,
:math:`\tau = \Delta t/2`); the energy changes by about :math:`10^{-15}`
over 50 steps.


.. _eigenvalue-problems:

Eigenvalue problems
-------------------

:cpp:class:`declib::EigenProblem` holds :math:`A x = \lambda x` or
:math:`A x = \lambda B x`, and :cpp:class:`declib::EigenSolver` finds the
eigenpairs nearest a target :math:`\sigma` with a SLEPc ``EPS``. SLEPc is
optional: PETSc configured with ``--download-slepc`` provides it, the CMake
option ``DECLIB_ENABLE_SLEPC`` (``AUTO``, ``ON`` or ``OFF``) decides, and
:cpp:func:`declib::EigenSolver::available` tells. Without it the problems
still build, and the solver throws.

.. code-block:: cpp

   // The lowest eigenvalues of the 0-form Laplacian with zero boundary values.
   auto V = M->space(0, Orientation::Straight)->with_essential({EssentialCondition{}});
   OpPtr d = ExteriorDerivative::create(V);
   auto problem = EigenProblem::create(transpose(d) * W1 * d, W0); // Hermitian by default
   EigenSolver solver(PETSC_COMM_WORLD, {.count = 6, .target = -1});
   solver.set_problem(problem);
   const EigenResult& r = solver.solve();
   Form x(V);
   solver.eigenvector(0, x); // normalized in the W0 inner product

.. code-block:: python

   solver = dl.EigenSolver(count=6, target=-1)
   solver.problem = dl.EigenProblem(s0 @ dl.hodge_laplacian(V0), s0)
   solver.solve()
   lam, x = solver.eigenvalues, solver.eigenvector(0)

Here ``W0`` and ``W1`` are the inner-product weights (diagonal operators on
the forms themselves); a pencil of an assembled star and the star applied
to an operator, :math:`(\star_0 \Delta, \star_0)`, is the same problem.

**The problem.** :math:`A` and :math:`B` are operators on forms or block
operators with the same domain, whose ranges have the sizes of the domain
component by component (a range may be a dual space). A problem is
:cpp:enumerator:`declib::EigenProblemType::Hermitian` (the default:
:math:`A` and :math:`B` symmetric, :math:`B` positive definite where it is
not zero; the solver checks the symmetry) or
:cpp:enumerator:`declib::EigenProblemType::NonHermitian`, whose eigenvalues
come in complex conjugate pairs: ``EigenResult::imaginary`` holds the
imaginary parts and ``eigenvector(i, re, &im)`` both parts of a vector.
The Hodge Laplacian :math:`\star^{-1} d^\dagger \star d` itself is not
symmetric where the weights vary; it can be solved as a non-Hermitian
standard problem, or as the symmetric pencil above.

**Essential conditions** of the domain spaces are homogeneous: the
eigenvectors vanish on the constrained values. Both matrices are
restricted to the free values (``MatCreateSubMatrix``), which, unlike
zeroing rows and columns with a unit diagonal, adds no spurious
eigenvalue.

**Shift and invert.** The eigenvalues nearest the target are found by
shift-and-invert (``STSINVERT``), with :math:`A - \sigma B` factored once:
MUMPS (Cholesky for Hermitian problems, with a pivoting threshold
``-mat_mumps_cntl_1 1e-6`` and workspace ``-mat_mumps_icntl_14 200``) when
PETSc has it, else PETSc's LU on one rank and ``PCREDUNDANT`` on several.
Options under ``<prefix>st_`` change the factorization, options under the
prefix the eigensolver (``-eps_view``, ``-eps_type``). The target must not
be an eigenvalue; for the Hodge Laplacian, whose spectrum is non-negative
with harmonic forms at zero, ``-1`` gives the smallest eigenvalues, zero
modes first. A target inside the spectrum gives the nearest eigenvalues on
both sides. PETSc's own LU does not pivot, so without MUMPS
:math:`A - \sigma B` also needs nonzero pivots (definite and symmetric
quasi-definite matrices have them).

**Growth rates.** With ``which``
:cpp:enumerator:`declib::EigenWhich::LargestReal` (Python: ``which="largest-real"``) the solver
finds the eigenvalues with the largest real part, largest first: the growth
rates of the modes of :math:`x_t = A x`, whatever their frequencies. A
non-Hermitian problem with at most ``dense_size`` (1500) values is solved
completely with LAPACK. For a larger one the solver finds the eigenvalues of
largest magnitude of :math:`e^{\tau A}`, applied as a product of
Taylor polynomials of :math:`A`; :math:`\tau` is ``time``,
by default :math:`30/\|A\|_\infty`. Fast neutral waves do not get in the way
there, as they would for a target on the real axis, but modes with equal
growth rates do not separate: ask for few eigenvalues, and only of operators
with growing modes. Such a problem takes no :math:`B`.

.. code-block:: cpp

   auto problem = EigenProblem::create(J, nullptr, EigenProblemType::NonHermitian);
   EigenSolver solver(PETSC_COMM_WORLD, {.count = 2, .which = EigenWhich::LargestReal});

**Repeated eigenvalues.** Krylov-Schur finds copies of an exactly repeated
eigenvalue only through rounding errors, and box spectra have many. The
solver asks SLEPc for :math:`2\,\mathrm{count} + 4` pairs, returns every
copy of the last wanted eigenvalue (``complete_eigenspaces``), and for
Hermitian problems checks the multiplicity (``check_multiplicity``): a
second solve, with the eigenvectors found up to a cutoff in the gap above
the wanted ones deflated, looks for one more below the cutoff, and if one
is found the solve is repeated with twice as many pairs (up to
``max_attempts`` solves). On a periodic square, asking for two eigenvalues
returns the zero mode and all four copies of the first nonzero one.

**Mixed pencils.** When :math:`B` vanishes on some components (every
block in their rows and columns is null,
:cpp:func:`declib::EigenProblem::constraint_components`), the pencil has
infinite eigenvalues there. This is the mixed Hodge Laplacian, with
:math:`\sigma = \delta u` as an unknown:

.. math::

   \begin{pmatrix} -W_{k-1} & D^T W_k \\ W_k D & D^T W_{k+1} D \end{pmatrix}
   \begin{pmatrix} \sigma \\ u \end{pmatrix}
   = \lambda \begin{pmatrix} 0 & 0 \\ 0 & W_k \end{pmatrix}
   \begin{pmatrix} \sigma \\ u \end{pmatrix}.

SLEPc's Lanczos in the semi-inner product of a singular :math:`B` can break
down on vectors without a :math:`u` part, so the solver inverts by hand on
the components :math:`u` where :math:`B` is nonzero:
:math:`T y = [(A - \sigma B)^{-1} B y]_u` has the eigenvalues
:math:`1/(\lambda - \sigma)` of the finite eigenvalues and no others. A
Hermitian problem gives SLEPc the symmetric pencil
:math:`(B_{uu} T, B_{uu})` (its solve with :math:`B_{uu}` takes the prefix
``<prefix>mass_``: Jacobi when :math:`B_{uu}` is diagonal), a non-Hermitian
one :math:`T` itself. The eigenvectors come back whole,
:math:`x = (\lambda - \sigma)(A - \sigma B)^{-1} B y`, flux included, with
the :math:`u` part normalized in the :math:`B_{uu}` inner product. With
:math:`\sigma` below the spectrum, :math:`A - \sigma B` is symmetric
quasi-definite, which the MUMPS defaults above are for.
