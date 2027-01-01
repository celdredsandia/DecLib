Linear operators: exterior derivative, Hodge star
=================================================

A :cpp:class:`declib::LinearOperator` maps one form space to another. The two
first-order operators of exterior calculus are the exterior derivative, which
is topological, and the Hodge star, which carries the metric. Everything else
on this page is built from them with the operator algebra.

The operator interface
----------------------

Every linear operator :math:`A : V \to W` can

- apply itself, ``A->apply(x, y)`` or ``(*A)(x)`` (``A(x)`` in Python);
- apply the transpose of its coefficient matrix,
  :cpp:func:`declib::LinearOperator::apply_transpose`;
- give its adjoint under the duality pairing,
  :cpp:func:`declib::LinearOperator::pairing_adjoint`, an operator
  :math:`A^\dagger : W^* \to V^*` with
  :math:`\langle A x, \beta \rangle = \langle x, A^\dagger \beta \rangle`
  exactly (see :doc:`pairings`);
- present itself to PETSc as a ``MATSHELL``
  (:cpp:func:`declib::LinearOperator::shell`) or as an assembled sparse
  matrix (:cpp:func:`declib::LinearOperator::assemble`), so ``KSP``, ``SNES``
  and ``TS`` use it directly.

Operators combine into new ones. Types are checked when the combination is
built, so a mismatched composition throws :cpp:class:`declib::TypeError` (or
a Python ``TypeError``) before anything runs.

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Operation
     - C++
     - Python
   * - Composition :math:`AB`
     - ``A * B``
     - ``A @ B``
   * - Sum, difference, scaling
     - ``A + B``, ``A - B``, ``2.0 * A``
     - ``A + B``, ``A - B``, ``2.0 * A``
   * - Coefficient transpose :math:`A^T`
     - :cpp:func:`declib::transpose`
     - ``A.T``
   * - Pairing adjoint :math:`A^\dagger`
     - ``A->pairing_adjoint()``
     - ``A.pairing_adjoint()``
   * - Identity
     - :cpp:func:`declib::identity`
     - :py:func:`declib.operators.identity`
   * - Diagonal :math:`y_i = d_i x_i`
     - :cpp:func:`declib::diagonal`
     - :py:func:`declib.operators.diagonal`
   * - Inverse
     - :cpp:func:`declib::inverse`
     - :py:func:`declib.operators.inverse`

:cpp:func:`declib::inverse` is exact for diagonal operators (such as the
diagonal Hodge star) and a ``KSP`` solve otherwise, configured with
:cpp:struct:`declib::KSPOptions` and the PETSc options database. It is a
:cpp:class:`declib::LinearSolver` inside an operator; solve systems with
boundary conditions, null spaces or block structure with
:cpp:class:`declib::LinearProblem` and :cpp:class:`declib::LinearSolver`
directly (:doc:`solvers`).

The capability contract
~~~~~~~~~~~~~~~~~~~~~~~

Every operator of the library, including the composites above, provides the
same set of capabilities, and one test (``tests/test_contract.cpp``) checks
them all against each other for every operator:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Capability
     - C++
     - Python
   * - Action
     - ``A->apply(x, y)``
     - ``A(x)``, ``A.apply(x, y)``
   * - Adjoint action (coefficient transpose)
     - :cpp:func:`declib::LinearOperator::apply_transpose`
     - ``A.apply_transpose(y, x)``
   * - Adjoint action (pairing adjoint)
     - ``A->pairing_adjoint()->apply(b, a)``
     - ``A.pairing_adjoint()(b)``
   * - Assembly
     - :cpp:func:`declib::LinearOperator::assemble`
     - ``A.assemble()``
   * - Adjoint assembly
     - :cpp:func:`declib::LinearOperator::assemble_transpose`
     - ``A.assemble_transpose()``
   * - Reassembly in place
     - :cpp:func:`declib::LinearOperator::assemble_into`
     - ``A.assemble_into(mat)``

The adjoint actions are matrix-free wherever the action is: the exterior
derivative, the Hodge stars, the trace and the frozen-argument wedge and
interior products (including the frozen-weight linearization of WENO) all
have transposed kernels, so reverse-mode differentiation through them never
assembles a matrix. ``assemble_into`` refills a matrix returned earlier by
``assemble``, keeping the same PETSc object, which is what a ``KSP`` or
``SNES`` holding it needs after a frozen form changed; if the sparsity
pattern changed too (an upwind side that flipped), the matrix grows to the
new pattern. :cpp:func:`declib::LinearOperator::is_identity` is true for
:cpp:func:`declib::identity` and its compositions and unit multiples.
Nonlinear operators add their Jacobian, its action and its adjoint action,
see :doc:`products`.

Exterior derivative
-------------------

:cpp:class:`declib::ExteriorDerivative` maps :math:`k`-forms to
:math:`(k+1)`-forms of the same orientation. It reads only the topology and
the grid mapping, never the geometry. On a cell :math:`\sigma` spanning the
sorted axes :math:`b_0 < b_1 < \dots`,

.. math::

   (d\omega)_\sigma = \sum_m (-1)^m \left( \omega_{\sigma^+_{b_m}} - \omega_{\sigma^-_{b_m}} \right),

where :math:`\sigma^\pm_b` are the faces of :math:`\sigma` at the high and
low end of axis :math:`b`. The formula is the same on the primal and on the
dual complex, because both orient their cells by sorted axes (see
:doc:`structured-grids`). It is the coboundary,
:math:`d_k = \partial_{k+1}^T`, so

- :math:`d \circ d = 0` holds to round-off;
- Stokes' theorem :math:`\langle d\alpha, c \rangle = \langle \alpha, \partial c \rangle`
  holds exactly on every chain :math:`c`;
- :math:`d` commutes with the de Rham map, :math:`d\,R(\omega) = R(d\omega)`,
  up to the quadrature error of :math:`R`.

On a non-periodic grid, the derivative of a form hosted on the dual complex
reads the extended dual boundary cells, which hold the natural boundary data
(zero unless set, see :doc:`boundary-conditions`).

Summation by parts holds exactly for forms of complementary type:

.. math::

   \langle d\alpha, \beta \rangle = (-1)^{k+1} \langle \alpha, d\beta \rangle

for a :math:`k`-form :math:`\alpha`, with the derivative on the right taken
on the opposite complex. This is the pairing adjoint of :math:`d`, and
``pairing_adjoint()`` returns it as an exterior derivative, without building a
transpose.

:cpp:class:`declib::ExteriorDerivative` takes scalar forms and forms valued
in a trivial bundle :math:`\mathbb{R}^r`. Tangent- and cotangent-valued
forms use the covariant exterior derivative below.

.. code-block:: cpp

   auto V1 = M->space(1, Orientation::Straight);
   auto d1 = ExteriorDerivative::create(V1);          // straight 1-forms -> straight 2-forms
   Form w  = V1->from_function(omega, FieldKind::OneForm);   // dx-coefficients of a 1-form
   Form dw = (*d1)(w);
   auto dT = d1->pairing_adjoint();                   // d on twisted (n-2)-forms, sign (-1)^(k+1) = +1

Forms on the boundary have their own exterior derivative,
:cpp:class:`declib::BoundaryExteriorDerivative`, described in
:doc:`boundary-conditions`; ``ExteriorDerivative`` rejects boundary spaces.

.. _covariant-exterior-derivative:

Connections and the covariant exterior derivative
-------------------------------------------------

A form valued in a vector bundle :math:`E` (:cpp:class:`declib::Bundle`:
tangent, cotangent or trivial) stores one fiber element per cell, in a frame
attached to that cell. Its derivative compares fibers at a cell and at the
cells in its boundary, which needs the parallel transport
:math:`U(\tau \to \sigma)` between their frames: a
:cpp:class:`declib::Connection`. The covariant exterior derivative
:cpp:class:`declib::CovariantExteriorDerivative` maps :math:`E`-valued
:math:`k`-forms to :math:`E`-valued :math:`(k+1)`-forms of the same
orientation,

.. math::

   (d^\nabla \alpha)_\sigma = \sum_{\tau \in \partial\sigma} [\sigma : \tau]\, U(\tau \to \sigma)\, \alpha_\tau ,

with :math:`[\sigma : \tau]` the incidence signs of :math:`d`.

**The trivial connection.** Every geometry in DecLib++ is a domain of
:math:`\mathbb{R}^n`, and bundle-valued forms are expressed in the global
Cartesian frame: :math:`\partial_1, \dots, \partial_n` for tangent vectors,
:math:`dx^1, \dots, dx^n` for covectors and the standard basis for
:math:`\mathbb{R}^r`. The frame is the same at every cell, so the
Levi-Civita connection of :math:`\mathbb{R}^n` transports by the identity,
:math:`U = I`. That is :cpp:class:`declib::TrivialConnection`. It does not
read the geometry, so it is the same on uniform, rectilinear and curvilinear
grids. With it

- :math:`d^\nabla` is :math:`d` applied to each fiber component, value for
  value;
- the connection is flat, so :math:`d^\nabla \circ d^\nabla = 0` to
  round-off;
- :math:`d^\nabla` commutes with the de Rham map, component by component;
- its pairing adjoint is exact, :math:`(-1)^{k+1} d^\nabla` on the dual
  bundle (tangent and cotangent swap) and the opposite complex.

:cpp:func:`declib::DiscreteManifold::connection` returns the connection
used for a bundle: one passed to :cpp:func:`declib::DiscreteManifold::create`
for that bundle, otherwise the trivial connection. Connections whose
transport is not the identity, such as those of non-Cartesian frames or of
curved surfaces, are not implemented yet; ``CovariantExteriorDerivative``
throws for them.

The codifferential and the Hodge Laplacian below use :math:`d^\nabla` on
tangent- and cotangent-valued forms, so with the trivial connection they act
componentwise too.

.. code-block:: cpp

   auto T  = Bundle::tangent(M->dimension());
   auto V0 = M->space(0, Orientation::Straight, T);       // vector fields at vertices
   auto dn = CovariantExteriorDerivative::create(V0);     // -> tangent-valued 1-forms
   Form grad_u = (*dn)(u);                                // the gradient of each component
   bool flat = M->connection(T)->is_flat();               // true
   OpPtr L = hodge_laplacian(V0);                          // vector Laplacian, built from d_nabla

.. code-block:: python

   T = dl.Bundle.tangent(M.dimension)
   V0 = M.space(0, dl.Orientation.STRAIGHT, T)
   dn = dl.CovariantExteriorDerivative(V0)
   grad_u = dn(u)
   assert M.connection(T).is_trivial

Hodge star
----------

:cpp:class:`declib::HodgeStar` maps :math:`k`-forms to :math:`(n-k)`-forms of
the opposite orientation. Under either grid mapping both live on the same
primal cells, one as primal cells and one as the dual cells crossing them, so
the default ``HodgeScheme::Diagonal`` is a pointwise scaling. For a cell
:math:`\tau` spanning the axes :math:`Q` and its partner :math:`\tau'` on the
other complex, spanning :math:`Q^c`,

.. math::

   (\star\alpha)_{\tau'} = s_Q\, \frac{|\tau'|}{|\tau|}\, \alpha_\tau,

where :math:`s_Q` is the sign of :math:`dx^Q \wedge dx^{Q^c}` and
:math:`|\cdot|` is the measure of a cell (length, area, volume, 1 for a
vertex). Half cells at a non-periodic boundary have half measures. The
scheme builds the star on the opposite complex from the same measures, so
:math:`\star\star = (-1)^{k(n-k)}` holds exactly and the inverse of a star is
the star of the opposite type up to sign. It is exact for forms that are
constant on each cell pair and second-order accurate in general.

This is the star of the domain. On a grid with boundaries it maps primal
cells to the dual cells crossing them, half cells included, and never reaches
the extended dual cells that lie in the boundary. Those are paired with the
primal boundary cells by the boundary star
:cpp:class:`declib::BoundaryHodgeStar`, a linear operator between boundary
form spaces (:cpp:class:`declib::BoundaryFormSpace`) that uses measures in the
boundary (codimension 1): diagonal by default, the codimension-1 version
of the Galerkin, discrete geometric or metric-averaged star on curved or
non-orthogonal boundaries, and a sparse summation-by-parts star for the
``Sbp`` variant (:ref:`sbp-hodge-star`); see :ref:`boundary-pairings`.
Domain forms reach the boundary through the trace
(:cpp:class:`declib::Trace`) or their natural boundary data
(:cpp:func:`declib::Form::boundary_values`).

The diagonal star needs an orthogonal geometry
(:cpp:func:`declib::Geometry::is_orthogonal`): a rectilinear geometry, or a
mapped geometry with an orthogonal map such as polar coordinates or a
stretched grid, where the measures are those of the curved cells and
materials are averaged over the curved diamonds (see
:ref:`orthogonal-maps`); on any other mapped geometry it throws
:cpp:class:`declib::TypeError`. Higher-order stars, and the Galerkin,
discrete geometric, metric-averaged and collocation stars, which work on
any mapped geometry, are described below.

.. code-block:: python

   V1 = M.space(1, dl.Orientation.STRAIGHT)
   s1 = dl.HodgeStar(V1)                  # straight 1-forms -> twisted (n-1)-forms
   s1_inv = dl.inverse(s1)                # exact: the star is diagonal

.. _high-order-hodge-stars:

High-order Hodge stars
~~~~~~~~~~~~~~~~~~~~~~

``HodgeScheme::HighOrder`` gives stars of order 4 or 6 on a
:cpp:class:`declib::stag::RectilinearGeometry`, chosen with a
:cpp:struct:`declib::HodgeOptions` (``HodgeOptions::high_order(order,
variant)``; every function that takes a ``HodgeScheme`` also takes the
options). The degrees of freedom are integrals over cells, so the star of
a form on a cell :math:`\tau` spanning the axes :math:`S` first turns the
cell integrals into point values at the cell centres with a one-dimensional
cell-average-to-point deconvolution along each axis of :math:`S`, and then
multiplies by the measure of the target cell:

.. math::

   (\star\alpha)_{\tau'} = s_Q\, |\tau'| \Big(\prod_{a \in S} D_a\Big) \frac{\alpha}{|\tau|} ,
   \qquad
   D^{(4)} = \tfrac{1}{24}[-1,\ 26,\ -1], \quad
   D^{(6)} = \tfrac{1}{1920}[9,\ -116,\ 2134,\ -116,\ 9],

with :math:`D_a` acting along axis :math:`a` on the neighbouring cells of
the same family. This is ``HighOrderVariant::Pam``, the stars of PAM
combined as a tensor product (PAM adds the axes instead, which drops the
cross term :math:`\delta_x^2\delta_y^2/576` of :math:`H_2` and is only fourth
order for multi-axis cells at "sixth" order). It is exact to the order
when the target cells are points; as an integral over a larger target cell
it is second order, because the point value at the centre stands for the
mean. ``HighOrderVariant::Full`` also convolves along the target cell's
axes with :math:`C^{(4)} = \tfrac{1}{24}[1,\ 22,\ 1]` or
:math:`C^{(6)} = \tfrac{1}{5760}[-17,\ 308,\ 5178,\ 308,\ -17]`, which gives
the integral over the target cell to the order for every degree.

``HighOrderVariant::Sbp`` is a summation-by-parts variant, with its own
wall treatment and its own reading of dual cochains; it is described in
:ref:`sbp-hodge-star`. The rest of this section is about ``Pam`` and
``Full``.

**One stencil per pair, and its inverse.** Of the two stars of a
primal-dual pair (primal :math:`k_s`-cells and the dual cells crossing them)
only one is the sparse stencil above; the other direction is its exact
inverse, up to the sign :math:`(-1)^{k(n-k)}`, applied by a Krylov solve
(``HodgeStar::is_sparse()`` tells which). So :math:`\star\star = (-1)^{k(n-k)}`
holds exactly, as for the diagonal star, and the codifferential built from
the same options is the exact adjoint of :math:`d` in the inner products of
those stars. By default the stencil goes on the direction whose source
cells span more axes, primal to dual on a tie, which gives PAM's
:math:`H_1`, :math:`H_2` and :math:`\bar H_2`; ``HodgeOptions::sparse_from``
picks the source complex of the stencil per pair instead. The stencil is a
small perturbation of the diagonal star (condition number below 2 after
diagonal scaling), so the inverse is a matrix-free Krylov solve
preconditioned by the diagonal star, which converges in a few iterations.
The stencil assembles (up to :math:`5^n` entries per row); its inverse is
dense, and ``assemble()`` on it throws ``TypeError``.

**Walls.** On a non-periodic axis with a uniform layout (``UniformPrimal``
or ``UniformDual``) the stencil is **symmetrically truncated**. Along each axis the one-dimensional factor is a graph on the
cells of one family: a coupling between two cells is kept only if both are
regular (inside the domain, of the uniform width and centred where their
neighbours expect them), and the weight of every removed coupling moves to
the diagonal. So the factor stays symmetric, strictly diagonally dominant
with a positive diagonal (hence positive definite), and reproduces
constants; the irregular cells next to a wall (the half dual cells on
uniform primal cells, the :math:`3h/2` primal cells and the cut dual cells
on uniform dual cells) keep only the diagonal entry, the diagonal star.

On a **shifted** axis (``ShiftedDual`` or ``ShiftedBoth``, see
:doc:`structured-grids`) the rows next to each wall come instead from
precomputed **closure blocks**: symmetric, positive definite, with the
bandwidth of the interior stencil, and exact for linear functions on that
layout's positions. That exactness is what the moved vertices make
possible: with the uniform cell measures no symmetric block can be both
accurate and consistent with them. The blocks are generated by
``tools/generate_hodge_closures.py`` (3 rows per wall at order 4, 4 at
order 6), the high wall mirrors the low one, and the wall vertex cell stays
decoupled, as essential conditions need. A shifted axis needs at least 10
cells at order 4 and 12 at order 6, for the two blocks and an interior
row; ``create`` throws ``TypeError`` below that.

Every identity above (:math:`\star\star = \pm 1`, symmetry and positivity,
the adjoint codifferential) holds unchanged on bounded grids of every
layout.

**Accuracy.** On periodic grids, the star of the de Rham map against the
de Rham map of the continuum star converges at orders 4 and 6 for every
degree with ``Full`` (both directions), and with ``Pam`` for 0-forms and
:math:`n`-forms (second order for the degrees in between); the Hodge
Laplacian built from ``Full`` stars converges at the order of the stars.
On bounded grids (``test_hodge_star.cpp``):

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * -
     - uniform layouts (truncation)
     - shifted layouts (closures)
   * - interior rows
     - order 4 or 6
     - order 4 or 6
   * - rows next to a wall
     - first order (max norm), about 3/2 (RMS), as the diagonal star
     - second order (4/2 and 6/2)
   * - wall vertex cells
     - first order
     - first order (decoupled)
   * - Poisson, 0-forms
     - second order (third at cell centres on uniform primal cells)
     - third order on both mappings, errors 5–10x smaller

For third-order Poisson solutions on bounded grids, pick a shifted layout.
The decoupled wall vertex row is first order, so a Neumann problem, whose
wall vertex values are unknowns, stays second order; see ``TODO.md``.

**Boundary star.** :cpp:class:`declib::BoundaryHodgeStar` with these options is
on each face the star of the face: the same one-dimensional factors along the
tangential axes, times :math:`|\sigma'_F| / |\sigma|`, with the same symmetric
truncation or closures at the edges of the face. It is sparse, symmetric and
positive definite from primal-hosted boundary forms, always in that direction
(``sparse_from`` does not apply), and the diagonal ratio for the boundary
0-forms of ``Pam`` and in 1D. The dual-hosted direction is its inverse, a CG
solve. :cpp:func:`declib::natural_load` uses it, so weak forms take natural data
with these stars: the largest error then falls as with essential data, first
order in :math:`du` on uniform layouts, second order on shifted ones
(``test_natural_load.cpp``). In such a weak form set ``sparse_from`` to
``Complex::Primal`` for every pair, so that the star is the mass matrix.

**Limits.** Order 6 needs a topology stencil width of 2. Materials have no
high-order version yet. Order 2 is the diagonal star.

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::high_order(4, HighOrderVariant::Full);
   auto s1 = HodgeStar::create(M->space(1, Orientation::Straight), h);
   OpPtr L = hodge_laplacian(M->space(1, Orientation::Straight), h);

.. code-block:: python

   h = dl.HodgeOptions.high_order(6, dl.HighOrderVariant.FULL)
   s1 = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h)
   L = dl.hodge_laplacian(M.space(1, dl.Orientation.STRAIGHT), h)

.. _sbp-hodge-star:

Summation-by-parts high-order stars
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HighOrderVariant::Sbp`` (Python ``HighOrderVariant.SBP``) is the third
variant of ``HodgeScheme::HighOrder``, at order 4 or 6 on a
:cpp:class:`declib::stag::RectilinearGeometry` or an orthogonal map
(:ref:`below <sbp-orthogonal-maps>`). It builds the star from the
norms of a staggered summation-by-parts pair instead of cell measures, so
that the 0-form Poisson problem converges at order 3 (order 4) or 4
(order 6) with Dirichlet **and** Neumann data on the uniform layouts, where
``Pam`` and ``Full`` are second order and the shifted layouts give third
order for Dirichlet data only.

**Two factors per axis.** Along each axis of :math:`N` cells of width
:math:`h`, the star uses

- the **vertex factor** :math:`H_n h`, diagonal, one positive weight per
  primal vertex (1 in the interior, about 0.37, 1.18, 0.95, ... from the
  wall at order 4 on uniform primal cells);
- the **edge factor** :math:`A/h` with :math:`A = S^T H_c S`, one row per
  primal edge. :math:`S` maps edge integrals to point values at the two
  walls and the :math:`N` cell centres (exact for polynomials up to the
  order), :math:`H_c` is the diagonal point norm on those points, so
  :math:`A` is banded, symmetric and positive definite. In the interior
  :math:`S` is the cell-average-to-point deconvolution of ``Pam``, so
  :math:`A` is that deconvolution applied twice.

The star of a primal :math:`k`-cell spanning the axes :math:`I` is the
tensor product of the edge factor along :math:`I` and the vertex factor
along the other axes, times the pairing sign; the star from the dual side is
its inverse up to :math:`(-1)^{k(n-k)}`, a Krylov solve preconditioned with
ILU of the assembled stencil (the wide wall rows are too far from the
diagonal star for Jacobi). The primal-sourced direction is always the
sparse one: ``sparse_from`` set to ``Complex::Dual`` throws ``TypeError``.
The wall rows of :math:`S`, :math:`H_c` and :math:`H_n` are precomputed
blocks, generated by ``tools/generate_sbp_star.py`` into
``src/stag/hodge_sbp_tables.hpp``: among the blocks of the required
accuracy the generator picks the least stiff (smallest spectral radius of
:math:`H_n^{-1} d^T A d`, times :math:`h^2`) whose weights stay positive.
A bounded axis must be ``UniformPrimal`` or ``UniformDual`` with at least
10 cells (order 4) or 14 and 18 (order 6, the two layouts), and the
topology stencil width must reach the wall radius of the edge factor, 3, 5
or 7; ``create`` throws ``TypeError`` otherwise. Periodic axes use the
interior stencils.

**What the dual cochains are.** The variant takes no measures, and its
dual cochains are **norm-weighted point values**, not dual-cell integrals:
the star maps the primal de Rham map to the dual de Rham map only to second
order in the interior and first order next to walls. Primal cochains stay
true cell integrals. So data
on a dual-hosted space, a right-hand side or a reference solution, must be
given in the same reading. :cpp:func:`declib::star_reduction` (Python
``dl.star_reduction``) gives it: on the dual cell of a primal cell
:math:`\sigma`, the tensor product over the axes of
:math:`\sum_j S_{ji} H_{c,j}\, \eta(x_j)` along each axis :math:`\sigma`
spans (the point norm applied to the values at the cell centres and the
walls, moved to the edge by :math:`S^T`) and :math:`H_{n,i} h\, \eta(x_i)`
at the vertex along the others, with :math:`\eta` the Hodge dual of the
field. For every other star, and on primal-hosted spaces,
``star_reduction`` is the star of the de Rham map of the partner space.
The star of the de Rham map (:math:`A` applied to edge integrals) is a
lower-order reading for ``Sbp``: dual-hosted Poisson problems with it
converge at 2 and 3 instead of 3 and 4, and with the dual de Rham map only
at 1.

Natural boundary data are read the same way:
``Form::set_boundary_values(region, omega, kind, options)`` (Python
``set_boundary_values(..., scheme=h)``) applies the face's version of the
point reduction to the extended boundary cells, and the Hodge Laplacian of
an expression passes its options there for the ``star_value``,
``star_derivative_value`` and ``codifferential_value`` conditions (see
:doc:`boundary-conditions`).

**Boundary star.** :cpp:class:`declib::BoundaryHodgeStar` with ``Sbp``
options is, on each face, the tensor product over the tangential axes of
the edge factor (along the axes the boundary cell spans) and the vertex
factor (along the others), summed over the faces a cell lies in. It is
sparse, symmetric and positive definite from primal-hosted boundary forms
of every degree, assembles, and pairs the boundary 0-form 1 with the
boundary measure exactly; the dual-hosted direction is its inverse, a CG
solve. It has the same layout and cell-count limits as the domain star.

.. _sbp-orthogonal-maps:

**On orthogonal maps.** On a mapped geometry declared orthogonal
(:ref:`orthogonal-maps`), :math:`J = R\,\mathrm{diag}(L)` with Lame
coefficients :math:`L_a`, the variant runs on the reference grid with the
Lame coefficients inside the norms. Per stratum the star is
:math:`s_T\, S^T D S`, with :math:`S` the tensor product of the point maps
along the axes :math:`T` the primal cells span and

.. math::

   D = \prod_{a \in T} \frac{H_{c,a}}{h_a L_a} \prod_{a \notin T} H_{n,a} h_a L_a

evaluated at the points of the stencil (the :math:`S` points along
:math:`T`, the vertices along the other axes). It is assembled once, equals
the rectilinear star on the identity map, and stays symmetric positive
definite on every orthogonal map with no check. The boundary star puts the
Lame coefficients of the tangential axes into its norms the same way (each
wall is a coordinate surface). ``star_reduction`` and the natural data of
``Form::set_boundary_values`` apply the reference weights to the reference
components of the pull-back :math:`\Phi^*\omega`: the dual cell integral
of :math:`\omega` is the reference cell integral of its pull-back, so no
metric factor enters.

``Pam`` and ``Full`` throw ``TypeError`` on mapped geometries. With a
varying metric weight :math:`w`, the high-order star that is accurate
(deconvolve, multiply by :math:`w`, convolve) is not symmetric, and every
symmetric version (its symmetric part, or :math:`w^{1/2} D D w^{1/2}` with
the deconvolution :math:`D`) is second order, already on a separable 1D
map. The SBP form keeps the metric between the two :math:`S` factors, where
it is diagonal, and loses nothing. Maps that are not orthogonal throw too, and so do
polynomial geometries (never orthogonal): their off-diagonal metric terms
are the cross terms of the collocation star
(:ref:`collocation-hodge-star`), whose ``Mass`` variant is this star on
rectilinear grids and orthogonal maps, walls included. Use that scheme for
maps that are not orthogonal and for materials (scalar or tensor), which
this variant does not take.

**The cross-paired reading.** The star is a mass matrix :math:`M = P^T S`
with :math:`P` the metric-free pairing of the point maps (:math:`S` along
the axes a cell spans, the norms and :math:`\tilde S` along the others).
:math:`S = P^{-T} M` maps cell integrals to dual cell integrals at the
order of the stencils, and :math:`M` applied to cell integrals gives the
norm-weighted values described above, :math:`P^T` applied to dual cell
integrals. The collocation star's ``CrossPaired`` variant is that
:math:`S`, with the pairing as :cpp:class:`declib::CrossPairing`; see
:doc:`../theory/hodge-star-constructions`.

**Accuracy.** Measured on bounded grids (``tests/test_sbp_star.cpp``, max
norm, relative errors, two grids from 16 or 18 cells per axis):

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Problem
     - order 4
     - order 6
   * - 0-form Poisson, primal-hosted, Dirichlet or Neumann (1D, 2D; 3D at
       order 4)
     - 2.8–3.7
     - 3.8–4.5
   * - 0-form Poisson, dual-hosted, with ``star_reduction`` data and
       reference
     - 2.5–3.0
     - 4.0–4.4
   * - 1-form Hodge Laplacian in 2D, nonzero essential or natural data on
       every face
     - 1.9–2.4
     - 3.0–3.15
   * - same, diagonal star (order 2), for comparison
     - 0.7–1.9
     -
   * - 0-form Poisson on the quarter annulus (orthogonal map,
       ``tests/test_orthogonal_high_order.cpp``), primal-hosted Dirichlet
       (2D, 3D shell at order 4)
     - 2.9–3.4
     - 3.7–3.8
   * - same, Neumann data on the high faces
     - 3.0–3.6
     - 3.8–4.0
   * - same, dual-hosted with ``star_reduction`` data and reference
     - 2.9–3.5
     - 3.9–4.0

The 1-form problem stays second order at order 4 with nonzero data on the
walls (third order only for fields whose wall terms vanish); see
``TODO.md``. On the annulus order 6 is pre-asymptotic on coarse grids
(rates 3.0–3.4 from 16 to 32 cells), so its rows start at 32 or 64 cells;
the error constants are larger than on the unit box (about 100 times at
order 6, where the curvature enters the wall blocks).

**When to pick it.** Pick ``Sbp`` on uniform layouts for third- or
fourth-order elliptic solutions with Neumann data, or when the Poisson
problem is posed on primal 0-forms and data in the norm-weighted reading
are acceptable. Pick ``Full`` on a shifted layout when dual cochains must
be dual-cell integrals (conservation statements on dual cells, coupling to
other operators that read integrals). ``Sbp`` costs more per application:
its 3D order-6 cell star has 579 and 770 nonzeros per row on the two
layouts against 107 for ``Pam``. Materials are not supported yet.

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::high_order(4, HighOrderVariant::Sbp);
   auto V = M->space(0, Orientation::Straight);                // primal-hosted
   OpPtr L = hodge_laplacian(V, h);
   auto W = HodgeStar::create(M->space(2, Orientation::Straight), h)->range();
   Form f = star_reduction(W, rhs, FieldKind::Components, h);  // dual-hosted data
   Form u = W->zeros();
   u.set_boundary_values(BoundaryRegion::all(), g, FieldKind::Components, h);
   auto B = BoundaryHodgeStar::create(M->boundary_space(0, Orientation::Straight), h);

.. code-block:: python

   h = dl.HodgeOptions.high_order(6, dl.HighOrderVariant.SBP)
   L = dl.hodge_laplacian(M.space(0, dl.Orientation.STRAIGHT), h)
   W = dl.HodgeStar(M.space(2, dl.Orientation.STRAIGHT), h).range
   f = dl.star_reduction(W, rhs, h)
   u = W.zeros()
   u.set_boundary_values(dl.BoundaryRegion.all(), g, scheme=h)
   B = dl.BoundaryHodgeStar(M.boundary_space(0, dl.Orientation.STRAIGHT), h)

.. _galerkin-hodge-star:

Galerkin Hodge stars: Whitney and MGD bases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HodgeScheme::Galerkin`` (``HodgeOptions::galerkin()``) is the mass matrix
of a tensor-product basis of the source complex, pulled back by the map of
the geometry: the lowest-order Whitney forms at order 2 (the default,
described first) and the mimetic Galerkin difference bases at orders 4
and 6 (:ref:`mgd-hodge-star`). It works on every rectilinear and
structured mapped geometry (:doc:`structured-grids`), orthogonal or not, so
it is the star to use on curvilinear grids, where the diagonal star throws.
For a source cell :math:`i` spanning the axes :math:`A_i`,

.. math::

   (\star\alpha)_i = s_{A_i} \sum_j (W_i, w\,W_j)_{L^2}\, \alpha_j ,
   \qquad
   (W_i, W_j)_{L^2} = \int c_i\, c_j\, C_k(g^{-1})_{A_i A_j}\, |\det J|\, d\hat x ,

where :math:`s_{A_i}` is the sign of the diagonal star on that cell (the
pairing sign, from ``orientation.hpp``), :math:`W_i = c_i\, d\hat x^{A_i}` is
the Whitney form of cell :math:`i` (a product of the hat functions
:math:`1 - t` or :math:`t` across the cell and :math:`1/h` along it, on each
reference box that contains the cell), :math:`C_k(g^{-1})` the
:math:`k`-th compound of the inverse metric :math:`g^{-1} = J^{-1}J^{-T}`
(its :math:`k \times k` minors) and :math:`w` the material, 1 by default.
The row of the result is the target cell paired with source cell
:math:`i`, on the same primal stratum, so the matrix is square. Its
special cases are the classical finite elements: the :math:`Q_1` nodal mass
matrix for 0-forms, the Nédélec edge and face mass matrices of the first
kind for 1- and :math:`(n-1)`-forms, and a diagonal :math:`1/|\tau|` for
:math:`n`-forms.

**Both directions.** Primal sources use the Whitney forms on the primal
:math:`n`-cells. Dual sources use the same construction on the dual
:math:`n`-cells, the reference boxes between neighbouring cell centres,
cut at the walls and integrated in pieces between primal planes. In a dual
cell cut at a wall the Whitney functions of the extended boundary cells
are merged into those of the inner cells at order 2 (the congruence
:math:`P^T M P`, with :math:`P` copying the inner values onto the wall),
so the star stays symmetric positive definite and exact for constants and
never reads boundary data. As for the high-order stars, of each primal-dual
pair one direction is this sparse matrix and the other its exact inverse
up to the sign :math:`(-1)^{k(n-k)}`, a Krylov solve
(``HodgeStar::is_sparse()``); by default the sparse direction is primal
to dual for every pair, and ``HodgeOptions::sparse_from`` chooses it per
pair. So :math:`\star\star = (-1)^{k(n-k)}`,
:math:`\langle \alpha, \star\beta \rangle = \langle \beta, \star\alpha \rangle`,
:math:`\langle \alpha, \star\alpha \rangle > 0` and the adjointness of the
codifferential hold exactly. The sparse direction is an assembled
``MATAIJKOKKOS`` matrix (``apply`` and ``apply_transpose`` are
``MatMult`` and ``MatMultTranspose``). The stored matrix is :math:`DM`,
with :math:`M` the symmetric positive definite mass matrix and
:math:`D = \mathrm{diag}(s_{A_i})` the pairing signs, which differ between
strata (so :math:`DM` is not symmetric on non-orthogonal maps, and
indefinite in general); the inverse direction is
:math:`(-1)^{k(n-k)} M^{-1} D`: it flips the signs and solves with
:math:`M` by CG (``HodgeOptions::inverse_solver``, relative
tolerance :math:`10^{-12}`; ``KSPOptions::ksp_type`` and ``pc_type``
choose others). The default preconditioner is
:cpp:func:`declib::HodgeStar::mass_approximate_inverse`: the mass matrix of
the rectilinear reference grid, a tensor product solved exactly line by
line, scaled on both sides to the diagonal of :math:`M`, which carries the
metric and the material. Its iteration counts do not grow with the grid;
they depend on how far the map is from orthogonal, because the reference
matrix does not couple the components of a form. On :math:`12^3` cells at
order 4, 1-forms need 6 iterations on an annulus (49 with Jacobi) and 17 on
the wavy map :math:`x_a = \xi_a + 0.04 \prod_b \sin 2\pi\xi_b` (41 to 48).
With essential faces it also preconditions :math:`P M P + I - P`, where
:math:`P` = ``boundary_projection()`` zeroes the values in the faces; pass it as
``KSPOptions::approximate_inverse`` or to
:cpp:func:`declib::LinearProblem::set_approximate_inverse`. On a rectilinear geometry without a material, with the
default ``inverse_solver``, :math:`M` is the tensor product of 1D
matrices on each stratum, and the solve is exact instead: one LU solve of
a 1D matrix per grid line and axis (any ``inverse_solver`` option selects
the Krylov solve). Along an axis split between ranks, the ranks of each
grid line first exchange their pieces, so that each holds whole lines for
a share of the transverse points, and send the solutions back. ``assemble()`` on it
throws ``TypeError``. With the barycentric dual placement the dual-sourced
direction still integrates over the images of the reference dual boxes, an
:math:`O(h^2)` change of the dual cells.

**Matrix-free mass matrix.** With ``HodgeOptions::matrix_free`` (default
``false``) the star does not store :math:`DM`: each application integrates
the cells again with a Kokkos kernel (interpolate the source to the
quadrature points axis by axis, apply the metric and material factors kept
per point, integrate back against the test functions). It builds several
times faster and holds far less memory, but each application costs about
5 to 7 times the flops of the assembled product, and the inverse direction
is always a CG solve with the preconditioner above (the diagonal of
:math:`M` is computed by the same kernel), unless the exact tensor-product
solve of rectilinear grids applies. ``assemble()`` still assembles. The
ghost layers of the topology must hold the basis functions of the cells a
rank owns: a stencil width of ``order + 1`` is enough, a narrower one
throws ``TypeError`` when a function would reach past it. Other schemes
throw ``TypeError`` with ``matrix_free``. Timings are in
:doc:`performance-portability`.

**Quadrature.** ``HodgeOptions::quadrature_points`` Gauss points per axis on
each piece of a cell (0: the default; for the basis of degree :math:`p`,
order :math:`p + 1`, it is :math:`p + 1` on rectilinear geometries, exact
without a material, :math:`p + 1 + r` for coordinates of degree
:math:`r`, :math:`p + 4` for analytic maps, so 2, :math:`r + 2` and 5 for
the Whitney basis).

**Materials.** A scalar material multiplies the integrand; a diagonal or
full tensor acts on the physical proxy of the source forms, the vector
:math:`J^{-T}\hat e_a` of a 1-form or the Piola flux
:math:`J\hat F/\det J` of an :math:`(n-1)`-form, chosen by the reading as
for the diagonal star (``FieldKind::OneForm``: the straight member of the
pair is a 1-form; ``FieldKind::NMinusOneForm``: an :math:`(n-1)`-form), so
in 2D the two readings give different stars. Piecewise-constant materials
(:cpp:func:`declib::Material::from_cells`) are read at the centre of each
primal :math:`n`-cell, so a dual cell sees the value of every primal cell it
crosses, and interfaces along cell faces are exact. The inverse direction
inverts the star of the reciprocal material, so both directions
approximate :math:`w\star` and :math:`\star_w^{-1} = \star_{1/w}` exactly.

**Uniform grids.** On a uniform rectilinear grid every row of the sparse
star is the diagonal ratio of measures times

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Along each axis
     - Weights
   * - spanned by the source cell
     - identity
   * - not spanned (across the cell)
     - :math:`[1,\ 4,\ 1]/6`, the consistent mass matrix

so it is second order on smooth fields (the diagonal star is the lumped
version).

**Accuracy** (``test_galerkin_star.cpp``, max norm, on 8 to 16 cells per
axis in 2D and 6 to 12 in 3D). The star of the de Rham map against the de
Rham map of the continuum star converges at about second order on smooth
periodic non-orthogonal maps (an analytic sine perturbation and its CG
interpolant, both dual placements: 1.5 to 2.5 on these grids, both
directions, every degree). On the bounded annulus the primal-sourced
sparse stars stay second order, while every star that involves the dual
cells cut at a wall is first order there in the max norm (1.1 to 1.5), as
with the diagonal and high-order stars. The Poisson problem for 0-forms
converges at second order on curved maps: primal-hosted with Dirichlet
data on the perturbed box (1.99 in 2D, 2.06 in 3D), its CG2 interpolant
(1.98) and the annulus (1.88 in 2D, 1.78 in 3D on 6 to 12 cells), and
dual-hosted with homogeneous natural data on the perturbed box (1.84 to
1.98). The star is
not exact for constant fields on non-affine cells (the Whitney forms are
not), the reason the discrete geometric star exists
(:ref:`discrete-geometric-hodge-star`).

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::galerkin();
   auto s1 = HodgeStar::create(M->space(1, Orientation::Straight), h);   // sparse
   auto s1d = HodgeStar::create(s1->range(), h);                        // its inverse, a solve
   OpPtr L = hodge_laplacian(M->space(0, Orientation::Straight), h);

.. code-block:: python

   h = dl.HodgeOptions.galerkin()
   s1 = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h)
   L = dl.hodge_laplacian(M.space(0, dl.Orientation.STRAIGHT), h)

.. _mgd-hodge-star:

Mimetic Galerkin difference bases (orders 4 and 6)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``HodgeOptions::mgd(order)`` (``HodgeOptions::galerkin(0, order)``, order 4
or 6) builds the same Galerkin star with the mimetic Galerkin difference
(MGD) basis of odd degree :math:`p = 3, 5` in place of the Whitney basis,
which is its :math:`p = 1` member (Eldred and Le Roux, *J. Comput. Phys.*
2018, doi:10.1016/j.jcp.2018.06.007, and 2019 for quadrilaterals; the
nodal functions are the Galerkin difference functions of Banks and
Hagstrom, *J. Comput. Phys.* 313, 2016). Along one axis, with nodes
:math:`y_0 < y_1 < \dots` (the primal vertices for primal sources, the
dual vertices for dual sources):

- the **nodal functions** :math:`\phi_t` are, on each interval
  :math:`[y_s, y_{s+1}]`, the degree-:math:`p` Lagrange basis of the
  :math:`p + 1` nodes :math:`s - m + 1, \dots, s + m`
  (:math:`p = 2m - 1`): continuous, interpolating, reproducing degree
  :math:`p`;
- the **edge functions** are :math:`e_t = -\sum_{l \le t} \phi_l'`:
  piecewise of degree :math:`p - 1`, histopolating
  (:math:`\int_{y_s}^{y_{s+1}} e_t = \delta_{st}`), reproducing degree
  :math:`p - 1`.

So the reconstruction of a cochain interpolates on 0-cells and
histopolates on :math:`k`-cells, and its derivative is the reconstruction
of :math:`d` of the cochain: with the library's :math:`d` the MGD star is a
finite element exterior calculus discretization, and nothing else changes.
The :math:`k`-form functions are tensor products (edge functions along the
axes of the cell, nodal functions across), pulled back by the map as the
Whitney forms are, and the mass matrix is built exactly as above (same
metric, materials, pieces, row signs, both directions, inverse by CG).

.. figure:: figures/mgd-basis.svg
   :alt: Nodal and edge functions of the MGD basis of degree 1, 3 and 5 next to a wall.

   Nodal and edge functions of degree 1 (Whitney), 3 and 5 on a bounded axis.

**Walls.** No ghost dofs are added: next to a wall the nodal stencils shift
inward (the extrapolation closure of Galerkin difference methods), so the
functions stay interpolating and polynomial-reproducing up to the wall, and
the edge functions follow. On the primal complex the wall vertex is a dof
(essential conditions act on it as usual). On the dual complex the nodes
along a bounded axis are the wall vertex, the cell centres and the other
wall vertex; the wall nodes are the extended boundary cells, which hold
natural boundary data, so at orders 4 and 6 a **dual-sourced star reads the
natural data** of its argument there (affine: ``assemble()`` gives the
linear part and :cpp:func:`declib::Form::boundary_lift` the rest; a
function on wall nodes of two or three axes, at an edge or corner of the
domain, is extrapolated along the face from the boundary cells of the first
axis). The inverse direction of such a pair uses the natural data of its
**result** form, when it has any: :math:`S z = D M z + D B g = \pm y` is
solved for :math:`z` with the data :math:`g` of :math:`z`. Without data the wall
nodes read zero. The order-2 Whitney star keeps merging the wall functions
instead (above), its behaviour unchanged.

**What the range side holds.** The row of target cell :math:`i` is the
**basis-weighted integral** :math:`s_i\int W_i \wedge w\star\alpha`, the
starred field integrated against basis function :math:`i`, spread over
:math:`2p` cells. In the interior it differs from the integral over the
target cell by :math:`O(h^2)` (in 1D for 0-forms
:math:`\int\phi_i u = h u_i + O(h^{p+1})` against
:math:`h u_i + h^3 u''/24`), as it does for the Whitney star, where its own
second-order error hides it. Next to a wall the difference is larger for
dual sources: the first interior dual node's function covers only part of
its primal cell (3/4 in 1D, the wall node taking the rest). Inside the
codifferential and the Hodge Laplacian the star and its inverse cancel and
the method is the finite element method of the MGD complex, at full order.
Data meant for the range side are put there as the star of the source-side
de Rham map; keep advected and plotted fields on the source side of their
pair (``HodgeOptions::sparse_from``).

**Sizes and cost.** Every axis needs at least :math:`p + 1` cells
(``TypeError`` otherwise). The rows reach :math:`p` cells further than the
Whitney star's: the matrix is assembled with global COO indices computed
from the DMStag ownership ranges, so the topology's stencil width can stay
1. Nonzeros per row in 3D for :math:`k = 0, 1, 2, 3` (per component): 27,
9, 3, 1 at order 2; 343, 245, 175, 125 at order 4; 1331, 1089, 891, 729
at order 6 (more on mapped grids, where components couple). At
:math:`k = n` the mass matrix is no longer diagonal. Each nonzero is one
COO entry: the cell contributions are summed per row first. On a
rectilinear geometry without a material the rows are products of 1D
matrices (no cell loop, except for the natural-data columns next to
walls); otherwise the cell integrals are sum-factorized, axis by axis
(:math:`O((p+1)^{2n} q)` per cell and pair of strata, with :math:`q`
points per axis). :doc:`performance-portability` lists build and solve
times.

**Restrictions.** With ``DualPlacement::Barycentric`` the dual basis
(dual-sourced directions) throws ``TypeError`` at orders 4 and 6: it lives
on the images of the reference dual boxes, an :math:`O(h^2)` change of the
dual cells; the same holds for the cross-paired variant below, which uses
the dual basis in both directions.

**Geometry.** The stars integrate on the mapped geometry as it is, so a
problem posed on that geometry (data from fields evaluated at its points)
converges at the star's order whatever the degree of its coordinates:
order 6 on CG3, CG4 and CG5 interpolants of the same map gives the same
errors (5.5 to 6.0). The degree :math:`r` of
:cpp:class:`~declib::stag::PolynomialGeometry` coordinates limits how well
the grid represents a given smooth domain: points and boundaries to
:math:`O(h^{r+1})`, cell measures faster (on the annulus, 4.0 for degree 2
and 6.0 for degree 3, round-off from degree 4 on 8 cells). Degrees 4 and 5
match order 6 there, and an :cpp:class:`~declib::stag::AnalyticGeometry`
built with ``checkpoint_degree`` 5 reloads from a checkpoint without its
map at that accuracy.

**Accuracy** (``test_mgd_star.cpp``, max norm, rates between the two
grids):

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Check
     - Order 2
     - Order 4
     - Order 6
   * - 1D star of the de Rham map against the basis-weighted integrals, every layout, primal and dual 0-forms (32 to 64 cells; 64 to 128 at order 6)
     - 1.9 (dual walls 1.1 to 1.5)
     - 3.9 to 4.2
     - 5.9 to 7.0
   * - Same, 1-forms (periodic / bounded)
     - exact
     - 3.9 / 3.9 to 4.2
     - 6.0 / 4.6 to 4.9
   * - Poisson for 0-forms, primal-hosted (Dirichlet) and dual-hosted (homogeneous natural data), every bounded layout, 1D (16 to 32 cells) and 2D (8 to 16; 12 to 24 at order 6)
     - 2
     - 4.0 to 5.0
     - 6.1 to 6.9
   * - Poisson, 2D non-orthogonal analytic map and its CG3 interpolant (order 4, 16 to 32 cells), its CG5 interpolant at order 6 (12 to 24 cells; the analytic map 24 to 48, not in CTest)
     - 2
     - 3.8 to 4.0
     - 5.5 to 6.0
   * - Poisson, 2D annulus, primal-hosted (32 to 64 cells; 24 to 48 at order 6)
     - 1.9
     - 3.9
     - 5.85

Edge functions reproduce degree :math:`p - 1`, so 1-form data next to
walls enter at order :math:`p` (5 at order 6); Poisson keeps order
:math:`p + 1` everywhere. On mapped grids the rates are pre-asymptotic on
coarse grids (order 4 on 8 to 16 cells: 3.2 to 3.5; order 6 on 12 to 24:
3.6). The mass matrices are symmetric positive definite on every geometry
and at every wall, with condition numbers independent of the grid size.

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::mgd(4);               // or galerkin(0, 4)
   auto s0 = HodgeStar::create(M->space(0, Orientation::Straight), h);  // sparse: D M
   OpPtr L = hodge_laplacian(M->space(0, Orientation::Straight), h);
   OpPtr DM = HodgeStar::create(s0->range(), h)->mass();    // the sparse star, from the inverse

.. code-block:: python

   h = dl.HodgeOptions.mgd(4)
   s0 = dl.HodgeStar(M.space(0, dl.Orientation.STRAIGHT), h)
   DM = dl.HodgeStar(s0.range, h).mass()

**Boundary star.** :cpp:class:`declib::BoundaryHodgeStar` with MGD options
is, on each boundary face :math:`F`, the MGD mass matrix of :math:`F` as an
:math:`(n-1)`-dimensional grid of its own: tensor products of the 1D edge
functions along the tangential axes the boundary cell spans and of the
nodal functions along the others, integrated against the surface metric
:math:`g_F = J_F^T J_F` (:math:`\sqrt{\det g_F}` for 0-forms,
:math:`g_F^{-1}\sqrt{\det g_F}` for 1-forms on 2D faces,
:math:`1/\sqrt{\det g_F}` for the top degree) with
``HodgeOptions::quadrature_points`` Gauss points per axis (default
:math:`p + 1`). It is summed over the faces a cell lies in, sparse,
symmetric and positive definite from primal-hosted boundary forms in every
degree, the top one included (in 1D the diagonal ratio of the measures),
and the dual-hosted direction is its inverse (CG with Jacobi). The wall
closure of the domain basis applies along the tangential axes (no ghost
dofs, shifted stencils), so every tangential axis needs :math:`p + 1`
cells. Both variants give this mass form. At degree 1 it is the Galerkin
(Whitney) boundary star entry by entry. Measured in
``tests/test_mgd_boundary.cpp``: on a 2D map with curved sides the perimeter
:math:`\langle 1, \star_\partial 1\rangle_\partial` is exact to
round-off and the boundary energy of the de Rham map of a smooth function
converges to the surface integral at 3.5 to 3.9 (order 4, 48 to 192 cells)
and 6.1 (order 6, 32 to 64); on the faces of the unit cube the energies of
0-, 1- and 2-forms converge at 3.4 to 3.7 (order 4, 16 to 32 cells; 3.8 to
4 from 64) and 6.1 (order 6, 12 to 24).

.. code-block:: cpp

   auto B = BoundaryHodgeStar::create(M->boundary_space(1, Orientation::Straight), HodgeOptions::mgd(4));

.. code-block:: python

   B = dl.BoundaryHodgeStar(M.boundary_space(1, dl.Orientation.STRAIGHT), dl.HodgeOptions.mgd(4))

**Proxies.** ``ProxyReconstruction::create(space, kind, at, order)`` with
order 4 or 6 evaluates the cochain in the same MGD basis (see
:doc:`checkpointing`).

.. _mgd-cross-paired-star:

Cross-paired MGD star
^^^^^^^^^^^^^^^^^^^^^

``HodgeOptions::mgd(order, GalerkinVariant::CrossPaired)`` uses one MGD
basis per complex, :math:`W_j` on the primal cells and :math:`\tilde W_i`
on the dual cells, joined by the **cross pairing**

.. math::

   P_{ij} = \int \tilde W_i \wedge W_j ,

with :math:`i` the dual cell crossing primal cell :math:`i`, oriented like
the topological pairing so that :math:`P` would be the identity for
biorthogonal bases. :math:`P` is metric free: on the reference grid it is
block diagonal over the strata of primal :math:`k`-cells, each block the
tensor product over the axes of the 1D cross matrices
:math:`\int \tilde\phi_t\, e_j` (axes the cell spans) and
:math:`\int \tilde e_s\, \phi_j` (the others), integrated exactly. It is
the same matrix on every map, non-symmetric, banded (half-bandwidth about
:math:`p` per axis) and well conditioned (about 2 per axis). The side named
by ``HodgeOptions::sparse_from`` (primal by default) carries the metric
through its Galerkin mass matrix :math:`D M` (the ``Mass`` star of that
side, with its row signs :math:`D`):

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Metric on
     - Star from the primal complex
     - Star from the dual complex
   * - primal (default)
     - :math:`y = P^{-T} D M x`: solve :math:`P^T y + P_\partial^T g(y) = D M x`
     - :math:`y = \pm (D M)^{-1} (P^T x + P_\partial^T g(x))`
   * - dual
     - :math:`y = \pm (\tilde D \tilde M)^{-1} P x` (reads :math:`g(y)`)
     - :math:`y = P^{-1} \tilde D \tilde M x` (reads :math:`g(x)`)

:math:`P_\partial` holds the columns of the dual wall functions, which
multiply the natural boundary data :math:`g` of the dual form, the
argument's or the result's, as for the dual-sourced ``Mass`` star; without
data they read zero. They read natural data at every order: at order 2
too, where the ``Mass`` star merges the dual wall functions into the inner
ones, both :math:`P` and :math:`\tilde D \tilde M` of the cross-paired
star keep them (so ``mass()`` with the metric on the dual side of a bounded
grid is not the order-2 ``Mass`` star there). Each direction takes a
solve: the inverse ``Mass`` direction as above (exact on rectilinear grids,
CG otherwise), and :math:`P`, the tensor product of the 1D cross matrices
on each stratum on every grid, by exact 1D LU solves along the grid lines
(also on several ranks per axis) when ``HodgeOptions::inverse_solver`` is
the default, else by GMRES with Jacobi on the assembled :math:`P`. ``assemble()`` throws ``TypeError``; the sparse pieces are
``mass()`` (the ``Mass`` star of the metric side, sparse from it) and
``cross_pairing()`` (:math:`P`, from the primal-hosted space of the pair to
the dual-hosted one, assemblable).

**What both sides hold.** Cell integrals: the star of the de Rham map of
:math:`\alpha` is the de Rham map of :math:`\star\alpha` on the other
complex, to the order of the bases away from walls, so data on either side
are plain de Rham maps and every operator that reads cochains as cell
integrals (interior products, plotting) sees the right values on both.
Next to walls the rows of the star converge at order 4 at orders 4 and 6
(order 1 at order 2: the Whitney cross pairing's wall rows are first
order).

**Symmetry.** The star is not symmetric in the cell-by-cell topological
pairing (no star between cell integrals can be, beyond second order; see
:doc:`../theory/hodge-star-constructions`), but it is in the cross pairing
(:cpp:class:`declib::CrossPairing`, :doc:`pairings`):
:math:`\langle \alpha, \star\beta \rangle_P = \alpha^T M \beta`, the
Galerkin mass matrix, symmetric positive definite. The inner product and
``mass(space, scheme)`` use :math:`M` on the side with the metric and throw
``TypeError`` on the other. The cross pairing commutes with :math:`d`
(:math:`P_{k+1}^T \tilde d = \pm d^T P_k^T`), so the codifferential of the
cross-paired star is the finite element adjoint of :math:`d`
(:math:`M_k^{-1} d^T M_{k+1}`), exactly at every order, on periodic and
bounded grids (the dual wall functions read natural data, so the identity
holds up to the walls).

**Solving with it.** A problem posed on the side without the metric (for
example a dual-hosted Poisson problem with the default ``sparse_from``)
uses the star's solves directly and converges at the order of the bases,
or better. On the metric side, the nested form
:math:`-\tilde d \star d u = \star f` with essential conditions is first
order at orders 4 and 6: the essential rows drop wall rows of a system that
only holds after multiplying by :math:`P^T`, and the star does not know the
natural data of its result there. Multiplied by :math:`P^T` row by row it
is the finite element system of the mass matrices,
:math:`d^T M_1 d\, u = M_0 f` (``BlockFormIsTheMassSystem`` in the tests),
sparse and symmetric: solve that with the ``mass()`` blocks and use the
cross-paired star to move the result to the other complex
(``examples/mgd_cross_paired_poisson``, :doc:`solvers`).

**Accuracy** (``test_mgd_cross.cpp``, max norm, rates between the two
grids):

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Check
     - Order 2
     - Order 4
     - Order 6
   * - 1D star of the de Rham map against the de Rham map of the star, every layout, both complexes, 0- and 1-forms, metric on either side, periodic (16 to 32 cells; 32 to 64 at order 6)
     - 1.9 to 4.0
     - 5.3 to 7.4
     - 9.5 to 11.5
   * - Same, bounded (the rows next to the walls)
     - 1.0 to 1.1 (1.8 to 2.0 for some pairs)
     - 3.8 to 4.2
     - 4.0 to 6.6
   * - Poisson for dual-hosted 0-forms with homogeneous natural data, metric on either side, every bounded layout, 1D (16 to 32 cells) and 2D (8 to 16; 12 to 24 at order 6)
     - 1.8 to 2.1
     - 4.4 to 5.0
     - 6.5 to 6.9
   * - Same, 2D non-orthogonal analytic map and its CG3 interpolant (16 to 32 cells; 24 to 48 at order 6, not in CTest)
     - 1.9 to 2.0
     - 3.8 to 3.9
     - 5.45 to 5.5
   * - Mixed Poisson in block form on a curved map, the potential moved to the cell centres by the star (``examples/mgd_cross_paired_poisson``, 16 to 32 cells)
     -
     - 4.1 (``Mass``: 1.0)
     -

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::mgd(4, GalerkinVariant::CrossPaired);
   auto s = std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(M->space(0, Orientation::Straight), h));
   Form y = (*s)(x);                          // a solve with P^T
   OpPtr DM = s->mass(), P = s->cross_pairing();  // sparse, assemblable
   Scalar e = (*CrossPairing::create(s->domain(), 4))(x, y);  // x^T M x > 0

.. code-block:: python

   h = dl.HodgeOptions.mgd(4, dl.GalerkinVariant.CROSS_PAIRED)
   s = dl.HodgeStar(M.space(0, dl.Orientation.STRAIGHT), h)
   y = s(x)
   DM, P = s.mass(), s.cross_pairing()
   e = dl.CrossPairing(s.domain, 4)(x, y)

The three high-order families side by side:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * -
     - ``HodgeScheme::HighOrder``
     - MGD ``Mass``
     - MGD ``CrossPaired``
   * - Geometries
     - rectilinear
     - all structured
     - all structured
   * - Symmetric
     - yes
     - yes
     - in the cross pairing
   * - Star rows at walls
     - 1, or 2 on shifted layouts
     - full order (basis-weighted integrals)
     - 4 at orders 4 and 6
   * - Poisson
     - 2, or 3 on shifted layouts
     - full order
     - full order (dual-hosted; metric side through the mass system)
   * - Range side holds
     - point values (``Pam``) or cell integrals (``Full``)
     - basis-weighted integrals
     - cell integrals
   * - Materials
     - no
     - yes
     - yes
   * - Sparse direction
     - yes
     - yes
     - no (``mass()`` and ``cross_pairing()`` are)
   * - Row width per axis (order 4)
     - 3
     - 5 to 7
     - 5 to 7 (:math:`M`), 7 (:math:`P`)

.. _discrete-geometric-hodge-star:

Discrete geometric Hodge star
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HodgeScheme::DiscreteGeometric`` (``HodgeOptions::discrete_geometric()``)
is the star of Codecasa, Specogna and Trevisan (*M2AN* 50(3), 2016):
piecewise-uniform basis functions built from geometric vectors only, with
no reference element. Like the Galerkin star it works on every rectilinear
and structured mapped geometry, orthogonal or not, in both directions, and
it is assembled from one small symmetric positive definite matrix per
source :math:`n`-cell; unlike it, it is **exact for uniform fields** on
every cell where that is possible (below).

**Definition.** On a source :math:`n`-cell :math:`v` (a primal cell, or the
dual cell around a primal vertex), each dof :math:`i` of the cell has two
vectors: :math:`a_i`, which measures a uniform field on the source cell
(the chord of an edge, the vector area of an :math:`(n-1)`-cell), and
:math:`b_i`, the vector of the piece of its partner cell inside :math:`v`
(the vector area of the piece of the dual :math:`(n-1)`-cell crossing an
edge, the chord of the piece of the dual edge crossing an
:math:`(n-1)`-cell), oriented to agree with :math:`a_i`. With
:math:`t_r = a_r\cdot b_r`, the region :math:`\tau_r` of dof :math:`r` has
volume :math:`|\tau_r| = t_r/n`, :math:`V = \sum_r |\tau_r|`, and the basis
function of dof :math:`i` is uniform on each region,

.. math::

   w_i(\tau_r) = \delta_{ir}\frac{b_r}{t_r} + \Big(I - \frac{b_r a_r^T}{t_r}\Big)\frac{b_i}{V},
   \qquad
   (\star\alpha)_i = s_{A_i} \sum_j \Big(\sum_v \sum_r |\tau_r|\, w_i(\tau_r)\cdot K_r\, w_j(\tau_r)\Big)\alpha_j ,

with :math:`s_{A_i}` the pairing sign of the source cell (as for the
Galerkin star) and :math:`K_r` the material on the region (identity by
default). Degrees 0 and :math:`n` are diagonal: the ratio of the
geometry's measures, times the material averaged over the :math:`n`-cell of
the pair. Edges in 2D and 3D use :math:`a` = edge chords; faces in 3D use
:math:`a` = face vector areas, :math:`b` = chords from the cell centre to
the face points. In 2D the vector area of a piece of a dual edge from
:math:`p` to :math:`q` is its rotated chord :math:`R(q - p)`, so the 2D
star needs no surface integral at all.

**Why it is exact.** For a uniform proxy :math:`u` the dofs are
:math:`a_i\cdot u` and the basis reproduces :math:`u` on every region
whenever :math:`\sum_i b_i a_i^T = V I`; the cell matrix then maps them to
:math:`b_i\cdot Ku`, the exact values on the partner pieces, and
conversely no symmetric cell matrix can be exact when that identity fails.
The identity holds for any polygon in 2D when the pieces of the dual edges
start at the chord midpoints of the edges (whatever the cell centre), and
for polyhedra with planar faces when the face points are the face
centroids. DecLib makes it hold on its curved cells by moving the corners
of the partner pieces in ways that cancel between the cells that share
them, so the assembled dual (or primal) cells are those of the geometry:

- the edge point of every piece moves to the chord midpoint of the edge (in
  a cut dual cell, to the wall end of a half dual edge, which is where its
  partner crosses it);
- 3D edges: each face :math:`F` of the cell has a defect
  :math:`D_F = -\tfrac13\sum_t a_t (p_F - m_t)^T` over the triangles
  :math:`t = (x_k, x_{k+1}, p_F)` of its corner loop, and the cell has
  :math:`\sum_i b_i a_i^T = V' I + \sum_F \sigma_F D_F` (:math:`\sigma_F` the
  outward sign). :math:`D_F + \kappa_F I` annihilates the unit normal of the
  chord loop for one :math:`\kappa_F`, so it is
  :math:`g_1 \bar b_1^T + g_2 \bar b_2^T` over the bimedians of the face, and
  moving :math:`\mp g_{1,2}/2` onto the pieces of the face's edges removes it
  (the cell on the other side of the face moves them back);
- 3D faces: each face has the defect :math:`E_F = p_F a_F^T - \int_F x\, n^T`,
  and moving its point :math:`p_F` along the dual edge (shared by the two
  cells) removes all of it but :math:`R_F = (E_F - \kappa_F I)(I - \nu\nu^T)`,
  which vanishes on planar faces;
- curved segments from the face points to the centre contribute their
  sliver areas :math:`\tfrac12\int x\times dx` to the pieces (they cancel in
  the identity and keep the pieces' sum equal to the curved dual cell).

So the star is exact for uniform fields on any quadrilateral grid in 2D
(straight or curved cells, both directions, both readings), for edges in 3D
(primal 1-forms and dual 1-forms) on any hexahedral grid, and for faces in
3D on hexahedra with planar faces (primal sources; dual cells have
non-planar faces except on affine grids). At walls the boundary faces have
no neighbour to cancel their moves: the rows of the boundary cells stay
exact on affine grids and are first order otherwise. Dual cells cut at a
wall use only the dofs inside the domain (their cell centre is the primal
vertex on the wall, where the extended boundary cells have no region), so
the star never reads boundary data; the dual faces cut by a wall keep their
points (their defect balances the cut cell's wall faces on affine grids).

**Both directions, inverse, quadrature.** As for the Galerkin star:
primal-sourced by default (``HodgeOptions::sparse_from`` per pair), the
stored matrix is :math:`DM` with :math:`M` symmetric positive definite, and
the inverse direction flips the signs and solves with :math:`M` by CG with
Jacobi. ``HodgeOptions::quadrature_points`` Gauss points integrate the
curved segments and faces (same defaults as the Galerkin star); the dual
vertices are those of the geometry's dual placement (reference centres or
barycentres).

**Materials.** Scalars, diagonal and full tensors, on the same proxies as the
Galerkin star (1-form proxies for edges, fluxes for faces, chosen by the
reading in 2D). Each region is split into the parts in each primal
:math:`n`-cell (two pyramids, apexes at the ends of the edge, for edges;
one pyramid per piece of the dual face for dual faces), the material is
read at their centroids (functions) or per primal cell
(:cpp:func:`declib::Material::from_cells`) and averaged over the region by
volume. The inverse direction inverts the star of the reciprocal material.

**Uniform grids.** On a uniform rectilinear grid every row of the sparse
star is the diagonal ratio of measures times

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Source cells
     - Weights
   * - vertices, :math:`n`-cells
     - identity (the diagonal star)
   * - edges in 2D
     - :math:`[1,\ 6,\ 1]/8` across the edge
   * - edges in 3D
     - :math:`1/2` on the edge, :math:`1/12` on the four parallel edges that
       share a face with it, :math:`1/24` on the four diagonal ones
   * - faces in 3D
     - :math:`[1,\ 4,\ 1]/6` along the normal (the Galerkin weights)

and the same from dual cells.

**Accuracy** (``test_discrete_geometric_star.cpp``, max norm, 8 to 16 cells
per axis in 2D and 6 to 12 in 3D). The patch test holds to round-off on
random straight-edged quadrilaterals and curved CG2 cells in 2D, on random
trilinear hexahedra and curved CG2 cells for 3D edges, on planar-faced
hexahedra for 3D faces and on sheared grids for everything, walls included
where stated above; 3D faces on non-planar cells are off by 1-2 % on 6
cells. The star of the de Rham map against the de Rham map of the continuum
star converges at about second order on the periodic perturbed maps
(1.6-2.1 in 2D, 1.5-2.3 in 3D, both directions, every degree); on the
bounded annulus the stars that involve cut dual cells or boundary faces are
first order there in the max norm (1.15-1.7, 1.25 for the diagonal 0-form
star itself in 3D). The Poisson problem for 0-forms converges at second
order: 1.97-2.0 on the perturbed box (primal-hosted with Dirichlet data and
dual-hosted with natural data, analytic and CG2), 2.13 (2D) and 2.28 (3D)
on the annulus.

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::discrete_geometric();
   auto s1 = HodgeStar::create(M->space(1, Orientation::Straight), h);   // sparse
   OpPtr L = hodge_laplacian(M->space(0, Orientation::Straight), h);

.. code-block:: python

   h = dl.HodgeOptions.discrete_geometric()
   s1 = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h)
   L = dl.hodge_laplacian(M.space(0, dl.Orientation.STRAIGHT), h)

.. _metric-averaged-hodge-star:

Metric-averaged Hodge star
~~~~~~~~~~~~~~~~~~~~~~~~~~

``HodgeScheme::MetricAveraged`` (``HodgeOptions::metric_averaged()``)
generalizes the C-grid conversion of Toy and Nair (*Mon. Wea. Rev.*
145(3), 2017) between covariant and contravariant components to every
degree in one to three dimensions. It is a point stencil, not a cell
matrix: the diagonal star corrected by the metric's off-diagonal terms,
averaged from the nearest neighbours. Like the Galerkin and discrete
geometric stars it works on every rectilinear and structured mapped
geometry, in both directions, with materials; it is the cheapest of the
three to build and has the smallest stencil.

**Definition.** In reference coordinates the star of a :math:`k`-form is
:math:`(\star\alpha)_{A^c} = s_A \sum_B \kappa_{AB}\,\alpha_B` with
:math:`\kappa_{AB} = \sqrt g\,\det (g^{-1})_{AB}`, the :math:`k`-th compound
of the inverse metric (the :math:`k\times k` minor with rows :math:`A` and
columns :math:`B`) times the volume element. For a source cell :math:`a`
spanning the axes :math:`A`, the stored star is :math:`s_A M` with

.. math::

   M_{aa} = \frac{|\star a|}{|a|}\, \kappa_{AA}\sqrt{\frac{G_A}{G_{A^c}}}
          = \frac{|\star a|}{|a|}\sqrt{\frac{G_A\, G_{A^c}}{g}},
   \qquad
   M_{ab} = \sum_U w_a w_b\, \frac{|U|\, \kappa_{AB}(x_U)}{|a|_{\mathrm{ref}}\, |b|_{\mathrm{ref}}},

where :math:`|\star a|/|a|` is the diagonal star (the geometry's measures),
:math:`G_A` the Gram determinant of the columns :math:`A` of the Jacobian,
read at the centre of the pair, so the factor
:math:`\sqrt{G_A G_{A^c}/g} \ge 1` measures the non-orthogonality
(:math:`1/\sin\theta` for 2D edges). The cross terms couple :math:`a` with
the source cells :math:`b` spanning :math:`B = A - p + q` (:math:`p \in A`,
:math:`q \notin A`: one axis swapped) that share a source
:math:`(k+1)`-cell :math:`U` spanning :math:`A + q` with it. :math:`U` has
two faces of each kind, so every pair of swapped axes gives four neighbours
(Toy and Nair's four-point average in 2D, and one such average in each
plane in 3D), with weights :math:`w = 1/2`; :math:`|U|` is the reference box
of :math:`U` times its complementary cell, :math:`x_U` its centre, and
:math:`|a|_{\mathrm{ref}}` the reference measure of :math:`a`. Degrees 0
and :math:`n` are diagonal. The metric is read from the map's Jacobian at
those points (Toy and Nair average :math:`\sqrt g` from cell centres
instead). :math:`M` is symmetric by construction: the pair :math:`(a, b)`
meets the same :math:`U` from both sides.

**Exactness and reductions.** On an orthogonal geometry
:math:`\kappa_{AB} = 0` for :math:`A \ne B` and the factor is 1, so the star
*is* the diagonal star (every layout, polar maps, stretched grids). On an
affine map (constant metric) it is exact for uniform fields, on periodic
and bounded grids, every degree, both directions: the four-point averages
reproduce a uniform field and at a wall the single shared cell :math:`U`
(half the weight) meets the half dual cell. On curved cells it is not
exact for uniform fields (it is second order, like the Galerkin star).

**Walls.** The boxes follow the cut cells: a box that crosses a wall stops
there. For dual sources a shared cell :math:`U` whose face on the wall side
is an extended boundary cell (not a dof) gives its weight 1 to the other
face, so the star never reads boundary data.

**Positive definiteness.** With a constant metric the star is positive
definite on every grid: per Fourier mode its symbol is
:math:`C\,\mathcal G\,C + \operatorname{diag}\big((1 - c_i^2)\mathcal G_{ii}\big)`
with :math:`\mathcal G` the (compound) metric and :math:`C = \operatorname{diag}(c_i)`,
:math:`c_i = \cos(\theta_i/2)`. With a varying metric that holds only
approximately, so ``HodgeStar::create()`` checks it: the scaled matrix
:math:`S = D^{-1/2} M D^{-1/2}` (:math:`D` the diagonal) passes when it is
strictly diagonally dominant, which proves it (the off-diagonal row sums
are :math:`|\rho|` in the 2D interior, :math:`|\rho|(1/\sqrt2 + 1/2)` next to
a wall and :math:`|\rho_{xy}| + |\rho_{xz}|` for 3D edges, with
:math:`\rho = \kappa_{AB}/\sqrt{\kappa_{AA}\kappa_{BB}}` the cosine of the
angle between the grid lines in the metric), and otherwise when the Lanczos
estimate of the smallest eigenvalue of :math:`S` from a CG solve exceeds
:math:`10^{-3}`. A grid that fails throws :cpp:class:`declib::TypeError`
(use the Galerkin or discrete geometric star there). On the 3D perturbed
test map the row sum of edges is 1.24 and the estimate 0.48; a shear with
:math:`|\rho| = 1 - 5\cdot 10^{-5}` is refused.

**Both directions, inverse, materials.** The same formula with the source
cells of the other complex (dual :math:`k`-cells spanning :math:`A`, located
at the primal cells they cross) gives the swapped direction; by Jacobi's
complementary minor theorem this is the covariant form
:math:`\kappa = \det g_{A^cB^c}/\sqrt g` up to the orientation signs. The
default sparse direction, the inverse (sign flip and CG on :math:`M` with
Jacobi) and ``HodgeOptions::inverse_solver`` are those of the Galerkin star;
``HodgeOptions::quadrature_points`` is ignored. A scalar material
multiplies :math:`\kappa`; a diagonal or full tensor acts on the same proxies as for
the Galerkin star (:math:`J^{-1}KJ^{-T}` on 1-form proxies,
:math:`J^TKJ/\det J` on fluxes), read at the box centres (functions) or
averaged over the primal cells each box overlaps, weighted by volume
(:cpp:func:`declib::Material::from_cells`). The inverse direction inverts
the star of the reciprocal material.

.. _metric-averaged-dual-side:

**Metric on the dual side.** ``HodgeOptions::sparse_from[k] = Complex::Dual``
makes the direction from the dual cells of the pair of primal
:math:`k`-cells the sparse one (the stencil above with the dual cells as
sources), and the direction from primal :math:`k`-forms the CG solve. It is
the second-order counterpart of the
:ref:`collocation star's dual side <collocation-dual-side>` and uses the
same option; nothing else changes (inverse, materials, ``mass()``,
``codifferential()`` and ``hodge_laplacian()`` follow the sparse side). The
positivity check tests the matrix of the side that is built, and the two
sides tolerate different skew. On a periodic 8-cell grid sheared by
:math:`x_0 \mathrel{+}= a \sin 2\pi\xi_1` (2D) the primal side is refused
from :math:`a = 0.6` (grid lines meeting at 18 degrees still pass) and the
dual side from :math:`a = 0.9` (11 degrees); with
:math:`x_0 \mathrel{+}= a(\sin 2\pi\xi_1 + \sin 2\pi\xi_2)`,
:math:`x_1 \mathrel{+}= a \sin 2\pi\xi_2` (3D) the stars whose sources are
faces (dual faces for the pair of edges, primal faces for the pair of
faces) are refused from :math:`a = 0.4`, those whose sources are edges from
0.3 (primal) and 0.35 (dual). The Hodge Laplacian with every star on the
dual side converges as with the primal side, with the hosts swapped
(1.75-1.98 in 1D and 2D, 1.59-1.95 in 3D, 16 to 32 cells on the periodic
perturbed maps).

Unlike the collocation star, this star keeps Maxwell energy-exact with
walls when one pair is on each side: with :math:`E = \tilde\star D` (the
pair of primal 1-cells on the dual side, explicit from :math:`D`) and
:math:`H = \star B` (the pair of primal 2-cells on the primal side), both
applied directions are sparse, and with perfectly conducting walls
(:math:`E = 0` on the wall edges, :math:`D` removed on their dual cells)
the semi-discrete energy :math:`\tfrac12(\langle D, E\rangle + \langle B, H\rangle)`
is conserved to round-off in 2D and 3D: the stencil never reads boundary
data, so the dual side is symmetric on all the cells that are kept. In the
unit square on the perturbed map (:math:`\epsilon = 0.04`) the largest
error of the first five cavity eigenvalues falls
:math:`3.8\cdot 10^{-2}`, :math:`6.3\cdot 10^{-3}`, :math:`1.8\cdot 10^{-3}`
at 16, 32 and 64 cells (primal side with the CG solve:
:math:`5.7\cdot 10^{-2}`, :math:`1.4\cdot 10^{-2}`, :math:`3.6\cdot 10^{-3}`),
though single modes converge less regularly than on the primal side (the
:math:`2\pi^2` mode: :math:`3.1`, :math:`2.9`, :math:`1.8\cdot 10^{-3}`).
The stars themselves are first order at the walls on such a map, from
either side (0.94-0.99 for 2D 1-forms).

.. code-block:: cpp

   HodgeOptions h = HodgeOptions::metric_averaged();
   h.sparse_from[1] = Complex::Dual;                             // E = star~ D, sparse
   auto V1 = M->space(1, Orientation::Straight);
   auto to_E = HodgeStar::create(V1->dual_space(), h);
   auto to_H = HodgeStar::create(M->space(2, Orientation::Straight), h);   // H = star B, sparse

.. code-block:: python

   h = dl.HodgeOptions.metric_averaged()
   h.sparse_from = (None, dl.Complex.DUAL, None, None)
   to_E = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT).dual_space(), h)

**Accuracy** (``test_metric_averaged_star.cpp``, max norm, 8 to 16 cells per
axis in 2D, 12 to 24 for the periodic 3D map, 6 to 12 on the 3D annulus).
The star of the de Rham map against the de Rham map of the continuum star
converges at about second order on the periodic perturbed maps (1.4-2.05 in
2D, analytic and CG2 with barycentric duals; 1.4-2.0 in 3D, where 6 to 12
cells are pre-asymptotic for edges and faces at 0.9-1.4, and 24 to 48 cells
give 1.85-1.99 for edges);
the inverse directions of 1-forms converge slowest. On the annulus (an
orthogonal map, where it is the diagonal star) the stars that involve the
cut dual cells are first order at the walls (1.06-1.3). The Poisson problem
for 0-forms converges at second order: 1.84-2.19 on the perturbed box
(primal-hosted with Dirichlet data and dual-hosted with natural data,
analytic and CG2), 2.03 (2D) and 2.02 (3D) on the annulus.

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::metric_averaged();
   auto s1 = HodgeStar::create(M->space(1, Orientation::Straight), h);   // sparse
   OpPtr L = hodge_laplacian(M->space(0, Orientation::Straight), h);

.. code-block:: python

   h = dl.HodgeOptions.metric_averaged()
   s1 = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h)
   L = dl.hodge_laplacian(M.space(0, dl.Orientation.STRAIGHT), h)

**Choosing among the three.** All three are symmetric, second order on
smooth maps and give second-order Poisson solves. The discrete geometric
star is exact for uniform fields on general cells; the Galerkin star is
positive definite on every valid grid (a mass matrix); the metric-averaged
star has the smallest stencil (at most :math:`1 + 4k(n-k)` entries per row,
against whole cell neighbourhoods for the other two) and the cheapest
assembly, but needs a grid that is not too skewed.

.. _collocation-hodge-star:

Collocation Hodge star (orders 4 and 6)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HodgeScheme::Collocation`` (``HodgeOptions::collocation(order, variant,
stencil)``) is the high-order form of the metric-averaged star: a point
stencil of the metric on the staggered points of the reference grid, between
one-dimensional deconvolutions. It works on rectilinear and structured
mapped geometries, orthogonal or not, at order 4 or 6, and comes in two
variants: a star between cell integrals on both complexes (``CrossPaired``,
the default) and its mass matrix (``Mass``), which on rectilinear grids and
orthogonal maps is the summation-by-parts star (:ref:`sbp-hodge-star`).
The definition below is written for periodic axes; walls follow in
:ref:`the walls paragraph <collocation-walls>`.

**Definition.** A primal :math:`k`-cell spanning the axes :math:`A` has a
point: its centre along the axes of :math:`A` and its vertex along the
others. Per axis, the deconvolution :math:`D` turns cell integrals into
:math:`h` times the value at the centre, and the midpoint interpolation
:math:`I` moves point values half a cell:

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * - Order
     - :math:`D`
     - :math:`I`
   * - 4
     - :math:`[-1, 26, -1]/24`
     - :math:`[-1, 9, 9, -1]/16`
   * - 6
     - :math:`[9, -116, 2134, -116, 9]/1920`
     - :math:`[3, -25, 150, 150, -25, 3]/256`

With :math:`G = \prod_{a \in A} D_a/h_a` (cell integrals of the component
:math:`A` to its values at the points) and :math:`H = \prod_a h_a`, the mass
matrix is the quadrature of the :math:`L^2` inner product at the points,

.. math::

   M = G^T H\, T\, G, \qquad
   T_{AA} = \kappa_{AA}(x_A), \qquad
   T_{AB} = \tfrac12\big(\kappa_{AB}(x_A)\, I_{AB} + I_{AB}\, \kappa_{AB}(x_B)\big),

with :math:`\kappa_{AB} = \sqrt g\,\det(g^{-1})_{AB}` the coefficients of the
continuum star in reference coordinates, as for the metric-averaged star,
read at the points through
:cpp:func:`declib::stag::GridMappedGeometry::grid_jacobian`. Two different
components differ by one swapped pair of axes, and :math:`I_{AB}` is the
product of the two midpoint interpolations along them, so a cross term
reads the 16 (order 4) or 36 (order 6) nearest points of the other
component (``MetricStencil::Averaged``: the mean of "interpolate, then
multiply" and "multiply, then interpolate", which makes :math:`T` and
:math:`M` symmetric). Degrees 0 and :math:`n` have no cross terms, and
:math:`M_0` is diagonal.

Two other **metric stencils** are positive definite by construction. With
:math:`E_A` the map that brings all :math:`m` components to the points of
component :math:`A` (its own untouched, the others by :math:`I_{AB}`):

.. math::

   \text{Collocated:}\quad H T = \frac1m \sum_A E_A^T H_A\, \kappa(x_A)\, E_A,
   \qquad
   \text{Split:}\quad \kappa = \tfrac1m \operatorname{diag}(s) + \kappa_r,\;
   s_A = 1/(\kappa^{-1})_{AA},

where ``Split`` applies the diagonal part at each component's own points (as
``Averaged`` does) and the rest :math:`\kappa_r` as ``Collocated`` does.
Each term of ``Collocated`` is positive semidefinite, since :math:`\kappa`
is positive definite at every point, and the terms share no null vector;
:math:`\kappa_r` is positive semidefinite because
:math:`\kappa^{-1} \le m \operatorname{diag}(\kappa^{-1})`. The library
assembles each row of both from the rows of the interpolations, using that
they are adjoint in the norms (:math:`H_A I_{AB} = (H_B I_{BA})^T`). Both
interpolate the diagonal blocks too, also on rectilinear grids, where they
are no longer the summation-by-parts star; ``Collocated`` damps the
highest grid modes (on a Cartesian grid the smallest eigenvalue of
:math:`T` is :math:`1/m`), ``Split`` much less. They have the same
stencil, so their matrices have the entries per row of ``Averaged`` with
cross terms.

.. figure:: figures/collocation-stencil.svg
   :alt: The points of the two components of a 1-form in 2D, the deconvolution along an edge and the 16 points of a cross term.

   The points of the two components of a 1-form in 2D and the two stencils
   of the order-4 star.

The **cross pairing** of the scheme is the deconvolution along every axis,

.. math::

   P = \prod_{a} D_a ,

the same stencil on every stratum and every map (metric free, and symmetric
on periodic axes, where :math:`P^T = P`): :math:`a^T P^T \tilde b` deconvolves both cochains to the
common point of each cell pair and multiplies, a high-order quadrature of
:math:`\int \alpha \wedge \tilde\beta`. The two variants, with :math:`s` the
signs of the diagonal star:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Variant
     - From primal :math:`k`-forms
     - From dual :math:`(n-k)`-forms
   * - ``CrossPaired``
     - :math:`s\,P^{-T} M`: the sparse product, then the pairing solve
     - :math:`(-1)^{k(n-k)} M^{-1} P^T s`: the pairing, then CG with :math:`M`
   * - ``Mass``
     - :math:`s\,M`, sparse (assemblable)
     - :math:`(-1)^{k(n-k)} M^{-1} s`, CG with :math:`M`

The **pairing solve** is not a Krylov iteration. The forward star applies
:math:`T G` (the values of :math:`\star\alpha` at the points) and then
:math:`h_b D_b^{-1}` along each axis :math:`b` the dual cells span, which is
:math:`s P^{-T} M`; the symbol of :math:`D` lies in :math:`[1, 7/6]` (order
4) or :math:`[1, 149/120]` (order 6), so :math:`D^{-1}` is a fixed Chebyshev
polynomial in :math:`D` that reaches round-off in 12 (order 4) or 13
(order 6) terms. The star is exactly linear and its transpose is the same
polynomial. The CG solves use ``HodgeOptions::inverse_solver``, as for the
Galerkin star. ``assemble()`` of the ``CrossPaired`` star throws
``TypeError``; its sparse pieces are ``mass()`` (the ``Mass`` star) and
``cross_pairing()`` (:math:`P`, from the primal-hosted space to the
dual-hosted one). By default the metric is on the primal side;
``HodgeOptions::sparse_from`` set to ``Complex::Dual`` puts it on the dual
side of that pair (:ref:`metric on the dual side <collocation-dual-side>`).

**What both sides hold.** With ``CrossPaired`` both complexes hold cell
integrals: the star of the de Rham map of :math:`\alpha` is the de Rham map
of :math:`\star\alpha` on the other complex to the order, in both
directions, on skewed maps. With ``Mass`` the dual-hosted values are
pairing-weighted, :math:`P^T` applied to the dual cell integrals, to the
order (the norm-weighted values of the ``Sbp`` variant); read as cell
integrals they are second order.

**Symmetry.** The ``CrossPaired`` star is symmetric positive definite in
the cross pairing (:cpp:class:`declib::CrossPairing` built from the same
options), :math:`\langle \alpha, \star\beta \rangle_P = \alpha^T M \beta`,
and that is the :cpp:class:`declib::InnerProduct` of the scheme (the mass
matrix of the primal side; on dual-hosted spaces it throws ``TypeError``,
as for the cross-paired MGD star). It is not symmetric in the cell-by-cell
topological pairing on curved grids (no star between cell integrals can be,
beyond second order; see the theory page). On a uniform affine grid (a
constant shear) :math:`M` has constant coefficients and commutes with
:math:`P`, and the star is symmetric in both pairings. The pairing commutes
with :math:`d`,
:math:`\langle d\alpha, \tilde\beta \rangle_P = (-1)^{k+1} \langle \alpha, \tilde d \tilde\beta \rangle_P`,
so the codifferential of primal-hosted forms is
:math:`\star^{-1} \tilde d \star = \pm M_{k-1}^{-1} d^T M_k` exactly, and
``codifferential()`` and ``hodge_laplacian()`` build it that way for both
variants (one CG solve, none for 1-forms). On dual-hosted forms they nest
the stars of the variant.

**Reductions.** Without cross terms in the metric (rectilinear grids and
orthogonal maps) :math:`T` is diagonal and the ``Mass`` variant equals
``HighOrderVariant::Sbp`` entry by entry, so this scheme adds the star
between cell integrals to it there, and extends it to maps that are not
orthogonal and to polynomial geometries.

**Positive definiteness.** :math:`M_0` and :math:`M_n` are positive on every
valid map. With cross terms, ``Averaged`` is positive definite on moderately
skewed grids but not by construction, so ``HodgeStar::create()`` runs the
check of the metric-averaged star on :math:`M` (strict diagonal dominance of
the scaled matrix, else a Lanczos estimate of its smallest eigenvalue above
:math:`10^{-3}`) and throws ``TypeError`` when it fails, pointing to the other two stencils. The margin is wide: a shear
whose slope swings between :math:`\pm 2\pi a` along the grid (8 cells per
axis) builds at :math:`a = 0.3` (grid lines 28 degrees apart) and is refused
from :math:`a` between 0.8 and 1 in 2D and from :math:`a = 0.4` in 3D; finer
grids tolerate more.
``MetricStencil::Collocated`` and ``MetricStencil::Split`` need no check:
on the shear with :math:`a = 1.5` (2D) and :math:`a = 1` (3D), where
``Averaged`` is refused, their scaled mass matrices have smallest
eigenvalues near :math:`9 \cdot 10^{-3}` and :math:`8 \cdot 10^{-4}`.

**Geometries and sizes.** Rectilinear geometries and every structured mapped
geometry with reference-centre dual vertices (barycentric dual vertices
throw: the dual cells must be the images of the reference dual boxes).
Polynomial geometries of degree 2 and above keep the order; degree 1 gives
order 2, since its cells are second-order approximations. Every axis needs
at least ``order`` cells (walls: see below); all pieces are assembled with
global indices, so a stencil width of 1 is enough at both orders. Entries per row of
:math:`M` on a map that is not orthogonal, order 4 (order 6): 41 (109) for
2D 1-forms, 77 (209) for 3D 1-forms, 385 (1881) for 3D 2-forms; without
cross terms 5 (9) per spanned axis as a tensor product. The stars never
store :math:`M`: they apply it as the three sparse products
:math:`G^T (H T) G` (3 to 25 entries per row in :math:`G`, 33 to 73 in
:math:`H T` in 3D), which is 2 to 25 times faster than the assembled
matrix; ``assemble()`` and ``mass()->assemble()`` build it on request
(:doc:`performance-portability`).

**Materials.** A scalar coefficient multiplies :math:`\kappa` at the points
(a piecewise-constant one, :cpp:func:`declib::Material::from_cells`, as the
mean of the primal cells that meet at the point); the inverse direction
inverts the star of the reciprocal material. Diagonal and full tensors act on
the proxy of their reading as for the metric-averaged star,
:math:`\kappa = J^{-1} K J^{-T} \det J` on 1-form proxies and
:math:`J^T K J/\det J` on fluxes (a diagonal tensor along the grid lines on
an orthogonal map), and add cross terms on every geometry when they are
full. On the reference box with the pulled-back tensor of an affine map
every stencil and both variants reproduce the star of the image to
round-off (``tests/test_collocation_metric.cpp``). Smooth coefficients keep
the order.

.. _collocation-walls:

**Walls.** A non-periodic axis needs the ``UniformPrimal`` or
``UniformDual`` layout (the shifted layouts have no wall tables and throw)
and at least 10 cells at order 4, 14 (``UniformPrimal``) or 19
(``UniformDual``) at order 6, where the wall blocks of the two ends stop
overlapping. Along it the points of a component that spans the axis are the
cell centres and the two walls, and every piece takes the wall rows of the
summation-by-parts tables of :ref:`sbp-hodge-star` (interior order 4 or 6,
walls 2 or 3):

- :math:`D/h` becomes :math:`S/h`, cell integrals to the values at the
  centres and the walls, with its norm :math:`H_c` in :math:`H`; along the
  axes a component does not span, :math:`H` holds the vertex norm
  :math:`H_n`. Without cross terms :math:`M = G^T H T G` is then the ``Sbp``
  star, so ``Mass`` equals ``HighOrderVariant::Sbp`` with walls too.
- The midpoint interpolations get wall rows of degree 1 (order 4) or 2
  (order 6) that are adjoint in the norms, :math:`H_c I_{xc} = (H_n
  I_{cx})^T`, which keeps :math:`H T` symmetric, and whose norm-weighted
  block has norm 1 (other choices made ``Averaged`` indefinite at walls).
- The pairing solve along a dual axis uses the dual map :math:`\tilde S`
  (dual cell integrals over :math:`h` to the vertex values, its own wall
  rows), inverted by a fixed Chebyshev polynomial on an interval that holds
  its spectrum at every length: 26 or 27 terms on ``UniformPrimal`` and 25 or
  34 on ``UniformDual`` (orders 4, 6), fixed by the tables, so the star is
  still exactly linear. The cross pairing becomes
  :math:`P^T = \prod_{a \in A} S_a^T H_{c,a} \prod_{b \notin A} H_{n,b} \tilde S_b`
  (:doc:`pairings`).

**Natural data.** The values of :math:`\star\alpha` at the wall points
are not dual cochain values: the forward star writes them as the natural
boundary data of its result (:doc:`boundary-conditions`), on the extended
boundary dual cells, and on the cells beyond two or more walls (the edges
and corners of the box) where its point grid has points too; these do not
appear in ``boundary_values()``, but copies and boundary lifts carry them.
The dual-sourced direction :math:`\pm M^{-1} P^T s` reads them, so
:math:`\star\star = \pm 1` from the primal side and
:math:`\langle \alpha, \star\beta \rangle_P = \alpha^T M \beta` exactly.
From the dual side the star is a left inverse only: the forward star has one
dimension per wall point less than the dual cochains with their data, and
:math:`\star\star\tilde\beta` differs from :math:`\pm\tilde\beta` by a
form the pairing does not see. Data for an argument (a Neumann flux, say)
come from ``Form::set_boundary_values(region, omega, kind, options)``, which
for this scheme is the de Rham map on the boundary dual cells plus the
values on the edge and corner cells; the plain overload derives those from
the faces (:ref:`corner values <dual-boundary-corner-values>`), which costs the order at the
corners at order 6. The pairing commutes with :math:`d` up
to a boundary term that holds the wall values of the dual form, so the
codifferential ``M^{-1} d^T M`` of primal-hosted forms (natural conditions:
no flux) is the nested :math:`\star^{-1}\tilde d\star` only for zero
natural data of :math:`\star\beta`; ``codifferential()`` builds the
former, as on periodic axes. Inside ``codifferential()`` and
``hodge_laplacian()`` (the nested form on dual-hosted spaces) the data the
forward star writes into an intermediate form are dropped, so the next
:math:`\tilde d` reads zero there, as with every other star, and the
compositions keep consistent transposes; a composition you build yourself,
such as :math:`\tilde d \star`, reads them, which ``apply_transpose()``
does not see.

Measured with walls on the perturbed unit square
:math:`x = \xi + 0.04 \prod_b \sin 2\pi\xi_b\,(1, \dots, 1)` (which
keeps the walls and has cross terms up to them; max norm, relative
errors, both layouts):

.. list-table::
   :header-rows: 1
   :widths: 52 24 24

   * - Problem
     - order 4
     - order 6
   * - Star of the de Rham map, every degree, both directions (from the dual complex with the data of the scheme), 1D and 2D (32 to 64 and 48 to 96 cells)
     - 1.87-2.40
     - 2.38-3.18
   * - Natural data written by the star against the de Rham map on the boundary dual cells
     - 2.15-2.91
     - 2.58-3.14
   * - Same star from dual 0-forms in 2D with the corner values derived from the faces (plain ``set_boundary_values``)
     - 1.84-2.14
     - 2.23-2.46
   * - :math:`(\Delta + 1) u = f`, 0-forms with zero normal derivative, 2D (32 to 64 and 48 to 96 cells)
     - 2.93, 3.02
     - 3.74, 4.05
   * - Same for the 1-forms :math:`u = d\phi` (zero normal component), 2D
     - 1.95, 1.96
     - 2.79, 3.04
   * - The same two problems in 1D (48 to 96 and 96 to 192 cells): 0-forms, 1-forms
     - 3.97-4.04, 2.90-2.93
     - 3.83-3.95, 2.85-2.95

The wall rows bound the max-norm rates by 2 and 3 for the star, one more
for 0-form problems; in 1D order 4 reaches 4 and 3, as order 6 does.
``UniformDual`` at order 6 is pre-asymptotic below about 50 cells in 1D.

**Accuracy** on periodic axes (``tests/test_collocation_star.cpp`` and the Python tests, max
norm, relative errors, on the periodic map
:math:`x = \xi + 0.04 \prod_b \sin 2\pi\xi_b\,(1, \dots, 1)`, which is not
orthogonal; 16 to 32 cells per axis at order 4 and 24 to 48 at order 6
unless noted):

.. list-table::
   :header-rows: 1
   :widths: 52 24 24

   * - Problem
     - order 4
     - order 6
   * - Star of the de Rham map against the de Rham map of the star, every degree, both directions, 1D and 2D
     - 3.85-3.98
     - 5.76-5.94
   * - Same in 3D (12 to 24 cells, pre-asymptotic)
     - 3.55-3.93
     - 5.30 (1-forms, ``DISABLED_Rates3D``)
   * - Same with a smooth scalar material, 1D and 2D
     - 3.63-3.96
     - 5.70-5.93
   * - Same on the CG 3 interpolant of the map, 2D
     - 3.86-3.94
     - 5.73-6.13
   * - Same on its CG 1 interpolant, 2D
     - 1.92-2.16
     - 1.97-2.00
   * - Hodge Laplacian of the de Rham map, every degree, both hosts, 1D and 2D (``CrossPaired``)
     - 3.43-3.93
     - 5.49-5.92
   * - :math:`(\Delta + 1) u = f` solved, every degree, both hosts, 1D and 2D (12 to 24 and 16 to 32 cells)
     - 3.77-3.97
     - 5.60-5.87
   * - The last two with ``Mass`` on dual-hosted forms (read as cell integrals)
     - 1.91-2.27
     - 1.97-2.03
   * - Maxwell eigenvalue :math:`4\pi^2` of :math:`d^T M_2 d\, u = \lambda M_1 u` in 2D (8 to 16 to 32 and 10 to 20 to 40 cells)
     - 3.89, 3.98
     - 5.80, 5.95

The three metric stencils side by side (``tests/test_collocation_metric.cpp``,
2D 1-forms, both directions, the same map; errors at the finer grid, then
the rate; 3D from its ``DISABLED_Rates3D`` test, 12 to 24 cells):

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Problem
     - ``Averaged``
     - ``Collocated``
     - ``Split``
   * - Star, periodic, order 4
     - 1.4-1.7e-4, 3.85-3.86
     - 2.7-2.8e-4, 3.89-3.92
     - 1.6-1.8e-4, 3.86-3.93
   * - Star, periodic, order 6
     - 7.9-8.1e-7, 5.76-5.88
     - 1.1-1.2e-6, 5.83
     - 6.8-7.1e-7, 5.84-5.88
   * - Star with walls, order 4 (16 to 32 cells)
     - 0.8-1.0e-2, 1.99-2.18
     - 1.0-2.4e-2, 1.86-1.95
     - 0.5-1.1e-2, 1.71-2.03
   * - Star with walls, order 6 (24 to 48 cells)
     - 1.2-2.2e-3, 2.83-2.85
     - 1.0-1.3e-3, 2.96-3.11
     - 0.9-1.7e-3, 2.89-2.92
   * - Star with a smooth full tensor, periodic, order 4 / order 6 (16 to 32 and 32 to 64 cells)
     - 2.1e-4, 3.61 / 2.9e-7, 5.85
     - 2.5e-4, 3.85 / 2.4e-7, 5.93
     - 1.6e-4, 3.79 / 2.6e-7, 5.72
   * - :math:`(\Delta + 1) u = f`, periodic, order 4 / order 6
     - see above
     - 4.5e-4, 3.95 / 1.2e-6, 5.83
     - 3.0e-4, 3.97 / 6.8e-7, 5.87
   * - 3D star, periodic, order 4: 1-forms, 2-forms
     - 4.9e-4, 3.77; 6.7e-4, 3.74
     - 1.0e-3, 3.82; 1.1e-3, 3.56
     - 7.6e-4, 3.83; 7.5e-4, 3.67
   * - 3D star, periodic, order 6, 1-forms
     - 5.1e-5, 5.30
     - 8.3e-5, 5.50
     - 6.7e-5, 5.49
   * - 3D star with walls, order 4: 1-forms, 2-forms
     - 1.3e-2, 1.93; 1.5e-2, 1.99
     - 2.3e-2, 1.84; 1.8e-2, 2.00
     - 1.6e-2, 1.73; 1.1e-2, 2.17

``Split`` matches ``Averaged`` (within about a third either way) and
``Collocated`` is about twice as large on periodic grids, from its damping;
at walls the three are close. ``Averaged`` stays the default: it is the
summation-by-parts star without cross terms and the smallest stencil.

**Boundary star.** :cpp:class:`declib::BoundaryHodgeStar` with collocation
options is, on each boundary face :math:`F`, the mass form
:math:`G_F^T H_F T_F G_F` of the star above with :math:`F` as an
:math:`(n-1)`-dimensional grid of its own: the maps :math:`S` of the tables
along the tangential axes the boundary cell spans, the vertex norm along the
others, and the coefficients :math:`\kappa = \sqrt{g_F}\,(g_F^{-1})^{(k)}`
of the surface metric :math:`g_F = J_F^T J_F` at the staggered points of the
face, joined by the metric stencil of the options. It is summed over the
faces a cell lies in, sparse, symmetric and positive definite from
primal-hosted boundary forms, and the dual-hosted direction is its inverse
(CG with Jacobi). In 1D it is the diagonal ratio of the measures. Both
variants give this mass form, so its dual cochains are pairing-weighted
values, the natural data the ``Mass`` variant reads. Without cross terms it
equals the ``Sbp`` boundary star entry by entry
(``tests/test_collocation_boundary.cpp``, rectilinear grids and orthogonal
maps, both layouts, 2D and 3D). On a 2D map with curved sides the perimeter
:math:`\langle 1, \star_\partial 1\rangle_\partial` and the boundary energy
of the de Rham map of a smooth function converge to their Gauss quadratures
at

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Layout, order
     - Perimeter
     - Energy
   * - ``UniformPrimal``, 4
     - 4.97
     - 4.43
   * - ``UniformPrimal``, 6
     - 6.76
     - 6.03
   * - ``UniformDual``, 4
     - 4.72
     - 6.14
   * - ``UniformDual``, 6
     - 6.79
     - 5.77

(the three stencils agree in 2D, where a face carries one component).

.. _collocation-dual-side:

**Metric on the dual side.** A scheme seldom needs both directions of a
star cheaply. Maxwell's equations in 3D apply straight 2-forms to twisted
1-forms (:math:`H = \star B`) and twisted 2-forms to straight 1-forms
(:math:`E = \star^{-1} D`); with the metric on the primal side the second is
a CG solve. ``HodgeOptions::sparse_from[k_s] = Complex::Dual`` puts the
metric of the pair of primal :math:`k_s`-cells on the dual side, so the
explicit direction starts from the dual complex. The construction is the
one above with the complexes swapped. For the dual cochain of component
:math:`A` (dual cells spanning the axes not in :math:`A`):

.. math::

   \tilde G = \prod_{b \notin A} \tilde S_b / h_b, \qquad
   \tilde\kappa = \kappa^{-1} \text{ (at each point)}, \qquad
   \tilde\star = (-1)^{k(n-k)} \prod_{a \in A} h_a S_{\mathrm{int},a}^{-1}\, E^T\, \tilde T\, \tilde G ,

where :math:`\tilde T` is the ``Averaged`` stencil of :math:`\tilde\kappa`,
:math:`E^T` keeps the points off the walls and :math:`S_{\mathrm{int}}` is
the square block of interior rows of :math:`S` (:math:`D` on periodic axes).
Like the pairing solve of the primal side, :math:`S_{\mathrm{int}}^{-1}` is
a fixed Chebyshev polynomial (14, 20, 28 and 57 terms for ``UniformPrimal``
4, 6 and ``UniformDual`` 4, 6, from the tables; 12 and 13 on periodic
axes), so the star from dual forms is explicit and exactly linear. Its mass
matrix is :math:`\tilde M = \tilde G^T (H \tilde T) \tilde G` on the dual
cochains, and

.. math::

   P\,\tilde\star = \tilde s\,\tilde M \quad \text{exactly},

with :math:`\tilde s` the signs of the dual source cells: the star is
symmetric positive definite in the cross pairing,
:math:`\langle \tilde\alpha, \tilde\star\tilde\beta \rangle_P = \tilde\alpha^T \tilde M \tilde\beta`.
The table of variants becomes

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Variant
     - From dual :math:`(n-k)`-forms
     - From primal :math:`k`-forms
   * - ``CrossPaired``
     - :math:`\tilde\star`: point values, then the polynomial solves (explicit)
     - :math:`(-1)^{k(n-k)}\,\tilde M^{-1} \tilde s\, P`: the pairing, then CG with :math:`\tilde M`
   * - ``Mass``
     - :math:`\tilde s\,\tilde M`, sparse (assemblable)
     - :math:`(-1)^{k(n-k)}\,\tilde M^{-1} \tilde s`, CG with :math:`\tilde M`

``mass()``, ``cross_pairing()``, :cpp:class:`declib::CrossPairing` and
:cpp:class:`declib::InnerProduct` (now on the dual-hosted space, the mass
matrix of the dual side; on the primal-hosted space it throws) follow, and
``codifferential()`` and ``hodge_laplacian()`` use :math:`\tilde M` where
the primal side used :math:`M` (one CG solve on dual-hosted forms, nested
stars on primal-hosted ones). Without cross terms in the metric (1D,
:math:`k = 0, n`, rectilinear grids and orthogonal maps) the two sides are
the same operator, since the stencils are diagonal and
:math:`\tilde\kappa = 1/\kappa`; with cross terms the two stars of a pair
agree to the order. Scalar materials follow the rule of the primal side: the
star from dual forms with :math:`1/w` inverts the star from primal forms
with :math:`w`, and so do tensor materials (with the matrix inverse
:math:`K^{-1}`, through the proxies of the primal side).
``MetricStencil::Collocated`` and ``MetricStencil::Split`` build
:math:`\tilde T` from :math:`\tilde\kappa` exactly as :math:`T` from
:math:`\kappa`: on the wavy shears where ``Averaged`` is refused (from
either side) they stay positive (smallest scaled eigenvalue 8e-3 to 1e-2
in 2D, 9e-4 in 3D), and they converge at the order (2D 1-forms on the
perturbed map: 3.71-3.90 and 5.81-5.89 periodic, 1.94-2.43 and 2.68-2.85
with walls, Helmholtz 3.90-3.93 and 5.86-5.88; smooth full and diagonal
tensors 3.60-3.92 and 5.84-5.92; ``tests/test_collocation_metric.cpp``
runs every check of the stencils and tensors on both sides).

With walls, :math:`\tilde G` also has rows at the wall points along
:math:`A`, whose inputs are the natural data of the dual argument (the
boundary dual cells in the wall), and the cross terms of :math:`\tilde T`
read them at the points next to a wall: the star from dual forms reads the
natural data of its argument, and the star from primal forms those of its
result (``y = s(x)`` solves for the interior of ``y`` given its data; zero
data are a homogeneous natural condition). On rectilinear grids, in 1D and
for :math:`k = 0, n` nothing is read. Data come from
``Form::set_boundary_values(region, omega, kind, options)``. The wall rows
are of order 2 and 3, as on the primal side. One property is lost:
:math:`P\,\tilde\star = \tilde s\,\tilde M` holds with the interior rows of
the pairing only, while the wall points of the summation-by-parts norm
carry weight. A scheme that keeps one pair on each side and needs the
adjointness of :math:`d` and :math:`\tilde d` through the full pairing, such
as Maxwell with :math:`H` on the primal side and :math:`E` on the dual
side, is energy-exact on periodic grids but not with walls at orders 4 and
6 (its discrete operator has complex eigenvalues; the eigenvalues still
converge at 2.1 to 2.9). Summation-by-parts tables with zero wall weight
restore the energy but make the eigenvalues first order, so they are not
offered (see ``tools/studies/cross-paired-collocation/FINDINGS.md``,
section 7). At order 2 the metric-averaged star has no such limit
(:ref:`its dual side <metric-averaged-dual-side>`).

Measured (``tests/test_collocation_dual.cpp``, max norm, relative errors,
the perturbed maps above):

.. list-table::
   :header-rows: 1
   :widths: 52 24 24

   * - Problem
     - order 4
     - order 6
   * - Star of the de Rham map, every degree, both directions, periodic, 1D and 2D (16 to 32 and 24 to 48 cells)
     - 3.71-3.97
     - 5.81-5.92
   * - Same with walls, both layouts (32 to 64 and 48 to 96 cells; from primal forms with the data of the result)
     - 1.87-2.40
     - 2.40-3.17
   * - Difference to the primal-side star, 2D 1-forms, periodic
     - 3.60-3.87
     - 5.72-5.80
   * - Hodge Laplacian of the de Rham map, every degree, both hosts, periodic, 1D and 2D
     - 3.48-3.93
     - 5.58-5.92
   * - :math:`(\Delta + 1) u = f` with walls (natural conditions), primal-hosted 0-forms, 1D and 2D
     - 3.08-4.00
     - 3.67-4.03
   * - Same for the 1-forms :math:`u = d\phi`, 1D and 2D
     - 1.89-2.93
     - 2.75-3.03

.. code-block:: cpp

   HodgeOptions hd = HodgeOptions::collocation(4);
   hd.sparse_from[1] = Complex::Dual;                            // the pair of primal 1-cells
   auto E = M->space(1, Orientation::Straight);                  // in 3D: E primal, D dual 2-forms
   auto to_E = HodgeStar::create(E->dual_space(), hd);           // D -> E, explicit
   auto to_D = HodgeStar::create(E, hd);                         // E -> D, CG with M~

.. code-block:: python

   hd = dl.HodgeOptions.collocation(4)
   hd.sparse_from = (None, dl.Complex.DUAL, None, None)
   E = M.space(1, dl.Orientation.STRAIGHT)
   to_E = dl.HodgeStar(E.dual_space(), hd)

**Maxwell with explicit stars.** With the metric of the pair of primal
1-cells on the dual side and that of the pair of 2-cells on the primal
side, both stars a Maxwell step applies are explicit: :math:`H = \star B`
and :math:`E = \tilde\star D`. Both are symmetric positive definite in the
cross pairing, and :math:`\tilde d` is the adjoint of :math:`d` there up
to :math:`(-1)^{n+1}`, so with :math:`\dot B = -dE` and
:math:`\dot D = (-1)^{n+1}\tilde d H` the energy
:math:`\tfrac12\langle D, E\rangle_P + \tfrac12\langle B, H\rangle_P` is
exact on periodic grids, and leapfrog
(:math:`B` at half steps) conserves
:math:`\langle D^m, E^m\rangle_P + \langle B^{m-1/2}, H^{m+1/2}\rangle_P`
to round-off with no Krylov solve in a step
(``CollocationDual.MaxwellLeapfrog``: :math:`10^{-14}` over a period on
the perturbed maps; a standing wave converges at 3.68 and 5.77 in 2D and
3.59 in 3D at order 4). The cavity eigenvalues of the periodic 2D map
converge at 4.11 and 5.72 (the eight lowest, 8 to 16 and 12 to 24 cells,
``python/tests/test_declib.py``). With walls this holds at order 2 only
(:ref:`metric-averaged star on the dual side <metric-averaged-dual-side>`),
for the reason given above.
:download:`examples/collocation_maxwell.cpp <../../examples/collocation_maxwell.cpp>`
(and :download:`collocation_maxwell.py <../../examples/collocation_maxwell.py>`)
runs one period of a standing wave on the perturbed periodic cube with
either side for the 1-cells, and a perfectly conducting cavity at order 2
with the metric-averaged star. Time per leapfrog step on one core
(optimized build), against the metric on the primal side, whose step is
a CG solve with :math:`M_1` (Jacobi) and the same stars otherwise:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Grid, order
     - dual side for 1-cells
     - primal side (CG)
     - error of :math:`E` (max, dual / primal)
   * - :math:`12^3`, order 4
     - 0.001 s
     - 0.004 s
     - 2.5e-3 / 2.9e-3
   * - :math:`16^3`, order 4
     - 0.003 s
     - 0.011 s
     - 8.3e-4 / 1.1e-3
   * - :math:`24^3`, order 4
     - 0.011 s
     - 0.038 s
     - 1.8e-4 / 2.4e-4
   * - :math:`16^3`, order 6
     - 0.007 s
     - 0.026 s
     - 1.4e-4 / 1.8e-4

.. literalinclude:: ../../examples/collocation_maxwell.cpp
   :language: cpp
   :start-at: for (int m = 0; m < steps; ++m) {
   :end-before: const auto t1 = std::chrono::steady_clock::now();

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::collocation(4);          // cross paired, averaged stencil
   auto V1 = M->space(1, Orientation::Straight);                 // primal-hosted 1-forms
   auto s1 = HodgeStar::create(V1, h);                           // cell integrals to dual cell integrals
   OpPtr mass = s1->mass();                                      // s M, sparse
   OpPtr P = s1->cross_pairing();                                // metric free
   Scalar e = (*CrossPairing::create(V1, h))(a, (*s1)(a));       // a^T M a > 0
   OpPtr L = hodge_laplacian(V1, h);
   auto sbp_like = HodgeStar::create(V1, HodgeOptions::collocation(6, CollocationVariant::Mass));

.. code-block:: python

   h = dl.HodgeOptions.collocation(4)
   V1 = M.space(1, dl.Orientation.STRAIGHT)
   s1 = dl.HodgeStar(V1, h)
   mass, P = s1.mass(), s1.cross_pairing()
   e = dl.CrossPairing(V1, h)(a, s1(a))
   L = dl.hodge_laplacian(V1, h)
   sm = dl.HodgeStar(V1, dl.HodgeOptions.collocation(6, dl.CollocationVariant.MASS))

.. _material-hodge-star:

Material Hodge star
-------------------

A material coefficient (permittivity, conductivity, density, inverse
permeability, ...) enters exterior calculus through the star:
:math:`\star_w = w\star`, so that the weighted inner product of
:math:`j`-forms is :math:`(\alpha, \beta)_{w} = \int \alpha \wedge \star_w \beta`.
:cpp:class:`declib::Material` holds a positive coefficient :math:`w(x)`,
the diagonal entries of a diagonal tensor, or a full symmetric positive
definite tensor, and
:cpp:func:`declib::HodgeStar::create` takes it as an optional third argument.
The Galerkin, discrete geometric and metric-averaged stars put :math:`w`
inside their matrices instead (see :ref:`galerkin-hodge-star`,
:ref:`discrete-geometric-hodge-star` and :ref:`metric-averaged-hodge-star`);
the identities below hold for them too, except
:math:`\star_w\star_w = \pm\bar w^2`. The diagonal scheme multiplies the
entry of every primal–dual pair
:math:`(\sigma, \star\sigma)` by one averaged value :math:`\bar w_\sigma`,

.. math::

   (\star_w)_{\sigma\sigma} = \bar w_\sigma \frac{|\star\sigma|}{|\sigma|},

and uses the same :math:`\bar w_\sigma` on the star of the opposite complex.
So, exactly:

- :math:`\star_w` with :math:`w = 1` is the plain star, and :math:`w = c` gives :math:`c\star`;
- :math:`\star_{1/w}\star_w = (-1)^{k(n-k)}`, with
  :cpp:func:`declib::Material::reciprocal` the material of :math:`1/w`
  (the same averages, inverted), and :math:`\star_w\star_w = \pm\bar w^2`;
- :math:`\langle \alpha, \star_w\alpha \rangle \ge 0`.

**Diamond averages.** :math:`\bar w_\sigma` is an average over the pair's
diamond, the region spanned by :math:`\sigma` and :math:`\star\sigma` (on a
structured grid the box :math:`\sigma \times (\star\sigma \cap M)`, half a
box at a physical boundary), chosen with
:cpp:enum:`declib::CoefficientAverage`:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Average
     - :math:`\bar w_\sigma`
   * - ``Point``
     - :math:`w` at the pair centre :math:`\sigma \cap \star\sigma`.
   * - ``Arithmetic``
     - The mean over the diamond.
   * - ``Harmonic``
     - The harmonic mean over the diamond.
   * - ``Layered`` (default)
     - The harmonic mean along the cell that holds the straight form of the
       pair, of the arithmetic mean across the cell that holds the twisted
       form: :math:`\big(\mathrm{mean}_s (\mathrm{mean}_t\, w)^{-1}\big)^{-1}`.
       "In series along the integration cell, in parallel across the flux
       cell", as in the finite integration technique.

On an orthogonal mapped geometry the diamond is the image of the reference
box: the averages integrate in reference space with the weight
:math:`\det J` and read :math:`w` at the image points (piecewise-constant
materials at the image of each reference cell centre).
All four are within :math:`O(h^2)` of the pointwise coefficient for a smooth
:math:`w` (:math:`O(h)` on the half diamonds at a physical boundary, whose
centroid is off the pair centre), and the weighted Hodge Laplacian built from
them converges at second order (``test_material.cpp``). For a
piecewise-constant coefficient, given per primal :math:`n`-cell with
:cpp:func:`declib::Material::from_cells`, interfaces lie on primal cell
faces, and ``Layered`` gives the exact series and parallel combinations of
layered media: a 1D two-layer problem is solved exactly. Straight forms on
the primal complex never cross a primal plane along their extent, so there
``Layered`` reduces to the parallel value; straight forms on the dual complex
(the twisted-on-primal mapping) do cross it and get the series value.

**Which member is in series.** The coefficient maps a field intensity,
integrated along one member of the pair, to a flux, integrated over the
other (:math:`D = \varepsilon E`: :math:`E` along primal edges, :math:`D`
over dual faces), and ``Layered`` is harmonic along the intensity member.
By default (``MaterialSeries::Straight``) that is the straight member: the
coefficient multiplies the straight form. A coefficient that enters through
its reciprocal maps the straight form as a flux to the twisted form as an
intensity, for example :math:`H = B/\mu` with :math:`B` a straight 2-form,
or :math:`1/\sigma` on the straight flux of a diffusion problem whose
gradient is twisted. Build it with ``MaterialOptions::series =
MaterialSeries::Twisted`` and pass its reciprocal(): ``Layered`` is then
harmonic in :math:`\mu` along the dual edge and arithmetic across the face,
the physical series and parallel combinations. reciprocal() always gives the
exact inverse of the pair weights, whatever the series side.

**Diagonal tensors.** A tensor :math:`K = \mathrm{diag}(K_1, \dots, K_n)` acts
on the vector proxy of a form, so it applies to stars whose pairs have a
one-dimensional member. The pair's weight is :math:`\bar K_i`, with :math:`i`
the axis of the cell holding the straight form (reading
``FieldKind::OneForm``: a 1-form, proxy tangent to the edge) or of the cell
holding the twisted form (``FieldKind::NMinusOneForm``: an
:math:`(n-1)`-form, proxy normal to the face). In 2D both readings apply to
degree-1 forms and give different stars, so the reading is part of the
material. A tensor on the star of 0-forms or :math:`n`-forms throws. On an
orthogonal mapped geometry the components act along the coordinate lines
(the grid frame :math:`R`, the unit tangents of the coordinate lines): every
star applies :math:`R\,\mathrm{diag}(K_1, \dots, K_n)\,R^T`, and the
diagonal star's pair weight is :math:`\bar K_i` along grid axis :math:`i`.

**Full tensors.** A full symmetric positive definite tensor :math:`K(x)` has
:math:`n(n+1)/2` components, the upper triangle row by row in the physical
frame (:math:`K_{11}, K_{12}, K_{22}` in 2D;
:math:`K_{11}, K_{12}, K_{13}, K_{22}, K_{23}, K_{33}` in 3D), for example an
anisotropic conductivity whose principal axes are not the grid axes. It
couples the axes, so the diagonal star takes it only where it is diagonal
in the grid frame (:math:`R^T K R` diagonal to :math:`10^{-8}` relative at
every quadrature point, :math:`R = I` on a rectilinear geometry; it then
acts like the diagonal tensor of its diagonal) and throws TypeError
otherwise, as does the high-order star; the Galerkin, discrete geometric and metric-averaged stars apply it to the
physical proxy of the form of its reading, :math:`D = KE` for
``FieldKind::OneForm`` and :math:`H = KB` for ``FieldKind::NMinusOneForm``:
:math:`J^{-1} K J^{-T}\det J` on 1-form proxies and :math:`J^T K J/\det J`
on fluxes in the Galerkin and metric-averaged stars, and :math:`K` on each
region's reconstructed vector in the discrete geometric star (rotated,
:math:`R K R^T`, for the 2D flux reading). Its reciprocal() is the matrix
inverse :math:`K^{-1}`, so the inverse direction inverts the star of
:math:`K^{-1}`. Piecewise-constant tensors average the matrices.
:cpp:func:`declib::Material::matrix` gives the :math:`n \times n` matrix of
any coefficient (:math:`wI`, the diagonal, or the full tensor; inverted for a
reciprocal) and checks that it is symmetric positive definite.
``cell_values()``, ``from_form()`` and ``from_checkpoint()`` take tensors of
every kind (a 0-form valued in a trivial bundle of rank
:math:`n(n+1)/2`). On the reference box with the pulled-back tensor
:math:`K = |\det A| A^{-1}A^{-T}` (1-form proxy) or :math:`A^T A/|\det A|`
(flux) each of the three stars reproduces the star of the image of the box
under the affine map :math:`x = A\hat x` to round-off
(``test_tensor_material.cpp``).

.. code-block:: cpp

   // An anisotropic conductivity rotated by 30 degrees: K = R diag(10, 1) R^T.
   auto K = Material::from_function(M->geometry_ptr(), [](std::span<const Real>, std::span<Real> v) {
       const Real c = std::cos(M_PI / 6), s = std::sin(M_PI / 6);
       v[0] = 10 * c * c + s * s; v[1] = 9 * c * s; v[2] = 10 * s * s + c * c;
   }, 3);
   auto s1 = HodgeStar::create(M->space(1, Orientation::Straight), HodgeOptions::galerkin(), K);

.. code-block:: python

   c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
   K = dl.Material.from_function(M.geometry, lambda x, y: (10 * c * c + s * s, 9 * c * s, 10 * s * s + c * c),
                                 components=3)
   s1 = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), dl.HodgeOptions.galerkin(), K)

**Coefficients from data.** :cpp:func:`declib::Material::from_form` builds a
material from a 0-form: hosted on the dual complex (values at cell centres)
it is piecewise constant per cell, hosted on the primal complex (values at
vertices) it is interpolated multilinearly. The 0-form may live on a coarser
mesh whose cells are unions of the target's cells, so one coefficient serves
every level of a refinement study.
:cpp:func:`declib::Material::cell_values` samples a material at the cell
centres as such a 0-form, and :cpp:func:`declib::Material::from_checkpoint`
reads one back from a :cpp:class:`declib::CheckpointFile`.

.. code-block:: cpp

   auto eps = Material::from_function(M->geometry_ptr(),
       [](std::span<const Real> x, std::span<Real> v) { v[0] = 2 + std::sin(x[0]); });
   auto s1 = HodgeStar::create(M->space(1, Orientation::Straight), HodgeScheme::Diagonal, eps);
   MaterialSet w;                       // w_j per degree j; unset means 1
   w.set(1, eps).set(2, mu->reciprocal());
   OpPtr L = hodge_laplacian(M->space(1, Orientation::Straight), w);

.. code-block:: python

   eps = dl.Material.from_function(M.geometry, lambda x, y: 2 + math.sin(x))
   s1 = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), material=eps)
   L = dl.hodge_laplacian(M.space(1, dl.Orientation.STRAIGHT), materials={1: eps})
   kappa = dl.Material.from_cells(M.geometry, lambda x, y: 1.0 if x < 0.5 else 10.0)

**Coefficients as inputs.** :cpp:class:`declib::MaterialHodgeStar` is the
diagonal star with its coefficient as the first input of an expression graph
node, :math:`(c, x) \mapsto \star_{w(c)} x`, so that a material can be
differentiated, as in parameter estimation, sensitivities and
PDE-constrained optimization. The coefficient :math:`c` is a 0-form on the
mesh of the star, read as :cpp:func:`declib::Material::from_form` reads it
(piecewise constant per primal :math:`n`-cell when hosted on the dual
complex, multilinear when hosted on the primal complex), scalar or valued in
a trivial bundle of rank :math:`n` for a diagonal tensor. The node computes

.. math::

   y_\sigma = \bar w_\sigma(c)\, (\star x)_\sigma,

with :math:`\star` the star without a material and :math:`\bar w_\sigma(c)`
the diamond average of the pair (every ``CoefficientAverage``, series and
reading; :math:`1/\bar w_\sigma` with ``reciprocal``), the same values as the
star of ``Material::from_form(geometry, c)``. The weights are written as
explicit functions of the coefficient's values: for each owned pair, the
quadrature samples of its diamond, their weights (times :math:`|\det J|` on a
mapped geometry) and the coefficient values each sample interpolates. Forward
dual numbers then give the directional derivative :math:`d\bar w[\delta c]`,
the gradient of every pair weight (for the transposes) and second
derivatives. The node is linear in :math:`x`, linear in :math:`c` for the
point and arithmetic averages without ``reciprocal`` (then bilinear), and
rational in the coefficient's values otherwise. Its derivatives in both
inputs are exact, with matrix-free transposes and assembled matrices, and so
are the second derivatives of every pair:

.. math::

   \partial_c^2 y[v, u] = d^2 \bar w[v, u] \odot \star x, \qquad
   \partial_c \partial_x y[v, u] = d \bar w[v] \odot \star u, \qquad
   \partial_x^2 y = 0.

:cpp:func:`declib::material_mass` gives the mass :math:`V \to V^*` with the
coefficient as an input (the star itself for the diagonal scheme). The node
takes rectilinear and orthogonal mapped geometries and
``HodgeScheme::Diagonal`` only; a full tensor is not an input (build a fixed
one with ``Material::from_form``). Positivity of the coefficient is checked
only where an average divides by it (harmonic, layered, reciprocal).

.. code-block:: cpp

   const auto C = M->space(0, Orientation::Twisted);   // straight_on_primal: one value per cell
   const auto S = MaterialHodgeStar::create(M->space(1, Orientation::Straight), C);
   const Expr c = Expr::argument(C, "c"), E = Expr::argument(S->input(1), "E");
   const auto G = ComposedOperator::create({(*S)({c, E})}, {c, E}, "D = eps(c) E");
   // G->tangent_operator(), G->adjoint_operator() and G->second_order_adjoint_operator() include c.

.. code-block:: python

   C = M.space(0, dl.Orientation.TWISTED)
   S = dl.MaterialHodgeStar(M.space(1, dl.Orientation.STRAIGHT), C, average=dl.CoefficientAverage.HARMONIC)
   c, E = dl.Expr.argument(C, "c"), dl.Expr.argument(S.domain, "E")
   G = dl.ComposedOperator(S(c, E), [c, E])

The boundary star :cpp:class:`declib::BoundaryHodgeStar` has no material
version yet.

Derived operators
-----------------

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Operator
     - Definition
     - Function
   * - Codifferential
     - :math:`\delta = (-1)^{n(k+1)+1} \star d \star`, :math:`k`-forms to
       :math:`(k-1)`-forms
     - :cpp:func:`declib::codifferential`
   * - Hodge Laplacian
     - :math:`\Delta = d\delta + \delta d` (:math:`d^\nabla` on tangent and
       cotangent bundles); :math:`d P \delta + \delta d` with essential
       conditions
     - :cpp:func:`declib::hodge_laplacian`
   * - Mass matrix
     - :math:`M = \star`, the inner product (:cpp:class:`declib::InnerProduct`,
       see :doc:`pairings`)
     - :cpp:func:`declib::mass`
   * - Weighted codifferential
     - :math:`\delta_w = (-1)^{n(k+1)+1} \star_{w_{k-1}}^{-1} d \star_{w_k}`,
       the adjoint of :math:`d` for the weighted inner products
     - :cpp:func:`declib::codifferential` with a :cpp:struct:`declib::MaterialSet`
   * - Weighted Hodge Laplacian
     - :math:`L_w = d\delta_w + \delta_w d`, in the continuum
       :math:`w_k^{-1}\delta(w_{k+1}du) + d(w_{k-1}^{-1}\delta(w_k u))`
     - :cpp:func:`declib::hodge_laplacian` with a :cpp:struct:`declib::MaterialSet`
   * - Weighted mass matrix
     - :math:`M_w = \star_{w_k}`
     - :cpp:func:`declib::mass` with a :cpp:struct:`declib::MaterialSet`
   * - Hodge Laplacian of an expression
     - :math:`L_w u` with the boundary data of the conditions of the space of
       :math:`u` (an affine expression, see :doc:`boundary-conditions`)
     - :cpp:func:`declib::hodge_laplacian`, :cpp:func:`declib::hodge_laplacian_terms`
       and :cpp:func:`declib::codifferential` with an :cpp:class:`declib::Expr`

The codifferential is the exact adjoint of :math:`d` in the inner product,
:math:`(d\alpha, \beta) = (\alpha, \delta\beta)`, whenever the natural
boundary data is zero, so :math:`\Delta = d\delta + \delta d` is positive
semi-definite in that inner product and :math:`\Delta u = f` is the discrete
:math:`-\nabla^2 u = f` for a 0-form. The Hodge Laplacian converges at second
order for every form degree in 1D, 2D and 3D on periodic grids, and for
essential conditions on every degree on bounded grids, under both grid
mappings. With essential conditions it is the Laplacian of the relative
complex; see :doc:`boundary-conditions`.

The weighted operators take a :cpp:struct:`declib::MaterialSet`, one
:cpp:class:`declib::Material` :math:`w_j` per degree (unset entries mean
:math:`w_j = 1`); a :math:`k`-form operator reads :math:`w_{k-1}`,
:math:`w_k` and :math:`w_{k+1}`. Exactly: :math:`M_w L_w` is symmetric and
positive semi-definite for natural and periodic conditions; constant weights
scale the two halves, :math:`L_w = (w_{k+1}/w_k)\,\delta d + (w_k/w_{k-1})\,d\delta`;
and :math:`\star_{w_k} L_w = \pm L_{w'} \star_{w_k}` with
:math:`w' = (1/w_{k+1}, 1/w_k, 1/w_{k-1})` on the :math:`(n-k)`-forms of the
opposite orientation, so a weighted twisted problem is the star conjugate of
a weighted straight one. With all weights 1 they are the plain operators.

The operators compose like any others. The Laplacian
:math:`\nabla^2 u = \star^{-1} d \star d u` of a 0-form, written out:

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :lines: 7-16

.. _block-operators:

Block operators
---------------

A :cpp:class:`declib::MultiOperator` maps a :cpp:class:`declib::MultiForm`
to another (see :doc:`concepts`, "Multi-form spaces"):

.. math::

   (A x)_i = \sum_j A_{ij} x_j, \qquad A_{ij} : V_j \to W_i ,

with each block a :cpp:class:`declib::LinearOperator` or null for a zero
block. Spaces are taken from the blocks; a row or column of zero blocks needs
its space passed explicitly. A block operator has the whole capability
contract, block by block: the matrix-free transpose
:math:`(A^T y)_j = \sum_i A_{ij}^T y_i`, the pairing adjoint
:math:`(A^\dagger)_{ji} = A_{ij}^\dagger`, which satisfies
:math:`\sum_i \langle (A x)_i, \beta_i \rangle = \sum_j \langle x_j, (A^\dagger \beta)_j \rangle`,
a ``MATSHELL`` on the monolithic vectors, and assembly. ``assemble()``
gives a ``MATNEST`` of the assembled blocks by default;
``assemble(MATAIJKOKKOS)`` gives one monolithic matrix (for direct solvers
or algebraic multigrid on the whole system), with the same action.
``assemble_into`` refills either kind. Products, sums, scalar multiples and
transposes of block operators are block operators;
:cpp:func:`declib::block_diag` and ``identity(W)`` build the common ones.

.. _one-kind-of-linear-operator:

One kind of linear operator
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:cpp:class:`declib::MultiOperator` derives from
:cpp:class:`declib::LinearOperator`: a block operator *is* a linear
operator, and every linear operator acts on multi-forms. The interface
that both share:

* ``domains()`` and ``ranges()`` are the multi-form spaces; an operator on
  forms has one component, the product of ``domain()`` and ``range()``.
* ``domain()`` and ``range()`` are the form spaces of a one-component
  operator and null for a block operator with several components.
* ``rows()``, ``cols()`` and ``block(i, j)``: an operator on forms is its
  own only block.
* ``apply`` and ``apply_transpose`` on multi-forms; an operator on forms
  takes one-component multi-forms (views of the same vector), and a
  one-by-one block operator takes forms.

So an ``OpPtr`` may hold either kind. Products, sums, differences, scalar
multiples and transposes of ``OpPtr`` values that involve a block operator
(or an operator with no single domain) are block operators, with operators
on forms taken as one-by-one blocks; ``MultiOperator::from(A)`` gives the
block view of any ``OpPtr``. :cpp:func:`declib::inverse` of a one-by-one
block operator is the inverse of its block; a larger block operator has no
inverse operator, solve with a :cpp:class:`declib::LinearSolver`. Default
arguments follow the static type: ``assemble()`` on a ``MultiOpPtr`` gives
a ``MATNEST``, on an ``OpPtr`` a monolithic ``MATAIJKOKKOS``; pass the type
to be explicit. The
problems (see :doc:`solvers`) take either kind with a form or a multi-form
right-hand side, as long as the shapes agree.

In Python, :class:`~declib.operators.MultiOperator` is a subclass of
:class:`~declib.operators.LinearOperator` with the same rules: ``A.domains`` and
``A.ranges`` are the :class:`~declib.forms.MultiFormSpace` objects,
``A.domain`` and ``A.range`` are the form spaces of a one-component
operator (``None`` otherwise), and ``L @ A``, ``L + A`` and ``A - L`` mix
both kinds.

.. code-block:: cpp

   OpPtr L = hodge_laplacian(V);
   MultiForm x(L->domains());                 // one component
   MultiForm y = (*L)(x);                     // L on the component
   OpPtr A = MultiOperator::create({{L}});    // a block operator as an OpPtr
   Form z = (*A)(x[0]);                       // one-by-one: acts on forms
   OpPtr B = A + L;                           // a block operator

.. code-block:: python

   L = dl.hodge_laplacian(V)
   y = L(L.domains.zeros())                   # a MultiForm
   A = dl.MultiOperator([[L]])
   z = A(V.zeros())                           # a Form
   B = A + L                                  # a MultiOperator

The mixed form of the Hodge Laplacian on :math:`(k-1)`-forms
:math:`\sigma` and :math:`k`-forms :math:`u`, as a saddle-point system:

.. code-block:: cpp

   using namespace declib;
   auto d  = ExteriorDerivative::create(V0);              // V0: (k-1)-forms
   auto s0 = HodgeStar::create(V0), s1 = HodgeStar::create(d->range());
   auto A  = MultiOperator::create({{s0, d->pairing_adjoint() * s1},
                                    {s1 * d, nullptr}});
   MultiForm x(A->domains());
   x["1"] = u0.copy();                                     // copy a form into a component
   MultiForm y = (*A)(x);
   Mat nest = A->assemble();                               // MATNEST
   Mat mono = A->assemble(MATAIJKOKKOS);                   // monolithic

.. code-block:: python

   d = dl.ExteriorDerivative(V0)
   s0, s1 = dl.HodgeStar(V0), dl.HodgeStar(d.range)
   A = dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]])
   x = A.domains.zeros()
   x[1] = u0
   y = A(x)
   nest, mono = A.assemble(), A.assemble("aijkokkos")
