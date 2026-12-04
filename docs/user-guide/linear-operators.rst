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
   * - Inverse
     - :cpp:func:`declib::inverse`
     - :py:func:`declib.operators.inverse`

:cpp:func:`declib::inverse` is exact for diagonal operators (such as the
diagonal Hodge star) and a ``KSP`` solve otherwise, configured with
:cpp:struct:`declib::KSPOptions` and the PETSc options database.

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
:cpp:class:`declib::BoundaryHodgeStar`, a diagonal linear operator between
boundary form spaces (:cpp:class:`declib::BoundaryFormSpace`) that uses
measures in the boundary (codimension 1); see :ref:`boundary-pairings`.
Domain forms reach the boundary through the trace
(:cpp:class:`declib::Trace`) or their natural boundary data
(:cpp:func:`declib::Form::boundary_values`).

The diagonal star needs an orthogonal geometry
(:cpp:func:`declib::Geometry::is_orthogonal`). ``HodgeScheme::Galerkin``, the
mass matrix of tensor-product Whitney forms for mapped geometries, is not
implemented yet.

.. code-block:: python

   V1 = M.space(1, dl.Orientation.STRAIGHT)
   s1 = dl.HodgeStar(V1)                  # straight 1-forms -> twisted (n-1)-forms
   s1_inv = dl.inverse(s1)                # exact: the star is diagonal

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

The codifferential is the exact adjoint of :math:`d` in the inner product,
:math:`(d\alpha, \beta) = (\alpha, \delta\beta)`, whenever the natural
boundary data is zero, so :math:`\Delta = d\delta + \delta d` is positive
semi-definite in that inner product and :math:`\Delta u = f` is the discrete
:math:`-\nabla^2 u = f` for a 0-form. The Hodge Laplacian converges at second
order for every form degree in 1D, 2D and 3D on periodic grids, and for
essential conditions on every degree on bounded grids, under both grid
mappings. With essential conditions it is the Laplacian of the relative
complex; see :doc:`boundary-conditions`.

The operators compose like any others. The Laplacian
:math:`\nabla^2 u = \star^{-1} d \star d u` of a 0-form, written out:

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :lines: 7-16
