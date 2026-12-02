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

Bundle-valued forms are differentiated componentwise, which needs a trivial
bundle; the covariant derivative for other bundles is not implemented yet.

.. code-block:: cpp

   auto V1 = M->space(1, Orientation::Straight);
   auto d1 = ExteriorDerivative::create(V1);          // straight 1-forms -> straight 2-forms
   Form w  = V1->from_function(omega, FieldKind::OneForm);   // dx-coefficients of a 1-form
   Form dw = (*d1)(w);
   auto dT = d1->pairing_adjoint();                   // d on twisted (n-2)-forms, sign (-1)^(k+1) = +1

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
     - :math:`\Delta = d\delta + \delta d`
     - :cpp:func:`declib::hodge_laplacian`
   * - Mass matrix
     - :math:`M = \star`, the inner product (see :doc:`pairings`)
     - :cpp:func:`declib::mass`

The codifferential is the exact adjoint of :math:`d` in the inner product,
:math:`(d\alpha, \beta) = (\alpha, \delta\beta)`, whenever the natural
boundary data is zero, so :math:`\Delta = d\delta + \delta d` is positive
semi-definite in that inner product and :math:`\Delta u = f` is the discrete
:math:`-\nabla^2 u = f` for a 0-form. The Hodge Laplacian converges at second
order for every form degree in 1D, 2D and 3D on periodic grids, and for the
Dirichlet problem of 0-forms on bounded grids, under both grid mappings.

The operators compose like any others. The Laplacian
:math:`\nabla^2 u = \star^{-1} d \star d u` of a 0-form, written out:

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :lines: 7-16
