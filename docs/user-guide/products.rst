Products, Lie derivatives and boundary data
===========================================

Phase 2 adds the bilinear and nonlinear operators of exterior calculus: the
wedge product, the interior product and its exact pairing adjoint, the Lie
derivative, and natural boundary data on the extended dual complex.

Bilinear operators
------------------

A :cpp:class:`declib::BilinearOperator` maps two forms to a third. Freezing
one argument gives a linear operator, which is how bilinear operators enter
solvers and how their Jacobians are formed:

.. math::

   \partial B(a, b)[\delta a, \delta b] = B(\delta a, b) + B(a, \delta b),

that is ``B->fix_right(b)`` applied to :math:`\delta a` plus
``B->fix_left(a)`` applied to :math:`\delta b`. A frozen argument is held by
reference: when it changes, the operator follows, and a cached assembled
matrix is rebuilt the next time it is needed (see
:cpp:func:`declib::Form::state`). The frozen form must outlive the operator.
In Python the operator keeps the form alive itself.

Wedge product
-------------

The first scheme is the cubical cup product of two straight forms,
:cpp:class:`declib::CupProduct`. Both forms live on the complex that hosts
straight forms. On a cell :math:`\sigma` spanning the axes :math:`S`,

.. math::

   (a \cup b)(\sigma) = \sum_{A \sqcup B = S} \epsilon(A, B)\,
       a(\sigma_A^{\mathrm{front}})\, b(\sigma_B^{\mathrm{back}}),

where :math:`\sigma_A^{\mathrm{front}}` is the face spanning :math:`A` at the
low end of the axes in :math:`B`, :math:`\sigma_B^{\mathrm{back}}` is the
face spanning :math:`B` at the high end of the axes in :math:`A`, and
:math:`\epsilon(A, B)` is the sign of :math:`dx^A \wedge dx^B` relative to
:math:`dx^S`. The product is topological (it reads no geometry), associative,
and satisfies the Leibniz rule exactly:

.. math::

   d(a \cup b) = da \cup b + (-1)^k a \cup db.

It is not graded commutative and converges at first order.
``CupProduct::Variant::Symmetrized`` averages it with the opposite-corner
product, :math:`\tfrac12 (a \cup b + (-1)^{kl} b \cup a)`. That keeps the
Leibniz rule, makes the product graded commutative and second-order accurate,
and gives up associativity. Products of straight with twisted forms, and of
twisted with twisted forms, are still to be designed.

Bundle-valued forms combine their fibers with a
:cpp:class:`declib::FiberProduct`: ``scalar``, ``scale`` (scalar times
vector), ``dot`` or ``cross``.

.. code-block:: cpp

   auto V1 = M->space(1, Orientation::Straight);
   auto wedge = Wedge::create(V1, V1, CupProduct::create());
   Form c = (*wedge)(a, b);                 // a 2-form

Interior product
----------------

The interior product follows the extrusion construction of Mullen, Memari,
de Goes and Desbrun, "Discrete Lie advection of differential forms" (Found.
Comput. Math. 11, 2011). For a :math:`(k-1)`-cell :math:`\sigma`,

.. math::

   \int_\sigma i_X \alpha = \frac{d}{dt}\Big|_{t=0} \int_{E_X(\sigma, t)} \alpha,

where :math:`E_X(\sigma, t)` is the region swept by :math:`\sigma` along the
flow of :math:`X`. On a structured grid the extrusion is split by
dimension. For each axis :math:`b` that :math:`\sigma` does not span, the
:math:`k`-cells :math:`\sigma + b` form a row of finite volumes with
:math:`\sigma` as the face between two of them, and

.. math::

   (i_X \alpha)(\sigma) = \sum_{b \notin \sigma} (-1)^{m_b}\, |\sigma|\,
       u^b(\sigma)\, \hat\alpha_b(\sigma).

Here :math:`m_b` is the position of :math:`b` among the axes of
:math:`\sigma + b`, :math:`u^b` is the velocity component averaged to the
centre of :math:`\sigma`, and :math:`\hat\alpha_b` is the density
:math:`\alpha / |\sigma + b|` reconstructed at :math:`\sigma`. The
reconstruction is the only free choice, made with
:cpp:class:`declib::ExtrusionScheme`:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Reconstruction
     - Properties
   * - ``Centered``
     - Average of the two neighbours. Bilinear, second order, no numerical
       dissipation; has an exact adjoint and gives energy-conserving
       advection.
   * - ``Upwind``
     - The upwind cell, the basic scheme of the paper. First order.
   * - ``WENO3``, ``WENO5``
     - Weighted essentially non-oscillatory reconstruction from the upwind
       side with the Jiang–Shu weights. Third and fifth order in the
       reconstruction (overall second order on general grids because the
       velocity is averaged to the cells), non-oscillatory at
       discontinuities. Need a topology with ``stencil_width`` 2 or 3. Near
       a non-periodic boundary the stencil falls back to WENO3 and then to
       first-order upwinding.

The vector field is a discrete form: a twisted :math:`(n-1)`-form (the flux
:math:`i_X \mathrm{vol}`) or a straight 1-form (the circulation
:math:`X^\flat`). Both work on either grid mapping.

The upwind and WENO reconstructions depend on the sign of :math:`X` and on
:math:`\alpha` itself, so they are not bilinear. For them ``fix_left``,
``fix_right`` and ``adjoint`` throw, and
:cpp:func:`declib::InteriorProduct::linearization` gives the linear operator
with the reconstruction frozen at a reference :math:`(X, \alpha)`. Applied to
:math:`\alpha` it reproduces ``apply(X, alpha)`` exactly.

Exact adjoint
~~~~~~~~~~~~~

For bilinear schemes, ``InteriorProduct::adjoint()`` gives
:math:`i_X^\dagger` with

.. math::

   \langle i_X \alpha, \beta \rangle = \langle \alpha, i_X^\dagger \beta \rangle

to round-off, defined as the pairing adjoint :math:`S_V A^T S_W` of the
assembled matrix :math:`A` of :math:`\alpha \mapsto i_X \alpha`. Exact
adjointness is what makes discrete Lie derivatives and Hamiltonian brackets
conserve energy.

Lie derivative
--------------

:cpp:func:`declib::lie_derivative` builds :math:`L_X = d\, i_X + i_X\, d`
by Cartan's formula. Because :math:`d \circ d = 0` holds exactly, the
discrete Lie derivative commutes with :math:`d` exactly, so closed forms stay
closed.

Energy-conserving advection
---------------------------

For a straight 0-form :math:`q`, let :math:`K = i_X d` and :math:`M = \star`.
The split form

.. math::

   q_t = -\tfrac12 \left( K q - M^{-1} K^\dagger M q \right)

is skew in the energy inner product :math:`(q, p) = \langle q, M p \rangle`,
because :math:`\langle q, M K q\rangle = \langle K q, M q\rangle = \langle q,
K^\dagger M q\rangle` exactly. Implicit midpoint keeps quadratic invariants of
linear skew systems, so the energy :math:`\tfrac12 \langle q, M q \rangle` is
conserved to round-off. This is the phase 2 acceptance test; the program is
:download:`examples/advection.cpp <../../examples/advection.cpp>`.

.. literalinclude:: ../../examples/advection.cpp
   :language: cpp
   :lines: 33-39

Natural boundary data
---------------------

Forms hosted on the dual complex take boundary data on the boundary cells of
the extended dual complex, with :cpp:func:`declib::Form::set_boundary_values`.
The values live in the ghosted local vector, outside the owned values, so they
are not degrees of freedom and ghost exchanges keep them. Operators read them
wherever their stencils reach the boundary, and the dual exterior derivative
then satisfies the discrete Stokes theorem with boundary terms,
:math:`d R(\omega) = R(d\omega)` on every dual cell.

Applying an operator to a form with boundary data is therefore affine.
Assembled and shell matrices hold the linear part, and forms that wrap PETSc
vectors carry no boundary data. To solve :math:`A x = b` with boundary data
:math:`g`, solve :math:`A x_0 = b - A\,\mathrm{lift}(g)` with the matrix,
where :cpp:func:`declib::Form::boundary_lift` gives
:math:`\mathrm{lift}(g)`:

.. code-block:: cpp

   Form lift = V->zeros();
   lift.set_boundary_values(BoundaryRegion::all(), g);
   Form rhs = V->from_function(f);
   rhs.axpy(-1, (*L)(lift));
   inverse(L)->apply(rhs, u);              // u has boundary values g

Forms hosted on the primal complex take essential conditions instead
(:cpp:func:`declib::FormSpace::with_essential`).

Nonlinear operators and functionals
-----------------------------------

Subclass :cpp:class:`declib::NonlinearOperator` with ``apply`` and
``jacobian``. :cpp:func:`declib::NonlinearOperator::attach` installs the
residual :math:`F(x) - b` and the assembled Jacobian on a PETSc ``SNES``.
Python subclasses of ``declib.NonlinearOperator`` have the same ``attach``
for a ``petsc4py.PETSc.SNES``. A :cpp:class:`declib::Functional` returns its
gradient in the dual space, through the metric-free pairing.
