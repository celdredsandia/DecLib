Pairings: topological pairing and inner product
===============================================

Two bilinear forms turn pairs of discrete forms into numbers. The topological
(duality) pairing needs no metric and pairs a form with one of the
complementary type. The inner product pairs two forms of the same type and is
built from the topological pairing and the Hodge star.

Topological pairing
-------------------

:cpp:class:`declib::Pairing` is the discrete counterpart of
:math:`\int_M \alpha \wedge \beta` for a :math:`k`-form :math:`\alpha` and a
form :math:`\beta` of the complementary type: degree :math:`n-k`, the
opposite orientation and the dual bundle. That type is
:cpp:func:`declib::FormSpace::dual_space`. Under either grid mapping the two
forms live on the same primal cells, :math:`\alpha` on a cell :math:`\tau`
and :math:`\beta` on its partner :math:`\tau'` on the other complex, so

.. math::

   \langle \alpha, \beta \rangle = \sum_\tau s_\tau\, \alpha_\tau\, \beta_{\tau'},
   \qquad s_\tau = \operatorname{sign}\left( dx^{Q} \wedge dx^{Q^c} \right),

where :math:`Q` are the axes :math:`\tau` spans. There are no metric
factors. The sign has a direct meaning: :math:`s_\tau = +1` exactly when the
outer orientation of :math:`\tau'` agrees with the inner orientation of
:math:`\tau` (see :ref:`orientation-conventions`), so each term is the
product of the two values measured in the same orientation. Vector-valued
forms are contracted with the canonical pairing of the fiber and its dual.

.. code-block:: cpp

   auto V  = M->space(1, Orientation::Straight);
   auto P  = Pairing::create(V);                 // V x V*, V* = twisted (n-1)-forms
   Scalar v = (*P)(alpha, beta);                 // reduced over all ranks
   Vec s   = Pairing::signs(*V);                 // the s_tau, in the layout of V

.. code-block:: python

   P = dl.Pairing(V)
   v = P(alpha, beta)

The pairing identifies :math:`V^*` with the dual of :math:`V`, which is why
it appears wherever a form must be moved to the dual space without a metric:

- the pairing adjoint :math:`A^\dagger : W^* \to V^*` of a linear operator
  :math:`A : V \to W` is defined by
  :math:`\langle A x, \beta \rangle = \langle x, A^\dagger \beta \rangle` and
  equals :math:`S_V A^T S_W` with :math:`S` the diagonal sign matrices. For
  the exterior derivative it is :math:`(-1)^{k+1} d` on the opposite complex
  (see :doc:`linear-operators`), and for the interior product it is
  :math:`i_X^\dagger` (see :doc:`products`);
- a :cpp:class:`declib::Functional` returns its gradient in the dual space,
  :math:`\langle \nabla F(x), \delta x \rangle = F'(x)\,\delta x`, without
  choosing an inner product;
- Stokes' theorem and summation by parts are statements about the pairing,
  and they hold exactly.

Inner product
-------------

The :math:`L^2` inner product of two forms of the same type is

.. math::

   (\alpha, \beta) = \langle \alpha, \star \beta \rangle = \langle \alpha, M \beta \rangle ,

with the mass matrix :math:`M = \star : V \to V^*`
(:cpp:func:`declib::mass`, :py:func:`declib.operators.mass`). With the
diagonal Hodge star the signs cancel,

.. math::

   (\alpha, \beta) = \sum_\tau \frac{|\tau'|}{|\tau|}\, \alpha_\tau \beta_\tau ,

so :math:`M` is symmetric positive definite and its inverse is exact. A
Galerkin star, not implemented yet, would give a sparse, non-diagonal
:math:`M` on mapped geometries with the same interface.

.. code-block:: cpp

   OpPtr Mv = mass(V);
   Scalar energy = 0.5 * (*Pairing::create(V))(q, (*Mv)(q));   // (q, q) / 2

The inner product is what makes the metric adjoints of the library exact:

- the codifferential is the adjoint of :math:`d`,
  :math:`(d\alpha, \beta) = (\alpha, \delta\beta)`, whenever the natural
  boundary data is zero;
- an operator :math:`K` is skew in the inner product when
  :math:`K^\dagger M = -M K`. The energy-conserving advection operator
  :math:`-\tfrac12 (K - M^{-1} K^\dagger M)` of :doc:`products` has this
  form for any :math:`K`, so its energy :math:`\tfrac12 (q, q)` is conserved
  to round-off.
