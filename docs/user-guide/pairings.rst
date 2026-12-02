Pairings: topological pairings and inner products
=================================================

Two kinds of bilinear forms turn pairs of discrete forms into numbers. A
topological (duality) pairing needs no metric and pairs a form with one of
the complementary type. An inner product pairs two forms of the same type
and is built from a topological pairing and a Hodge star.

On a grid with boundaries each comes twice. The pairing and inner product
of the *domain* sum over primal cells and the dual cells that cross them
(half cells at the boundary). The pairing and inner product of the
*boundary* sum over primal cells that lie in the boundary and the extended
dual cells that lie in the boundary, the cells that hold natural boundary
data (see :doc:`boundary-conditions`).

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Domain
     - Boundary
   * - Topological pairing
     - :cpp:class:`declib::TopologicalPairing`
     - :cpp:class:`declib::BoundaryTopologicalPairing`
   * - Hodge star
     - :cpp:class:`declib::HodgeStar`
     - :cpp:class:`declib::BoundaryHodgeStar`
   * - Inner product
     - :cpp:class:`declib::InnerProduct`
     - :cpp:class:`declib::BoundaryInnerProduct`

Topological pairing
-------------------

:cpp:class:`declib::TopologicalPairing` is the discrete counterpart of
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
   auto P  = TopologicalPairing::create(V);       // V x V*, V* = twisted (n-1)-forms
   Scalar v = (*P)(alpha, beta);                  // reduced over all ranks
   Vec s   = TopologicalPairing::signs(*V);       // the s_tau, in the layout of V

.. code-block:: python

   P = dl.TopologicalPairing(V)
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
- Stokes' theorem and summation by parts are statements about the pairings,
  and they hold exactly.

Inner product
-------------

The :math:`L^2` inner product of two forms of the same type is
:cpp:class:`declib::InnerProduct`,

.. math::

   (\alpha, \beta) = \langle \alpha, \star \beta \rangle = \langle \alpha, M \beta \rangle ,

with the mass matrix :math:`M = \star : V \to V^*`
(:cpp:func:`declib::InnerProduct::mass`, also :cpp:func:`declib::mass`).
With the diagonal Hodge star the signs cancel,

.. math::

   (\alpha, \beta) = \sum_\tau \frac{|\tau'|}{|\tau|}\, \alpha_\tau \beta_\tau ,

so :math:`M` is symmetric positive definite and its inverse is exact.
Fibers of bundle-valued forms are contracted with the Euclidean metric of
the global Cartesian frame. A Galerkin star, not implemented yet, would give
a sparse, non-diagonal :math:`M` on mapped geometries with the same
interface.

.. code-block:: cpp

   auto I = InnerProduct::create(V);
   Scalar energy = 0.5 * (*I)(q, q);                    // (q, q) / 2
   OpPtr  Mv     = I->mass();                           // the star, V -> V*

.. code-block:: python

   I = dl.InnerProduct(V)
   energy = 0.5 * I(q, q)

The inner product is what makes the metric adjoints of the library exact:

- the codifferential is the adjoint of :math:`d`,
  :math:`(d\alpha, \beta) = (\alpha, \delta\beta)`, whenever the natural
  boundary data is zero;
- an operator :math:`K` is skew in the inner product when
  :math:`K^\dagger M = -M K`. The energy-conserving advection operator
  :math:`-\tfrac12 (K - M^{-1} K^\dagger M)` of :doc:`products` has this
  form for any :math:`K`, so its energy :math:`\tfrac12 (q, q)` is conserved
  to round-off.

.. _boundary-pairings:

Boundary pairing, Hodge star and inner product
----------------------------------------------

The boundary :math:`\partial M` of a box is an :math:`(n-1)`-dimensional
complex of its own. Its primal cells are the primal cells of :math:`M` that
lie in the boundary faces. Its dual cells are the extended dual cells that
lie in the boundary (figure on :doc:`boundary-conditions`): a primal
:math:`k`-cell :math:`\sigma` in a face :math:`F` has a partner
:math:`\sigma'_F`, an :math:`(n-1-k)`-cell of the extended dual complex in
:math:`F`. A primal cell on an edge or a corner of the box lies in several
faces and has one partner in each; together they make up its dual cell in
:math:`\partial M`.

Forms hosted on the primal complex are read on the boundary through their
values on primal boundary cells, their *trace*. Forms hosted on the dual
complex are read through their natural boundary data.

**Boundary topological pairing.**
:cpp:class:`declib::BoundaryTopologicalPairing` is the discrete
:math:`\int_{\partial M} \operatorname{tr}\alpha \wedge \operatorname{tr}\beta`,
between a :math:`k`-form hosted on the primal complex and an
:math:`(n-1-k)`-form of the opposite orientation and dual bundle, hosted on
the dual complex:

.. math::

   \langle \alpha, \beta \rangle_\partial = \sum_F \sum_{\sigma \subset F} s_{\sigma,F}\, \alpha_\sigma\, \beta_{\sigma'_F} .

The signs are fixed by one requirement: discrete integration by parts holds
exactly,

.. math::

   \langle d\alpha, \beta \rangle = (-1)^{k+1} \langle \alpha, d\beta \rangle + \langle \alpha, \beta \rangle_\partial ,

the discrete form of
:math:`\int_M d\alpha \wedge \beta = (-1)^{k+1} \int_M \alpha \wedge d\beta + \int_{\partial M} \alpha \wedge \beta`
with :math:`\partial M` oriented by the outward normal. For :math:`\alpha = 1`
and the flux :math:`\beta` of a vector field it is the outward flux, the
divergence theorem. Either argument may come first; with the dual-hosted
form first the pairing is :math:`(-1)^{k(n-1-k)}` times the swapped one.

**Boundary Hodge star.** :cpp:class:`declib::BoundaryHodgeStar` maps
between primal boundary :math:`k`-cells and their boundary dual partners,
with measures in :math:`\partial M` (codimension 1):

.. math::

   (\star_\partial \alpha)_{\sigma'_F} = s_{\sigma,F}\, \frac{|\sigma'_F|}{|\sigma|}\, \alpha_\sigma .

On a primal-hosted space it turns the trace of :math:`\alpha` into the
natural boundary data of a dual-hosted :math:`(n-1-k)`-form; on a
dual-hosted space it turns boundary data back into values on the primal
boundary cells, gathering the partners of each cell by measure. The two
directions satisfy :math:`\star_\partial \star_\partial = (-1)^{k(n-1-k)}`
on traces. Boundary data are not degrees of freedom, so the boundary star
is not a :cpp:class:`declib::LinearOperator` and has no matrix. See
:doc:`linear-operators` for the star of the domain.

**Boundary inner product.** :cpp:class:`declib::BoundaryInnerProduct` is
:math:`(\alpha, \beta)_\partial = \langle \alpha, \star_\partial \beta \rangle_\partial`,
the discrete :math:`\int_{\partial M} \operatorname{tr}\alpha \cdot \operatorname{tr}\beta`.
For traces,

.. math::

   (\alpha, \beta)_\partial = \sum_F \sum_{\sigma \subset F} \frac{|\sigma'_F|}{|\sigma|}\, \alpha_\sigma \beta_\sigma ,

symmetric and positive definite on traces; for dual-hosted forms it reads
their boundary data.

.. code-block:: cpp

   auto V0 = M->space(0, Orientation::Straight);           // primal vertices
   auto Pb = BoundaryTopologicalPairing::create(V0);       // with twisted (n-1)-forms
   auto Sb = BoundaryHodgeStar::create(V0);
   Form g  = (*Sb)(u);                                     // boundary data |sigma'| u on the boundary
   Scalar flux = (*Pb)(one, q);                            // outward flux of the twisted (n-1)-form q
   Scalar l2   = (*BoundaryInnerProduct::create(V0))(u, u); // int over the boundary of u^2

.. code-block:: python

   Pb = dl.BoundaryTopologicalPairing(V0)
   g = dl.BoundaryHodgeStar(V0)(u)
   l2 = dl.BoundaryInnerProduct(V0)(u, u)

All three need ``DualBoundary::Extended``. On a grid that is periodic in
every direction the boundary is empty: the pairing and inner product are
zero and the star writes nothing.
