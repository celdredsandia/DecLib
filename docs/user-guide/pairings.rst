Pairings: topological pairings and inner products
=================================================

Two kinds of bilinear forms turn pairs of discrete forms into numbers. A
topological (duality) pairing needs no metric and pairs a form with one of
the complementary type. An inner product pairs two forms of the same type
and is built from a topological pairing and a Hodge star.

On a grid with boundaries each comes twice. The pairing and inner product
of the *domain* act on the form spaces of :math:`M` and sum over primal
cells and the dual cells that cross them (cut at the boundary). The
pairing and inner product of the *boundary* act on the boundary form
spaces of :math:`\partial M`, whose cells are the primal cells that lie in
the boundary and the extended dual cells that lie in the boundary, the cells
that hold natural boundary data (see :doc:`boundary-conditions`).

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Domain
     - Boundary
   * - Form spaces
     - :cpp:class:`declib::FormSpace`
     - :cpp:class:`declib::BoundaryFormSpace`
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
the global Cartesian frame. With the Galerkin star
(:ref:`galerkin-hodge-star`) :math:`M` is the Whitney mass matrix, sparse
and symmetric positive definite up to the same pairing signs, on any mapped
geometry: :math:`(\alpha, \beta)` is then the :math:`L^2` inner product of
the Whitney interpolants, and with ``sparse_from`` on the other complex
:math:`M` is the inverse of a mass matrix, a Krylov solve. The discrete
geometric star (:ref:`discrete-geometric-hodge-star`) gives the same
structure, with the piecewise-uniform basis functions in place of the
Whitney forms, and an inner product that is exact for uniform fields; so
does the metric-averaged star (:ref:`metric-averaged-hodge-star`), with a
point stencil from the metric.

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

Boundary form spaces
--------------------

The boundary :math:`\partial M` of a box is an :math:`(n-1)`-dimensional
complex of its own. Its primal cells are the primal cells of :math:`M` that
lie in the boundary faces. Its dual cells are made of the extended dual
cells that lie in the boundary (figure on :doc:`boundary-conditions`): a
primal :math:`k`-cell :math:`\sigma` in a face :math:`F` has a partner
:math:`\sigma'_F`, an :math:`(n-1-k)`-cell of the extended dual complex in
:math:`F`. A primal cell on an edge or a corner of the box lies in several
faces and has one partner in each; together they make up its dual cell
:math:`\sigma'` in :math:`\partial M`, with :math:`|\sigma'| = \sum_F |\sigma'_F|`.

:cpp:func:`declib::FormSpace::boundary_space` (or
:cpp:func:`declib::DiscreteManifold::boundary_space`) gives the space of
forms of the same type on :math:`\partial M`, a
:cpp:class:`declib::BoundaryFormSpace`. It lives on the same complex as the
domain space:

- a space hosted on the primal complex has one value per primal boundary
  :math:`k`-cell, the *trace*;
- a space hosted on the dual complex has one value per boundary dual
  :math:`k`-cell :math:`\sigma'`, the natural boundary data gathered over
  its parts, :math:`g_\sigma = \sum_F s_{\sigma,F}\, \beta_{\sigma'_F}`.

The signs orient each boundary dual cell so that its outer orientation agrees
with the inner orientation of its primal partner in :math:`\partial M`,
oriented by the outward normal. Both kinds of space index their values by
primal boundary cells, in the same order for a space and its partner of
degree :math:`n-1-k`. Boundary values are degrees of freedom of the boundary
space: forms on the boundary are ordinary forms, and operators between
boundary spaces are ordinary linear operators with matrices. A boundary space
has no essential conditions and no boundary of its own, and the operators of
the domain (:math:`d`, the Hodge star, products) reject it.

Domain forms move to the boundary and back with

- :cpp:func:`declib::Form::boundary_values`: the trace of a primal-hosted
  form, or the gathered boundary data of a dual-hosted one;
- :cpp:class:`declib::Trace`: the trace as a linear operator
  :math:`\Lambda^k(M) \to \Lambda^k(\partial M)`; its transpose extends by
  zero;
- :cpp:func:`declib::Form::set_boundary_values` with a boundary form
  :math:`g`: sets the natural boundary data of a dual-hosted form, splitting
  each boundary dual cell over its parts by measure,
  :math:`\beta_{\sigma'_F} = s_{\sigma,F}\, g_\sigma |\sigma'_F| / |\sigma'|`,
  so that ``boundary_values()`` gives :math:`g` back.

The de Rham map of a boundary space (``from_function``) integrates over its
own cells, so :math:`\operatorname{tr} R(\omega) = R_\partial(\operatorname{tr} \omega)`.

.. code-block:: cpp

   auto V0 = M->space(0, Orientation::Straight);      // primal vertices
   auto B0 = V0->boundary_space();                   // primal boundary vertices
   Form tu = (*Trace::create(V0))(u);                // = u.boundary_values()
   auto W  = M->space(1, Orientation::Twisted);      // in 2D: dual edges
   Form g  = W->boundary_space()->from_function(flux, FieldKind::NMinusOneForm);
   Form q  = W->zeros();
   q.set_boundary_values(g);                         // natural boundary data of q

.. code-block:: python

   B0 = V0.boundary_space()
   tu = dl.Trace(V0)(u)
   g = W.boundary_space().from_function(flux, kind=dl.FieldKind.N_MINUS_ONE_FORM)
   q = W.zeros()
   q.set_boundary_values(g)

Boundary pairing, Hodge star and inner product
----------------------------------------------

**Boundary topological pairing.**
:cpp:class:`declib::BoundaryTopologicalPairing` is the discrete
:math:`\int_{\partial M} \alpha \wedge \beta` between a boundary space of
:math:`k`-forms and its ``dual_space()``, the boundary space of degree
:math:`n-1-k`, opposite orientation and dual bundle. One of them lives on the
primal boundary cells and the other on their boundary dual cells, which are
indexed the same way and oriented to agree, so

.. math::

   \langle \alpha, \beta \rangle_\partial = \sum_{\sigma \subset \partial M} \alpha_\sigma\, \beta_{\sigma'}

with the primal-hosted form first, and :math:`(-1)^{k(n-1-k)}` times that
with the dual-hosted form first. Face by face, in terms of the natural
boundary data of a domain form, it is
:math:`\sum_F \sum_{\sigma \subset F} s_{\sigma,F}\, \alpha_\sigma\, \beta_{\sigma'_F}`.
The signs are fixed by one requirement: discrete integration by parts holds
exactly,

.. math::

   \langle d\alpha, \beta \rangle = (-1)^{k+1} \langle \alpha, d\beta \rangle + \langle \operatorname{tr} \alpha, \beta|_\partial \rangle_\partial ,

the discrete form of
:math:`\int_M d\alpha \wedge \beta = (-1)^{k+1} \int_M \alpha \wedge d\beta + \int_{\partial M} \alpha \wedge \beta`
with :math:`\partial M` oriented by the outward normal, where
:math:`\beta|_\partial` is ``beta.boundary_values()``. For
:math:`\alpha = 1` and the flux :math:`\beta` of a vector field it is the
outward flux, the divergence theorem. For convenience the pairing also takes
domain forms and reads them through ``boundary_values()``. Its signs
(:cpp:func:`declib::TopologicalPairing::signs` on a boundary space) give the
pairing adjoint of any operator between boundary spaces; for example the
adjoint of the trace maps boundary data into the dual space of the domain.

**Boundary Hodge star.** :cpp:class:`declib::BoundaryHodgeStar` maps a
boundary space to the boundary space of degree :math:`n-1-k`, opposite
orientation and the same bundle, with measures in :math:`\partial M`
(codimension 1). A primal boundary cell and its boundary dual cell index the
same value, so the star is diagonal:

.. math::

   (\star_\partial \alpha)_{\sigma'} = \frac{|\sigma'|}{|\sigma|}\, \alpha_\sigma ,
   \qquad
   (\star_\partial \beta)_{\sigma} = (-1)^{k(n-1-k)}\, \frac{|\sigma|}{|\sigma'|}\, \beta_{\sigma'} ,

for primal-hosted :math:`\alpha` and dual-hosted :math:`\beta`. It is a
:cpp:class:`declib::LinearOperator`: ``assemble()`` gives the diagonal
matrix, ``inverse()`` is exact, and
:math:`\star_\partial \star_\partial = (-1)^{k(n-1-k)}` holds exactly. Given
a domain space it acts on its boundary space. See :doc:`linear-operators`
for the star of the domain.

**Boundary inner product.** :cpp:class:`declib::BoundaryInnerProduct` is
:math:`(\alpha, \beta)_\partial = \langle \alpha, \star_\partial \beta \rangle_\partial`,
the discrete :math:`\int_{\partial M} \alpha \cdot \beta`. The signs cancel,

.. math::

   (\alpha, \beta)_\partial = \sum_{\sigma \subset \partial M} \frac{|\sigma'|}{|\sigma|}\, \alpha_\sigma \beta_\sigma

on a primal-hosted space (and with :math:`|\sigma| / |\sigma'|` on a
dual-hosted one), so it is symmetric positive definite. Its ``mass()`` is the
boundary star. Like the pairing it also takes domain forms.

.. code-block:: cpp

   auto S  = BoundaryHodgeStar::create(B0);                  // B0 -> boundary twisted (n-1)-forms
   Mat  Ms = S->assemble();                                  // diagonal
   auto Pb = BoundaryTopologicalPairing::create(B0);
   Scalar flux = (*Pb)(one, q.boundary_values());            // outward flux of the twisted (n-1)-form q
   Scalar l2   = (*BoundaryInnerProduct::create(B0))(tu, tu); // int over the boundary of u^2

.. code-block:: python

   S = dl.BoundaryHodgeStar(B0)
   Pb = dl.BoundaryTopologicalPairing(B0)
   flux = Pb(one, q.boundary_values())
   l2 = dl.BoundaryInnerProduct(B0)(tu, tu)

On a grid that is periodic in every direction the boundary is empty: boundary spaces have no values, the
pairing and inner product are zero.
