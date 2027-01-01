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

.. _cross-pairing:

Cross pairing of the MGD bases
------------------------------

:cpp:class:`declib::CrossPairing` pairs the same two spaces through the
mimetic Galerkin difference reconstructions of both arguments, the primal
basis :math:`W_j` for the primal-hosted form and the dual basis
:math:`\tilde W_i` for the dual-hosted one (:ref:`mgd-cross-paired-star`):

.. math::

   \langle \alpha, \tilde\beta \rangle_P = \int_M R\alpha \wedge \tilde R \tilde\beta
   = \sum_i s_i\, (P \alpha)_i\, \tilde\beta_i ,
   \qquad P_{ij} = \int \tilde W_i \wedge W_j ,

with the signs :math:`s_i` of the topological pairing. :math:`P` is metric
free (``CrossPairing::matrix()``, the same as
``HodgeStar::cross_pairing()``). It is not the cell-by-cell pairing, even at
order 2 (the Whitney bases of the two grids are not biorthogonal), and it
commutes with :math:`d` like the topological pairing does:
:math:`\langle d\alpha, \tilde\beta \rangle_P = (-1)^{k+1} \langle \alpha, \tilde d \tilde\beta \rangle_P`
on periodic grids (on bounded grids with the wall terms of the natural
data, at every order). With the dual-hosted form first it is
:math:`(-1)^{k(n-k)}` times the pairing with the primal-hosted form first.
A dual-hosted argument with natural boundary data contributes it through
the dual wall functions (at every order, also at order 2).

It is the pairing in which the cross-paired star is symmetric: with the
metric on the primal side,
:math:`\langle \alpha, \star\beta \rangle_P = \alpha^T M \beta = \langle \alpha, D M \beta \rangle`,
the Galerkin mass matrix of the ``mass()`` of the star.

**The pairing of the collocation star.** ``CrossPairing::create(space,
options)`` reads the pairing from the options of a cross-paired star: the
MGD pairing above for ``HodgeOptions::mgd(order,
GalerkinVariant::CrossPaired)``, and for
``HodgeOptions::collocation(order)`` (:ref:`collocation-hodge-star`) the
pairing of the deconvolutions,

.. math::

   \langle \alpha, \tilde\beta \rangle_P = \sum_i s_i\, (P \alpha)_i\, \tilde\beta_i ,
   \qquad P = \prod_a D_a ,

with :math:`D_a` the deconvolution along the axis :math:`a` (cell integral
to :math:`h` times the value at the centre): both cochains are brought to
the common point of each primal-dual cell pair and multiplied, a quadrature
of :math:`\int \alpha \wedge \tilde\beta` of order 4 or 6. It is metric
free, the same stencil for every degree, commutes with :math:`d` in the
same way, and is the pairing in which the cross-paired collocation star is
symmetric positive definite,
:math:`\langle \alpha, \star\beta \rangle_P = \alpha^T M \beta`.
With walls, :math:`D` becomes the summation-by-parts map :math:`S` along the
axes the primal cell spans (cell integrals to the centres and the two walls,
weighted by its norm :math:`H_c`) and the dual map :math:`\tilde S` with the
vertex norm :math:`H_n` along the others,
:math:`P^T = \prod_{a \in A} S_a^T H_{c,a} \prod_{b \notin A} H_{n,b} \tilde S_b`,
and the wall points of the dual cochain are its natural boundary data
(written by the forward star, set by
``Form::set_boundary_values(region, omega, kind, options)``): the pairing
reads them, so it stays exact with the stars, and it commutes with
:math:`d` for dual forms without natural data (the boundary term holds the
wall values). With the metric on the dual side of the pair
(``HodgeOptions::sparse_from`` ``Complex::Dual``,
:ref:`metric on the dual side <collocation-dual-side>`) the pairing keeps only its interior rows: the
dual-side star reads the natural data itself, and
:math:`\langle \tilde\alpha, \tilde\star\tilde\beta \rangle_P = \tilde\alpha^T \tilde M \tilde\beta`
for dual forms without data. Other options throw ``TypeError``.

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::mgd(4, GalerkinVariant::CrossPaired);
   auto P = CrossPairing::create(V, 4);             // V x V*, MGD bases of order 4
   Scalar e = (*P)(a, (*HodgeStar::create(V, h))(a));   // a^T M a > 0

   const HodgeOptions c = HodgeOptions::collocation(4);
   auto Pc = CrossPairing::create(V, c);            // the pairing of the collocation star
   Scalar ec = (*Pc)(a, (*HodgeStar::create(V, c))(a));

.. code-block:: python

   P = dl.CrossPairing(V, 4)
   e = P(a, dl.HodgeStar(V, h)(a))
   c = dl.HodgeOptions.collocation(4)
   ec = dl.CrossPairing(V, c)(a, dl.HodgeStar(V, c)(a))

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
With the MGD ``Mass`` star (:ref:`mgd-hodge-star`) :math:`M` is the mass
matrix of the MGD basis. With the cross-paired MGD star the inner product
uses that mass matrix of the side that carries the metric
(``HodgeOptions::sparse_from``), symmetric positive definite, and throws
``TypeError`` on the other side, where
:math:`\langle \alpha, \star\beta \rangle` is not symmetric. The
collocation star (:ref:`collocation-hodge-star`) follows the same rule:
its inner product is the mass matrix :math:`M = G^T H T G` of the
primal-hosted forms, for both of its variants, or with the metric on the
dual side (:ref:`metric on the dual side <collocation-dual-side>`) the mass matrix
:math:`\tilde M = \tilde G^T H \tilde T \tilde G` of the dual-hosted
forms.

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
same value, so the diagonal star (the default, on orthogonal geometries) is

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

**Curved and non-orthogonal boundaries.** Like the domain star, the
diagonal boundary star needs an orthogonal geometry, and
``BoundaryHodgeStar::create(space, options)`` takes the Galerkin, discrete
geometric and metric-averaged schemes for the others (any rectilinear or
structured mapped geometry). Each is the codimension-1 version of the domain
star of the same scheme: the sum over the boundary faces :math:`F` of the
star of :math:`F` as an :math:`(n-1)`-dimensional grid, with the surface
metric :math:`g_F = J_F^T J_F` of the tangential columns of the Jacobian.
From primal-hosted forms it is a sparse symmetric positive definite mass
matrix :math:`M_\partial`; the opposite direction is
:math:`(-1)^{k(n-1-k)} M_\partial^{-1}`, applied by CG with Jacobi
(``HodgeOptions::inverse_solver``) and not assembled.

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Scheme
     - Sparse cases
     - Boundary star
   * - Galerkin
     - 0-forms; 1-forms in 3D
     - Q1 nodal and edge Whitney mass matrices of the boundary face cells,
       :math:`\int_F W_i \cdot g_F^{-1} W_j \sqrt{\det g_F}`, with
       ``HodgeOptions::quadrature_points`` Gauss points per axis
   * - Discrete geometric
     - 1-forms in 3D
     - per face cell the 2D construction of the domain star with
       :math:`a_i` the edge chords and :math:`b_i = \nu \times (c - m_i)`
       (:math:`\nu` the unit normal of the chord quadrilateral, :math:`c`
       the image of the reference centre, :math:`m_i` the chord midpoint);
       exact for uniform tangential fields on planar cells
   * - Metric-averaged
     - 1-forms in 3D
     - :math:`|\sigma'_F|/|\sigma| \sqrt{g_{pp} g_{qq}/g}` per face piece
       on the diagonal, :math:`-g_{pq}/(4\sqrt g)` between the edges along
       :math:`p` and :math:`q` of each face cell; the diagonal star on
       orthogonal grids, exact for uniform fields on affine faces

The high-order star in its three variants (``Pam`` and ``Full`` on rectilinear
grids only), the Galerkin star of order 4 and 6 (MGD basis) and the collocation star have boundary stars of
their own, the face versions of their mass stars on the reference grid of
the face (see :ref:`sbp-hodge-star`, :ref:`mgd-hodge-star` and
:ref:`collocation-hodge-star`); every degree is sparse there, the top one
included, except the diagonal 0-forms of ``Pam``.

The other cases (the top boundary degree :math:`k = n-1` for every scheme,
0-forms for the discrete geometric and metric-averaged schemes, and so every
2D boundary star of those two) are the diagonal ratio above on any geometry.
The extended dual boundary cells lie in the boundary, so their measures are
the measures of the curved boundary pieces. Measured in
``test_curved_boundary_star.cpp``: the boundary inner product of the traces
of smooth fields converges at second order to the surface integral on curved
non-orthogonal faces (0-forms with the Galerkin star 2.00 in 2D and 3D,
1-forms in 3D 1.96 Galerkin, 2.02 discrete geometric, 2.14 metric-averaged,
6 to 12 cells), and the diagonal star does the same on the polar annulus
(2.03); constants and uniform 1-forms are exact on affine faces.

.. code-block:: cpp

   auto B1 = M->boundary_space(1, Orientation::Straight);    // a curved 3D grid
   auto S  = BoundaryHodgeStar::create(B1, HodgeScheme::Galerkin);   // sparse, SPD
   auto I  = BoundaryInnerProduct::create(B1, HodgeOptions::metric_averaged());

.. code-block:: python

   B1 = M.boundary_space(1, dl.Orientation.STRAIGHT)
   S = dl.BoundaryHodgeStar(B1, dl.HodgeScheme.GALERKIN)
   I = dl.BoundaryInnerProduct(B1, dl.HodgeOptions.metric_averaged())

**Boundary inner product.** :cpp:class:`declib::BoundaryInnerProduct` is
:math:`(\alpha, \beta)_\partial = \langle \alpha, \star_\partial \beta \rangle_\partial`,
the discrete :math:`\int_{\partial M} \alpha \cdot \beta`. The signs cancel,

.. math::

   (\alpha, \beta)_\partial = \sum_{\sigma \subset \partial M} \frac{|\sigma'|}{|\sigma|}\, \alpha_\sigma \beta_\sigma

on a primal-hosted space (and with :math:`|\sigma| / |\sigma'|` on a
dual-hosted one), so it is symmetric positive definite. Its ``mass()`` is the
boundary star; with another scheme it is
:math:`\langle \alpha, M_\partial \beta \rangle` (primal-hosted) or
:math:`\langle \alpha, M_\partial^{-1} \beta \rangle` (dual-hosted), still
symmetric positive definite. Like the pairing it also takes domain forms.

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
