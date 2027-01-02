Bilinear and nonlinear operators: wedge products, interior products and Lie derivatives
=======================================================================================

This page covers the operators of exterior calculus that are not linear: the
wedge product, the interior product and its exact pairing adjoint, the Lie
derivative, pointwise algebra and special functions on 0-forms and
n-forms, composed operators built from all of these, and the interfaces
for nonlinear operators and functionals.
Natural boundary data on the extended dual complex is described in
:doc:`boundary-conditions`.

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

:cpp:func:`declib::BilinearOperator::jacobian` gives the whole derivative at
:math:`(a, b)` as a 1x2 block operator
:math:`[\,\partial_a B \;\; \partial_b B\,] = [\,B(\cdot, b) \;\; B(a, \cdot)\,]`
(a :cpp:class:`declib::MultiOperator`, see :ref:`block-operators`) on the
multi-form space :math:`U \times V` with components ``"left"`` and
``"right"``. It throws ``TypeError`` when the operator is not linear in an
argument (upwind and WENO interior products);
:cpp:func:`declib::BilinearOperator::approximate_jacobian` then gives
``[approximate_jacobian_left(a, b), approximate_jacobian_right(a, b)]``, with
a null block where the approximation drops the dependence. For interior
products both blocks freeze the reconstruction at :math:`(X, \alpha)`: the
Picard linearization in :math:`\alpha`, and in :math:`X` the derivative with
the upwind side and the WENO weights fixed (plus the derivative of a smooth
upwind switch), which is exact away from :math:`X = 0` for upwind.

.. code-block:: cpp

   MultiOpPtr J = w->jacobian(a, b);      // [w(., b)  w(a, .)]
   MultiForm v(J->domains());             // (da, db)
   MultiForm dw = (*J)(v);                // w(da, b) + w(a, db)

.. code-block:: python

   J = w.jacobian(a, b)
   dw = J(J.domains.zeros())

Wedge product
-------------

The wedge product is the cubical cup product of two straight forms,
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
and gives up associativity. Products of straight with twisted forms are
described in :ref:`straight-twisted-products`, products of two twisted forms
in :ref:`twisted-twisted-products`.

Bundle-valued forms combine their fibers with a
:cpp:class:`declib::FiberProduct`: ``scalar``, ``scale`` (scalar times
vector), ``dot`` or ``cross``.

.. code-block:: cpp

   auto V1 = M->space(1, Orientation::Straight);
   auto wedge = Wedge::create(V1, V1, CupProduct::create());
   Form c = (*wedge)(a, b);                 // a 2-form

**Walls.** With :cpp:func:`declib::GridMapping::twisted_on_primal` straight
forms live on the dual complex, and next to a wall the cup reads the
arguments' natural boundary data on extended dual cells. The result gets
natural boundary data of its own (``BoundaryValues::Trace``, the default):
the same formula evaluated on each extended dual boundary cell, which reads
only the arguments' boundary data. The dual exterior derivative of the result
then sees the product all the way to the wall, and the Leibniz rule holds on
every dual cell when the boundary data of :math:`da` and :math:`db` are the
boundary derivatives (:cpp:class:`declib::BoundaryExteriorDerivative`) of
those of :math:`a` and :math:`b`, in particular when all of them are zero.
Where two walls meet (box edges, from two dimensions up) the formula also
reads extended cells of codimension two and three; setting boundary data
fills those (see :ref:`corner values <dual-boundary-corner-values>`), and the rule is exact
there too. ``BoundaryValues::None`` leaves the result's boundary data alone. On
the primal complex every cell is in the domain and the policy has no effect.

.. _straight-twisted-products:

Straight and twisted products
-----------------------------

A straight :math:`k`-form :math:`b` (on the complex S that hosts straight
forms) and a twisted :math:`l`-form :math:`\tilde c` (on the other complex,
T) multiply to a twisted :math:`(k+l)`-form on T.
:cpp:class:`declib::AdjointCup` defines it as the pairing adjoint of the cup
product:

.. math::

   \langle a, b \wedge \tilde c\rangle = \langle a \cup b, \tilde c\rangle
   \qquad\text{for every straight } (n-k-l)\text{-form } a,

with :math:`\langle\cdot,\cdot\rangle` the topological pairing (straight
form first, :cpp:class:`declib::TopologicalPairing`) and :math:`\cup` the
cup product of the chosen variant (``Symmetrized`` by default). The
twisted-first product is :math:`\tilde c \wedge b = (-1)^{kl}\, b \wedge \tilde c`.
The stencil is the transpose of the cup's. In 1D with the symmetrized cup,

.. math::

   (b^0 \wedge \tilde c^1)_i = b_i\, \tilde c_i, \qquad
   (b^0 \wedge \tilde c^0)_{i+1/2} = \tfrac12 (b_i + b_{i+1})\, \tilde c_{i+1/2}, \qquad
   (b^1 \wedge \tilde c^0)_i = \tfrac12 (b_{i-1/2}\, \tilde c_{i-1/2} + b_{i+1/2}\, \tilde c_{i+1/2}),

and in 2D :math:`b^1 \wedge \tilde c^1` on the twisted cell around a vertex
:math:`v` is :math:`\tfrac12 \sum_{e \ni v} \pm b_e \tilde c_e`, the kinetic
energy product of TRiSK schemes. The product reads no geometry and satisfies
exactly

- the Frobenius identity above (by construction),
- the Leibniz rule
  :math:`d(b \wedge \tilde c) = db \wedge \tilde c + (-1)^k\, b \wedge d\tilde c`,
  with the exterior derivative of each complex,
- graded commutativity (by definition of the twisted-first product).

With the symmetrized cup, :math:`\tilde x \mapsto b \wedge \tilde x` is the
graded pairing adjoint of :math:`a \mapsto b \wedge a`. With
``CupProduct::Variant::Plain`` the product is associative with the plain cup,
:math:`(a \cup b) \wedge \tilde c = a \wedge (b \wedge \tilde c)`; its rows
next to walls are not consistent, so the plain variant needs periodic axes
(it throws ``TypeError`` on a grid with walls).

**Walls.**

- With :cpp:func:`declib::GridMapping::straight_on_primal` the result lives
  on the dual complex; the pairing fixes it on every dual cell of the domain
  (cup terms on primal cells outside the domain are left out). With
  ``BoundaryValues::Trace`` the result also gets natural boundary data from
  the same construction one dimension down, with the boundary pairing of
  traces,
  :math:`\langle \operatorname{tr} a, b \wedge \tilde c\rangle_\partial
  = \langle \operatorname{tr} a \cup \operatorname{tr} b, \tilde c\rangle_\partial`,
  which reads the natural boundary data of :math:`\tilde c`. The Leibniz rule
  then holds on every dual cell, box edges included, whatever the boundary
  data of :math:`\tilde c`.
- With :cpp:func:`declib::GridMapping::twisted_on_primal` the result lives
  on the primal complex, which has no extended cells, and the cup reads the
  natural boundary data of the straight (dual) forms. Frobenius holds
  exactly when the test form :math:`a` has no boundary data (otherwise the
  terms with those data are added), and the Leibniz rule as for the cup on
  the dual complex. The rows on primal cells in a wall leave out the cup
  terms that read the test form on extended cells, so they are consistent
  only where the straight argument vanishes on the dual cells cut by the
  wall (the TRiSK wall closure of this mapping holds the velocity there at
  zero). Making them consistent would cost the exact Frobenius identity,
  which fixes the result on every primal cell.

**Accuracy.** Measured in 2D for every degree pair (max norm relative to the
largest value, 16 → 32 cells): the symmetrized variant converges at second
order on periodic grids (rates 1.84–2.07) and, with
``straight_on_primal``, at first order or better next to walls (0.98–2.02:
the cells next to a wall are half cells with one-sided sums). The plain
variant is first order (0.79–1.14) on periodic grids. The test ``AdjointCup.ConvergesToContinuousWedge``
prints every rate.

.. code-block:: cpp

   auto M  = /* ... */;                       // straight_on_primal
   auto S1 = M->space(1, Orientation::Straight);
   auto T1 = M->space(1, Orientation::Twisted);
   auto ke = Wedge::create(S1, T1, AdjointCup::create());
   Form k  = (*ke)(u, F);                    // twisted 2-form on the dual cells

.. code-block:: python

   ke = dl.Wedge(S1, T1, dl.AdjointCup())
   k = ke(u, F)

.. _twisted-twisted-products:

Products of twisted forms
-------------------------

:cpp:class:`declib::WhitneyCup` multiplies two twisted forms. Twisted forms
live on one complex (the dual one with ``straight_on_primal``, the primal one
with ``twisted_on_primal``), and their product is a straight form on the
other complex, defined by the Whitney triple integral

.. math::

   \langle \tilde a \wedge \tilde b, \tilde c\rangle
     = \sum_Q \int_Q W(\tilde a) \wedge W(\tilde b) \wedge W(\tilde c)

for every twisted :math:`(n-k-l)`-form :math:`\tilde c` (topological pairing,
straight form first). :math:`W` is the cubical Whitney (tensor-product)
interpolation on the complex that hosts twisted forms and :math:`Q` runs over
its top cells, each mapped to the unit cube. On a top cell every axis is
spanned by exactly one of the three forms: that form contributes its cochain
value, the other two contribute 1D hats, and

.. math::

   \int_0^1 \phi_p \phi_q = \tfrac13 \ (p = q), \qquad \tfrac16 \ (p \ne q),

so every coefficient is a product of :math:`1/3` and :math:`1/6` over the
axes, times the sign of :math:`dx^A \wedge dx^B \wedge dx^C`. In 2D the
product of two twisted 0-forms weighs the vertices of each cell like the
bilinear mass matrix, and :math:`\tilde x \mapsto \tilde 1 \wedge \tilde x`
gives each vertex a quarter of each of its cells for a twisted 2-form (the
TRiSK :math:`R` with weights 1/4) and :math:`\pm 1/4` of each edge of a cell
perpendicular to a given one for a twisted 1-form (the four-point C-grid
average). The product reads no geometry at all, not even the positions of
dual vertices, so it is the same on rectilinear and mapped geometries, and it
satisfies exactly

- the Leibniz rule
  :math:`d(\tilde a \wedge \tilde b) = d\tilde a \wedge \tilde b + (-1)^k\, \tilde a \wedge d\tilde b`,
- graded commutativity,
  :math:`\tilde a \wedge \tilde b = (-1)^{kl}\, \tilde b \wedge \tilde a`,
- the Frobenius identity
  :math:`\langle \tilde a \wedge \tilde b, \tilde c\rangle = \langle \tilde a, \tilde b \wedge \tilde c\rangle`,

and :math:`\tilde x \mapsto \tilde 1 \wedge \tilde x` is a cochain map from
twisted to straight forms. It is not associative.

**Walls.**

- With :cpp:func:`declib::GridMapping::straight_on_primal` the twisted forms
  live on the dual complex, whose extended boundary cells are cells of the
  Whitney complex like any other (the half cells at walls count as whole
  cubes): the arguments' natural boundary data enter the product there. The
  result lives on the primal complex, so the Leibniz rule holds with no extra
  values when the boundary data of :math:`d\tilde a` and :math:`d\tilde b`
  are the boundary derivatives of those of :math:`\tilde a` and
  :math:`\tilde b`. Frobenius holds when only :math:`\tilde b` has boundary
  data (the pairings leave the extended cells out). The rows next to walls
  are not consistent: the hat of the first dual vertex covers three quarters
  of its primal cell (half cells weighed as whole ones), so
  :math:`\tilde 1 \wedge \tilde x` gives 3/4 of a constant 2-form there.
- With :cpp:func:`declib::GridMapping::twisted_on_primal` the result lives
  on the dual complex. With ``BoundaryValues::Trace`` (the default) it gets
  natural boundary data: the same construction in each face, from the
  arguments' values on the primal cells of the face. The Leibniz rule then
  holds on every dual cell, box edges included, and Frobenius with the
  domain pairing.

**Accuracy.** Measured in 2D for every degree pair (max norm relative to the
largest value, 16 → 32 cells): second order on periodic grids (rates
1.84–1.92) and with ``twisted_on_primal`` on box and channel grids (1.84–1.92).
With ``straight_on_primal`` the wall rows above keep the error from
converging at walls. The test ``WhitneyCup.ConvergesToContinuousWedge``
prints every rate.

.. code-block:: cpp

   auto M  = /* ... */;
   auto T0 = M->space(0, Orientation::Twisted);
   auto T2 = M->space(2, Orientation::Twisted);
   auto R  = Wedge::create(T0, T2, WhitneyCup::create());
   Form eta = (*R)(one, zeta);               // straight 2-form: 1~ ^ zeta~

.. code-block:: python

   R = dl.Wedge(T0, T2, dl.WhitneyCup())
   eta = R(one, zeta)

.. _trisk-operators:

.. _weighted-mass-matrix:

Weighted mass matrices
----------------------

:cpp:class:`declib::WeightedMass` puts a weight at every vertex into the mass
matrix of a Hodge star. For a 0-form :math:`w` and a :math:`k`-form
:math:`a`, both on the primal complex,

.. math::

   M[w]\, a = \sum_v w_v M_v\, a \approx \int w\, a \wedge \star\, \cdot\,,
   \qquad M_v = M_v^T \ge 0, \qquad \sum_v M_v = M,

with :math:`M` the star's own mass matrix. These hold to round-off for every
star and weight:

- :math:`M[1] = M`, and :math:`\sum_v T_v \tfrac{1}{T_v} M_v = M` for any
  :math:`T`;
- :math:`M[w]` is symmetric, and positive semidefinite for :math:`w \ge 0`;
- the density :math:`\rho_v = a^T M_v b` (``density(a, b)``, the transpose of
  :math:`w \mapsto M[w] a`, in graphs ``transpose_left(W)``) sums to
  :math:`a^T M b`, and :math:`\rho(a, a) \ge 0` at every vertex.

A diagonal mass matrix is easy to divide by a temperature that varies in
space. One that couples neighbours is not: scaling its rows or columns loses
the symmetry, averaging the weight between the two factors of the star loses
its order. A dissipative bracket built with :math:`M[w]` has both.

The split follows from :math:`M = \sum_q s_q s_q^T`, a sum of squares at
places :math:`q` of the grid. The vertices around a place share it with
weights :math:`\theta_{qv} \ge 0`, :math:`\sum_v \theta_{qv} = 1`, and
:math:`M_v = \sum_q \theta_{qv} s_q s_q^T`:

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Star
     - Squares
     - Needs
   * - ``Diagonal``
     - the cells
     - an orthogonal geometry, as the star
   * - ``MetricAveraged``, ``DiscreteGeometric``
     - cells, and pairs of cells that the metric couples
     - a diagonally dominant mass matrix (not ``DiscreteGeometric`` in 3D)
   * - ``Collocation``
     - the points; with ``MetricStencil::Averaged`` also pairs of points
     - with ``Averaged``: a diagonally dominant point stencil. ``Split`` and
       ``Collocated`` work on every grid
   * - ``Galerkin`` (every order)
     - the quadrature points
     - a topology stencil width of the order plus one

``HodgeScheme::HighOrder``, and a star without the property it needs, throw
``TypeError``. The matrix is on the primal side whatever
``HodgeOptions::sparse_from`` says, and the forms must be scalar valued.

:math:`a^T M[w] a` converges to :math:`\int w |a|^2` at second order with
every star, because the weight is read as a piecewise linear function
(measured on a wavy square with walls, 16 to 32 cells: rates 1.8 to 2.1; the
test ``WeightedMass.ConvergesToTheWeightedIntegral`` prints them).
The order of :math:`M[1]` is that of the star.

The operator is linear in both arguments, with exact transposes and
assembled partial applications, so graphs differentiate it exactly. The
diagonal, metric-averaged and discrete geometric stars run generated kernels
in graphs; the others are calls (two sparse matrices for the collocation star,
the kernel of ``HodgeOptions::matrix_free`` for the Galerkin star).

.. code-block:: cpp

   auto V1 = M->space(1, Orientation::Straight);
   auto W  = WeightedMass::create(V1, HodgeOptions::collocation(4));
   Form r  = (*W)(w, a);                 // M[w] a
   Form rho = W->left()->zeros();
   W->density(a, a, rho);                // >= 0 at every vertex

.. code-block:: python

   V1 = M.space(1, dl.Orientation.STRAIGHT)
   W = dl.WeightedMass(V1, dl.HodgeOptions.collocation(4))
   r = W(w, a)
   rho = dl.transpose_left(W)(a, a)

TRiSK operators
---------------

The operators of the TRiSK scheme for the rotating shallow water equations
(Thuburn et al., J. Comput. Phys. 228, 2009; Ringler et al., J. Comput. Phys.
229, 2010), on two-dimensional structured grids, in the notation of Eldred
and Bauer (arXiv:2210.07476): the mass :math:`\tilde h` is a twisted 2-form,
the velocity :math:`u` a straight 1-form (circulations along the edges), the
mass flux :math:`\tilde F` a twisted 1-form and the absolute vorticity
:math:`\eta = du + f` a straight 2-form. Both grid mappings work, on periodic
and bounded axes, rectilinear and mapped geometries; write :math:`S` for the
complex that hosts straight forms and :math:`T` for the other one.

**Kites.** The metric weights all come from the kites
:math:`|c \cap \tilde c|`, the parts of a primal 2-cell inside the dual
2-cells of its four vertices: products of the 1D distances between vertices
and dual vertices on rectilinear grids, :math:`\int \det J` over the
reference sub-box on mapped ones. Walls cut the dual cells of boundary
vertices to half and quarter cells, which keep their own kites.

**R** (:cpp:class:`declib::TriskR`) maps twisted 2-forms to straight
2-forms: each twisted 2-cell spreads its value over the straight 2-cells it
overlaps, with weights :math:`R_{c,\tilde c} = |c \cap \tilde c| / |\tilde c|`
(``TriskWeights::Metric``, the default) or one over the number of those
cells (``TriskWeights::Combinatorial``, 1/4 inside, the operator
:math:`\tilde 1 \wedge` of :cpp:class:`declib::WhitneyCup`). Its columns sum
to 1, so :math:`\sum_c (R\tilde h)_c = \sum \tilde h`. With
``twisted_on_primal`` and dual vertices at the cell centres the two weights
agree.

**W** (:cpp:class:`declib::TriskW`) maps twisted 1-forms (fluxes) to
straight 1-forms. It is the unique operator on the TRiSK stencil (the edges
of the two twisted cells next to an edge) with

- potential vorticity compatibility,
  :math:`d_S W \tilde F = R\, d_T \tilde F` on every straight 2-cell, so that
  a constant potential vorticity stays constant;
- antisymmetry in the topological pairing,
  :math:`\langle W\tilde F, \tilde G\rangle = -\langle W\tilde G, \tilde F\rangle`,
  so that the Coriolis term does no work.

It is built cell by cell from R: for two edges :math:`e, e'` of a twisted
cell, :math:`|W_{e,e'}| = |1/2 - \sum R_{v,\tilde c}|` over the straight
2-cells :math:`v` passed going counter-clockwise from :math:`e` to
:math:`e'`, with the signs of the incidences and the pairing. At walls the
straight cells outside the domain count as corners of zero weight, which
keeps both identities on the half and quarter cells. With combinatorial
weights W is :math:`\tilde 1 \wedge` on twisted 1-forms; with metric weights
on stretched or mapped grids the edge opposite to :math:`e` gets a nonzero
weight too.

**Walls.** With ``straight_on_primal`` the zero flux through the walls is
natural (the extended dual boundary edges, not read) and every edge is
dynamic: W is antisymmetric on all edges and PV compatibility holds on every
primal cell. Its rows on the wall edges are nonzero, so total circulation
needs the Kelvin rule of the Q operator at walls. With ``twisted_on_primal``
the primal wall edges carry no flux (an essential condition): W ignores
those columns, its rows on the half dual edges that cross the walls (where
:math:`u = 0`) are what PV compatibility needs on the half dual cells, and
antisymmetry holds on the interior edges. W writes nothing on the extended
boundary dual edges, which hold the wall tangential circulation.

**Phi and the kinetic energy.** :cpp:class:`declib::TriskPhi` multiplies a
straight and a twisted 1-form into a twisted 2-form,

.. math::

   \mathrm{Phi}(u, \tilde y)_{\tilde c} = \sum_e \phi_{\tilde c,e}\, s_e\, u_e \tilde y_e,

with :math:`s_e` the signs of the topological pairing and weights that sum to
1 over the twisted cells of each edge, so
:math:`\sum_{\tilde c} \mathrm{Phi}(u, \tilde y)_{\tilde c} = \langle u, \tilde y\rangle`.
``PhiScheme::Combinatorial`` (the default) gives each of the two cells 1/2
(the whole edge to the one cell next to a primal wall edge with
``twisted_on_primal``) and equals the :cpp:class:`declib::AdjointCup`
product; ``PhiScheme::Metric`` gives each cell its share of the diamond of
the edge (half kites). :cpp:class:`declib::KineticEnergy` is
:math:`\tilde K = \tfrac12 \mathrm{Phi}(u, \star u)`, non-negative cell by
cell with the diagonal star, with :math:`\sum \tilde K = \tfrac12\langle u, \star u\rangle`
and an exact Jacobian.

**Mass flux.** :cpp:class:`declib::MassFlux` is the derivative of the
kinetic energy :math:`\sum_{\tilde c} (\tilde h_{\tilde c}/|\tilde c|)\, \tilde K_{\tilde c}`
in :math:`u`,

.. math::

   \tilde F = \tfrac12 \left(h_e \odot \star u + S \star^T S\, (h_e \odot u)\right),
   \qquad h_e = \sum_{\tilde c} \phi_{\tilde c,e}\, \tilde h_{\tilde c} / |\tilde c|,

with :math:`S` the pairing signs. For the diagonal star this is
:math:`h_e \star u`. Because the flux comes from the same Phi as the kinetic
energy, :math:`\tfrac{d}{d\epsilon} E(u + \epsilon v) = \langle v, \tilde F\rangle`
holds to round-off for every Phi and every Hodge star (diagonal, Galerkin on
mapped grids), which is what makes the shallow water energy conserved.
``MassFlux::edge_depth`` returns :math:`h_e`.

**Kinetic energies against the Hollingsworth instability.** In the
vector-invariant form the derivatives of :math:`u` in :math:`dK` and in the
vorticity flux cancel analytically but not discretely, which makes
height-coordinate (non depth-weighted) models grow near the grid scale at
small equivalent depths (Hollingsworth, Kållberg, Renner and Burridge, Q. J.
R. Meteorol. Soc. 109, 1983; Bell, Peixoto and Thuburn, Q. J. R. Meteorol.
Soc. 143, 2017). Three more ``PhiScheme`` values change the kinetic energy;
:cpp:struct:`declib::PhiOptions` carries their parameters and converts from
a ``PhiScheme``:

- ``PhiScheme::Blended`` (Gassmann, Mon. Wea. Rev. 141, 2013; MPAS):
  :math:`\tilde K = \alpha \tilde K_{\mathrm{cell}} + (1-\alpha) \hat R K_{\mathrm{vertex}}`
  with ``blend`` :math:`\alpha` (3/4 by default, MPAS uses 0.625).
  :math:`K_{\mathrm{vertex}}` is the kinetic energy of the straight 2-cells
  (weights 1/2 over the straight 2-cells of each edge) and
  :math:`\hat R_{\tilde c, v} = |v \cap \tilde c| / |v|` spreads it over
  the twisted 2-cells by the kites. It is still a Phi (columns sum to 1), so
  :cpp:class:`declib::TriskPhi` accepts it and
  :math:`\sum \tilde K = \tfrac12\langle u, \star u\rangle`.
- ``PhiScheme::Hollingsworth``:
  :math:`\tilde K = (1-\beta)\, \tilde K(u) + \beta\, \tilde K(\bar u)` with the
  combinatorial Phi, where :math:`\bar u_e` averages the two edges parallel
  to :math:`e` one row away on either side across the flow,
  :math:`\bar u_e = (\sqrt{\sigma_+}\, u_+ + \sqrt{\sigma_-}\, u_-) / (2\sqrt{\sigma_e})`
  with :math:`\sigma` the diagonal star (a neighbour outside a wall is
  replaced by :math:`e`). HKRB and NEMO use :math:`\beta = 1/3`, matched to
  the vorticity averaging of the energy-enstrophy (EEN) scheme. The default
  ``cross_weight`` :math:`\beta = 1/4` matches the energy-conserving
  :cpp:class:`declib::TriskQ`, whose averaging of :math:`\hat q` across the
  flow has the symbol :math:`\tfrac34 + \tfrac14\cos k\Delta`. Its energy
  norm is not :math:`\tfrac12\langle u, \star u\rangle`: on a uniform grid
  a transverse mode :math:`\cos(ky)\,dx` has
  :math:`\sum \tilde K = (1 - \beta + \beta\cos^2 k\Delta)\, \tfrac12\langle u, \star u\rangle`.
  It needs the diagonal star.
- ``PhiScheme::Custom``: user ``terms`` :math:`(w_k, A_k)`,
  :math:`\tilde K = \sum_k w_k \tilde K(A_k u)` with the combinatorial Phi,
  :math:`w_k \ge 0` and :math:`A_k` maps of the straight 1-forms (null is
  the identity).

For the last two the mass flux is
:math:`\tilde F = \sum_k w_k A_k^\dagger \tilde F_0(\tilde h, A_k u)`
(:math:`A^\dagger` the pairing adjoint), still exactly the derivative of the
kinetic energy, so the shallow water energy stays conserved;
:cpp:class:`declib::TriskPhi` rejects them, and the edge depth (also that of
:cpp:class:`declib::MassFluxRatio`) is the combinatorial one.

Linear stability, measured (``tools/studies/trisk-hollingsworth/``): the
height-coordinate equations :math:`\tilde h_t = -\tilde d \tilde F(\tilde h, u)`,
:math:`u_t = -Q(q)\tilde F(H, u) - dB` with :math:`q = (du + f)/(RH)`,
linearized about a uniform flow :math:`U` and depth :math:`H` on a periodic
grid (both mappings, same numbers), largest growth rate in units of
:math:`U/\Delta x`, energy-conserving Q:

.. list-table::
   :header-rows: 1

   * - :math:`c/U`, :math:`f\Delta x/U`
     - Combinatorial
     - Blended 0.75
     - Blended 0.625
     - HKRB (1/3)
     - Hollingsworth (1/4)
   * - 0.1, 0.5
     - 0.22
     - 0.13
     - 0.069
     - 0.093
     - :math:`< 10^{-13}`
   * - 1, 0.5
     - 0.043
     - 0.021
     - 0.011
     - 0.014
     - :math:`< 10^{-13}`

The default Hollingsworth energy is neutrally stable for every gravity wave
speed, Coriolis parameter and flow angle tried; without rotation every
energy is. With ``QScheme::Accurate`` the cell kinetic energy is already
stable and every modified energy makes it unstable. The depth-weighted
shallow water equations conserve energy and are stable with every energy.
``tests/test_trisk_kinetic.cpp`` and ``python/tests/test_declib.py``
(``test_trisk_hollingsworth_stability``) check these.

.. code-block:: cpp

   PhiOptions ke(PhiScheme::Hollingsworth);         // cross_weight 1/4
   auto K = KineticEnergy::create(S1, ke);
   auto F = MassFlux::create(S1, ke);              // the same energy
   PhiOptions blend(PhiScheme::Blended);
   blend.blend = 0.625;
   auto Kb = KineticEnergy::create(S1, blend);

.. code-block:: python

   K = dl.KineticEnergy(S1, dl.PhiScheme.HOLLINGSWORTH)
   F = dl.MassFlux(S1, dl.PhiScheme.HOLLINGSWORTH)
   Kb = dl.KineticEnergy(S1, dl.PhiScheme.BLENDED, blend=0.625)

**Potential vorticity.** :cpp:func:`declib::trisk_potential_vorticity` gives
:math:`\tilde q = \eta / (R\tilde h)`, a twisted 0-form on the cells paired
with the straight 2-cells, so that
:math:`\sum_c \tilde q_c (R\tilde h)_c = \sum_c \eta_c`.

**Q, the PV flux.** :cpp:class:`declib::TriskQ` gives the vorticity term
:math:`Q(\tilde q)\tilde F` of :math:`u_t = -Q(\tilde q)\tilde F - d(\dots)`,
a straight 1-form, from the potential vorticity :math:`\tilde q` (twisted
0-form) and a flux. It lives on the stencil of W,

.. math::

   (Q(\tilde q)\tilde F)_e = \sum_{e'} W_{e,e'}\, c_{e,e'}\, \tilde F_{e'},

with :math:`c_{e,e'} = (\hat q_e + \hat q_{e'})/2`
(``QScheme::EnergyConserving``, the default: antisymmetric in the pairing
for every :math:`\tilde q`, so the term does no work) or
:math:`c_{e,e'} = \hat q_e` (``QScheme::Accurate``). The edge values
:math:`\hat q_e` come from the two values of :math:`\tilde q` at the ends of
the twisted edge across :math:`e`:

- ``QEdgeReconstruction::Centered`` (the default): their mean; with
  ``straight_on_primal`` a wall edge takes the value of its interior cell.
  ``centered_order`` 4 and 6 use the line of four and six values through the
  ends: the value at the edge of the polynomial with these means over the
  straight 2-cells, on equal cells :math:`(-1, 7, 7, -1)/12` and
  :math:`(1, -8, 37, 37, -8, 1)/60`, the centered reconstructions of the
  same orders (stencil width 2 and 3; the order drops by two where a line
  leaves the domain). They read no velocity and stay linear in
  :math:`\tilde q`. Use them for the part of the vorticity that must not be
  upwinded, such as :math:`f/h` beside a WENO value of :math:`\zeta/h`: Q is
  linear in the edge values, so the sum of two Q with different edge values
  conserves energy as well.
- ``QEdgeReconstruction::Apvm``: the anticipated potential vorticity method,
  :math:`\hat q_e = \bar q_e - \tau (v_e \partial_b \tilde q + w_e \partial_e \tilde q)`
  with the scale-invariant :math:`\tau = c\,|e| / \sqrt{v_e^2 + w_e^2}`
  (``apvm_c``, default 1/2). :math:`w_e = u_e/|e|` is the velocity along
  :math:`e`, :math:`v_e = \pm (W\star u)_e / |e|` the TRiSK velocity across
  it (the sign comes from the orientation of the edges and of the star);
  :math:`\partial_b` differences :math:`\tilde q` across the edge (with the
  boundary data at a wall-edge midpoint closing a half edge), :math:`\partial_e`
  differences :math:`\tilde q` averaged to the two ends of :math:`e` (from
  the cells around an interior vertex, from the boundary data of the wall
  edges at a wall vertex). Linear in :math:`\tilde q`; exact for linear
  data and a uniform flow; ``TriskQ::velocity_derivative`` is its exact
  derivative in :math:`u`.
- ``QEdgeReconstruction::Weno``: WENO of order 3 or 5
  (``weno_order``, ``weno_epsilon``; ``weno_weights``: those of Jiang and Shu or the Z
  weights) along the line of values through the two
  ends, upwinded by :math:`v_e` (``weno_upwind``, below). The values are taken as means
  over the straight 2-cells around their points, with the measures of these cells as
  widths, so the order holds on stretched and smoothly mapped grids (as for the centered
  values of order 4 and 6). A point on a wall (``twisted_on_primal``) holds the value there and its half
  cell counts twice; with ``straight_on_primal`` the
  boundary data at a wall-edge midpoint are the last point of a line, a cell of no width. A line
  that is too short drops to order 3, then to the centred value. It needs a
  topology stencil width of 2 (order 3) or 3 (order 5). Not linear in
  :math:`\tilde q`: ``TriskQ::linearization`` freezes the weights and the
  velocity (Picard). Measured on cell means of a smooth profile (max
  norm, 32 to 128 cells): WENO5 4.7 to 5.3, WENO3 2.0 (the Jiang-Shu
  weights lose an order at extrema), with either upwinding. On cells that vary in width by a
  factor of 2.2 (64 to 128 cells) WENO5 has order 4.4 and an error of
  7.3e-6 at 128 cells; the weights of equal cells would give order 2 and 1.2e-4.

``QWenoUpwind`` weighs the two one-sided WENO values :math:`q^-_e` (upwind
for :math:`v_e > 0`) and :math:`q^+_e`. ``Sign`` (the default) takes the one
upwind of the edge, so the edge value jumps where :math:`v_e` changes sign.
``Smooth`` takes

.. math::

   \hat q_e = \frac{1 + c_e}{2}\, q^-_e + \frac{1 - c_e}{2}\, q^+_e, \qquad
   c_e = \frac{v_e}{\sqrt{v_e^2 + w_e^2}},

upwind for a flow across the edge and the mean of both sides for a flow along
it, with ``TriskQ::velocity_derivative`` as its derivative in :math:`u`. The
difference matters with ``QScheme::EnergyConserving`` where the flow follows
the grid: there :math:`v_e` is round-off or a small perturbation on the edges
along the flow, their edge values multiply the large flux beside them, and
the jumps of ``Sign`` act as a forcing of finite size. In a zonal shallow
water jet on 192 x 144 cells (GEMINA's Galewsky case with a height
perturbation of 1 mm) they grow within a day to vorticity waves of
:math:`8 \cdot 10^{-8}\,\mathrm{s}^{-1}`, against
:math:`5 \cdot 10^{-12}\,\mathrm{s}^{-1}` with ``Smooth``, and break up the jet
days too early.

All three keep constants, so :math:`\tilde q = 1` (with boundary data 1)
gives :math:`Q = W` and PV compatibility carries over.

*Walls with* ``straight_on_primal``. The primal wall edges carry dynamic
velocities and W has rows there, so the total circulation
:math:`\sum_c (d_S Q\tilde F)_c` needs a rule. Pairs of a wall edge and an
interior edge use the edge value of the interior edge, and pairs of two wall
edges use ``QWallRule::BoundaryData`` (the default: the mean of the boundary
data of :math:`\tilde q` at the two wall-edge midpoints, its natural data;
exact total circulation when they are one constant per wall loop, the box
or each wall of a channel), ``QWallRule::LoopMean`` (the mean of
:math:`\hat q` over the wall loop: exact for any data, one reduction per
evaluation) or ``QWallRule::Plain`` (no rule). All three keep antisymmetry
and :math:`Q(1) = W`. With ``twisted_on_primal`` and on periodic grids the
rule plays no part.

``TriskQ::fix_left`` (:math:`\tilde F \mapsto Q(\tilde q)\tilde F`),
``fix_right`` (Centered and APVM) and ``linearization`` are matrix-free
with matrix-free transposes, run generated kernels and are assembled on
request; they follow :math:`\tilde q`, :math:`\tilde F` and the velocity. The velocity that APVM and WENO read is held
by reference; its derivative is not part of the bilinear structure, so
composed operators leave it out of their Jacobians (``velocity_derivative``
gives it for APVM; for WENO it is zero away from :math:`v_e = 0`).
``TriskQ::node`` makes the velocity an input of a graph node with those
derivatives (see :doc:`differentiation`).

The tests check all of these identities on periodic, box and channel grids
with every wall layout, a stretched box, a perturbed periodic map and an
annulus sector, for both mappings and both weights (``tests/test_trisk.cpp``,
``tests/test_trisk_q.cpp``).

.. code-block:: cpp

   auto S1 = M->space(1, Orientation::Straight);
   auto T1 = M->space(1, Orientation::Twisted);
   auto T2 = M->space(2, Orientation::Twisted);
   auto R  = TriskR::create(T2);                    // metric weights
   auto W  = TriskW::create(T1);
   auto F  = MassFlux::create(S1);                  // combinatorial Phi, diagonal star
   auto K  = KineticEnergy::create(S1);
   Form flux = (*F)(h, u);                           // twisted 1-form
   Form q    = trisk_potential_vorticity(eta, h, *R);
   TriskQOptions qo;
   qo.edge = QEdgeReconstruction::Apvm;
   qo.velocity = &u;                                 // held by reference
   auto Q    = TriskQ::create(T1, qo);
   Form vort = (*Q)(q, flux);                        // straight 1-form

.. code-block:: python

   R, W = dl.TriskR(T2), dl.TriskW(T1)
   F, K = dl.MassFlux(S1), dl.KineticEnergy(S1)
   flux = F(h, u)
   q = dl.trisk_potential_vorticity(eta, h, R)
   Q = dl.TriskQ(T1, edge=dl.QEdgeReconstruction.APVM, velocity=u)
   vort = Q(q, flux)

**Upwinded mass flux.** :cpp:class:`declib::MassFluxRatio` is the depth
part of the energy-conserving upwinding of Wimmer, Cotter and Bauer
(J. Comput. Phys. 401, 2020, eqs. 2.3.8-2.3.9) in DEC form. Frozen at the
mass and the flux, it is the diagonal map :math:`\tilde F \mapsto r \odot \tilde F`
on twisted 1-forms with

.. math::

   r_e = \hat h_e / h_e,

:math:`h_e` the edge depth of Phi (as in MassFlux) and :math:`\hat h_e` the
density :math:`\tilde h / |\tilde c|` reconstructed at the twisted edge
:math:`e` from the line of twisted 2-cells across it, upwinded by the sign
of :math:`\tilde F_e` (the cell whose incidence with :math:`e` is :math:`+1`
is upwind of a positive flux). ``DepthReconstruction::Centered`` (the
default) gives :math:`r = 1`; ``Upwind`` takes the upwind cell (first
order); ``Weno`` is WENO of order 3 or 5 (``weno_order``,
``weno_epsilon``, ``weno_weights``, topology stencil width 2 or 3) with the measures of
the cells as their widths. The shallow water
equations with it are

.. math::

   \partial_t \tilde h = -\tilde d(r \odot \tilde F), \qquad
   \partial_t u = -Q(\tilde q)\tilde F - r \odot dB,

where ``pairing_adjoint()`` gives :math:`r` on the straight 1-forms. The
same :math:`r` multiplies both terms, so
:math:`\langle B, \tilde d(r\odot\tilde F)\rangle + \langle r \odot dB, \tilde F\rangle`
vanishes by summation by parts and the energy is conserved for every
reconstruction; mass stays exact. :math:`r = 1` on edges whose line reaches
a cell cut by a wall (``straight_on_primal``), lies partly outside the
domain or is too short (WENO5 drops to WENO3 first), so total circulation
stays exact too. Potential vorticity compatibility is lost when
:math:`r \ne 1` (:math:`d(r \odot dB) \ne 0`). ``ratio()`` returns
:math:`r`; ``mass_derivative(G)`` is
:math:`\delta\tilde h \mapsto G \odot \partial r/\partial\tilde h\,\delta\tilde h`
(exact for Upwind, frozen weights for WENO), with a matrix-free transpose;
with a straight :math:`G` it is the derivative of the gradient factor.
``MassFluxRatio::node`` makes :math:`\tilde h` and :math:`\tilde F` inputs
of a graph node (see :doc:`differentiation`).
A bound of :math:`\hat h_e` is an option (below).
Measured on a smooth density and flux (max norm, 64 to 128 cells, both
mappings): :math:`r - 1` converges at 1.00 for Upwind and 1.98 to 1.99 for
WENO3 and WENO5, where the centred :math:`h_e` limits it. Measures:
:cpp:func:`declib::trisk_cell_measures` returns the :math:`|\tilde c|` that
MassFlux and MassFluxRatio divide by.

.. _trisk-edge-bounds:

**Bounds of the edge values.** ``MassFluxRatioOptions::bound`` limits the
edge thickness :math:`\hat h_e` and ``TriskQOptions::bound`` the edge
potential vorticity :math:`\hat q_e` (:cpp:struct:`declib::EdgeBoundOptions`;
a bare :cpp:enum:`declib::EdgeBound` takes the defaults). With
:math:`\sigma_i` the value of the cell upwind of the edge and
:math:`[m_j, M_j]` the local bounds of the cell downwind of it, the edge
value is moved toward :math:`\sigma_i` until it lies in

- ``EdgeBound::Positive``: :math:`[0, \kappa\sigma_i]` (``kappa``, default 2);
- ``EdgeBound::Local``: :math:`[m_j, M_j] \cap [\sigma_i - c\,(M_i - \sigma_i),\;
  \sigma_i + c\,(\sigma_i - m_i)]` (``band`` :math:`c`, default 1), with the
  bounds of a cell taken from it and its neighbours as for a mixing ratio
  (``ratio_bounds``, ``neighbourhood``, by default ``Star``, ``relaxation``) and the global
  ``lower`` and ``upper``. The thickness has a lower bound of at least 0.

What this proves holds for a forward Euler step, hence for a step of an SSP
Runge-Kutta method, under a condition on the volume that leaves a cell, in
every stage with the velocity of that stage:

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Bound
     - After the step
     - Time step
   * - thickness, ``Positive``
     - :math:`\tilde h \ge 0`
     - :math:`\kappa\,\Delta t \sum_{out} |\tilde F_e| / h_e \le |\tilde c|`
   * - thickness, ``Local``
     - :math:`\tilde h/|\tilde c|` in the bounds of its neighbours, where the
       volume flux :math:`\tilde F_e/h_e` has no divergence;
       :math:`\tilde h \ge 0` always
     - :math:`(1 + c)\,\Delta t \sum_{out} |\tilde F_e| / h_e \le |\tilde c|`
   * - potential vorticity, ``Local``, ``QScheme::Accurate``
     - :math:`\eta / R\tilde h` in the bounds of its neighbours
     - :math:`(1 + c)\,\Delta t \sum_{out} |(W\tilde F)_e| \le (R\tilde h)_i`

The conditions are not checked. The one of the potential vorticity is about
the vorticity :math:`\eta = du + f` that the equation for :math:`u` moves:
:math:`R\tilde h` has to move with the same flux, so give :math:`Q` the flux
that the continuity equation uses, :math:`r \odot \tilde F`, and with
``straight_on_primal`` walls take ``QWallRule::Plain``, because the other
rules replace the edge values along the walls. With
``QScheme::EnergyConserving`` the coefficient of an edge is a mean of two
edge values, so the bound limits what enters but proves nothing about
:math:`\tilde q`; the term stays antisymmetric and still does no work.

- The ratio :math:`r` with a bound multiplies both terms as before, so energy
  and mass stay exact. An edge whose upwind cell is empty has :math:`r = 0`
  and feels no pressure gradient; start from a thin layer instead of a dry
  bed. With ``straight_on_primal`` the limiter also acts on edges next to
  the walls, where :math:`r` is 1 without it; where it does, the total
  circulation is no longer exact.
- The upwind side of the bound of :math:`\hat q_e` comes from the sign of
  :math:`(W\tilde F)_e`. ``TriskQ`` reads that sign from
  ``TriskQOptions::flux``, which it holds by reference and needs with a
  bound, so that it stays linear in its flux argument. ``TriskQ::node`` takes
  it from its flux input. Where the flux vanishes nothing is limited.
- The bounds read cell values, not boundary data, and need a stencil width
  of 2 (``RatioBounds::Local``) or 3 (``Relaxed``, ``SmoothExtrema``).
- Derivatives follow the active branch of the limiter
  (:doc:`differentiation`).

Measured (``tools/studies/local-bounds/FINDINGS.md``, section 5): the shapes of
`Choosing a limiter`_ in a solid-body rotation, as the thickness (``Weno`` depths) and as the
potential vorticity of a uniform thickness, on :math:`100^2` cells. Relative L1 errors:

.. list-table::
   :header-rows: 1

   * - Bound
     - Thickness
     - Potential vorticity
   * - ``None``
     - 0.196
     - 0.205
   * - ``Local``, ``Axis``
     - 0.251
     - 0.265
   * - ``Local``, ``Star``
     - 0.224
     - 0.236
   * - ``Local``, ``Block``
     - 0.215
     - 0.226
   * - ``Local`` with ``RatioBounds::SmoothExtrema``, ``Star``
     - 0.206
     - 0.219

With ``RatioBounds::Local`` and ``Axis`` or ``Star`` no stage left the range of a cell and its face
neighbours by more than round-off.

.. _trisk-thin-layers:

**Thin layers in rotation.** The admissible time step contains
:math:`|\tilde F_e|/h_e`, the velocity, so a layer that speeds up without
limit ends the run whatever the bounds. That is what a nearly dry cell does in
rotation with ``QScheme::EnergyConserving``: the pair of a thin edge
:math:`e` and a deep edge :math:`e'` has the coefficient
:math:`(\hat q_e + \hat q_{e'})/2 \approx f / 2h_e`, which multiplies
:math:`\tilde F_{e'} \approx h_{e'} u_{e'}`, so the fluid in the thin layer
feels the Coriolis acceleration times the ratio of the depths.
``TriskQOptions::depth_ratio`` (:math:`\kappa`, 0 for none) caps the
coefficients by the depth. Each one takes the factor

.. math::

   \min\left(1,\; \frac{\kappa\, \max(|\eta_e|, |\eta_{e'}|)}
   {\max(h_e, h_{e'})\, \max(|\hat q_e|, |\hat q_{e'}|)}\right) ,

with :math:`\eta_e` the larger absolute vorticity
:math:`\tilde q\, R\tilde h` per area at the ends of the edge value and
:math:`h_e` the larger depth beside the edge (at walls the coefficients of the
wall rule take the place of :math:`\hat q`).

- No pair of edges then accelerates the fluid by more than :math:`\kappa`
  times the absolute vorticity times the velocity at the other edge.
- The factor is the same for :math:`(e, e')` and :math:`(e', e)`, so the term
  stays antisymmetric and does no work.
- It is 1 where the depths around the two edges differ by less than the
  factor :math:`\kappa` and the edge values lie between the values at the ends, so
  flows without thin layers do not change. Where it is less, a uniform
  :math:`\tilde q` does not stay uniform, and with ``straight_on_primal``
  walls the total circulation is not exact.
- ``TriskQ`` reads the depth from ``TriskQOptions::mass``, held by reference,
  and ``TriskQ::node`` from a fourth input. The derivatives in
  :math:`\tilde q` and in the mass
  (``TriskQ::mass_derivative``) are those of the active branch.
- ``QScheme::Accurate`` is refused: it does not conserve energy, and its
  energy grew in experiments with a cap of the same kind.

Measured (``tools/studies/local-bounds/FINDINGS.md``, section 5): a column of
depth 0.5 falls onto a layer of depth :math:`10^{-3}` or :math:`10^{-5}`, 16 x
16 cells, WENO5 depths with ``EdgeBound::Positive`` and :math:`\hat q` with
``EdgeBound::Local``, rotation :math:`f = 2` and 10, both mappings. Without the
cap seven of the eight runs speed up beyond 40 times the wave speed; with
:math:`\kappa` = 1, 2 and 4 all 24 finish, with velocities up to 9, depths
that stay nonnegative and energies within 0.4%. Take 2 to 4. The cap makes
``TriskQ`` with centered edge values 2 to 2.6 times as expensive.

Without rotation the thickness bound alone is enough: every run without any
bound reached negative depths, and with it every one stayed nonnegative to the
end. ``examples/trisk_shallow_water.cpp`` and ``.py`` run the column with and
without the bounds and the cap.

.. code-block:: cpp

   MassFluxRatioOptions ro;
   ro.reconstruction = DepthReconstruction::Weno;
   ro.bound = EdgeBound::Positive;
   TriskQOptions qo;
   qo.scheme = QScheme::Accurate;
   qo.bound = EdgeBound::Local;
   qo.flux = &F;                                     // held by reference
   auto r = MassFluxRatio::create(h, flux, ro);
   auto Q = TriskQ::create(T1, qo);
   F = (*r)(flux);
   Form vort = (*Q)(q, F);

   qo.scheme = QScheme::EnergyConserving;            // a thin layer in rotation
   qo.depth_ratio = 2;
   qo.mass = &h;                                     // held by reference
   auto Qthin = TriskQ::create(T1, qo);

.. code-block:: python

   r = dl.MassFluxRatio(h, flux, dl.DepthReconstruction.WENO, bound=dl.EdgeBound.POSITIVE)
   F = r(flux)
   Q = dl.TriskQ(T1, dl.QScheme.ACCURATE, bound=dl.EdgeBound.LOCAL, flux=F)
   vort = Q(q, F)
   Qthin = dl.TriskQ(T1, bound=dl.EdgeBound.LOCAL, flux=F, depth_ratio=2, mass=h)  # a thin layer in rotation

**Wall closure with** ``twisted_on_primal``. The half dual edges that cross
the walls carry :math:`u = 0` (held, not evolved), and the extended boundary
dual edges carry the wall circulation :math:`u_b` as the velocity's natural
data, which the vorticity :math:`du` on the half and quarter dual cells
reads. :cpp:class:`declib::TriskWallClosure` closes the equations:

- ``set_wall_bernoulli(QF, B)`` writes the wall Bernoulli values
  :math:`B_w` at the wall-edge midpoints into the natural data of
  :math:`B` (a straight 0-form), chosen so that
  :math:`(Q\tilde F + dB)_e = 0` on every wall-crossing edge: they are the
  multipliers of the no-flux constraint;
- ``wall_circulation_tendency(B)`` gives
  :math:`\partial_t u_b = -d_\partial B_w`
  (:cpp:class:`declib::BoundaryExteriorDerivative` of B's boundary values),
  a form of the velocity's boundary space.

Then :math:`d(\partial_t u) = R\,\partial_t\tilde h` on the half and quarter
cells (with :math:`\partial_t u_b` as the natural data of :math:`\partial_t u`),
so :math:`\tilde q = 1` stays 1; :math:`\sum u_b` around each wall loop and
the total circulation are constant (the discrete Kelvin theorem), and the
energy is exact because the flux through the walls vanishes. That last step
needs the diagonal star (a Galerkin star couples the wall flux to interior
velocities): ``TriskWallClosure::create(velocity, star)`` throws a
``TypeError`` for a star that is not diagonal. Holding :math:`u_b = 0`
instead (skipping ``wall_circulation_tendency``, the MPAS-style masking)
keeps energy but loses PV compatibility next to the walls. With
``straight_on_primal`` the walls take a QWallRule instead and need no
closure.

The tests check energy, mass, total circulation and :math:`\tilde q = 1` at
round-off for both mappings, every wall rule and every depth reconstruction,
the upwind side, the convergence of :math:`r`, and the mass derivative
against finite differences (``tests/test_trisk_closure.cpp``).

.. code-block:: cpp

   MassFluxRatioOptions ro;
   ro.reconstruction = DepthReconstruction::Weno;
   auto r = MassFluxRatio::create(h, flux, ro);      // holds h and flux
   Form ht = (*dT1)((*r)(flux));                     // then scale by -1
   auto closure = TriskWallClosure::create(S1);      // twisted_on_primal, walls
   closure->set_wall_bernoulli(QF, B);               // B_w into B's natural data
   Form ubt = closure->wall_circulation_tendency(B);
   Form ut  = (*r->pairing_adjoint())((*d0)(B));     // r dB; then add QF, scale by -1

.. code-block:: python

   r = dl.MassFluxRatio(h, flux, dl.DepthReconstruction.WENO)
   ht = -dT1(r(flux))
   closure = dl.TriskWallClosure(S1)
   closure.set_wall_bernoulli(QF, B)
   ubt = closure.wall_circulation_tendency(B)
   ut = -(QF + r.pairing_adjoint()(d0(B)))

**Open boundaries with** ``twisted_on_primal``. Faces listed as open (each
a ``BoundaryRegion::face`` or ``BoundaryRegion::all``; periodic axes and
labels throw a ``TypeError``) carry flux: the half dual edges that cross
them hold a prognostic velocity and the primal wall edges a flux
:math:`\tilde F_w`. Pass the same faces to ``TriskW::create(T1, weights,
open)``, ``TriskQOptions::open`` and ``TriskWallClosure::create(S1, star,
open)``. W reads the open wall edges like interior edges (Thuburn's cell
rule over interior and open edges together); its rows on the closed wall
edges of a corner cell read the open edges of that cell, and its rows on
the extended boundary dual edges hold :math:`\pm 1/2` for each open edge at
the boundary vertex. These weights are the unique local ones with
:math:`W = -W^T` and exact budgets, and the interior weights do not change.

On the open edges :math:`B_w` is boundary data, the port variable: set it
in the natural data of :math:`B` (``Form::set_boundary_values``) or with
``set_radiation_bernoulli(F, g, H, B)`` before ``set_wall_bernoulli``,
which keeps it. The open form of ``wall_circulation_tendency(B, q, F,
q_in)`` adds the PV flux of the open edges: each sends
:math:`-q_w F^{out}_w / 2` into the vorticity of the dual cells of its two
ends, where :math:`F^{out}_w` is the outward flux and :math:`q_w` the mean
of the inflow data ``q_in`` at the two ends where the flux enters and of
:math:`\tilde q` where it leaves. Then, exactly,

.. math::

   \partial_t \sum \tilde h = -\sum_w F^{out}_w, \qquad
   \partial_t E = -\sum_w B_w F^{out}_w, \qquad
   \partial_t \sum du = -\sum_w q_w F^{out}_w,

and :math:`\tilde q = 1` stays 1 on every dual cell with inflow data 1.
The radiation (Flather-type) condition
:math:`B_w = gH + F^{out}_w / \lambda_w`, :math:`\lambda_w = |w|\sqrt{gH}/g`,
lets an outgoing long wave leave without reflection at normal incidence and
gives :math:`\partial_t (E - gH \sum \tilde h) = -\sum_w (F^{out}_w)^2 / \lambda_w \le 0`.
In the study behind it (``tools/studies/trisk-open-boundaries``) a Kelvin
wave leaving a channel leaves :math:`3 \cdot 10^{-5}` of its energy behind
at 32 cells per unit length, and an obliquely incident hump reflects
:math:`6 \cdot 10^{-4}`. ``tests/test_trisk_open.cpp`` checks the
antisymmetry, the three budgets, PV compatibility and the radiation
inequality on channels, boxes, corners, all-open boxes and stretched grids.

.. code-block:: cpp

   std::vector<BoundaryRegion> open{BoundaryRegion::face(0, Side::High)};
   auto W = TriskW::create(T1, TriskWeights::Metric, open);
   TriskQOptions qo;
   qo.open = open;
   auto Q = TriskQ::create(T1, qo);
   auto closure = TriskWallClosure::create(S1, MF->star(), open);
   closure->set_radiation_bernoulli(F, g, H, B);      // B_w on the open edges
   closure->set_wall_bernoulli(QF, B);                // closed walls, keeps the open data
   Form ubt = closure->wall_circulation_tendency(B, q, F, q_in);

.. code-block:: python

   open_ = [dl.BoundaryRegion.face(0, dl.Side.HIGH)]
   W, Q = dl.TriskW(T1, open=open_), dl.TriskQ(T1, open=open_)
   closure = dl.TriskWallClosure(S1, MF.star(), open=open_)
   closure.set_radiation_bernoulli(F, g, H, B)
   closure.set_wall_bernoulli(QF, B)
   ubt = closure.wall_circulation_tendency(B, q, F, q_in)

**Open boundaries with** ``straight_on_primal``. The depth lives on the
dual cells of the primal vertices and every primal edge, the wall edges
included, carries a dynamic velocity. The half (or quarter) dual cell of a
boundary vertex :math:`v` on an open face :math:`f` exchanges mass through
its extended boundary dual edge in :math:`f`, the *slot* :math:`(v, f)`,
whose flux :math:`F_b` is natural data of :math:`\tilde F` (one value per
slot; a vertex on two open faces has two). The twisted :math:`d` reads
them, so :math:`\partial_t \tilde h = -d\tilde F` needs nothing more.
``TriskW::create(T1, weights, open)`` and ``TriskQOptions::open`` read
them through the slot columns

.. math::

   W_{e, (v, f)} = D_T[v, (v, f)]\; R_{c(e), v} / D_S[c(e), e]

on the wall edges :math:`e` of :math:`f` at :math:`v`, with :math:`c(e)`
the cell next to :math:`e`: the unique local weights that keep PV
compatibility with the slot fluxes. At a corner of the box that cell has two
wall edges at :math:`v`, one of them in the other face, and each takes half
of the weight, which makes W of a uniform flow through :math:`f` exact on
both. The interior weights do not change.
The slot columns act on natural data, so they are part of the action (an
affine lift) and not of assembled matrices. In Q the slot column of row
:math:`e` takes the boundary data :math:`q_e` of :math:`\tilde q` at the
midpoint of :math:`e` as its coefficient.

:cpp:class:`declib::TriskOpenBoundary` closes the equations:
``set_open_pv(F, q_in, q)`` writes :math:`q_e` (the inflow data ``q_in``
where the flux enters, the value of the cell next to :math:`e` where it
leaves), ``set_radiation_flux(B, q, g, H, F)`` writes the slot fluxes of
the radiation condition, and ``outward_flux``, ``energy_flux`` and
``pv_flux`` give the boundary terms. With the boundary Bernoulli values
:math:`B^*_b = B_v + \sum_e s_e (R_{c(e), v} / D_S[c(e), e])\, q_e \tilde F_e`
(:math:`s_e` the sign of the topological pairing on :math:`e`) and :math:`\bar q_b = \sum_e R_{c(e), v}\, q_e`, exactly,

.. math::

   \partial_t \sum \tilde h = -\sum_b F_b, \qquad
   \partial_t E = -\sum_b B^*_b F_b, \qquad
   \partial_t \sum du = -\sum_b \bar q_b F_b,

the last with ``QWallRule::LoopMean``, and :math:`\tilde q = 1` stays 1
on every primal cell with boundary data 1. The radiation condition
:math:`F_b = \lambda_b (B^*_b - gH)`, :math:`\lambda_b = |b|\sqrt{gH}/g`
(:math:`|b|` half the length of the wall edges of :math:`f` at :math:`v`),
gives :math:`\partial_t (E - gH \sum \tilde h) = -\sum_b F_b^2/\lambda_b \le 0`.
:math:`B^*` reads :math:`q_e` and ``set_open_pv`` reads the sign of the
slot fluxes, so a time step sets :math:`q_e` from a predicted flux (the
flux of the previous stage, or a first ``set_radiation_flux`` with
outflow data); any data keep the balance laws exact. In the study a Kelvin
wave leaving a channel leaves :math:`8 \cdot 10^{-5}` of its energy behind
at 32 cells per unit length, and an obliquely incident hump reflects
:math:`2 \cdot 10^{-3}`. A flow along an open face or a wall needs the
correction of the half cells below. Boundary data that come as boundary forms
go through ``slot_flux_node()``: the cells of a boundary space bend around
the corners of the box, and ``set_boundary_values`` spreads their values over
both faces, a closed wall included. The tests in
``tests/test_trisk_open.cpp`` (``TriskOpenStraight``) check PV
compatibility of W with the slot fluxes, the three budgets, :math:`\tilde
q = 1` and the radiation identity on the same grids.

.. code-block:: cpp

   std::vector<BoundaryRegion> open{BoundaryRegion::face(0, Side::High)};
   TriskQOptions qo;
   qo.open = open;
   qo.wall_rule = QWallRule::LoopMean;
   auto Q = TriskQ::create(T1, qo);
   auto ob = TriskOpenBoundary::create(T1, open);
   Form F = (*MF)(h, u);
   ob->set_open_pv(F_prev, q_in, q);                   // q_e from a predicted flux
   ob->set_radiation_flux(B, q, g, H, F);              // slot fluxes into F
   Form ht = (*dT1)(F);                                // then scale by -1
   Form QF = (*Q)(q, F);                               // reads the slot fluxes

.. code-block:: python

   ob = dl.TriskOpenBoundary(T1, [dl.BoundaryRegion.face(0, dl.Side.HIGH)])
   Q = dl.TriskQ(T1, wall_rule=dl.QWallRule.LOOP_MEAN, open=ob.open)
   F = MF(h, u)
   ob.set_open_pv(F_prev, q_in, q)
   ob.set_radiation_flux(B, q, g, H, F)
   ht = -dT1(F)
   ut = -(Q(q, F) + d0(B))

**Half cells at boundaries with** ``straight_on_primal``. The boundary runs
through the points where :math:`\tilde h` lives and cuts their dual cells in
half. Two things make the momentum equation inconsistent there, by
:math:`fU/4` to :math:`fU/2` at every resolution in a steady geostrophic
flow :math:`U` along the boundary:

- :math:`\tilde h/|\tilde c|` as the mean over a half cell sits a quarter
  cell inside, but the difference :math:`dB` reads it as the value on the
  boundary. Take it as that value: set :math:`\tilde h_v = |\tilde c|\,
  h(x_v)` in the boundary cells (initial data, exterior states, errors).
  The mass balance is second order for these values as well.
- W and Q give the edge that leaves a half cell inward only half of the
  Coriolis term, because the other half cell is missing. No other weights on
  this stencil are PV compatible, antisymmetric and exact for steady flows.

:cpp:class:`declib::TriskHalfCellFlux` cures the second one with a map of
the fluxes, :math:`P = 1 + N d`, which passes the outflow of each boundary
cell on through the first three edges of the line that leaves it inward, with
weights -1, 2, -1. Its adjoint replaces the value on the first of these edges
by the linear extrapolation from the other two. With
:math:`P^\dagger Q P` in place of Q

- the energy is exact, for every :math:`\tilde q`;
- :math:`P^\dagger` adds a gradient, so the vorticity and the circulation of
  the walls have the balances of Q;
- flows along the boundary are second order and uniform ones exact, corners
  included, and :math:`P\tilde F = \tilde F` in every flow without divergence in the
  boundary cells, so steady flows stay steady;
- the price is PV compatibility in the four straight cells next to the
  boundary, where a uniform :math:`\tilde q` changes in proportion to the
  divergence of the boundary cells.

In the shallow water studies of GEMINA steady flows along walls and open
boundaries become second order, with errors in the velocity 20 to 90 times
smaller at 64 cells. A Kelvin wave, whose flow converges at the wall, keeps
order 1.5 in the velocity, with an error twice as large.

.. code-block:: cpp

   auto P = TriskHalfCellFlux::correction(T1);
   auto Pt = P->pairing_adjoint();                     // straight 1-forms
   Form ut = (*Pt)((*Q)(q, (*P)(F)));                  // closed walls; then + dB, times -1

.. code-block:: python

   P = dl.TriskHalfCellFlux.correction(T1)
   ut = -(P.pairing_adjoint()(Q(q, P(F))) + d0(B))

With open faces :math:`P` reads the slot fluxes of :math:`\tilde F` in
:math:`d`, and its result needs them again before Q reads it:
``slot_flux_node()`` puts them on. The boundary Bernoulli value then has the
term :math:`N^\dagger Q P\tilde F` at :math:`v`.

**The closures as graph nodes.** Each closure function that writes natural
data has a node form for composed operators, so a model whose tendency
uses the closures is one ``ComposedOperator`` with exact tangents,
adjoints and Jacobians (see :doc:`differentiation`). The functions evaluate
these nodes. Each node returns its last input with the data that the
function writes; its derivatives and their transposes carry the data parts,
and inputs whose data the closure reads take derivatives in those data too.

.. list-table::
   :header-rows: 1

   * - Node
     - Inputs
     - Result
   * - ``TriskWallClosure::wall_bernoulli_node()``
     - :math:`Q\tilde F`, :math:`B`
     - :math:`B` with the closed-wall values :math:`B_w`
   * - ``TriskWallClosure::radiation_bernoulli_node(g, H)``
     - :math:`\tilde F`, :math:`B`
     - :math:`B` with the radiation values :math:`B_w` on the open walls
   * - ``TriskWallClosure::circulation_tendency_node()``
     - :math:`u_t`, :math:`B` (with open faces also :math:`\tilde q`, :math:`\tilde F`, :math:`\tilde q_{in}`)
     - :math:`u_t` with :math:`\partial_t u_b` as natural data
   * - ``TriskOpenBoundary::open_pv_node()``
     - :math:`\tilde F`, :math:`\tilde q_{in}`, :math:`\tilde q`
     - :math:`\tilde q` with the open-edge data :math:`q_e`
   * - ``TriskOpenBoundary::radiation_flux_node(g, H)``
     - :math:`B`, :math:`\tilde q`, :math:`\tilde F`
     - :math:`\tilde F` with the radiation slot fluxes
   * - ``TriskOpenBoundary::slot_flux_node()``
     - :math:`\tilde F` and one flux per open face
     - :math:`\tilde F` with the slot fluxes of each face, all of what its flux takes out at a corner

The circulation tendency node takes the velocity tendency
:math:`u_t = -(Q\tilde F + dB)` as its first input and puts
:math:`\partial_t u_b` on it as natural data: a sum in a graph drops data
(as :cpp:func:`declib::Form::axpy` does), so the data go on last. The upwind choices (the side of :math:`q_w` and of :math:`q_e`) are
picked by the sign of the flux, so in :math:`\tilde F` those nodes give
the derivative of the active branch (``Linearization::Piecewise``); every
other derivative is exact. They run in generated kernels, on their own and in
compiled graphs (:doc:`../developer/stencil-representation`).

.. code-block:: cpp

   auto eQF = Expr::argument(S1, "QF"), eB = Expr::argument(S0, "B");
   auto eF = Expr::argument(T1, "F"), eq = Expr::argument(T0, "q"), ein = Expr::argument(T0, "q_in");
   auto Nb = closure->wall_bernoulli_node();
   auto Nr = closure->radiation_bernoulli_node(g, H);
   auto Nt = closure->circulation_tendency_node();
   Expr Br = (*Nr)({eF, (*Nb)({eQF, eB})});
   Expr ut = (*Nt)({-1.0 * ((*d0)(Br) + eQF), Br, eq, eF, ein});

.. code-block:: python

   Br = closure.radiation_bernoulli_node(eF, closure.wall_bernoulli_node(eQF, eB), g, H)
   ut = closure.circulation_tendency_node(-(d0(Br) + eQF), Br, eq, eF, ein)
   qd = ob.open_pv_node(eF, ein, eq)
   Fr = ob.radiation_flux_node(eB, qd, eF, g, H)
   Fs = ob.slot_flux_node(P(Fr), Fr)              # one open face

**The shallow water equations.**
:download:`examples/trisk_shallow_water.cpp <../../examples/trisk_shallow_water.cpp>`
(and :download:`trisk_shallow_water.py <../../examples/trisk_shallow_water.py>`)
put the pieces together, with :math:`B = (\tilde K + g\tilde h)/|\tilde c|`
the derivative of :math:`E = \sum (\tilde h/|\tilde c|)\tilde K + \tfrac g2 \sum \tilde h^2/|\tilde c|`
and classical RK4 in user code, on periodic grids and boxes with both
mappings, every wall rule and the upwinded depth. Over 100 steps of a
geostrophic adjustment on 16 by 16 cells the energy changes by
:math:`1.6 \cdot 10^{-9}` (time-stepping error), mass and total
circulation by round-off (:math:`8 \cdot 10^{-7}` circulation drift with
``QWallRule::Plain``), and :math:`\tilde q = 1` stays 1 to
:math:`4 \cdot 10^{-15}`.

.. literalinclude:: ../../examples/trisk_shallow_water.cpp
   :language: cpp
   :start-at: // Tendencies; u carries
   :end-before: Real sum(const Form& f)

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
       advection. ``ExtrusionOptions::centered_order`` 4 or 6
       (``ExtrusionScheme::centered(velocity_order, order)``) uses the point
       value at the face of the polynomial of the 4 or 6 cells around it,
       :math:`(-a_{-1} + 7a_0 + 7a_1 - a_2)/12` and
       :math:`(a_{-2} - 8a_{-1} + 37a_0 + 37a_1 - 8a_2 + a_3)/60` on uniform
       cells (from the cell extents next to irregular ones); still bilinear.
       Measured rates on smooth periodic data with the velocity order equal
       to the order: 3.97 and 5.94 in 1D (32 → 64), 3.86 to 3.92 and 5.82 to
       5.87 in 2D (16 → 32). Within one or two cells of a wall the order
       drops to 4, then to the average of two cells, so with walls the
       max-norm rate is that of order 2 (2.4 on every bounded layout).
       Pencil stencils only; ``stencil_width`` ``order / 2``. Next to cells
       of another width (at the walls of the dual-uniform and shifted
       layouts) the order 2 formula takes a third cell. Where a rank holds
       so few cells at a wall that this cell lies beyond one ghost layer,
       the constructor throws: use a ``stencil_width`` of 2 or fewer ranks.
   * - ``Upwind``
     - The upwind cell, the basic scheme of the paper. First order. Linear
       in the form for a fixed velocity (the upwind side follows the sign of
       :math:`X`), so ``fix_left(X)`` and ``lie_derivative`` accept it.
   * - ``WENO3``, ``WENO5``
     - Weighted essentially non-oscillatory reconstruction from the upwind
       side with the Jiang–Shu weights. Third and fifth order, provided the
       velocity order is high enough (see below); non-oscillatory at
       discontinuities. Need a topology with ``stencil_width`` 2 or 3. Near
       a non-periodic boundary see `Inflow data`_. The weights depend on
       the form, so the product is nonlinear in it; ``linearization(X,
       alpha)`` freezes them.
   * - ``WENO``
     - The WENO family: the order and the nonlinear weight rule come from
       ``ExtrusionOptions::recon`` (:cpp:struct:`declib::ReconstructionOptions`):
       Jiang–Shu, Z (the default) or Z+ weights at orders 3, 5 and 7, and the
       central-upwind WENO-CU6 at order 6, with the domain-mean or a fixed
       :math:`\epsilon` (by default the one the rule keeps its order with).
       With ``WenoWeights::JiangShu`` it gives the numbers of ``WENO3`` and
       ``WENO5`` to round-off. Pencils, and orders 3 and 5 on block stencils. See
       `Reconstruction families`_.
   * - ``TENO``
     - Targeted ENO of orders 5, 6 and 8 (Fu, Hu and Adams): candidates that
       the smoothness sensor marks as crossing a discontinuity get weight
       zero, the others keep their linear weights. Sharp, smooth or adaptive
       cutoff. Pencil stencils only. See `TENO and WENO-CU6`_.
   * - ``AdaptiveOrder``
     - Adaptive-order WENO of order 5 (``ReconstructionOptions::adaptive``):
       WENO-AO(5,3) and CWENO-Z. The polynomial on the whole stencil is one
       candidate next to lower-degree ones, and its weight falls back to
       theirs at a discontinuity. Pencil stencils only. See
       `Adaptive order`_.
   * - ``Limited``
     - TVD (MUSCL) limited linear reconstruction: the upwind cell's value
       plus a limited slope (``ReconstructionOptions::limiter``:
       monotonized central, Koren, superbee). Second order, exact
       for lines on every layout, no new extrema. On block stencils the
       multi-dimensional Barth–Jespersen limiter. See `Limiters`_.
   * - ``MP5``
     - The fifth-order linear value clipped into the monotonicity-preserving
       interval of Suresh and Huynh. Pencil stencils only. See `Limiters`_.
   * - ``PPM``
     - The piecewise parabolic method with the extremum-preserving limiter
       of Colella and Sekora. Fourth order. Pencil stencils only. See
       `Limiters`_.

In the WENO weights, :math:`\epsilon_b = c\,\overline{(\Delta_b \hat\alpha)^2}`:
the mean over the domain of the squared difference of neighbouring densities
along :math:`b`, times :math:`c` = ``weno_epsilon`` (default 1). For smooth data this
is of order :math:`h^2`, which keeps WENO3 at third order near critical
points, where the usual fixed :math:`\epsilon = 10^{-6}` drops it to second
order. At a discontinuity it stays far below the jump squared, so the
weights still switch off stencils that cross it. It does not change when the
form is scaled or shifted.

Reconstruction families
~~~~~~~~~~~~~~~~~~~~~~~

``Reconstruction::WENO`` runs a generic pencil engine that splits a face
reconstruction into parts that weight rules combine:

- **Candidates:** for order :math:`2r - 1` the :math:`r` substencils of
  :math:`r` cells that contain the upwind cell, each with the polynomial
  :math:`p_k` of degree :math:`r - 1` whose cell averages match the
  densities, and the linear weights :math:`d_k` that combine their face
  values into the face value of the polynomial on all :math:`2r - 1` cells.
- **Smoothness indicators:** the Jiang–Shu
  :math:`\beta_k = \sum_{l \ge 1} h^{2l - 1} \int_{c} (p_k^{(l)})^2\,dx`
  over the upwind cell :math:`c`, a quadratic form :math:`v^T B_k v` in the
  densities :math:`v` of the substencil.
- **Weight rule** (``ReconstructionOptions::weights``):
  :math:`\omega_k = \alpha_k / \sum_j \alpha_j` with, for the candidates
  :math:`k = 0, \dots, r - 1` (0 fully upwind),

  .. list-table::
     :header-rows: 1
     :widths: 16 54 30

     * - ``WenoWeights``
       - :math:`\alpha_k`
       - Reference
     * - ``JiangShu``
       - :math:`d_k / (\epsilon_b + \beta_k)^2`
       - Jiang and Shu (1996)
     * - ``Z`` (default)
       - :math:`d_k \bigl(1 + (\tau / (\beta_k + \epsilon_b))^p\bigr)`,
         :math:`p` = ``z_power`` (default 2)
       - Borges et al. (2008); order 3: Don and Borges (2013)
     * - ``ZPlus``
       - :math:`d_k \bigl(1 + ((\tau + \epsilon_b) / (\beta_k + \epsilon_b))^2 + \lambda (\beta_k + \epsilon_b) / (\tau + \epsilon_b)\bigr)`,
         :math:`\lambda` = ``zplus_lambda``, by default :math:`N_b^{-2/3}`
       - Acker, Borges and Costa (2016)

  with the global indicators :math:`\tau = |\beta_0 - \beta_1|` (order 3),
  :math:`\tau = |\beta_0 - \beta_2|` (order 5) and
  :math:`\tau = |\beta_0 + 3\beta_1 - 3\beta_2 - \beta_3|` (order 7; Castro,
  Costa and Don 2011). The Z and Z+ rules
  need every candidate: at a face next to a wall where some are dropped,
  the weights are Jiang and Shu's.
- **Epsilon** (``ReconstructionOptions::epsilon_scale``):
  ``EpsilonScale::DomainMean`` is :math:`\epsilon_b` as above;
  ``EpsilonScale::Fixed`` is the constant ``fixed_epsilon`` (default
  :math:`10^{-40}`, as in the papers of the Z weights), which is not scale
  invariant but leaves the Z weights' :math:`\tau` alone to handle critical
  points. ``EpsilonScale::Auto`` (the default) picks per rule what the
  reconstruction study measured best (:cpp:func:`declib::resolved_epsilon_scale`):
  the fixed epsilon for the Z weights of orders 5 and 7, WENO-CU6, TENO and
  the adaptive-order family, also on directional and sector candidates
  (they keep their order at critical points with it and stop overshooting);
  the domain mean for the Jiang–Shu and Z+ weights and order 3 (which drop
  an order at critical points with the fixed one) and for the
  multi-resolution weights of block stencils (where the fixed one clips
  extrema). The presets ``WENO3`` and ``WENO5`` always take the domain mean
  and Jiang and Shu's weights. See `Defaults`_.

On uniform cells the face values, linear weights and indicators are the
literal tables of the presets. On the irregular cells next to the walls of
the dual-uniform and shifted layouts they come from the cell lengths
(:cpp:enum:`declib::stag::AxisLayout`) and are computed once per axis and
cell index when the operator is built, then read from a small device table.
Stencils that would need a cell beyond the data fall back as the presets
do (order 7 to 5 to 3 to upwind). Face bounds, mixing ratios, smooth
upwind switches, velocity orders and inflow data apply to the family as to
the presets, and the frozen linearization holds the weights fixed. The
topology needs a ``stencil_width`` of :math:`r`. The family runs on pencil
stencils (``ExtrusionStencil::Pencil``) and throws ``TypeError`` with block
stencils.

On Henrick, Aslam and Powers' :math:`\sin(\pi x - \sin(\pi x)/\pi)`,
whose critical points have a vanishing first derivative, the face values of
order 3 and 5 converge at rates 3.0 and 5.0 with every rule and the
domain-mean epsilon; with a fixed :math:`\epsilon = 10^{-40}` WENO5-Z keeps
5.0, WENO5-Z+ drops to about 4.1 and WENO3-Z to 2.0. Measured in 1D
(``tools/studies/extrusion-reconstructions/``, ``FINDINGS.md`` section 2;
200 cells, Jiang–Shu combination after one period, SSP-RK3 at CFL 0.4;
the mapped weights, also measured there, were removed, see
`Removed reconstructions`_):

.. list-table::
   :header-rows: 1
   :widths: 30 14 18 20 18

   * - Scheme
     - Critical-point error, 320 cells
     - Dissipation-free up to :math:`kh`
     - Jiang–Shu L1 error
     - Overshoot
   * - WENO5 (Jiang–Shu)
     - 1.6e-9
     - 0.69
     - 2.9e-2
     - 2.7 %
   * - WENO5-Z
     - 4.8e-10
     - 0.88
     - 2.6e-2
     - 4.4 %
   * - WENO5-Z+
     - 4.8e-10
     - 0.88
     - 2.6e-2
     - 4.0 %
   * - WENO5-Z, fixed :math:`\epsilon`
     - 4.8e-10
     - 0.88
     - 2.6e-2
     - 0.02 %
   * - WENO5-Z+, fixed :math:`\epsilon`
     - 1.6e-9
     - 1.08
     - 2.4e-2
     - 0.02 %
   * - WENO3 (Jiang–Shu)
     - 4.8e-6
     - 0.39
     - 6.9e-2
     - 1.8 %
   * - WENO3-Z
     - 1.7e-6
     - 0.49
     - 5.4e-2
     - 3.9 %

("Dissipation-free up to" is the largest :math:`kh` with
:math:`-\mathrm{Im}\,\varphi' < 0.01` in the approximate dispersion
relation on 64 cells.)

.. code-block:: cpp

   // Fifth-order WENO with Jiang-Shu weights through the family.
   auto s = ExtrusionScheme::weno(5, WenoWeights::JiangShu);
   // The same through the options (Jiang-Shu takes the domain-mean epsilon).
   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::WENO;
   o.recon.order = 5;
   o.recon.weights = WenoWeights::JiangShu;
   auto t = ExtrusionScheme::create(o); // t->name() == "extrusion-weno5-jiang-shu"
   // The family default: WENO5-Z with the papers' fixed epsilon.
   o.recon.weights = WenoWeights::Z;
   auto z = ExtrusionScheme::create(o); // z->name() == "extrusion-weno5-z"
   // WENO5-Z with the domain-mean epsilon instead.
   o.recon.epsilon_scale = EpsilonScale::DomainMean;
   auto d = ExtrusionScheme::create(o); // d->name() == "extrusion-weno5-z-dm"

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.WENO,
                          recon=dl.ReconstructionOptions(5, dl.WenoWeights.JIANG_SHU))
   assert s.name == "extrusion-weno5-jiang-shu" and s.stencil_width == 3
   z = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(5))
   assert z.name == "extrusion-weno5-z"  # the default: Z weights, fixed epsilon

TENO and WENO-CU6
~~~~~~~~~~~~~~~~~

Both reconstruct from candidate stencils of three to five cells around
the upwind cell, offsets counted downwind from it (0 is the upwind cell):

.. list-table::
   :header-rows: 1
   :widths: 18 46 36

   * - Scheme
     - Candidates
     - Linear weights :math:`d_k`
   * - TENO5
     - [-2, 0], [-1, 1], [0, 2]
     - 1/10, 3/5, 3/10
   * - TENO6
     - TENO5's and [0, 3]
     - 1/20, 9/20, 3/10, 1/5
   * - TENO8
     - TENO6's, [-3, 0] and [0, 4]
     - 2/35, 3/7, 9/35, 6/35, 1/70, 1/14
   * - WENO-CU6
     - [-2, 0], [-1, 1], [0, 2], [1, 3]
     - 1/20, 9/20, 9/20, 1/20

The :math:`d_k` combine the candidates' face values into the face value of
the polynomial on the whole stencil (orders 5, 6 and 8; the order-6 and
order-8 stencils are central or central-biased; TENO7 was removed, see
`Removed reconstructions`_). The smoothness indicators
are those of the family. TENO measures each candidate with

.. math::

   \gamma_k = \Bigl(C + \frac{\tau}{\beta_k + \epsilon_b}\Bigr)^q, \qquad
   \chi_k = \gamma_k / \textstyle\sum_j \gamma_j,

:math:`C = 1`, :math:`q = 6` (``gamma_constant``, ``gamma_power``),
:math:`\tau = |\beta_0 - \beta_2|` at order 5 and
:math:`\tau = |\beta_{\rm big} - (\beta_0 + \beta_2 + 4 \beta_1)/6|` at
orders 6 and 8,
with :math:`\beta_{\rm big}` the indicator of the whole stencil, and
switches each candidate with a cutoff :math:`C_T` (``teno_cutoff``; default
:math:`10^{-5}`, :math:`10^{-7}`, :math:`10^{-8}` at orders
5, 6, 8):

- ``TenoCutoff::Sharp``: :math:`\delta_k = 0` if :math:`\chi_k < C_T`,
  else 1 (Fu, Hu and Adams 2016);
- ``TenoCutoff::Smooth``: :math:`\delta_k = 1 / (1 + (C_T / \chi_k)^s)`,
  :math:`s` = ``teno_steepness`` (default 4), differentiable in the form;
- ``adaptive_cutoff``: :math:`C_T = 10^{-\lfloor 10.5 - 3.5 (1 - g(m)) \rfloor}`
  from the local smoothness :math:`m` of the Ren et al. sensor over the
  neighbouring cells, :math:`g(m) = (1 - m)^4 (1 + 4m)` (TENO-A, Fu et al.
  2018);

and :math:`\omega_k = d_k \delta_k / \sum_j d_j \delta_j`. WENO-CU6
(``WenoWeights::CentralUpwind``, order 6; Hu, Wang and Adams 2010) uses
:math:`\alpha_k = d_k (C + \tau / (\beta_k + \epsilon_b))^q` with
:math:`C = 20`, :math:`q = 1` and the downwind candidate's indicator
replaced by :math:`\beta_{\rm big}`. ``ExtrusionScheme::teno(order,
cutoff)`` builds the TENO schemes.

Where the whole stencil is not available (next to a wall, or on the
irregular cells of the dual-uniform and shifted layouts) they fall back to
the family with Jiang–Shu weights of order 5 (order 7 for TENO8). The
topology needs a ``stencil_width`` of 3 (4 for TENO8). Face bounds, mixing
ratios, upwind switches, velocity orders and inflow data apply as to the
family, and the frozen linearization holds the weights :math:`\omega_k`
fixed.

The domain-mean :math:`\epsilon_b` is too large for these schemes: next
to a discontinuity it lets the sensor take the central candidates, and a
step overshoots by 6 to 12 %. ``EpsilonScale::Auto`` (the default) gives
them ``EpsilonScale::Fixed``; a tiny ``weno_epsilon`` with the domain mean
(:math:`10^{-30}` times the domain mean gives the same numbers as
:math:`10^{-40}`) stays scale invariant. The adaptive cutoff's sensor takes
the papers' unscaled :math:`\xi^2` with the fixed epsilon, so TENO-A is
scale invariant only with the domain mean. Measured in 1D
(``FINDINGS.md`` section 3; columns as in the table above, Jiang–Shu
combination with :math:`\epsilon = 10^{-40}`, after 1 and 10 periods):

.. list-table::
   :header-rows: 1
   :widths: 18 16 16 17 17 16

   * - Scheme
     - Critical-point error, 320 cells
     - Dissipation-free up to :math:`kh`
     - L1, 1 period
     - L1, 10 periods
     - Overshoot, 10 periods
   * - TENO5
     - 4.8e-10
     - 0.88
     - 2.3e-2
     - 4.0e-2
     - 4.0 %
   * - TENO6
     - 8.6e-12
     - 1.77
     - 1.9e-2
     - 3.0e-2
     - 0.08 %
   * - TENO8
     - 1.5e-12 (160 cells)
     - 1.67
     - 1.5e-2
     - 2.8e-2
     - 0.6 %
   * - WENO-CU6
     - 8.6e-12
     - 1.37
     - 1.9e-2
     - 3.1e-2
     - 0.7 %
   * - WENO5-Z
     - 4.8e-10
     - 0.88
     - 2.6e-2
     - 4.4e-2
     - 1.6 %

Every cutoff variant keeps the full order at critical points; sharp and
smooth cutoffs, the steepness and the adaptive cutoff change the errors
by less than 1 %. With velocity order 6 the periodic rates are 5 (TENO5),
6 (TENO6, WENO-CU6) and 6 to 7.7 (TENO8) in 1D to 3D for every degree.

.. code-block:: cpp

   // TENO6 with the sharp cutoff (and the fixed epsilon, its default).
   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::TENO;
   o.recon.order = 6;
   auto t = ExtrusionScheme::create(o); // t->name() == "extrusion-teno6"
   // WENO-CU6 through the family.
   auto c = ExtrusionScheme::weno(6, WenoWeights::CentralUpwind); // "extrusion-weno6-central-upwind"
   // TENO5 with the smooth cutoff.
   auto s = ExtrusionScheme::teno(5, TenoCutoff::Smooth);          // "extrusion-teno5-smooth"

.. code-block:: python

   t = dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=dl.ReconstructionOptions(6))
   assert t.name == "extrusion-teno6" and t.stencil_width == 3
   c = dl.ExtrusionScheme(dl.Reconstruction.WENO,
                          recon=dl.ReconstructionOptions(6, dl.WenoWeights.CENTRAL_UPWIND))
   assert c.name == "extrusion-weno6-central-upwind"

Adaptive order
~~~~~~~~~~~~~~

``Reconstruction::AdaptiveOrder`` (order 5, ``ReconstructionOptions::adaptive``
picks the scheme) reconstructs from the polynomial :math:`P_0` on the big
stencil [-2, 2] and smaller candidates :math:`P_k` with positive linear
weights :math:`\gamma_k` that sum to one, recombined as

.. math::

   \hat\alpha = \frac{\omega_0}{\gamma_0}\Bigl(P_0 - \sum_{k \ge 1} \gamma_k P_k\Bigr)
               + \sum_{k \ge 1} \omega_k P_k,

which is :math:`P_0` when :math:`\omega = \gamma` and falls back to the
small candidates when :math:`\omega_0 \to 0`. The weights are
:math:`\omega_k = \alpha_k / \sum_j \alpha_j` with :math:`\epsilon_b` as for
the family:

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - ``AdaptiveOrderScheme``
     - Candidates, :math:`\gamma`
     - :math:`\alpha_k`
   * - ``WenoAO``
     - [-2, 2]; [-2, 0], [-1, 1], [0, 2];
       :math:`\gamma_0 = \gamma_{Hi}`, the central parabola
       :math:`(1 - \gamma_{Hi})\gamma_{Lo}`, the outer ones half the rest;
       :math:`\gamma_{Hi} = \gamma_{Lo} = 0.85`
     - :math:`\gamma_k (1 + (\tau / (\beta_k + \epsilon_b))^2)`,
       :math:`\tau` the mean of :math:`|\beta_0 - \beta_k|` (Balsara, Garain
       and Shu 2016)
   * - ``CentralWenoZ``
     - the same, :math:`\gamma_{Hi} = 0.75`, :math:`\gamma_{Lo} = 0.5`
       (parabolas 1:2:1)
     - :math:`\gamma_k (1 + (\tau / (\beta_k + \epsilon_b))^p)`,
       :math:`\tau = |\beta_{[-2,0]} - \beta_{[0,2]}|`, :math:`p` =
       ``z_power`` (Cravero, Puppo, Semplice and Visconti 2017)

``linear_weight_high`` and ``linear_weight_low`` replace
:math:`\gamma_{Hi}` and :math:`\gamma_{Lo}`. The indicators are those of
the family, summed over all derivatives of each polynomial. The family
takes the fixed epsilon by default (``EpsilonScale::Auto``); WENO-ZQ and
the one-dimensional multi-resolution WENO were removed (`Removed
reconstructions`_). On the irregular cells of the
dual-uniform and shifted layouts the polynomials and indicators come from
the cell lengths, as for the family; where a cell of [-2, 2] is missing
(next to a wall) they fall back to the family with Jiang–Shu weights of
order 5. The stencil width is 3. ``ExtrusionScheme::adaptive_order(scheme, epsilon,
velocity_order)`` builds them.

WENO7 (``Reconstruction::WENO`` with ``order = 7``, every weight rule)
needs a ``stencil_width`` of 4. Measured in 1D (``FINDINGS.md`` section 4;
columns as in the TENO table, Jiang–Shu combination after 1 and 10
periods; WENO-ZQ, MR-WENO and TENO7, measured there too, were removed):

.. list-table::
   :header-rows: 1
   :widths: 22 16 16 15 15 16

   * - Scheme
     - Critical-point error, 320 cells
     - Dissipation-free up to :math:`kh`
     - L1, 1 period
     - L1, 10 periods
     - Overshoot, 10 periods
   * - WENO-AO, :math:`\epsilon = 10^{-40}`
     - 4.8e-10
     - 0.88
     - 2.3e-2
     - 4.1e-2
     - 3.5 %
   * - CWENO-Z, :math:`\epsilon = 10^{-40}`
     - 4.8e-10
     - 0.88
     - 2.5e-2
     - 4.7e-2
     - none
   * - WENO7-Z, :math:`\epsilon = 10^{-40}`
     - 2.5e-13
     - 1.18
     - 1.9e-2
     - 3.1e-2
     - none
   * - WENO5-Z, :math:`\epsilon = 10^{-40}`
     - 4.8e-10
     - 0.88
     - 2.6e-2
     - 4.4e-2
     - 1.6 %

With the domain-mean epsilon all of them overshoot by 4 to 7 %. On smooth
periodic data with velocity order 6 the adaptive-order schemes converge at
5 and WENO7 at 6 in 1D (the sixth-order product caps it) and
6.5 to 7.9 in 2D and 3D; with a constant velocity WENO7 gives 7. Next to
walls WENO7 gives :math:`i_X` 3.9 and :math:`L_X` 2.9 against WENO5's 3
and 2 (1D, 128 to 512 cells).

.. code-block:: cpp

   // WENO-AO(5,3) (with the fixed epsilon, its default).
   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::AdaptiveOrder;
   o.recon.adaptive = AdaptiveOrderScheme::WenoAO;
   auto a = ExtrusionScheme::create(o); // a->name() == "extrusion-weno-ao5"
   // CWENO-Z through the factory.
   auto c = ExtrusionScheme::adaptive_order(AdaptiveOrderScheme::CentralWenoZ); // "extrusion-cweno-z5"
   // WENO7-Z.
   auto z = ExtrusionScheme::weno(7, WenoWeights::Z); // "extrusion-weno7-z", stencil width 4

.. code-block:: python

   a = dl.ExtrusionScheme(dl.Reconstruction.ADAPTIVE_ORDER,
                          recon=dl.ReconstructionOptions(5, adaptive=dl.AdaptiveOrderScheme.WENO_AO))
   assert a.name == "extrusion-weno-ao5" and a.stencil_width == 3
   z = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(7, dl.WenoWeights.Z))
   assert z.name == "extrusion-weno7-z" and z.stencil_width == 4

Limiters
~~~~~~~~

Three limited reconstructions, all on pencils, and a clip for the
families. Their face values are built from the densities :math:`a_j` of
the cells -2 to 2 of the upwind side (offsets counted downwind from the
upwind cell) by selections (minmod, median, min, max) and products with
frozen ratios, so each face value is a linear form in the densities whose
coefficients are the frozen weights: the linearization applied to the
form gives the operator, as for the WENO weights.

- ``Reconstruction::Limited``: the TVD (MUSCL) limited linear
  reconstruction :math:`\hat\alpha = a_0 + (x_f - x_0)\, s` with
  :math:`s` the limited slope of the one-sided slopes
  :math:`s_\pm` (centres from the cell extents on irregular cells), chosen
  by ``ReconstructionOptions::limiter``:

  .. list-table::
     :header-rows: 1
     :widths: 26 74

     * - ``SlopeLimiter``
       - :math:`s`
     * - ``MonotonizedCentral`` (default)
       - :math:`\operatorname{minmod}(2 s_-, (s_- + s_+)/2, 2 s_+)`
     * - ``Koren``
       - :math:`\operatorname{minmod}(2 s_+, (s_- + 2 s_+)/3, 2 s_-)`
         (the third-order upwind-biased slope where it is allowed)
     * - ``Superbee``
       - the larger in magnitude of :math:`\operatorname{minmod}(2 s_-, s_+)`
         and :math:`\operatorname{minmod}(s_-, 2 s_+)`

  (minmod is the smallest in magnitude of its arguments if they share a
  sign, else 0; the minmod and van Leer limiters were removed, see
  `Removed reconstructions`_.) Second order, exact for lines on every layout; next to a wall that
  leaves one neighbour the slope is the one-sided slope towards the
  other. Stencil width 2. ``ExtrusionScheme::limited(limiter,
  velocity_order)`` builds it.
  On ``ExtrusionStencil::Block`` the limited linear reconstruction is
  multi-dimensional, with the gradient limiters of
  ``ReconstructionOptions::block_limiter`` (see :ref:`limited linear blocks <limited-blocks>`).
- ``Reconstruction::MP5`` (Suresh and Huynh 1997): the upwind quintic
  :math:`(2a_{-2} - 13a_{-1} + 47a_0 + 27a_1 - 3a_2)/60`, kept if it lies
  between :math:`a_0` and :math:`a_0 + \operatorname{minmod}(a_1 - a_0,
  \alpha (a_0 - a_{-1}))`, else clipped into the interval built from the
  curvatures :math:`d_j = a_{j-1} - 2a_j + a_{j+1}`, which keeps smooth
  extrema; :math:`\alpha` = ``ReconstructionOptions::mp_alpha`` (4).
  ``ExtrusionScheme::mp5(alpha, velocity_order)``.
- ``Reconstruction::PPM``: the edge value of the piecewise parabolic method
  with the extremum-preserving limiter of Colella and Sekora (2008), in
  the form of McCorquodale and Colella (2011) with :math:`C = 1.25`:
  fourth-order interface values limited where they leave the range of
  their neighbours, then the parabola of the upwind cell scaled at local
  extrema by the ratio of the limited to its own second difference, and
  kept monotone elsewhere. ``ExtrusionScheme::ppm(velocity_order)``.
- ``ReconstructionOptions::monotonicity_preserving`` (MP-WENO, Balsara and
  Shu 2000): after any rule of ``WENO``, ``TENO`` or ``AdaptiveOrder``, the
  face value is clipped into the MP5 interval; it keeps the rule's value
  where it lies inside. The stencil width is at least 3.

MP5, PPM and the clip need the five cells -2..2 on uniform cells; next to
walls and on irregular cells MP5 and PPM fall back to ``WENO5`` over the
usable substencils (and keep its orders there), and the clip leaves the
family's value. ``FaceBound`` and ``MixingRatio`` (`Bound-preserving
limiters`_) apply after every one of them. Measured (``FINDINGS.md``
section 5; 1D Jiang–Shu combination at 200 cells and CFL 0.4, and the 2D
solid-body rotation of LeVeque's slotted cylinder, cone and hump at 100 x
100 cells for one revolution):

.. list-table::
   :header-rows: 1
   :widths: 24 14 15 15 16 16

   * - Scheme
     - Order (smooth, periodic)
     - L1, 10 periods
     - Overshoot, 10 periods
     - 2D L1
     - 2D range
   * - Limited, MC
     - 2
     - 1.5e-1
     - none
     - 0.28
     - [0, 0.99]
   * - Limited, Koren
     - 2
     - 1.0e-1
     - none
     - 0.25
     - [0, 0.99]
   * - Limited, superbee
     - 2
     - 4.0e-2
     - none
     - 0.145
     - [0, 1.000]
   * - MP5
     - 5
     - 3.7e-2
     - 0.02 %
     - 0.116
     - [-0.006, 1.07]
   * - PPM
     - 4
     - 5.5e-2
     - none
     - 0.154
     - [-0.006, 0.995]
   * - WENO5-Z, domain-mean :math:`\epsilon`, with the MP clip
     - 5
     - 3.7e-2
     - 0.02 %
     - 0.132
     - [-0.008, 1.04]
   * - TENO6 with the MP clip, :math:`\epsilon = 10^{-40}`
     - 6
     - 3.0e-2
     - 0.1 %
     - 0.097
     - [-0.11, 1.08]
   * - WENO5 (Jiang–Shu), for comparison
     - 5
     - 5.4e-2
     - 3.7 %
     - 0.177
     - [-0.011, 1.03]

The TVD limiters are second order in the 2-norm; in the max norm the
cells where they clip the slope near extrema move with the grid, so their
rates scatter, and :math:`L_X` drops towards first order there. Every
limiter treats the four-cell wave as a row of extrema and is as
dissipative as upwind at :math:`kh = \pi/2`; superbee is anti-dissipative
at long waves and steepens smooth profiles. The MP clip turns WENO5-Z or
WENO-AO with the domain-mean epsilon into nearly bounded schemes with a
lower error (the same numbers as MP5) and changes nothing after a fixed
tiny epsilon, whose values already lie in the interval. In 2D the pencils
are split by direction, so a face value inside its 1D interval no longer
bounds the update: MP5, PPM and the clipped schemes undershoot by up to
1 % (TENO6 by 11 %), and ``FaceBound::Positive`` removes that at a small
cost. A density carried by another (``MixingRatio``) is bounded only with
the mixing ratio, the TVD limiters included. For 0-forms
(:math:`L_X f = i_X\, df`) the limiters act on :math:`df` and do not bound
:math:`f`; ``FaceBound::Monotone`` and ``FaceBound::SmoothExtrema`` do
(`Bound-preserving limiters`_).

.. code-block:: cpp

   auto tvd = ExtrusionScheme::limited(SlopeLimiter::Superbee); // "extrusion-limited-superbee", width 2
   auto mp5 = ExtrusionScheme::mp5();                           // "extrusion-mp5", width 3
   auto ppm = ExtrusionScheme::ppm();                           // "extrusion-ppm"
   // WENO5-Z on the domain-mean epsilon with the MP clip, positivity on top.
   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::WENO;
   o.recon.order = 5;
   o.recon.weights = WenoWeights::Z;
   o.recon.epsilon_scale = EpsilonScale::DomainMean;
   o.recon.monotonicity_preserving = true;
   o.bound = FaceBound::Positive;
   auto s = ExtrusionScheme::create(o); // "extrusion-weno5-z-mp-dm-positive"

.. code-block:: python

   tvd = dl.ExtrusionScheme(dl.Reconstruction.LIMITED,
                            recon=dl.ReconstructionOptions(limiter=dl.SlopeLimiter.SUPERBEE))
   assert tvd.name == "extrusion-limited-superbee" and tvd.stencil_width == 2
   s = dl.ExtrusionScheme(dl.Reconstruction.WENO, bound=dl.FaceBound.POSITIVE,
                          recon=dl.ReconstructionOptions(5, dl.WenoWeights.Z, monotonicity_preserving=True,
                                                         epsilon_scale=dl.EpsilonScale.DOMAIN_MEAN))
   assert s.name == "extrusion-weno5-z-mp-dm-positive"

Boundary variation diminishing (THINC-BVD)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ReconstructionOptions::bvd`` (Sun, Inaba and Xiao 2016; Deng, Shimizu
and Xiao 2018) adds a second candidate after the rule of ``WENO`` (orders
3, 5 and 6), ``TENO`` (orders 5 and 6), ``AdaptiveOrder``, ``Limited``,
``MP5`` or ``PPM``: the THINC (hyperbolic tangent) reconstruction. Where
the cells :math:`a_{-1}, a_0, a_1` around the upwind cell are strictly
monotone, THINC fits

.. math::

   q(x) = q_{\min} + \frac{\Delta q}{2}\left(1 + \theta \tanh\big(\beta (x - x_d)\big)\right),
   \qquad x \in [0, 1] \text{ across the cell},

with :math:`q_{\min} = \min(a_{-1}, a_1)`, :math:`\Delta q = |a_1 - a_{-1}|`,
:math:`\theta = \operatorname{sign}(a_1 - a_{-1})`, :math:`\beta` =
``ReconstructionOptions::thinc_beta`` (1.6) and the jump position
:math:`x_d` set by the cell average :math:`a_0`; elsewhere it gives
:math:`a_0`. Its face value is a convex combination :math:`(1 - r)\,
q_{\min} + r\, q_{\max}` of the two neighbours. Each cell then takes the
candidate with the smaller total boundary variation

.. math::

   \mathrm{TBV}_i = |q^L_{i-1/2} - q^R_{i-1/2}| + |q^L_{i+1/2} - q^R_{i+1/2}|,

with the face values of the cell and of both neighbours from the same
candidate. The selection and :math:`r` are frozen in the linearization,
so the linearization applied to the form gives the operator. The
neighbours' face values read three cells either side of the upwind cell:
the stencil width is at least 4, the rules that read three cells upwind
(WENO7, TENO8) throw ``Error``, and BVD runs where the cells -3..3
are uniform and inside the domain; next to walls and on irregular cells
the rule's value stands. Pencil stencils only (``TypeError`` otherwise).
``FaceBound``, ``MixingRatio`` and the MP clip of the family apply as
before (the clip before the selection, the bounds after it).

Where the rule is exact its boundary variation is zero, so THINC is never
picked on lines, and on resolved smooth data the rule wins: BVD keeps the
order of its base on every layout (``FINDINGS.md`` section 6). Measured
(1D Jiang–Shu combination at 200 cells and CFL 0.4; 2D solid-body rotation
of LeVeque's slotted cylinder, cone and hump at 100 x 100 cells):

.. list-table::
   :header-rows: 1
   :widths: 30 16 16 18 20

   * - Base (L1 without -> with BVD)
     - 1 period
     - 10 periods
     - 2D rotation
     - 2D range with BVD
   * - WENO3-Z
     - 5.4e-2 -> 2.8e-2
     - 1.1e-1 -> 4.9e-2
     - 0.31 -> 0.101
     - [-0.001, 1.000]
   * - WENO5-Z, :math:`\epsilon = 10^{-40}`
     - 2.6e-2 -> 1.6e-2
     - 4.4e-2 -> 2.7e-2
     - 0.152 -> 0.097
     - [-0.0007, 1.06]
   * - TENO6, :math:`\epsilon = 10^{-40}`
     - 1.9e-2 -> 1.8e-2
     - 3.0e-2 -> 3.0e-2
     - 0.104 -> 0.100
     - [-0.14, 1.16]
   * - Limited, MC
     - 5.5e-2 -> 3.8e-2
     - 1.5e-1 -> 7.3e-2
     - 0.28 -> 0.122
     - [0, 1.000]
   * - Limited, superbee
     - 2.7e-2 -> 2.9e-2
     - 4.0e-2 -> 4.1e-2
     - 0.145 -> 0.105
     - [0, 1.000]
   * - MP5
     - 2.2e-2 -> 1.5e-2
     - 3.7e-2 -> 2.3e-2
     - 0.116 -> 0.114
     - [-0.0002, 1.04]
   * - PPM
     - 2.7e-2 -> 2.6e-2
     - 5.5e-2 -> 4.9e-2
     - 0.154 -> 0.146
     - [-0.005, 1.006]

BVD helps most where the base smears a discontinuity over several cells
(WENO3-Z, WENO5-Z, MC, MP5); TENO6, WENO-CU6 and PPM already keep it
within about two cells and change little at :math:`\beta = 1.6`. The
gains depend on :math:`\beta` in a sharply non-monotone way (on the
Jiang–Shu square wave, TENO6 gains 40 % at :math:`\beta = 2` and nothing
at 1.8 or 2.2; MP5 gains at 1.4–1.6 only), and :math:`\beta = 2` gives
18 % undershoots in 2D, so the default stays at 1.6. BVD does not cure a
base that oscillates: after the domain-mean epsilon the THINC face values
amplify the small wiggles a rule of order 5 or 6 leaves next to
discontinuities (WENO5 with Jiang–Shu weights overshoots by 52 % after
ten periods, against 3.5 % without BVD), so ``ExtrusionScheme::create``
throws ``Error`` for BVD after such a rule on the domain-mean epsilon
unless the MP clip runs first. Use the fixed epsilon (the default of the
Z weights, TENO and WENO-CU6), the MP clip, or a limited reconstruction.
Order 3 takes the domain mean and stays bounded with BVD (WENO3-Z above). On under-resolved smooth data (3D grids of 8–16 cells per
wavelength) THINC can win the selection and raise the error of WENO3-Z
2.5 times. With the TVD limiters the selection keeps the range to
round-off.

.. code-block:: cpp

   // WENO5-Z (fixed epsilon, its default) and THINC-BVD.
   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::WENO;
   o.recon.order = 5;
   o.recon.weights = WenoWeights::Z;
   o.recon.bvd = true;
   auto s = ExtrusionScheme::create(o); // "extrusion-weno5-z-bvd", width 4
   auto m = ExtrusionScheme::mp5()->options();
   m.recon.bvd = true;                  // "extrusion-mp5-bvd"

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(5, dl.WenoWeights.Z, bvd=True))
   assert s.name == "extrusion-weno5-z-bvd" and s.stencil_width == 4
   m = dl.ExtrusionScheme(dl.Reconstruction.MP5, recon=dl.ReconstructionOptions(bvd=True))
   assert m.name == "extrusion-mp5-bvd"

Vector fields
~~~~~~~~~~~~~

The vector field :math:`X` is one of two kinds of discrete form
(:cpp:enum:`declib::VectorRepresentation`), and the interior product picks
the kind from the type of the space that holds it
(:cpp:func:`declib::representation_of`):

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - Representation
     - Form
     - :math:`u^b` read from
   * - ``Flux``
     - twisted scalar :math:`(n-1)`-form :math:`i_X \mathrm{vol}`
     - the cell normal to :math:`b`, divided by its measure
   * - ``Vector``
     - straight 0-form with values in the tangent bundle (or a trivial
       bundle of rank :math:`n`)
     - component :math:`b` at a vertex

Both work on either grid mapping. Any other type, such as a straight
:math:`(n-1)`-form, a 1-form in 3D or a twisted vector 0-form, throws
:cpp:class:`declib::TypeError`. Build the velocity with
:cpp:func:`declib::FormSpace::from_vector_field`, which stores the normal
components as fluxes (see :ref:`vector-fields-on-cells`):

.. code-block:: cpp

   auto XS = M->space(1, Orientation::Twisted);                      // 2D fluxes
   Form X  = XS->from_vector_field(u, FieldKind::NMinusOneForm);
   auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5));

.. code-block:: python

   X = M.space(1, dl.Orientation.TWISTED).from_vector_field(u, dl.FieldKind.N_MINUS_ONE_FORM)
   ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5))
   assert ip.representation == dl.VectorRepresentation.FLUX

Velocity order
~~~~~~~~~~~~~~

:math:`u^b` is interpolated to :math:`\sigma` with centered, linear,
tensor-product stencils of order 2, 4 or 6 (``velocity_order``). Each 1D
factor is exact for polynomials of degree below the order. It maps point
values or cell averages, as the representation stores them, to the point
value along :math:`b` and along the axes :math:`\sigma` does not span, and
to the average along the axes it does. Above order 2 the average over
:math:`\sigma` of the product :math:`u^b \hat\alpha_b` is also taken to
fourth order (order 4, and order 6 on block stencils):

.. math::

   \langle u \hat\alpha \rangle_\sigma = \langle u \rangle \langle \hat\alpha \rangle
       + \sum_{c \in \sigma} \frac{h_c^2}{12}\, \partial_c \langle u \rangle\,
       \partial_c \langle \hat\alpha \rangle + O(h^4),

with the derivatives taken as central differences over the neighbouring
targets. With order 6 on pencil stencils the product is sixth order: in
index units (:math:`h_c = 1`)

.. math::

   \langle u \hat\alpha \rangle_\sigma = \langle u \rangle \langle \hat\alpha \rangle
       + \sum_{c \in \sigma} \Bigl[ \frac{u_c \hat\alpha_c}{12}
       + \frac{u_{cc} \hat\alpha_{cc} - u_c \hat\alpha_{ccc} - u_{ccc} \hat\alpha_c}{720} \Bigr]
       + \frac{u_{xy} \hat\alpha_{xy}}{144} + O(h^6),

with the subscripts derivatives of the averages and the last term summed
over the pairs of axes of :math:`\sigma`. The derivatives are central
differences over up to 13 targets (the face and two neighbours on each
side along each axis of :math:`\sigma`, plus the four diagonal ones), and
the velocity at the extra targets is interpolated to fourth order, which
keeps the stencil width. Where those targets are not all full uniform
cells (next to walls and on irregular cells) the product falls back to
fourth order. Schemes with a face bound (``FaceBound::Positive``) keep the
fourth-order product: near vacuum, clipping the sixth-order terms' part of
a mixing ratio's correction pushed the ratios leaving nearly empty cells
to the ends of the ratio interval and broke the cell bounds. Near a non-periodic boundary, stencils that would leave the full
cells fall back to lower orders. Every velocity order keeps the centered
scheme bilinear, so its adjoint stays exact and energy-conserving advection
still conserves energy. The scheme's ``stencil_width`` grows to 3
(order 4) or 4 (order 6).

Upwind switch
~~~~~~~~~~~~~

The upwind and WENO reconstructions are upwind-biased: they reconstruct
:math:`\hat\alpha_b` from the side :math:`u^b` comes from. By default the
side is picked by the sign of :math:`u^b`, which makes :math:`i_X \alpha` a
non-smooth function of :math:`X` where :math:`u^b` changes sign: its
one-sided derivatives there are the left and right reconstructions. A
smooth switch (``ExtrusionOptions::upwind_switch``,
:cpp:enum:`declib::UpwindSwitch`) blends the two,

.. math::

   \hat\alpha_b = \theta(u^b)\, \hat\alpha_b^{\,\mathrm{left}}
       + \bigl(1 - \theta(u^b)\bigr)\, \hat\alpha_b^{\,\mathrm{right}},

with :math:`\theta` the step :math:`\mathbf{1}(u > 0)` for ``Sign``,
:math:`\tfrac12 (1 + \tanh(u/\delta))` for ``Tanh`` and
:math:`\tfrac12 (1 + u / \sqrt{u^2 + \delta^2})` for ``Algebraic``.
:math:`\delta` (``switch_width``, positive) is an absolute velocity scale,
in the units of :math:`u^b`. Far from :math:`u^b = 0` compared with
:math:`\delta` both smooth switches pick one side (``Tanh`` to round-off
once :math:`|u| \gtrsim 20\delta`, ``Algebraic`` with algebraic tails).
Both one-sided reconstructions have the scheme's order, so a smooth switch
keeps it. The upwind reconstruction stays linear in the form (without limits
of its product correction, see `Bound-preserving limiters`_); WENO weights
are still taken per side. The centered reconstruction ignores the switch,
and on a non-periodic boundary the inflow or outflow choice still follows
the sign. The scheme name gets ``-tanh`` or ``-algebraic``.

With a smooth switch :math:`i_X \alpha` is differentiable in :math:`X`:
``approximate_jacobian_left(X, alpha)`` adds :math:`\theta'(u)` times the
difference of the two sides at every target of the product correction (the
fourth- and sixth-order velocity terms), on pencil stencils without a face
bound, reference state or mixing ratio, and is then the exact derivative
(``exact_jacobian_left``, see :doc:`differentiation`). It is matrix-free,
with a matrix-free transpose, and assembled on request.

Applied to :math:`X` this derivative is not :math:`i_X \alpha`: the
derivative of the switch adds a term where :math:`|u|` is below
:math:`\delta`. ``held_jacobian_left(X, alpha)`` leaves it out and is the
map :math:`w \mapsto E(X, \alpha; w, \alpha)` with the face values of
``apply()``, and ``LieDerivative::vector_field_jacobian(alpha,
SwitchDerivative::Held)`` (``hold_switch=True`` in Python) uses it.
Lie–Poisson brackets need this one: their transport then keeps the bounds
of a mixing ratio, and ``frozen_apply()`` is differentiable in the state.

.. code-block:: cpp

   ExtrusionOptions o;
   o.reconstruction = Reconstruction::WENO5;
   o.upwind_switch  = UpwindSwitch::Tanh;
   o.switch_width   = 0.05;               // velocity scale delta
   auto s = ExtrusionScheme::create(o);   // "extrusion-weno5-tanh"

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, upwind_switch=dl.UpwindSwitch.TANH, switch_width=0.05)

Bound-preserving limiters
~~~~~~~~~~~~~~~~~~~~~~~~~

WENO face values of a positive density can be negative, and a forward Euler
step of :math:`\partial_t \alpha + d\, i_X \alpha = 0` with them can leave a
cell with a negative density. Two limiters keep linear bounds of twisted
:math:`n`-forms (densities), and a third the range of a 0-form (`Local
bounds of a 0-form <local-bounds-of-a-0-form_>`_, below). All blend the face value with the upwind
density :math:`\alpha_u` (the cell the sign of :math:`u^b` picks, whatever
the upwind switch),

.. math::

   \hat\alpha_f \leftarrow \alpha_u + \theta_f\, (\hat\alpha_f - \alpha_u),
   \qquad \theta_f \in [0, 1],

with the largest :math:`\theta_f` that keeps the face value in a closed-form
interval. Since the flux is :math:`u_f |f|\, \hat\alpha_f`, this is algebraic
flux correction with the upwind flux as the low-order flux: the face's
antidiffusive flux is scaled by :math:`\theta_f`, with no time step in the
limiter. :math:`\theta_f` depends on the form the reconstruction reads,
like the WENO weights, and is frozen with them, so every linearization
(``linearization``, ``approximate_jacobian_left``,
``LieDerivative::vector_field_jacobian``) is a linear map with an exact
matrix-free adjoint; :math:`w \mapsto d\, i_w \alpha` with frozen weights is
what makes a Lie–Poisson bracket skew, and it stays so.

**Positivity** (``ExtrusionOptions::bound = FaceBound::Positive``,
:cpp:enum:`declib::FaceBound`): :math:`0 \le \hat\alpha_f \le \kappa\,
\alpha_u` with :math:`\kappa` = ``bound_kappa`` (default 2). What a cell
imports is not negative and what it exports is at most :math:`\kappa` times
its density, so a forward Euler step keeps nonnegative densities
nonnegative if :math:`\kappa\, \Delta t \sum_{f\ \text{out}} u_f^+ |f| \le
|c|` in every cell, and strong-stability-preserving Runge–Kutta methods
inherit the bound. The face values of the upwind reconstruction keep it by
themselves, so at velocity order 2 nothing is limited and the scheme stays
linear in the form. The product correction of the higher velocity orders
(below) does not keep it and is clipped, as for the other reconstructions:
with a ``FaceBound`` or a mixing ratio the upwind scheme is then nonlinear in
the form, with the derivatives of the active branch. The centered
reconstruction is not upwind-biased and throws ``TypeError``.

**Mixing ratio** (:cpp:struct:`declib::MixingRatio`, passed to
``InteriorProduct::create`` or as ``LieOptions::mixing_ratio``): a density
:math:`\alpha` carried by a density :math:`\rho` (the *carrier*, a form of
the same space held by reference) gets the face value
:math:`\hat\alpha_f = \hat\rho_f\, \hat\sigma_f`, with :math:`\hat\rho_f` the
carrier's face value (with its positivity limiter) and :math:`\hat\sigma_f`
the face ratio. That is sequential limiting: the target is
:math:`\hat\alpha` 's own reconstruction, blended toward the upwind cell by
the carrier's :math:`\theta_f` (so that :math:`\alpha = c\,\rho` gives
:math:`c\,\hat\rho_f`), and its ratio to :math:`\hat\rho_f` is clipped
toward the upwind ratio :math:`\sigma_i` into, for a face with upwind cell
:math:`i` and downwind cell :math:`j`,

.. math::

   \hat\sigma_f \in [m_j, M_j] \cap
   \bigl[\sigma_i - c\,(M_i - \sigma_i),\ \sigma_i + c\,(\sigma_i - m_i)\bigr],

an interval that contains :math:`\sigma_i`, with :math:`c` = ``ratio_band``
(default 1). Where nothing is clipped the face value is :math:`\alpha` 's
own reconstruction, at its full order (a reconstruction of the cell ratios
:math:`\alpha_k / \rho_k` would be second order only, since they differ
from averages of :math:`\sigma` by :math:`h^2 \rho' \sigma' / 12\rho`). So :math:`i_X \alpha = \hat\sigma\, i_X \rho` face by face: the
ratio is transported by the carrier's mass flux, a uniform ratio exactly,
and with positive densities forward Euler keeps
:math:`m_i \le \sigma_i' \le M_i` if :math:`(1 + c)\, \kappa\, \Delta t
\sum_{f\ \text{out}} u_f^+ |f| \le |c_i|`. The bounds
(``ExtrusionOptions::ratio_bounds``, :cpp:enum:`declib::RatioBounds`) are

- ``Local``: the smallest and largest :math:`\sigma` of the cell and its
  neighbours (within the global bounds), a local minimum and maximum
  principle; it clips smooth extrema of :math:`\sigma`;
- ``Global``: ``MixingRatio::lower`` and ``upper``; inactive on smooth data
  whose range lies inside them;
- ``Relaxed``: the local bounds widened by ``ratio_relaxation`` (default
  0.5) times the largest second difference
  :math:`|\sigma_{k-1} - 2\sigma_k + \sigma_{k+1}|` nearby, of order
  :math:`h^2` on smooth data, then cut to the global bounds: the local
  principle up to :math:`O(h^2)`, full order on smooth data, the global
  bounds everywhere. At a jump the second difference is the jump itself, so
  there only the global bounds hold;
- ``SmoothExtrema``: the local bounds, widened only at extrema that the grid
  resolves, then cut to the global bounds: full order on smooth data, and the
  strict local bounds at fronts. With the second differences
  :math:`d_k = \sigma_{k-1} - 2\sigma_k + \sigma_{k+1}` of the cell and its two
  neighbours along the axis (:math:`d_{\min}` and :math:`d_{\max}` their smallest
  and largest) and :math:`s` the smaller of the largest rise and the largest
  fall between neighbours among the five cells they read,

  .. math::

     m_i \to m_i - r \min\bigl(s,\ (2 d_{\min} - d_{\max})^+\bigr), \qquad
     M_i \to M_i + r \min\bigl(s,\ (d_{\min} - 2 d_{\max})^+\bigr),

  with :math:`r` = ``ratio_relaxation``. At a smooth extremum the widening is
  :math:`r` times the second difference. It is zero where the five values are
  monotone, and where one second difference is twice another: the curvature
  is not steady, which is what a grid shows of a feature narrower than 6 to 9
  cells. ``ratio_relaxation`` must be at least :math:`1/(3c)`; below that
  the band of an exported ratio clips the peak of a parabola. The bounds stay
  strict in a cell where one of the five values is missing (next to a wall
  without exterior values, next to a cell without carrier). The scheme has a
  stencil width of at least 3.

The neighbours of all but ``Global`` are chosen by
``ExtrusionOptions::ratio_neighbourhood``
(:cpp:enum:`declib::RatioNeighbourhood`):

- ``Star`` (the default): the cell and the :math:`2n` cells that share a
  face with it;
- ``Axis``: the cell and its two neighbours along the reconstruction axis;
- ``Block``: the :math:`3^n` cells around the cell that share a vertex with
  it, and the cell itself.

The guarantee and its time step are the same for every choice: after a forward
Euler step the ratio of a cell lies in the range of its neighbourhood (with
``Axis``, whose bounds differ from axis to axis, in that of ``Star``), widened
by the amount above with ``Relaxed`` and ``SmoothExtrema``. The
proof needs only that the face ratio lies in the interval above, whatever
cells :math:`m` and :math:`M` come from: what a cell imports lies in its
range, and what it exports leaves behind a ratio inside it
(:doc:`../theory/bound-preserving-limiting`). A larger
neighbourhood clips less and admits more. ``Axis`` is the strictest and
the most dissipative, and guarantees no more than ``Star``. In 1D the three are the same. ``Relaxed`` and
``SmoothExtrema`` take their second differences along the axis in each. With exterior values the cells
beyond an inflow boundary count as neighbours.

For compressible Euler in the variables :math:`(\rho, m, s)` the invariant
domain :math:`\rho > 0`, :math:`s \ge \sigma_{\min}\rho` is linear; with the
entropy density carried by the mass density it becomes positivity of
:math:`\rho` and :math:`\sigma \ge \sigma_{\min}`. For moisture or tracers
:math:`\sigma` is the mixing ratio. The carrier must be positive on the
cells the stencils read; cells where it is not are left out of the ratio
stencils. Twisted scalar :math:`n`-forms only (not hosted on the dual
complex of a grid with a non-periodic axis), with an upwind or WENO scheme.
The scheme name gets ``-positive``, ``-ratio-global``, ``-ratio-relaxed`` or
``-ratio-smooth``, and ``-ratio-axis`` or ``-ratio-block``.

**Local bounds of a density.** A density with no mass density to carry it
(the mass density itself, a tracer density in a divergence-free flow) is
bounded by its neighbours with the volume form as the carrier,
``MixingRatio::volume()``. The ratio is then the density
:math:`\sigma_c = \alpha_c / |c|`, the carrier's face value is 1 (nothing is
stored, reconstructed or bounded for it), and its flux is the flux :math:`F`
of :math:`X` itself. The lemma for the ratio reads, for a forward Euler step,

.. math::

   m_i \le \frac{\alpha_i'}{\mu_i'} \le M_i, \qquad
   \mu_i' = |c_i| - \Delta t\, (dF)_i, \qquad
   \text{if}\quad (1 + c)\, \Delta t \sum_{f\ \text{out}} u_f^+ |f| \le |c_i| .

The time step has no :math:`\kappa`: half the upwind CFL number with
:math:`c = 1`. Under a discretely divergence-free flux
:math:`\mu_i' = |c_i|` and the density itself keeps a local minimum and
maximum principle; in a compressive flow a density rightly grows beyond its
neighbours, and the bound says that nothing but the compression did it. A
uniform density under a divergence-free flux is steady for every
reconstruction. ``lower`` and ``upper`` add global bounds of
:math:`\alpha / \mu`; ``lower = 0`` keeps the density nonnegative, so no
``FaceBound`` is needed. On a mapped geometry the operator takes the path of
``ExtrusionOptions::geometric_carrier``: physical densities moved by the
physical flux. At velocity order 6 the product correction is that of order 4,
as with a face bound. Of the upwind reconstruction only that correction is
limited: its face values keep the bounds by themselves. With an offset
reference the deviation is reconstructed and the whole density bounded
(`Limiters with a reference`_).
Densities on the dual complex of a bounded grid: :ref:`Cells cut by walls
<bounds-in-cut-cells>`.

The bounds act inside the operator and need no time step, at the price of the
factor :math:`1 + c`; :cpp:class:`declib::LimitedFlux` (`Bounds inside a time
step`_) knows the time step and keeps bounds up to the full upwind CFL
number.

Measured (``tests/test_limiter.cpp``): advecting a density with a jump from
1 to :math:`10^{-10}` and a ratio in three pieces by a compressive velocity,
SSPRK3 at a quarter of the upwind CFL number keeps :math:`\rho \ge 0` and
:math:`0.2 \le \sigma \le 5` to round-off in 1D and 2D with every choice of
bounds, while plain WENO5 undershoots. On smooth data the ratio limiter with
``Global`` bounds outside the data's range, or ``Relaxed`` or
``SmoothExtrema`` bounds, changes nothing; ``Local`` bounds change
:math:`L_X \alpha` by about 1% at 80 cells.
``tests/test_volume_carrier.cpp`` takes random densities between 0.1 and 3 and
rough fluxes of both signs at the largest time step of the lemma, in 1D to 3D,
periodic and between walls with inflow data, on perturbed and terrain-following
grids: every Euler stage of SSPRK3 keeps the range of the neighbourhood to
round-off with each choice, for the volume form and for a stored carrier, on
pencils and blocks, and the unlimited schemes leave it.

.. _local-bounds-of-a-0-form:

**Local bounds of a 0-form.** A 0-form is transported by
:math:`L_X f = i_X\, df`, with no density to bound: the reconstruction acts on
the slopes :math:`g_e = (df)_e / |e|` of the edges. ``FaceBound::Monotone``
keeps the value :math:`\hat g_b` that the axis :math:`b` takes at a vertex
between 0 and :math:`\kappa\, g_u`, with :math:`g_u` the slope of the upwind
edge, whatever its sign. A forward Euler step is then

.. math::

   f_v' = f_v - \Delta t \sum_b |u^b|\, r_b\, \frac{f_v - f_{w_b}}{h_b},
   \qquad r_b \in [0, \kappa],

with :math:`w_b` the upwind neighbour along :math:`b`: a convex combination of
the value at the vertex and those of its upwind neighbours if

.. math::

   \kappa\, \Delta t \sum_b \frac{|u^b|}{h_b} \le 1 ,

so :math:`f` keeps a local minimum and maximum principle, for every velocity,
divergence-free or not, given as a flux or as a vector field, on either
complex, with pencils and blocks, and on mapped grids (:math:`u^b` and
:math:`h_b` in the grid's coordinates). :math:`d\, L_X f = L_X\, df` still
holds: both sides use the same interior product. ``Monotone`` is accepted on
every degree. On a density of one sign it is ``Positive``; elsewhere it keeps
the sign of the upwind value and bounds no range.

``Monotone`` clips smooth extrema of :math:`f`, and its order falls to that of
the strict bounds of a density. ``FaceBound::SmoothExtrema`` widens the
interval on both sides by :math:`\kappa w` at extrema that the grid resolves,
with the measure of ``RatioBounds::SmoothExtrema``: with :math:`d_{\min}` and
:math:`d_{\max}` the smallest and largest of the three differences between the
four edge slopes around the vertex along the axis (times :math:`h`, the second
differences of :math:`f`), and :math:`s` the smaller of the largest rise and
the largest fall of :math:`f` along those edges,

.. math::

   w = r \min\bigl(s,\ (2 d_{\min} - d_{\max})^+ + (d_{\min} - 2 d_{\max})^+\bigr)

in the units of the slopes, and :math:`r` = ``ratio_relaxation``, which must be
at least :math:`1/(2\kappa)` or the peak of a parabola is clipped all the same.
It has the order of the reconstruction on smooth data, and the bound of
``Monotone`` where the four slopes have one sign or their differences are not
steady, and where one of the four edges has no value. It needs the 1-forms of
:math:`L_X f` (or an interior product of 1-forms); other degrees, and a mixing
ratio, throw ``TypeError``. With a reference state see `Limiters with a
reference`_. The names get ``-monotone`` and ``-monotone-smooth``.

Next to a wall the inflow data count among the neighbours, and the edges they
sit on in the time step. On the dual complex of a bounded grid the edge between
a wall and the first vertex :math:`v_0` inside is cut by the wall. Where the velocity
leaves through the wall and enters :math:`v_0` from it (it changes sign in between),
that edge is upwind and its value on the wall is extrapolated from inside. With
a face bound its slope is kept between 0 and that from :math:`v_0` to the
next vertex :math:`v_1`,

.. math::

   \hat T = \min(\max(T, \min(0, D)), \max(0, D)), \qquad D = \pm (f_{v_0} - f_{v_1}),

so :math:`f_{v_0}` moves towards :math:`f_{v_1}` at most and stays in the range.
On mapped grids :math:`D` is taken along the coordinate line of the reference grid.
Without a face bound, for the plain upwind scheme too, the
extrapolated value is used as it is, and :math:`f` can leave its range at such a
vertex. (``LieOptions::rate_limiter``, below, bounds it there too.)

Measured (``tools/studies/local-bounds/FINDINGS.md``, section 3; WENO5 at
velocity order 2, 0-forms with the shapes of the table below on
:math:`100^2` vertices at CFL 0.3, the Jiang-Shu combination on 200):

.. list-table:: 0-forms: L1 errors, the range in the rotation (exact: 0 to 1), and the order on smooth data
   :header-rows: 1

   * - Bound
     - Rotation
     - Range
     - Deformation
     - Jiang-Shu
     - Order (L1, max)
   * - None
     - 0.264
     - -0.008 to 1.004
     - 0.284
     - 0.0353
     - 5.0, 5.0
   * - ``Monotone``
     - 0.358
     - 0 to 0.951
     - 0.376
     - 0.0509
     - 2.4, 1.6
   * - ``SmoothExtrema``
     - 0.310
     - 0 to 0.962
     - 0.335
     - 0.0374
     - 5.0, 5.0

On smooth data the errors of ``SmoothExtrema`` are those of the unlimited
scheme from 20 cells per wavelength on. One Euler stage left the strict range
of the neighbours by up to 0.03 in these runs, at extrema that look resolved;
``Monotone`` keeps it to round-off. Both cost at most 1.6 times the unlimited
scheme. Where a density is at hand, carrying :math:`f` as a mixing ratio is
more accurate for shapes with jumps, with or without a bound.

.. code-block:: cpp

   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::WENO5;
   o.bound          = FaceBound::SmoothExtrema;      // or Monotone
   auto L = LieDerivative::create(X, V0, ExtrusionScheme::create(o)); // V0 straight or twisted 0-forms

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.SMOOTH_EXTREMA)
   L = dl.LieDerivative(X, V0, s)

*With the time step.* A 0-form has no fluxes to conserve, so nothing ties the axes together: the whole rate
:math:`R = L_X f` can be limited at each point by the range :math:`[m, M]` of *all* its neighbours.
:cpp:class:`declib::LimitedRate` does that for a step of the size :math:`\Delta t`,

.. math::

   \hat R = \theta R = \min\Bigl(\max\Bigl(R,\ -\frac{M - f}{\Delta t}\Bigr),\ \frac{f - m}{\Delta t}\Bigr),

so :math:`f - \Delta t\, \hat R` stays in :math:`[m, M]` for every scheme and every :math:`\Delta t`, and so does each stage of a
strong-stability-preserving Runge-Kutta method. Up to the full Courant number, :math:`\Delta t \sum_b |u^b| / h_b \le 1`, the
upwind rate is inside these bounds, so there is always room for a consistent one; with longer steps the values stay bounded
and the transport is wrong. ``LieOptions::rate_limiter`` and ``LieOptions::time_step`` put it into the Lie derivative:

.. code-block:: cpp

   LimitedRateOptions b;
   b.bounds = RatioBounds::SmoothExtrema;                     // default: RatioBounds::Local, the strict range
   const auto limiter = LimitedRate::create(V0, b);
   Form dt = limiter->steps()->form(std::array<Scalar, 1>{0.01});
   LieOptions o;
   o.rate_limiter = limiter;
   o.time_step = &dt;
   auto L = LieDerivative::create(X, V0, ExtrusionScheme::weno(5), o);

.. code-block:: python

   limiter = dl.LimitedRate(V0, bounds=dl.RatioBounds.SMOOTH_EXTREMA)
   L = dl.LieDerivative(X, V0, dl.ExtrusionScheme.weno(5), rate_limiter=limiter, time_step=0.01)
   L.time_step.fill(0.005)                                    # a new step
   rate = limiter(f, advection + reaction, dt)                # any other rate, on forms or in a graph

The options are those of the densities: the rule of the bounds (``RatioBounds``, with the widening of
``SmoothExtrema`` and ``Relaxed`` from the values of :math:`f` along each axis), the neighbourhood (``Star``, or ``Block`` with the points
across the corners) and bounds ``lower`` and ``upper`` of all values. Next to a wall that the flow enters through, the exterior value
beside a point counts as a neighbour. With a reference state the local bounds are those of the deviation, and the
reference moves as without a limiter; ``lower`` and ``upper`` bound :math:`f` itself. :math:`d\, L_X f` is then the derivative of the
limited rate: transport :math:`df` by it, not by a Lie derivative of 1-forms, to keep the two consistent.

The same runs as above, with WENO5 and no face bound:

.. list-table:: 0-forms with ``LieOptions::rate_limiter``
   :header-rows: 1

   * - Bounds
     - Rotation
     - Range
     - Deformation
     - Jiang-Shu
     - Order (L1, max)
   * - ``Local``, ``Star``
     - 0.283
     - 0 to 0.978
     - 0.312
     - 0.0500
     - 2.4, 1.6
   * - ``Local``, ``Block``
     - 0.274
     - 0 to 0.985
     - 0.303
     - 0.0500
     - 2.4, 1.6
   * - ``SmoothExtrema``, ``Star``
     - 0.271
     - -0.0003 to 0.986
     - 0.294
     - 0.0369
     - 5.0, 5.0

The strict bounds cost 7 to 10% of the L1 error of WENO5 in 2D (9% at 0.95 of the full Courant number of
the rotation) in place of the 32 to 35% of ``Monotone``, and less than
``FaceBound::SmoothExtrema``, which is no strict bound. In 1D, with one axis and one upwind neighbour, they gain little.
``FaceBound`` remains the choice without a time step: steady states, and implicit steps.

.. _choosing-local-bounds:

**Choosing the bounds.** WENO5 at velocity order 2, the volume form as the
carrier and no global bounds (``tools/studies/local-bounds/FINDINGS.md``):
LeVeque's slotted cylinder, cone and hump on :math:`100^2` cells after one
rotation, and in the time-reversing deformation, at CFL 0.4; the 1D
Jiang-Shu combination on 200 cells after one period; and
:math:`1 + \sin(2\pi x)/2` on 20 to 320 cells.

.. list-table:: L1 errors, the range in the rotation (exact: 0 to 1), and the order on smooth data
   :header-rows: 1

   * - Bounds and neighbourhood
     - Rotation
     - Range
     - Deformation
     - Jiang-Shu
     - Order (L1, max)
   * - No limiter
     - 0.177
     - -0.011 to 1.028
     - 0.208
     - 0.0292
     - 5.0, 5.0
   * - ``Local``, ``Axis``
     - 0.229
     - 0 to 0.988
     - 0.271
     - 0.0371
     - 2.4, 1.6
   * - ``Local``, ``Star``
     - 0.204
     - 0 to 0.991
     - 0.246
     - 0.0371
     - 2.4, 1.6
   * - ``SmoothExtrema``, ``Star``
     - 0.187
     - 0 to 0.993
     - 0.235
     - 0.0288
     - 5.0, 5.0
   * - ``SmoothExtrema``, ``Block``
     - 0.183
     - -0.0006 to 0.995
     - 0.229
     - 0.0288
     - 5.0, 5.0
   * - ``Relaxed``, ``Star``
     - 0.177
     - -0.011 to 1.028
     - 0.208
     - 0.0292
     - 5.0, 5.0

``SmoothExtrema`` with ``Star`` suits a density or a tracer with both smooth
extrema and fronts, with ``lower = 0`` where it must stay nonnegative.
``Local`` is the choice where the local minimum and maximum principle must
hold strictly in every step: ``SmoothExtrema`` let one Euler stage leave the
strict range by up to 0.04 in these runs, at extrema that look resolved over
five cells. ``Relaxed`` without global bounds hardly limits, and with them
it gives the results of ``Global``. ``SmoothExtrema`` costs about 1.4 times
``Local`` per application (compiled, 2D and 3D). `Choosing a limiter`_ compares
these bounds with the other limiters of the library.

**Derivatives.** ``jacobian()`` of an operator with a limiter is the Picard
linearization, with the limiter's factors frozen like the WENO weights. The
derivative of the active branch (of the clips, of the minima and maxima
over the neighbours, and of the widening at extrema) comes from ``derivative_in_form``,
``piecewise_jacobian_left`` and ``piecewise_jacobian_right``, from the
composed operators with ``Linearization::Piecewise``, and with every second
derivative from the frozen extrusion node; see :ref:`differentiation`. They
need the sign switch for the derivative in :math:`X` and an epsilon that is
not the domain mean.

**Velocity orders 4 and 6.** For top-degree forms in 2D and 3D the flux
through a face adds the fourth-order product correction
:math:`k \sum_a (\Delta_a u)(\Delta_a \hat\alpha)` from the face's
tangential neighbours (:math:`k = h^2/48` per central difference on uniform
cells), which is not a face value times :math:`u_f |f|`. The limiter treats
the face's effective value :math:`\hat\alpha_f + P/u_f` instead: with
``Positive`` the correction is scaled by the largest :math:`\theta` that
keeps it in :math:`[0, \kappa\alpha_u]` (and dropped where :math:`u_f =
0`); with a mixing ratio the carrier's flux :math:`F = u_f\hat\rho_f +
\theta_\rho P_\rho` is limited that way, and the ratio's part
:math:`P_\sigma = k \sum_a (\Delta_a u)(\Delta_a \hat\alpha - \hat\sigma_f
\Delta_a \hat\rho)` by the largest :math:`\theta_\sigma` that keeps
:math:`\hat\sigma_f + \theta_\sigma P_\sigma / F` in the ratio interval.
The flux is then :math:`F` times a bounded ratio, the forward Euler bounds
above hold unchanged, a uniform ratio is still exact, and unclipped the flux
is the unlimited fourth-order one. The coefficients are frozen like the
weights. Measured: velocity orders 4 and 6 keep the bounds to round-off in
2D and 3D on the same problem.

.. code-block:: cpp

   ExtrusionOptions o;
   o.reconstruction = Reconstruction::WENO5;
   o.bound          = FaceBound::Positive;
   o.ratio_bounds   = RatioBounds::Relaxed;
   auto s = ExtrusionScheme::create(o);       // "extrusion-weno5-positive-ratio-relaxed"
   auto Lrho = LieDerivative::create(u, V, s);
   LieOptions lo;
   lo.mixing_ratio = {&rho, sigma_min, sigma_max};
   auto Ls = LieDerivative::create(u, V, s, lo); // s carried by rho

   // A density bounded by the cells around it, and nonnegative.
   o.bound         = FaceBound::None;
   o.ratio_bounds  = RatioBounds::SmoothExtrema;
   lo.mixing_ratio = MixingRatio::volume(0);
   auto La = LieDerivative::create(u, V, ExtrusionScheme::create(o), lo);

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE,
                          ratio_bounds=dl.RatioBounds.RELAXED)
   Ls = dl.LieDerivative(u, V, s, carrier=rho, lower=sigma_min, upper=sigma_max)

   # A density bounded by the cells around it, and nonnegative.
   t = dl.ExtrusionScheme(dl.Reconstruction.WENO5, ratio_bounds=dl.RatioBounds.SMOOTH_EXTREMA)
   La = dl.LieDerivative(u, V, t, volume=True, lower=0)

Convergence
~~~~~~~~~~~

Observed rates of the relative max-norm error of :math:`i_X \alpha` against
the de Rham map of the exact product, for a smooth non-constant velocity on
the periodic unit cube with velocity order 6. Rates are the same for both
representations, both grid mappings and every degree
:math:`1 \le k \le n`. The full table, including :math:`L_X \alpha` for
:math:`0 \le k \le n`, comes from ``build/tests/declib_interior_convergence``.

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Reconstruction
     - 1D (64 → 128)
     - 2D (32 → 64)
     - 3D (32 → 64)
   * - ``Centered``
     - 2.0
     - 2.0
     - 2.0
   * - ``WENO3``
     - 3.0
     - 2.9 to 3.0
     - 2.8 to 2.9
   * - ``WENO5``
     - 5.0
     - 5.0
     - 4.6 (16 → 32)

With velocity order 2, every reconstruction converges at second order once
the velocity varies; velocity order 4 caps WENO5 at fourth order. For
:math:`k \ge 2` the fourth-order product of velocity order 4 bounds WENO5 at
fourth order asymptotically, but the fifth-order term dominates on these
grids; velocity order 6 takes the product to sixth order on pencil
stencils, so TENO6 and WENO-CU6 converge at 6 for every degree. The Lie
derivative of a top-degree form, :math:`d\, i_X \alpha`, differences the WENO
error, so on coarse grids it converges more slowly than :math:`i_X \alpha`
itself; for WENO3 it is 2.1 in 2D and 1.7 in 3D between 32 and 64 cells.

``weno_epsilon`` trades accuracy on coarse grids against sharpness at
discontinuities. With the default of 1, a step advected with WENO5 overshoots
by about 1%. With 0.1 the overshoot drops to about 0.3%, and WENO3 needs
grids roughly twice as fine to reach third order.

Block stencils
~~~~~~~~~~~~~~

``ExtrusionOptions::stencil`` chooses which cells the reconstruction reads.
``ExtrusionStencil::Pencil`` (the default) is everything above: rows of
cells along each swept axis. ``ExtrusionStencil::Block`` reconstructs from
multi-dimensional blocks, so the stencil and the smoothness indicators see
variation across the swept axis as well, including the mixed derivatives
of strongly deforming flows.

For a target :math:`\sigma` and an axis :math:`b`, the cells
:math:`\sigma + b` form an :math:`n`-dimensional array. Around a cell
:math:`C` of that array, the candidate :math:`q_l` of level :math:`l` is
the polynomial of total degree :math:`2l` in the index coordinates that

* matches the density of :math:`C` exactly, and
* matches the other cells of the :math:`(2l+1)^n` block around :math:`C`
  in the least-squares sense.

The data are averages along the axes the cells extend along and point
values along the others. :math:`q_1` is the density of :math:`C`. The face
density is the polynomial evaluated at the face of :math:`C` along
:math:`b` and averaged over :math:`\sigma`.

The four reconstructions on blocks:

``Centered``
   Averages the :math:`q_2` of the two cells beside the face. Bilinear.
``Upwind``
   Takes :math:`q_1` of the upwind cell, as the pencil does.
``WENO3`` and ``WENO5``
   Combine :math:`\{q_1, q_2\}` and :math:`\{q_1, q_2, q_3\}` on the
   upwind cell with the multi-resolution WENO of Zhu and Shu (J. Comput.
   Phys. 375, 2018). The candidates are
   :math:`p_1 = q_1` and
   :math:`p_l = q_l / \gamma_{l,l} - \sum_{m<l} (\gamma_{m,l} / \gamma_{l,l}) p_m`,
   with linear weights :math:`\gamma_{m,l} \propto 10^{m-1}`. The
   smoothness indicators are
   :math:`\beta_l = \sum_{1 \le |a| \le 2l} \int_C (D^a q_l)^2` over the
   unit box around :math:`C` (index units); those of the :math:`p_l`
   differ from :math:`\beta_1` by :math:`O(h^2)` relative on smooth data,
   which moves the weights off the linear ones by as much and costs order
   (3.7 instead of 5 on 1D 0-forms from 64 to 128 cells). :math:`\beta_1` combines the
   linear polynomials on the :math:`2^n` corner stencils
   :math:`\{C, C \pm e_a\}`. The nonlinear weights are
   :math:`\omega_l \propto \gamma_{l,L}(1 + \tau / (\beta_l + \epsilon))`,
   with :math:`\tau = (\sum_{l<L} |\beta_L - \beta_l| / (L-1))^2` and
   :math:`\epsilon` scaled as for the pencils (``weno_epsilon``).

``ExtrusionStencil::Directional`` keeps the blocks and replaces the
multi-resolution weights of WENO3 and WENO5 with the directional
candidates of Dumbser and Käser (J. Comput. Phys. 221, 2007). With
:math:`L = 1` (WENO3) or 2 (WENO5), there are :math:`2n + 1` candidates of
total degree :math:`2L`, all exact on the upwind cell :math:`C`:

* the central one, :math:`q_L` on the block centred at :math:`C`;
* :math:`2n` one-sided ones, on the blocks shifted by :math:`\pm L` along
  each axis (clamped where a wall would be crossed).

The weights are
:math:`\omega_s \propto \lambda_s / (\sigma_s + \epsilon)^4`, with
:math:`\lambda = 10^5` for the central candidate and 1 for the others, and
:math:`\sigma_s` the indicator :math:`\beta` of the candidate. On smooth
data the central candidate carries almost all of the weight, so the
orders are those of ``Block``. Centered and Upwind are the same as for
``Block``.

``ExtrusionStencil::Sector`` replaces the :math:`2n` one-sided blocks of
``Directional`` with the :math:`2^n` sector (corner) blocks shifted by
:math:`\pm L` along every axis, as in the finite-volume TENO of Ji, Fu et
al. on unstructured meshes (arXiv:2105.02127): near the corner of a
discontinuity one sector can lie in the smooth region where no axis-shifted
block does. The cells read form the :math:`(4L+1)^n` cube around the
upwind cell; widths and restrictions are those of ``Directional``.

**Weight rules on blocks.** ``Reconstruction::WENO`` (order 3 or 5) and
``Reconstruction::TENO`` (order 5) run on every block stencil, configured
by ``ExtrusionOptions::recon`` as on the pencils:

* ``WenoWeights::JiangShu`` is the published rule above (WENO3 and WENO5).
* ``WenoWeights::Z`` on ``Block`` weights the nested candidates by
  :math:`\gamma_{l,L}(1 + (\tau / (\beta_l + \epsilon))^p)` with
  :math:`\tau` the mean of :math:`|\beta_L - \beta_l|`, unsquared (also
  in :math:`\beta_1`), and :math:`p` = ``z_power``. On ``Directional`` and
  ``Sector`` it gives :math:`\lambda_s (1 + (\tau / (\sigma_s +
  \epsilon))^p)` with :math:`\tau` the mean of :math:`|\sigma_s -
  \sigma_0|` over the one-sided candidates.
* ``Reconstruction::TENO`` applies the TENO cutoff (``teno_cutoff``, sharp
  or smooth, the smoothness measure :math:`(C + \tau/(\beta + \epsilon))^q`)
  with the same :math:`\tau` to the nested candidates of ``Block``, always
  keeping :math:`q_1`, and to the candidates of ``Directional`` and
  ``Sector``, always keeping the smoothest.

With ``EpsilonScale::Fixed`` these rules are homogeneous of degree 1 in the
data (:math:`\tau / (\beta + \epsilon)` has degree 0), so a uniform ratio
under global ratio bounds is transported exactly on every block stencil.
By default (``EpsilonScale::Auto``) the rules take the domain mean on
``Block`` (the fixed epsilon clips extrema there, see below) and the fixed
epsilon on ``Directional`` and ``Sector``.
Other weight rules, TENO above order 5, the MP clip and the adaptive cutoff
raise ``TypeError`` on blocks.

On smooth data every rule keeps the linear weights, so the orders are those
of the Jiang-Shu blocks (above 4.4 for order 5 in 1D and 2D, 4 in 3D).
In LeVeque's solid-body rotation of the slotted cylinder and swirling
deformation (100 x 100 cells, one period, reconstruction study section 7b):

* The block stencils overshoot by 15-17% with every rule on ``Directional``
  and ``Sector``: the corner overshoot does not come from the choice of
  candidates. TENO with the fixed epsilon on sectors halves the undershoot
  (3.3-4.2% against 7-9%) and cuts the overshooting mixing :math:`l_o` of
  correlated tracers 13 times.
* Z and TENO with the fixed epsilon on ``Block`` stay in :math:`[0, 1]`
  (mixing overshoot at round-off) but clip the extrema (maximum 0.91 to
  0.93, :math:`L_1` error 11-34% larger than Jiang-Shu): with an epsilon
  below every indicator, :math:`q_1` takes the weight wherever the
  higher candidates curve. With the domain-mean epsilon they sit between
  the two (overshoot 11-15%).
* The pencils stay the most accurate (WENO5-Z with the fixed epsilon: rotation
  :math:`L_1` 0.15 against 0.19 to 0.25 for the blocks, overshoot 0.8 to
  5.5%). Bounded blocks need ``FaceBound::Positive`` and mixing ratios
  (see below).

At a wall, a block that would cross the wall is shifted inward, with one
exception: along :math:`b`, the cells beyond the wall upstream of the face
hold the exterior values and are read as inflow data, as for the pencils.
Above velocity order 2, the fourth-order product average takes the
derivatives of the density along :math:`\sigma` from the same polynomial.

The weights are frozen in the linearizations exactly as for the pencils,
so every operator, adjoint and Jacobian works with every stencil. Blocks
run on the reference grid of a mapped geometry, like the pencils.

**Limiters and switches on blocks.** ``FaceBound``, ``MixingRatio`` and a
smooth ``UpwindSwitch`` act on the block stencils as on the pencils, with
the face value and the product correction written over the block's cells:

* ``FaceBound::Positive`` blends the face weights toward the upwind cell
  by :math:`\theta` so that :math:`0 \le \hat a_f \le \kappa a_u`, and
  scales the product correction
  :math:`\sum_t k_t (u_{t+} - u_{t-})\, \partial_t \hat a` so that the face
  value plus the correction per unit velocity stays in the same interval.
* ``MixingRatio`` reconstructs the carrier on the same block first
  (bounded likewise), then the form; its face ratio is clipped toward the
  upwind ratio into the ratio interval, which reads the pencil cells
  along :math:`b` (``RatioBounds``) and with ``RatioNeighbourhood::Star`` (the
  default) or ``Block`` those beside them (``Block`` matches the cells the
  blocks reconstruct from), and the ratio's part of the product
  correction is scaled to keep the effective ratio inside it. Where the
  face carrier is a small difference of large terms (beside a near-vacuum
  cell whose block reaches dense cells, amplification
  :math:`\sum_m |\lambda_m \rho_m| / \rho_f > 10^6`), the face takes the
  upwind ratio, whose weights do not cancel.
* A smooth switch blends the reconstructions from both cells beside the
  face, :math:`\theta(u)` and :math:`1 - \theta(u)`; the velocity
  linearization adds the slope term :math:`u\, \theta'(u)` times the
  difference of the two one-sided face values.

The bounds hold under SSP-RK3 at the CFL number of the pencils
(``tests/test_block_limiters.cpp``: positivity near vacuum and the entropy
bounds of a carried ratio, ``Block`` and ``Directional``, velocity orders 2
to 6). A uniform ratio is transported exactly with local and relaxed ratio
bounds; with global bounds by ``Directional`` and ``Sector``, and by
``Block`` with the Z or TENO weights and a fixed epsilon: the published
multi-resolution weights of ``Block`` are not scale invariant
(:math:`\tau / (\beta + \epsilon)` is quadratic in the data), so
:math:`c\rho` gets other weights than :math:`\rho`.

.. _limited-blocks:

**Limited linear blocks.** ``Reconstruction::Limited`` on
``ExtrusionStencil::Block`` reconstructs the linear polynomial
:math:`a_C + \nabla a \cdot x` in the index coordinates of the upwind cell
:math:`C`: exact on :math:`C` and fitted in the least-squares sense to the
other cells of the :math:`3^n` block (shifted inward at walls, with the
exterior densities upstream as inflow data). The gradient is scaled by
:math:`\phi = \min_v \phi_v` over the :math:`2^n` vertices :math:`x_v` of
:math:`C`, with the increment :math:`\Delta_v = \nabla a \cdot (x_v - x_C)`
and the bound :math:`\Delta^+_v = M_v - a_C` (or :math:`m_v - a_C` for a
negative increment). ``ReconstructionOptions::block_limiter`` chooses
:math:`\phi_v`; ``BlockLimiter::BarthJespersen`` (the default and only
one, Barth and Jespersen 1989) takes :math:`\min(1, \Delta^+_v /
\Delta_v)` with :math:`M_v, m_v` the extremes of the :math:`3^n` block.
(Venkatakrishnan's limiter and MLP-u1 were removed, see `Removed
reconstructions`_.)

The face value is :math:`a_C + \phi\, \partial_b a\, \sigma/2`, and the
product correction of velocity orders 4 and 6 takes
:math:`\phi\, \partial_t a`. A vertex on a wall that shifted the block is
left out of the minimum, so the gradient extrapolates there as the
one-sided slopes of the pencils do. :math:`\phi` is frozen in the
linearizations, and the reconstruction is homogeneous of degree 1 in the
data, so a uniform ratio under global ratio bounds is transported exactly.
Barth-Jespersen keeps every face value in the range of the block,
reproduces linear data (:math:`\phi = 1`) and converges at second order on
smooth data (2.0 to 2.2 in the 2-norm). Directional and sector candidates, and MP5 and PPM on blocks,
raise ``TypeError``. Stencil width 2.

In the 2D rotation and deformation of a density (100 x 100 cells, one
period, reconstruction study section 7c) Barth-Jespersen keeps the
densities in :math:`[0, 1]` without face bounds, at :math:`L_1` errors
about 10% above the MC pencils (0.31 against 0.28). On a jittered vertex grid Barth-Jespersen blocks beat
the MC pencils (0.56 against 0.66). In LeVeque's 3D deformation
(:math:`32^3` cells) they stay bounded at 1.4 times the cost of the
pencils, with :math:`L_1` 0.79 against 0.62 for MC pencils; WENO5 blocks
cost 9 times the pencils there and overshoot by 26%.

.. code-block:: cpp

   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::Limited;
   o.stencil = ExtrusionStencil::Block;
   const auto s = ExtrusionScheme::create(o);   // "extrusion-limited-barth-jespersen-block"

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.LIMITED, stencil=dl.ExtrusionStencil.BLOCK)
   assert s.name == "extrusion-limited-barth-jespersen-block"

The following raise ``TypeError`` with block stencils:

* forms hosted on the dual complex of a grid with walls;
* irregular layouts on a bounded axis;
* bounded axes with fewer than :math:`2L + 1` cells.

``Directional`` and ``Sector`` have the same restrictions. The stencil
width is 3 for WENO5 (and the order-5 families) and 2 otherwise with
``Block``, and 5 for order 5 and 3 for order 3 with ``Directional`` and
``Sector``, whose one-sided blocks reach :math:`2L` cells past the upwind
cell (the velocity order can ask for more).

Measured rates of :math:`i_X \alpha` with velocity order 6, periodic grids
(``declib_interior_convergence ... block``):

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Reconstruction
     - 1D (128 → 256)
     - 2D (32 → 64)
     - 3D (16 → 32)
   * - ``Centered``
     - 4.0
     - 4.0
     - 3.8 to 3.9
   * - ``WENO3``
     - 3.0
     - 2.9 to 3.0
     - 2.8 to 2.9
   * - ``WENO5``
     - 4.7 to 4.9 (round-off near 1e-10)
     - 5.0
     - 4.6 to 4.7

The centered block reconstruction is fourth order: averaging :math:`q_2`
from both sides gives the symmetric four-cell interpolation along
:math:`b`. On an open box with inflow data in 2D (32 to 64 cells), the WENO3
blocks reach 3.0 to 3.3 for :math:`i_X \alpha` and 2.4 to 2.6 for
:math:`L_X \alpha`, where the pencils reach 1.9 to 2.1 and 1.0 to 1.5.
``Directional`` gives the same rates on smooth data (within 0.1),
periodic and on the open box. For a square advected diagonally, the face
values of both block stencils overshoot the upwind range by 2 to 9% of the
jump at the corners, where the pencils stay within 0.2%. The
cost per face is that of the blocks: up to :math:`5^3 = 125` cells and 35
coefficients for WENO5 in 3D (425 cells for ``Directional``, 729 for ``Sector``), against 6
cells for a pencil.

.. code-block:: cpp

   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::WENO5;
   o.velocity_order = 6;
   o.stencil = ExtrusionStencil::Block;
   const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, velocity_order=6, stencil=dl.ExtrusionStencil.BLOCK)
   ip = dl.InteriorProduct(X.space, V, s)

TENO on sector candidates (with the fixed epsilon, its default there; on
``Block`` the default is the domain mean):

.. code-block:: cpp

   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::TENO;
   o.recon.order = 5;
   o.stencil = ExtrusionStencil::Sector;
   const auto s = ExtrusionScheme::create(o);   // "extrusion-teno5-sector"

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.TENO, stencil=dl.ExtrusionStencil.SECTOR,
                          recon=dl.ReconstructionOptions(5))
   assert s.name == "extrusion-teno5-sector"

Curvilinear grids
~~~~~~~~~~~~~~~~~

The interior product is metric free: for a map :math:`\Phi` from the
reference grid, :math:`\Phi^*(i_X \alpha) = i_{\hat X} \Phi^* \alpha` with
:math:`\hat X = J^{-1} X` the contravariant components, and cochains do not
change under the pull-back. On a structured mapped geometry
(:cpp:class:`declib::stag::AnalyticGeometry`,
:cpp:class:`declib::stag::PolynomialGeometry`) the extrusion therefore runs on
the reference grid
(:cpp:func:`declib::stag::GridMappedGeometry::reference_geometry`), with the
same kernels, reconstructions, limiters and velocity orders as on a
rectilinear grid:

- densities are the cochains over the reference measures;
- a vector 0-form gives :math:`\hat X = J^{-1} X` at each of its points,
  with :math:`J` from the map (the extended boundary vertices of dual-hosted
  fields on the wall, their exterior values at the ghost points outside);
- a flux :math:`F` (twisted :math:`(n-1)`-form) is the pull-back of
  :math:`i_X \mathrm{vol} = i_{\hat X} (\det J)\, \widehat{\mathrm{vol}}`, so the
  reference velocity is :math:`\hat u^b = (-1)^b F / (|\hat f| \det J)` with
  :math:`\det J` at the face centre. That conversion is second order, so on a
  curved map flux velocities converge at second order whatever the velocity
  order; vector velocities keep it.

Everything built on the interior product follows: its exact adjoint, the
Lie derivative of scalar and trivial-bundle forms (with inflow data on open
grids), conservation of :math:`\sum L_X \rho` on periodic grids, and the
adjoint fiber term (which still does no work on the velocity). On a map that
is rectilinear the numbers are those of
:cpp:class:`declib::stag::RectilinearGeometry` for the centered and upwind
reconstructions (and for every reconstruction on the identity map); the
WENO weights see the reference densities, so on a scaled map they differ.

The gradient fiber term of tangent- and cotangent-valued forms uses
:cpp:class:`declib::VelocityGradient`. On a mapped geometry it differences
the Cartesian components of :math:`X` (the Piola proxy) on the reference grid
and applies the chain rule,
:math:`\partial_c X^a = \sum_b \partial_{\xi_b} X^a\, (J^{-1})_{bc}`, with
:math:`J` at the reference centre of each target cell. It is exact for
affine :math:`X` on affine maps and second order on smooth maps in the
interior; at the walls of the annulus its largest error converges at 1.5 to
1.7 between 32 and 64 cells (1.8 on an identity-mapped box, from the
one-sided differences of the proxy). :math:`L_X Y = [X, Y]` for vector
0-forms follows: exact for affine :math:`X` and constant :math:`Y` on a
sheared grid with walls, second order on the annulus.

:cpp:class:`declib::DensityWeightedVelocity` with ``order = 4`` works on the
reference grid too: :math:`X(T) = \int_{\hat T} \hat f / \rho`, with
:math:`\hat f` the reference density of the mass flux and :math:`\rho` the
physical density, so its windows read reference averages of :math:`\rho`.
The cell values :math:`R / M` are averages over the physical cells, which
differ from those by
:math:`\sum_c \tfrac{w_c^2}{12} \partial_c \rho\, \partial_c \langle J \rangle / \langle J \rangle`,
and each cell's density is corrected by that term (from three neighbouring
cells along each axis, so the topology needs a stencil width of 3). The
velocity is then fourth order: 3.9 on the perturbed periodic map and 3.7 on
the annulus with and without exterior values between 16 and 32 cells
(about 2.0 on the perturbed map without the correction).

Observed rates of :math:`i_X \alpha` between 32 and 64 cells in 2D
(relative max norm, velocity order 4, vector velocities, :math:`k = 1, 2`),
on the periodic perturbed map
:math:`x = \xi + 0.1 \sin 2\pi\xi_0 \sin 2\pi\xi_1 (1, 1)` and on the polar
annulus :math:`r \in [1, 2]`, :math:`\theta \in [0, \pi/2]` with inflow data
(``declib_interior_convergence 2 straight 16 "" 1 primal unit annulus``):

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Reconstruction
     - Perturbed map (periodic)
     - Annulus (walls)
   * - ``Centered``
     - 1.9 to 2.0
     - 2.0 to 2.8
   * - ``WENO3``
     - 1.8 to 2.1 (2.8 from 64 to 128)
     - 2.3 to 2.7
   * - ``WENO5``
     - 4.5 to 4.6
     - 2.6 to 3.4

On the strongly perturbed map the WENO3 weights switch on the metric
variation of the reference densities up to about 64 cells; with linear
weights (a large ``weno_epsilon``) it is third order there too. At the walls
of the annulus the rates are those of an open rectilinear box (first order
next to the walls for forms on cut dual cells).

**Piecewise maps.** A :cpp:class:`declib::stag::PolynomialGeometry` has one
Jacobian per element, which jumps across element boundaries by
:math:`O(h^p)`: a first-order error for the vertex (degree-1) grids if the
velocity conversions read it at the points of :math:`X` and at face centres.
The densities on the reference grid do not suffer from it: the cells of
corresponding positions are images of smooth samples of the map, so the
cochains over reference measures are smooth from one cell to the next. The
conversions therefore read
:cpp:func:`declib::stag::GridMappedGeometry::grid_jacobian` (``grid_jacobian``
in Python): sixth-order differences of the map along the reference axes
from seven points (centred, shifted inside at walls), and
:cpp:func:`declib::MappedGeometry::jacobian` itself on an
:cpp:class:`declib::stag::AnalyticGeometry`. With it the degree-1
interpolant of the perturbed map gives the rates of the table (centered 1.9
to 2.0, WENO3 1.8 to 2.1, WENO5 4.3 for vector velocities;
``declib_interior_convergence 2 straight 16 "" 1 periodic - polynomial1``),
where the pointwise Jacobian gave 0.9 to 1.0 for WENO5. The degree-2 and
degree-3 interpolants give the rates of the analytic map.
:cpp:class:`declib::VelocityGradient` reads the same Jacobian.

.. code-block:: cpp

   // A flux or vector field and a form on an AnalyticGeometry or PolynomialGeometry:
   auto ip = InteriorProduct::create(X.space_ptr(), V, ExtrusionScheme::weno(5, 1, 4));
   Form iXa = (*ip)(X, alpha);

.. code-block:: python

   ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5, velocity_order=4))
   iXa = ip(X, alpha)

Indicator space
~~~~~~~~~~~~~~~

On a mapped geometry the reconstructions read the reference densities
:math:`\alpha_C / |C|_{\text{ref}}`, which carry the factor :math:`\det J`
of the map. On analytic and smooth polynomial maps that factor is smooth;
on a vertex grid (:cpp:class:`declib::stag::PolynomialGeometry` of degree 1)
of an irregular mesh it jumps from cell to cell, and the smoothness
indicators see a rough field where the physical one is smooth.
:cpp:enum:`declib::IndicatorSpace` (``ExtrusionOptions::indicators``,
``indicators=`` of :py:class:`~declib.operators.ExtrusionScheme`) picks the densities
the nonlinear weights read:

- ``Reference``: the reference densities.
- ``Physical``: the physical densities :math:`\alpha_C / |C|_{\text{phys}}`
  for the smoothness indicators, the WENO epsilon scale, the TENO cutoff,
  the adaptive-order indicators and the indicators of the ``Block`` and
  ``Directional`` stencils. The weights so found are applied to the
  reference densities, so the face values, the face bounds and mixing
  ratios, the frozen linearizations, the transposes and conservation are
  those of the reference reconstruction. The epsilon gets the floor
  :math:`(10^{-10} \max |\rho|)^2` over the stencil (and the indicators are
  computed from densities shifted by the one next to the face), so a uniform
  physical state gets the linear weights instead of weights of rounding noise.
- ``Auto`` (the default): ``Physical`` on vertex grids, ``Reference`` on
  every other geometry. Rectilinear grids and the centered and upwind
  reconstructions are not affected.

Limiter decisions (``Limited``, ``MP5``, ``PPM`` and the
monotonicity-preserving clip) always read the reference densities: on a
uniform physical state every slope ratio would be :math:`0/0`, and the
limiters would fall to first order on the reference densities (the wavy map
below loses two orders of magnitude that way).

.. code-block:: cpp

   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::WENO5;
   o.indicators = IndicatorSpace::Physical;
   auto ip = InteriorProduct::create(X.space_ptr(), V, ExtrusionScheme::create(o));

.. code-block:: python

   s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, indicators=dl.IndicatorSpace.PHYSICAL)

Measured (``tests/test_indicator_space.cpp``): on the smooth perturbed map
both spaces give the same orders (WENO5 4.4 to 4.5 between 32 and 64 cells
on pencils, blocks and directional stencils, physical errors up to 13%
smaller on pencils; TENO6 identical). On a vertex grid with every vertex
moved pseudo-randomly by up to a quarter cell, the distance of WENO5 to its
linear scheme drops from 0.19 to 0.034 (pencils), from 3.6e-2 to 2.5e-5
(``Block``) and from 2.9e-2 to 1.8e-5 (``Directional``) with physical
indicators.

In transport of a discontinuous density for one period (64 x 64 cells,
CFL 0.4, velocity order 6; the reconstruction study's ``curvilinear`` mode
in ``tests/extrusion_study.cpp``, section 7 of
``tools/studies/extrusion-reconstructions/FINDINGS.md``), the two spaces
agree to 0.3% on the annulus and on a wavy degree-2 map. On the jittered
vertex grid physical indicators lower the L1 error of WENO5 from 0.65 to
0.53 (WENO5-Z 0.66 to 0.53, TENO6 0.58 to 0.53), change nothing for
``Directional`` (0.41, the best scheme there) and cost 7% for ``Block``
(0.46 to 0.49).

A uniform state is not kept on such grids by any upwind-biased
reconstruction, whatever the indicator space: the reference densities of
:math:`\rho = 1` are :math:`|C|_{\text{phys}} / |C|_{\text{ref}}`, which jump
with the jitter, and after one period the densities range from about 0.5
to 2.3 (centered stays within 1%). On the annulus the uniform state is
kept to round-off, on the wavy map to :math:`2 \cdot 10^{-9}` to
:math:`2 \cdot 10^{-6}` with reference indicators (WENO, TENO, MP5, PPM and
the blocks; about :math:`2 \cdot 10^{-5}` with physical ones, which read the
drift of the state; :math:`2 \cdot 10^{-2}` for upwind). Smooth maps or a
centered reconstruction are the choice where uniform states matter on
vertex grids; a free-stream preserving reconstruction is listed in
``TODO.md``. For densities (:math:`n`-forms) carried by a divergence-free
flux, the geometric carrier below keeps uniform states for every rule.

.. _geometric-carrier:

Uniform states on mapped grids: the geometric carrier
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the reference grid a uniform physical density :math:`c` has the reference
densities :math:`c\,|c| / |\hat c| \approx c \det J`, which vary from cell to
cell, while the flux conversion divides by :math:`\det J` at the face
centre. The face value is therefore :math:`F` times :math:`c` times the
ratio of the reconstructed :math:`\det J` to the one at the face, and
:math:`d\, i_F \alpha` of a uniform :math:`\alpha` under a divergence-free
:math:`F` is the reconstruction error of :math:`\det J`: second order for
the centered rule, of the rule's order where the weights are linear, and
:math:`O(1)` wherever the weights switch on the metric (on a degree-1
"jittered" grid every upwind-biased rule loses the uniform state by 50 to
200 percent).

:cpp:member:`declib::ExtrusionOptions::geometric_carrier` (``geometric_carrier=True``
in Python) treats the volume form as the carrier of the density: the scheme
reconstructs the ratio of :math:`\alpha` to the cell integrals of 1, the
physical density :math:`\sigma_c = \alpha_c / |c|` (exterior cells beyond
walls too), and the carrier's face value is the :math:`\det J` the flux
conversion divides by, so the face value is :math:`\hat\sigma_f` times the
physical flux through the face: :math:`F` itself for a flux velocity, and
:math:`\operatorname{adj} J\, X = \det J\, J^{-1} X` at the points of a vector
velocity, integrated over the face with the velocity order. Every rule keeps
a constant :math:`\sigma` exactly, so :math:`\alpha = c\,|c|` (``c`` times
the de Rham map of 1) under a flux with :math:`dF = 0` is steady to
round-off, and the face bound and ratio bounds act on the physical density.
It applies to scalar :math:`n`-forms on mapped geometries; on rectilinear
geometries and for lower degrees it changes nothing. In a cell that a wall cuts
:math:`|c|` is the volume inside the domain, and the inflow data are measured by the
volume of the part outside. Supplied face values and
limiters of an offset reference on a mapped geometry need it: their face
values are physical densities.

Measured in ``tests/well_balanced_study.cpp`` (mode ``uniform``, results in
``tools/studies/well-balanced-weno/FINDINGS.md``): with the geometric
carrier a uniform density under a divergence-free flux is kept to round-off
(residuals 3e-16 to 7e-16) by every rule on a perturbed map, its degree-1
interpolant and a terrain-following grid; without it the residual is a
truncation error, 1e-2 (upwind) to 1e-4 (TENO6) on the terrain grid at 64
cells. In transport of a smooth bump the carrier is 3 to 6 times more
accurate for upwind, TENO6 and PPM (which otherwise treat the variation of
det J as structure), 25 to 35 % for MC and MP5, and 5 to 20 % less accurate
for WENO3/5. Turn it on for densities carried by a divergence-free flux on
mapped grids; it costs nothing beyond a different table.

.. code-block:: cpp

   ExtrusionScheme::Options o = ExtrusionScheme::weno(5)->options();
   o.geometric_carrier = true;
   auto ip = InteriorProduct::create(F.space_ptr(), V, ExtrusionScheme::create(o));

.. code-block:: python

   ip = dl.InteriorProduct(F.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5, geometric_carrier=True))

Reference states
~~~~~~~~~~~~~~~~

A rest state of a model with gravity or bathymetry (a lake with a flat
surface, a hydrostatic atmosphere) is steady exactly when, on every face,
:math:`\sum_i D_{i,f}\, (dB_i)_f = 0`, with :math:`D_{i,f}` the face values
of the densities that the interior product reconstructs and :math:`B_i` the
derivatives of the Hamiltonian. That is the only place a reconstruction
enters a rest state; the derivation, which states are balanced with any
reconstruction, and the literature are on the theory page
:doc:`../theory/well-balanced-reconstruction`. Two things follow:

- **The cells must be a discrete equilibrium.** The de Rham map of a
  continuous lake at rest, next to a bathymetry sampled at the cell
  centres, misses :math:`\star h + b = H_0` by :math:`O(h^2)` for every
  reconstruction, the centered one included. Set the centre values and
  apply the star from 0-forms instead: ``h = (*HodgeStar::create(B))(H0 - b)``
  with ``B`` the space of straight 0-forms.
- **One density needs no reference.** For shallow water the condition is
  :math:`dB = 0`, with no face value in it, so a lake at rest set that way
  is steady to round-off for every reconstruction and any bathymetry
  (measured below). So are isothermal rest states and uniform ratios (the
  weights are scale invariant). Stratified states, where a ratio and its
  conjugate both vary, need a reference in ratio form with the face ratio
  the balance asks for (`Ratio references and supplied faces`_).

A reference makes a reconstruction read the deviation from a stored state
(:cpp:struct:`declib::ReferenceState`, passed to ``InteriorProduct::create``
or as ``LieOptions::reference``). The face value of :math:`\alpha` becomes

.. math::

   \hat a_f = r_f + \sum_m \lambda_m(w)\, w_m, \qquad
   w = \alpha - \alpha_{\mathrm{ref}},

with the weights :math:`\lambda(w)` of the scheme's rule computed from the
deviation (its WENO epsilon included) and :math:`r_f` the centered face
value of the reference (``ReferenceFace::Centered``: the centered
reconstruction of order ``ReferenceState::face_order``, 2 by default, the
average of the two cells beside the face, with the scheme's velocity
interpolation and product correction). That is

.. math::

   i_X \alpha = i_X^{\mathrm{scheme}}(\alpha - \alpha_{\mathrm{ref}})
     + i_X^{\mathrm{centered}}\, \alpha_{\mathrm{ref}},

two interior products, with the exterior values (inflow data) of the
deviation those of :math:`\alpha` minus those of the reference. Measured
in ``tests/test_well_balanced.cpp``:

1. **Exact on the offset family:** every :math:`\alpha = \alpha_{\mathrm{ref}}
   + c\,\mu`, :math:`\mu` of constant density along the reconstruction axes,
   gets the centered face values from either upwind side (to round-off,
   every rule, degree, grid mapping, orientation and grid kind, pencils
   and blocks). One stored state, :math:`h_{\mathrm{ref}} = \star(H_0 - b)`,
   balances every level of the lake.
2. **Single valued:** at :math:`\alpha_{\mathrm{ref}} + \delta p` the face
   values move from :math:`r_f` by exactly :math:`\delta` times their
   response to :math:`p` (to :math:`10^{-7}` relative at
   :math:`\delta = 10^{-6}`), so a perturbed rest state responds at
   :math:`O(\delta)` whatever the rule.
3. **Perturbation accurate:** a smooth deviation over a random reference
   converges at the design order of WENO3 and WENO5 (rates 2.8 and 3.0,
   4.9 and 5.0 between 32, 64 and 128 cells); without the reference the
   error does not converge (the reference is rough at every resolution).

The Lie derivative with a reference uses it in both terms, with
:math:`d\alpha_{\mathrm{ref}}` (recomputed when the reference changes) as
the reference of :math:`i_X\, d\alpha`, so :math:`L_X \alpha_{\mathrm{ref}}`
is the centered Lie derivative of the reference for every scheme, and
:math:`d L_X = L_X d`, :math:`L_X f = i_X df` and conservation of
:math:`n`-forms hold as without a reference.

With a reference the map :math:`\alpha \mapsto i_X \alpha` is affine.
``is_linear_in_right()`` is false and ``fix_left`` throws;
``linearization(X, alpha)`` is the linear part (the rule's weights frozen
at the deviation), and ``linearization_lift(X, alpha)`` the rest, so that
the two add up to ``apply``. For the centered and upwind rules the
linear part is the operator without a reference, so the Lie derivative's
``jacobian()`` stays exact (``has_exact_jacobian()`` does not change; its
composed operator uses ``Linearization::Approximate``, which is that
linear part). ``approximate_jacobian_left`` holds the total face values,
reference included, so a momentum equation built from its pairing adjoint
sees the same face values as the transport.

**Order of the reference faces.** At rest the order of :math:`r_f` does
not matter; in motion the reference is carried with these face values, so
they cap the accuracy of a moving perturbation. ``face_order`` 4 or 6
uses the centered reconstructions of those orders (the topology needs a
``stencil_width`` of ``face_order / 2``; with ``ReferenceFace::Supplied``
the order is not used). Measured on linear transport of a smooth density
over a stored smooth reference with a variable velocity, against the exact
solution (L1 rates 128 → 256 cells, ``FINDINGS.md`` section 3): face
order 2 caps every rule at 2.0 (WENO5 error 300 times that without a
reference at 256 cells); order 4 gives 4.9 for WENO5, 4.4 for TENO6 and
4.1 for WENO7-Z; order 6 gives the errors without a reference to 3
digits (5.0, 6.0 and 6.9). In ``tests/test_well_balanced.cpp`` the
interior product of a WENO5 deviation converges at 2.0, 4.5 and 5.0 with
offset and ratio references of face order 2, 4 and 6. Use ``face_order``
6 (or at least the order of the rule) when a reference is installed for
balance and the motion matters.

Face bounds and ratio bounds with a reference are described under
`Limiters with a reference`_ below, the reference in the `Adjoint fiber
term`_ there. The reference is held by reference, without natural boundary data.

Measured on shallow water in the velocity form
(:math:`h_t = -d\, i_{\star u} h`, :math:`u_t = -d(g(\star h + b) + K)`,
SSP-RK3; ``tests/well_balanced_study.cpp``, results in
``tools/studies/well-balanced-weno/FINDINGS.md``):

- lakes at rest set from the centre values stay at rest to round-off for
  every rule, with and without a reference, 1D and 2D, over a smooth bump,
  a step and a rough bottom; set by the de Rham map they have a residual of
  :math:`O(h^2)` (3.8e-2, 9.9e-3, 2.5e-3 at 50, 100, 200 cells per unit
  length) whatever the rule;
- a smooth pulse of amplitude :math:`10^{-3}` over a step: L1 errors of
  1.74e-2, 4.96e-3, 1.43e-3 (rate 1.8) at 50, 100, 200 cells without a
  reference, 1.60e-2, 4.28e-3, 1.08e-3 (rate 2.0) with one; with a
  reference every rule gives the same error, the second-order error of
  the model;
- as two interior products the reference costs 1.7 to 2.0 times the
  plain apply; in one kernel pass (below) 1.00 to 1.11 times.

**One kernel pass.** For an offset reference on scalar :math:`n`-forms on
pencils (rectilinear grids, or mapped grids with the geometric carrier; no
cut cells; supplied faces at velocity order 2) the interior product runs
the kernel once over the deviation and adds the reference's face value
:math:`r_f` on every face, the total :math:`\lambda \cdot w + r_f` then
taking the product correction of velocity orders 4 and 6 as a whole. The
face values are computed once and cached while the reference does not
change (they do not depend on :math:`X`). It is the default
(:cpp:member:`declib::ReferenceState::single_pass`); it agrees with the
composition of two interior products to round-off in ``apply``, the
linearization and its lift, the derivatives in :math:`X` and in the form,
their transposes and their assembly (``tests/test_reference_jacobians.cpp``,
1D to 3D, periodic and bounded, every rule, face orders 2 and 4, mapped
grids), and costs 1.00 to 1.11 times the plain apply instead of 1.7 to 2.0
(``FINDINGS.md`` section 6). Other reference states (lower degrees, bundles,
block stencils, ratio references) use the composition; ``single_pass =
false`` (Python ``reference_single_pass=False``) asks for it everywhere.

.. code-block:: cpp

   // h_ref = *(H0 - b): the depth of the lake at rest at the cell centres.
   Form depth = B->zeros();
   VecSet(depth.global_vec(), H0);
   depth.axpy(-1, b);
   const Form href = (*HodgeStar::create(B))(depth);
   auto ip = InteriorProduct::create(V, H, ExtrusionScheme::weno(5), ReferenceState{&href});
   LieOptions lo;
   lo.reference.form = &href;
   lo.reference.face_order = 6;   // sixth-order centered reference faces (stencil_width 3)
   auto L = LieDerivative::create(flux, H, ExtrusionScheme::weno(5), lo);

.. code-block:: python

   href = dl.HodgeStar(B)(depth)
   ip = dl.InteriorProduct(V, H, dl.ExtrusionScheme(dl.Reconstruction.WENO5), reference=href)
   L = dl.LieDerivative(flux, H, dl.ExtrusionScheme(dl.Reconstruction.WENO5), reference=href,
                        reference_face_order=6)
   lift = ip.linearization_lift(flux, h)   # apply - linearization(flux, h)(h)
   c6 = dl.ExtrusionScheme(dl.Reconstruction.CENTERED, velocity_order=6, centered_order=6)

Ratio references and supplied faces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A second density carried by the first (the buoyancy :math:`S = s h` of
thermal shallow water, the entropy density :math:`S = \rho s` of a
compressible atmosphere) is balanced at rest when, on every face,
:math:`h_f\, dB_h + S_f\, dB_S = 0`: the face ratio :math:`S_f / h_f` must
be the secant :math:`-dB_h / dB_S` of the state, whatever face density
the scheme gives :math:`h`. A uniform ratio gets it from any rule; a
stratified one gets it from no reconstruction of its cells (the residual
is of second order whatever the rule, see the theory page). A *ratio
reference* reconstructs the deviation of the density from the reference
ratio times the live carrier and adds the reference's face ratio times
the carrier's flux:

.. math::

   w_m = \alpha_m - \sigma_{\mathrm{ref},m}\, \rho_m, \qquad
   i_X \alpha = \sigma_{\mathrm{ref},f}\; i_X^{\mathrm{scheme}} \rho
     + i_X^{\mathrm{scheme}} w \quad \text{(face by face)},

with :math:`\sigma_{\mathrm{ref}} = \alpha_{\mathrm{ref}} / \rho_{\mathrm{ref}}`
cell by cell and :math:`\rho` the carrier of a
:cpp:struct:`declib::MixingRatio`. It is set by
``ReferenceState::carrier`` (:math:`\rho_{\mathrm{ref}}`) together with a
``MixingRatio``, on twisted scalar :math:`n`-forms, with any extrusion rule
(the centered one too) on pencils and blocks. The face ratio
:math:`\sigma_{\mathrm{ref},f}` is the quotient of the centered face densities
of :math:`\alpha_{\mathrm{ref}}` and :math:`\rho_{\mathrm{ref}}`
(``ReferenceFace::Centered``) or read from a form
(``ReferenceFace::Supplied``, ``ReferenceState::face_values``: a form in the
range space whose value on each face is the number itself). Supplied faces
work for offset references of :math:`n`-forms too: the reference's part is
then :math:`r_f` times the centered transport of the unit density. Measured
in ``tests/test_well_balanced.cpp``:

- every :math:`\alpha = (\sigma_{\mathrm{ref}} + c)\rho`, for any positive
  carrier and any :math:`c`, is transported as
  :math:`\sigma_{\mathrm{ref},f} + c` times the scheme's flux of
  :math:`\rho`, to round-off, with and without inflow data, 1D to 3D (on
  blocks at :math:`c = 0` only: their multi-resolution weights are not
  scale invariant);
- supplied face values equal to the centered ones give the operator with
  centered faces;
- GEMINA-DEC's three thermal lakes at rest (uniform buoyancy over a
  mountain; flat bottom with :math:`h^2 s` constant; uniform depth with the
  buoyancy following the mountain) are balanced to round-off in the
  collocated Lie–Poisson form: the first with every rule and no reference,
  the second with a centered ratio reference (its centered face ratio
  :math:`C/(h_L h_R)` is the secant) or the centered rule, the third with
  supplied secant face ratios and any rule. Without them WENO loses the
  second and every rule the third.

With both bounds of the ``MixingRatio`` infinite the ratio is not limited
(``ExtrusionOptions::ratio_bounds`` is not read, unlike a mixing ratio
without a reference); a finite bound turns the limiter on, see
`Limiters with a reference`_. The derivative of the offset in the
carrier is left out of the linearizations, as the carrier's is with a
mixing ratio. ``approximate_jacobian_left`` holds the face ratio times
the carrier's frozen transport plus the frozen transport of the
deviation, so the momentum term of a Lie–Poisson model sees the balanced
face values. The cost is two passes of the rule: 2.0 times the plain
apply and 1.2 times a limited mixing ratio, for every rule (2D, 64 by 64
cells).

Measured in the study (``tools/studies/well-balanced-weno/FINDINGS.md``,
section 2): in a 1D velocity form of thermal shallow water over a bump,
the lake with the buoyancy following the bottom moves at
:math:`|u| \approx 2 \times 10^{-4}` after :math:`t = 0.5` for every
rule without secant faces and stays at rest to round-off with them, from
centre values or the de Rham map; a surface pulse of :math:`10^{-3}` on
it has a 15 to 20 times smaller error with secant faces. Hydrostatic
columns of an ideal gas with constant Brunt–Väisälä frequency or two
lapse rates are balanced to round-off with secant faces (residuals
:math:`10^{-7}` to :math:`10^{-4}` of the gravity term without, second
order for the constant frequency and first order at the kink of the two
lapse rates). The
example ``examples/hydrostatic_balance.cpp`` (and ``.py``) shows both
constructions of a discrete equilibrium: centre values with the inverse
star, and a ratio reference with secant faces.

**Mapped and terrain-following grids.** The balance condition is face by
face, and on a mapped grid both densities' face values meet the same
conversion of the velocity at each face, so the secant face ratios balance a
rest state there too, with or without the geometric carrier (`Uniform
states on mapped grids: the geometric carrier`_). Ratios do not depend on
the measures, so ratio references (centered or supplied) mean the same
thing on mapped grids; supplied face values of an offset reference are
physical face densities and need the geometric carrier. Measured
(``MappedReferences.AtmosphereAtRestOverAMountain``, the study's
``mountain`` mode): the supplied secant face ratios balance a stably
stratified atmosphere over a mountain on a terrain-following grid to
round-off for every rule, with cells from centre values or the de Rham map
and with or without the geometric carrier (both densities share each
face's velocity conversion, so the face ratio does not see the map).
Without the reference the residual is 1e-2 to 1e-3 of the gravity term and
converges at first order from centre values.

.. code-block:: cpp

   // The secant face ratio -dB_h / dB_S of the rest state, in the range space of i_X on H.
   auto iS = InteriorProduct::create(F, H, ExtrusionScheme::weno(5), MixingRatio{&h},
                                     ReferenceState{&S_ref, ReferenceFace::Supplied, &h_ref, &secant});
   LieOptions lo;
   lo.mixing_ratio = MixingRatio{&h};
   lo.reference = ReferenceState{&S_ref, ReferenceFace::Centered, &h_ref};
   auto L = LieDerivative::create(flux, H, ExtrusionScheme::weno(5), lo);

.. code-block:: python

   iS = dl.InteriorProduct(F, H, dl.ExtrusionScheme(dl.Reconstruction.WENO5), carrier=h,
                           reference=S_ref, reference_carrier=h_ref, reference_face_values=secant)

Limiters with a reference
~~~~~~~~~~~~~~~~~~~~~~~~~

The limiters of the extrusion blend a face value toward a low-order one,
the upwind cell's value, which is not an equilibrium face value on a
varying reference: an active limiter would undo the balance. With a
reference they bound the face value of the total and blend toward a
balanced low-order value (on pencil and block stencils; for densities in cells cut by
walls as :ref:`described there <references-in-cut-cells>`):

- ``FaceBound::Positive`` with an offset reference. The low-order value is
  the upwind deviation carried to the face,

  .. math::

     a_L = \min\big(\max(r_f + w_u, 0), \kappa\, a_u\big), \qquad
     \hat a_f = a_L + \theta\, (r_f + \hat w_f - a_L),

  with :math:`a_u = \alpha_u` the upwind total density and :math:`\theta`
  the largest value in :math:`[0, 1]` that keeps :math:`\hat a_f` in
  :math:`[0, \kappa\, a_u]`. With :math:`\alpha_{\mathrm{ref}} = -b` (a
  lake over the bottom :math:`b`) this is the hydrostatic reconstruction
  of Audusse et al. (SIAM J. Sci. Comput. 25, 2004),
  :math:`h_L = \max(0, \eta_u - b_f)`. The positivity proof of the face
  bound only uses :math:`0 \le \hat a_f \le \kappa\, a_u`, so it stands: a
  forward Euler step under the CFL of the bound keeps the depth
  nonnegative. At an equilibrium nothing is blended unless the clamp acts
  (a face above the water), so a lake at rest has the face depths
  :math:`\eta - b_f` wherever its stencil is wet and zero behind dry
  cells. The upwind reconstruction is limited too, since :math:`r_f + w_u`
  is not bounded by the upwind cell.
- ``FaceBound::Monotone`` and ``SmoothExtrema`` with an offset reference: the
  same with the interval of either sign, between 0 and :math:`\kappa\, a_u`,
  widened for ``SmoothExtrema`` by the differences of the total slopes. In
  :math:`L_X f = i_X\, df` of a 0-form with the reference
  :math:`f_{\mathrm{ref}}`, :math:`a_u` is the slope of :math:`f` itself, so
  its new values stay in the range of their neighbours under the time step of
  `Local bounds of a 0-form <local-bounds-of-a-0-form_>`_, while the reconstruction reads the deviation.
  A state :math:`f_{\mathrm{ref}} + c` is transported as the centered scheme
  transports :math:`f_{\mathrm{ref}}` wherever the centered slope at a vertex
  lies between 0 and :math:`\kappa` times that of the upwind edge (with
  ``SmoothExtrema`` also at the extrema that the grid resolves); elsewhere the bound acts
  on the reference too, which the centered scheme would carry out of its range.

  Forms of every degree take these bounds and ``Positive``, component by
  component. Below degree :math:`n` a target has one face value per swept axis,
  so the reference has too. On block stencils of a grid with walls these need
  ``face_order`` 2 (``TypeError`` otherwise).
- Bounds of a ratio reference (a finite ``MixingRatio::lower`` or
  ``upper`` turns them on, with the ``RatioBounds`` of the scheme). The
  bounds stay bounds of the ratio :math:`\sigma = \alpha / \rho` itself (the
  deviation obeys no maximum principle). The clip toward the admissible
  interval starts from the balanced ratio
  :math:`\sigma_{\mathrm{ref},f} + (\sigma_u - \sigma_{\mathrm{ref},u})` where
  that lies in it, from :math:`\sigma_u` otherwise; the interval always
  holds :math:`\sigma_u`, so the proof of the mixing ratio stands. The
  product correction of velocity orders 4 and 6 acts on the deviation of
  the face ratios from :math:`\sigma_{\mathrm{ref},f}`, so every
  :math:`(\sigma_{\mathrm{ref}} + c)\rho` is still carried as
  :math:`\sigma_{\mathrm{ref},f} + c` times the carrier's flux where nothing
  is clipped. ``FaceBound::Positive`` then bounds the carrier's face values
  as without a reference; with both bounds infinite it throws
  ``TypeError``.
- Local bounds of a density (``MixingRatio::volume()``) with an offset
  reference. The ratio is the whole density :math:`\sigma_c = \alpha_c / |c|`
  and the reference's ratios are its densities, so the clip starts from
  :math:`r_f + w_u` where that lies in the interval of the neighbours' range,
  from :math:`\sigma_u` otherwise. Each Euler step keeps the whole density in
  that range, under the time step without a reference, while the
  reconstruction reads the deviation: a depth over topography keeps the face
  values :math:`r_f + c` of a lake at rest and gets no new extrema.
  ``lower = 0`` makes it nonnegative. The product correction is that of the
  whole density, as with an offset reference and no bounds; the centered faces
  of the reference and the supplied ones are both taken. The bounds are always
  on (the local ones need no finite ``lower`` or ``upper``).

  The bounds are those of the density and do not know the reference, so they
  act on the reference too where its own face values leave them: at every
  extremum of a hilly bottom with ``RatioBounds::Local``, which then loses the
  balance there. ``SmoothExtrema`` with ``ratio_relaxation = 1`` keeps the lake
  over extrema that the grid resolves (the default 0.5 is just short of what
  centered faces need), and ``Global`` with ``lower = 0`` over any bottom that
  is wet.

A limited face value is written as weights over the deviation plus a
constant per face, frozen together and computed in one pass of the kernel
(no second interior product, as for the unlimited offset reference
above): ``linearization`` is the frozen weights,
the constant goes to ``linearization_lift``, and
``approximate_jacobian_left`` holds both, so applied to :math:`X` it gives
:math:`i_X \alpha`. The Lie derivative's Jacobian is then approximate
(``has_exact_jacobian()`` is false, for the upwind rule too). Where the
limiter does not act the result is the composition of the unlimited
reference to round-off.

**Block stencils.** On ``Block``, ``Directional`` and ``Sector`` the same
limiters run in the block kernel. The block face value
:math:`a_0 = \lambda \cdot w + k_0` and its product terms
:math:`a_t = \lambda_t \cdot w + k_t` (velocity order 4) get constants:
for an offset reference :math:`k_0 = r_f` and :math:`k_t` the difference of
the reference's face values at the neighbours along the product axis (the
centered reference's correction), so that unlimited the face values are
those of the composition; for a ratio reference the block's face ratio is
clipped from the balanced base as above, and the ratio's part of the
product correction acts on :math:`P_t(w) + \sigma_{\mathrm{ref},f}\,
P_t(\rho)`. Measured in ``tests/test_block_reference_limiters.cpp``
(every block rule: MR-WENO3 and WENO5, the limited linear block, upwind,
and WENO5 on the directional and sector candidates): where the limiters do
not act the face values are the composition to round-off at velocity
orders 2 and 4; the depth around a dry island stays nonnegative over
SSP-RK3 runs with the bound and goes negative without it; bounded ratio
references keep the ratio in its bounds on a near-vacuum carrier under
every ``RatioBounds`` while the unbounded one leaves them; a ratio
reference at rest is kept under global bounds; and the frozen
linearizations, their transposes and the lift reproduce the operator. The
ratio family :math:`(\sigma_{\mathrm{ref}} + c)\rho` is still exact on
``Block`` at :math:`c = 0` only (its weights are not scale invariant).
In the study (``FINDINGS.md`` section 7: 2D transport for one period,
pencils against ``Block``, ``Directional`` and ``Sector``) the bounded
options keep the ratio in its bounds on every stencil and the bound keeps
depths nonnegative around a dry island, where the reference without it
makes the limited and upwind blocks negative too; local ratio bounds give
the accuracy of the mixing ratio without a reference. The ratio bounds
need the time step of their condition, which counts every outflow face
(here 0.125 per axis in 2D): at 0.2 relaxed and global bounds were left
on pencils and blocks alike.

Measured in ``tests/test_reference_limiters.cpp``: with an island in a
lake and a wave running toward it, the depth stays nonnegative over SSP-RK3
runs in 1D and 2D with the bound and goes negative without it (upwind,
WENO3, WENO5); the face depths of a lake at rest are :math:`\eta - b_f`
to round-off where the stencil is wet; bounded ratio references keep the
ratio in its bounds on a near-vacuum carrier under every
``RatioBounds``, while the unbounded reference leaves them. A ratio
reference at rest (:math:`\alpha = \sigma_{\mathrm{ref}}\rho`) stays exact
under local bounds where the reference ratio is monotone and the flow
stays away from the walls; at an extremum of the reference only global
bounds keep it exactly (local ones stop a cell from exporting a ratio
beyond its own, relaxed ones widen that by :math:`O(h^2)` only, relative
differences 3e-3 and 4e-6 at 40 cells). At a wall the local bounds see one
neighbour, so a monotone reference counts as an extremum in the cell next
to it.

Measured in the study (``tools/studies/well-balanced-weno/FINDINGS.md``,
section 4): shallow water around a dry island (with a wet/dry switch of
the momentum in the driver) keeps a lake at rest to 1e-13 for every rule
and variant; a wave running up the island keeps nonnegative depths with
the bound for every rule, with and without the reference, while without
it every upwind-biased rule makes negative depths and WENO5 with an
unbounded reference blows up. On linear transport of a ratio jump over a
smooth reference ratio on a near-vacuum carrier, the unbounded reference
leaves the bounds (by 0.6 for WENO3 at 100 cells), every bounded variant
keeps them, and relaxed or global bounds keep the unbounded reference's
accuracy (1% at 400 cells, 5 to 8% better than the mixing ratio without a
reference); local bounds cost 2 to 11%.

.. code-block:: cpp

   // The lake over the bottom b: the reference -b, depths kept nonnegative.
   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::WENO5;
   o.bound = FaceBound::Positive;
   LieOptions lo;
   lo.reference.form = &minus_b;
   auto L = LieDerivative::create(flux, H, ExtrusionScheme::create(o), lo);
   // A ratio reference with the ratio kept in [0, 2.5].
   auto iS = InteriorProduct::create(F, H, ExtrusionScheme::create(o), MixingRatio{&rho, 0.0, 2.5},
                                     ReferenceState{&S_ref, ReferenceFace::Centered, &rho_ref});

.. code-block:: python

   pos = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE)
   L = dl.LieDerivative(flux, H, pos, reference=minus_b)
   iS = dl.InteriorProduct(F, H, pos, carrier=rho, lower=0.0, upper=2.5, reference=S_ref,
                           reference_carrier=rho_ref)

Choosing a reference
~~~~~~~~~~~~~~~~~~~~

The well-balanced study (``tools/studies/well-balanced-weno/``,
``FINDINGS.md``, driver ``tests/well_balanced_study.cpp``) ran every
reference option on shallow water, thermal shallow water, hydrostatic
columns, a near-dry shore, bounded ratios, mapped grids and block
stencils. Its runs predate the defaults of `Defaults`_: "WENO5" there is
Jiang–Shu with the domain-mean epsilon, and the Z weights with the fixed
epsilon are named as such. Recommendations by situation:

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Situation
     - Use
     - Measured
   * - Rest state with one density (lake at rest in the velocity form,
       isothermal or isentropic column, uniform ratio)
     - No reference; build the cells as a discrete equilibrium (centre
       values and the star from 0-forms, `Reference states`_)
     - Steady to round-off (:math:`10^{-13}` or less) for every rule with
       or without a reference; the de Rham map of the continuous state is off by
       :math:`O(h^2)` for every rule, the centered one included (3.8e-2,
       9.9e-3, 2.5e-3 at 50, 100, 200 cells). An offset reference still
       lowers the error of a pulse over a step or a rough bottom (by 25 %
       at 200 cells), where the background's upwind face values are
       :math:`O(1)` wrong at the bottom's edges.
   * - Stratified rest state (thermal lakes with varying buoyancy,
       hydrostatic atmospheres)
     - Ratio reference with supplied secant face ratios
       :math:`-dB_h / dB_S` (`Ratio references and supplied faces`_,
       ``examples/hydrostatic_balance``)
     - Round-off (:math:`10^{-14}` to :math:`10^{-17}`) for every rule and
       resolution, from de Rham cells too except on isothermal columns;
       a pulse over thermal lake c is 18 times more accurate at 200 cells.
       A centered ratio reference leaves a second-order residual, the same
       for every rule, and is worse than WENO5 alone on a stable column
       (6.9e-6 against 2.0e-6 at 50 cells).
   * - Perturbation moving over a smooth reference with a high-order rule
     - ``ReferenceState::face_order`` 6, or at least the rule's order
       (pencils)
     - Face order 2 caps every rule at second order (1.2e-3 at 256 cells
       for every rule, 300 times WENO5 without a reference); order 4
       restores WENO5, order 6 gives the errors without a reference up to
       WENO7-Z. The default stays 2.
   * - Shore, near-dry or near-vacuum density
     - ``FaceBound::Positive`` with the offset reference :math:`-b` (the
       hydrostatic reconstruction)
     - Depth nonnegative to round-off for every rule and stencil, lake at
       rest kept to :math:`10^{-13}`. Without the bound every upwind-biased
       rule goes negative, and a reference makes it worse: WENO5 with a
       reference blows up on the 1D shore, and the limited and upwind
       blocks go negative too.
   * - Bounded ratio over a reference (tracer, entropy)
     - A ratio reference with finite ``RatioBounds``: ``Local`` near a
       vacuum edge of the carrier, ``SmoothExtrema``, ``Relaxed`` or
       ``Global`` elsewhere;
       a time step within the bounds' condition
       :math:`(1 + c)\, \kappa\, \Delta t \sum u^+ |f| \le |c|`
     - Bounds kept to round-off on every stencil (the unbounded reference
       leaves them by up to 115 next to a near-vacuum edge). Local bounds
       match the mixing ratio's accuracy; relaxed and global bounds keep
       the unbounded reference's accuracy (5 to 8 % better than the mixing
       ratio in 1D, best with WENO5-Z and the fixed epsilon) and need the
       time step: at 0.2 per axis in 2D they failed on pencils and blocks
       alike, the condition allows 0.125.
   * - Mapped or terrain-following grids
     - ``ExtrusionOptions::geometric_carrier`` for scalar :math:`n`-forms
       (needed by supplied offset faces and offset-reference bounds there)
     - Uniform states kept to round-off by every rule and stencil (without
       it up to 1e-2 on the terrain grid at 64 cells); transport 3 to 6
       times more accurate for upwind, TENO6 and PPM, 5 to 20 % less for
       WENO3 and WENO5. The secant ratio reference balances an atmosphere
       at rest over a mountain to round-off with or without it.
   * - Implicit time stepping
     - A differentiable rule with an offset or unbounded ratio reference
       and the exact Jacobian (`Exact Jacobians`_)
     - Newton 2.3 to 8 iterations per step against Picard's 3.2 to 24.5
       (Picard fails steps from CFL 4); the reference itself cuts Picard's
       iterations by 10 to 39 %. Limiters that read the reference have the
       derivative of their active branch (``Linearization::Piecewise``).
   * - Block stencils
     - The same options as on pencils (centered faces of order 2 only)
     - Bounds and positivity as on pencils; ``Directional`` and
       ``Sector`` within 1 to 4 % of ``Block`` with the WENO5 preset;
       WENO5-Z with the fixed epsilon on ``Block`` is 19 % more accurate
       with the reference at a dry shore.

Cost: an offset reference on a scalar :math:`n`-form on pencils runs in
one kernel pass (``ReferenceState::single_pass``, 1.00 to 1.11 times the
plain apply); the other cases compose two interior products (1.7 to 2.1
times), and a ratio reference costs 2.0 times the plain apply (1.2 times
a limited mixing ratio).

What a reference does not do: moving equilibria (moving water,
geostrophic balance) involve the kinetic energy and potential vorticity
operators and are not balanced by a reconstruction; partially dry cells
(a shoreline inside a cell) are left to the model.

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

Exact Jacobians
~~~~~~~~~~~~~~~

A nonlinear reconstruction gives each face density as
:math:`F = \sum_m \lambda_m(v)\, v_m`, with :math:`v` the cell values of the
pencil and :math:`\lambda` weights that depend on them. The Picard
linearization (``InteriorProduct::linearization``) freezes
:math:`\lambda`; the derivative in the form,
:cpp:func:`declib::InteriorProduct::derivative_in_form`, also differentiates
the weights:

.. math::

   \frac{\partial F}{\partial v_m} = \lambda_m + \sum_j v_j\, \frac{\partial \lambda_j}{\partial v_m}.

The reconstruction is a statement of the stencil representation, and its
derivative is generated from that statement (see
:doc:`../developer/stencil-representation`), so it is that of the code that
computes :math:`F`, to round-off, on every stencil: through the smoothness
indicators of the block candidates, the slope limiters and the
Barth-Jespersen factor :math:`\phi` of the vertex that sets it too. It is
matrix-free in both directions (its ``apply_transpose`` runs the adjoint
statements), and its matrix is generated as well.

It is the exact Jacobian when the rule is differentiable in the form
(:cpp:func:`declib::InteriorScheme::is_differentiable_in_form`):

- centered and upwind (linear; not upwind with a face bound or a mixing ratio
  above velocity order 2, whose product correction is clipped);
- without a face bound: every WENO weight rule (Jiang–Shu, Z, Z+,
  central-upwind), the adaptive-order rules, and TENO with
  ``TenoCutoff::Smooth`` and a fixed cutoff, without the MP clip and
  THINC-BVD. The epsilon may be fixed (the default of the Z weights,
  WENO-CU6, TENO and the adaptive-order family) or scaled by the domain mean
  (the presets ``WENO3`` and ``WENO5`` and the rules of order 3): the
  derivative carries the chain rule through that mean, a dense term of
  rank one per axis and component, applied matrix-free (see
  :ref:`differentiation`).

The other
rules get the derivative of their active branch and keep the
Picard Jacobian: the sharp or adaptive TENO cutoffs, the TVD
limiters, MP5, PPM, the MP clip, THINC-BVD and the block limiter (branch
selections), face bounds and mixing ratios, with a reference state too (see
:doc:`differentiation`). The absolute
values in the Z rules' :math:`\tau` (and in the global indicator of every
block rule, including :math:`\beta_1`) have kinks where two indicators
cross, where the derivative is that of one side. Block, directional and
sector stencils on grids with walls run a hand-written kernel, whose
derivative holds a domain-mean epsilon fixed.

:cpp:func:`declib::InteriorProduct::has_exact_jacobian_right` is true for
differentiable schemes without a mixing ratio (an unbounded ratio reference
is fine) and without a limiter that reads a reference, and
``exact_jacobian_right(X, alpha)`` (used by ``BilinearOperator::jacobian()``
and the composed operators) is then the derivative. So
:cpp:class:`declib::LieDerivative` and every composed operator that contains
such an interior product have exact Jacobians and adjoints, and Newton's
method converges quadratically (see the implicit benchmark below). With a
reference state the derivative is that of the deviation's reconstruction:
at :math:`w = \alpha - \alpha_{\mathrm{ref}}` for an offset reference (one
or two passes, centered or supplied faces, mapped grids) and at
:math:`w = \alpha - \sigma_{\mathrm{ref}}\rho` for a ratio reference with
an unbounded :cpp:struct:`declib::MixingRatio` (the carrier held fixed);
the reference's own part does not depend on :math:`\alpha`. A limiter that
reads the reference (``FaceBound`` with an offset reference, finite bounds
of a ratio reference) has the derivative of its active branch, for the upwind
rule too.
The tests compare the derivative with Richardson-extrapolated central
differences in 1D to 3D on pencils and blocks (:math:`10^{-7}`; the frozen
weights miss by :math:`10^{-3}` to 1), check :math:`J(\alpha)\alpha =
i_X\alpha` for the scale-invariant rules, and run the Taylor test of the
operator contract.

.. code-block:: cpp

   ExtrusionScheme::Options o;
   o.reconstruction = Reconstruction::WENO;
   o.recon.weights = WenoWeights::Z;                 // fixed epsilon by default: differentiable
   auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
   OpPtr D = ip->derivative_in_form(X, a);           // exact in the form
   auto L = LieDerivative::create(X, V, ExtrusionScheme::create(o));
   bool exact = L->has_exact_jacobian();             // true
   OpPtr J = L->jacobian(a), P = L->approximate_jacobian(a); // exact, Picard

.. code-block:: python

   r = dl.ReconstructionOptions(5, dl.WenoWeights.Z)   # fixed epsilon by default
   s = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=r)
   assert s.is_differentiable_in_form
   D = dl.InteriorProduct(XS, V, s).derivative_in_form(X, a)
   L = dl.LieDerivative(X, V, s)
   J, P = L.jacobian(a), L.approximate_jacobian(a)   # exact, Picard

**Implicit time stepping** (benchmark J.6 of the study, mode ``implicit``
of ``tests/extrusion_study.cpp``). The 1D Jiang–Shu combination on 200
cells, one period with the implicit midpoint rule, each step solved to a
relative residual of :math:`10^{-10}` by defect correction with LU on the
assembled Jacobian:

.. list-table:: Mean nonlinear iterations per step (steps not converged in 30)
   :header-rows: 1

   * - scheme
     - CFL 1, Picard
     - CFL 1, Newton
     - CFL 4, Picard
     - CFL 4, Newton
   * - WENO5 (domain-mean epsilon)
     - 8.3 (0)
     - n/a
     - 11.7 (0)
     - n/a
   * - WENO5-JS, fixed :math:`\varepsilon = 10^{-6}`
     - 13.7 (0)
     - 4.0 (0)
     - 28.1 (23)
     - 9.9 (0)
   * - WENO5-Z, fixed :math:`\varepsilon = 10^{-6}`
     - 15.9 (1)
     - 4.1 (0)
     - 29.7 (47)
     - 12.6 (0)
   * - WENO-AO(5,3), fixed :math:`\varepsilon = 10^{-6}`
     - 27.7 (142)
     - 4.6 (0)
     - 29.2 (44)
     - 12.0 (2)
   * - TENO6, smooth cutoff
     - 28.7 (182)
     - 18.5 (93)
     - 30 (50)
     - 28.1 (44)

Newton with the exact Jacobian converges quadratically for the smooth WENO
rules (3 to 4 iterations per step up to CFL 1, 2.5 to 4.5 times faster than
Picard with the same epsilon), and converges almost every step at CFL 4 to
16, where Picard stalls. The steep sigmoid of the smooth TENO cutoff makes
its Jacobian change faster than Newton's steps, so it gains little. The
domain-mean epsilon flattens the weights, so Picard converges with it in 7
to 21 iterations at every CFL number. The study's ``FINDINGS.md``
(section 8) has the whole table.

On block stencils (mode ``implicit2d``: solid-body rotation of smooth
cosine bells and of LeVeque's shapes on :math:`24^2` cells, same solver):

.. list-table:: Mean nonlinear iterations per step on blocks (steps not converged)
   :header-rows: 1

   * - scheme
     - bells CFL 1, Picard
     - bells CFL 1, Newton
     - LeVeque CFL 1, Picard
     - LeVeque CFL 1, Newton
     - LeVeque CFL 4, Picard
     - LeVeque CFL 4, Newton
   * - WENO5-Z, pencils
     - 9.8 (0)
     - 3.0 (0)
     - 15.5 (3)
     - 4.1 (0)
     - 30 (27)
     - 11.9 (0)
   * - WENO5-Z, ``Block``
     - 14.5 (0)
     - 3.0 (0)
     - 27.2 (47)
     - 4.1 (0)
     - 30 (27)
     - 15.5 (4)
   * - WENO5-JS, ``Directional``
     - 8.2 (0)
     - 2.9 (0)
     - 11.1 (3)
     - 3.5 (0)
     - 17.6 (8)
     - 5.6 (0)
   * - WENO5-Z, ``Sector``
     - 4.2 (4)
     - 2.5 (1)
     - 4.8 (3)
     - 2.5 (0)
     - 6.9 (3)
     - 4.3 (1)

Newton is as effective on the multi-resolution blocks as on pencils. The
directional and sector candidates with Z weights stay close to their
linear weights (the central weight is :math:`10^5`), so Picard converges in
a few iterations there and Newton saves about a third. Smooth TENO5 blocks
gain nothing, as on pencils (``FINDINGS.md`` section 8b).

**Implicit time stepping with a reference** (mode ``implicit`` of
``tests/well_balanced_study.cpp``, section 6 of the well-balanced study's
``FINDINGS.md``). Transport of a perturbation over a stored reference
(200 cells, implicit midpoint, a top hat or a smooth perturbation of size
0.1, CFL 1 to 16): the exact Jacobian with a reference converges like the
one without, Newton taking 2.3 to 8 iterations per step where Picard takes
3.2 to 24.5 (and fails steps at CFL 4 and above) for WENO5-JS and WENO5-Z
with :math:`\varepsilon = 10^{-6}`. The reference itself cuts Picard's
iterations by 10 to 39% and Newton's by up to 21%, since the weights see
the perturbation rather than the background. The presets with the
domain-mean epsilon keep Picard at 2 to 5.5 iterations, with or without a
reference.

Choosing a reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~

The comparison study (``tools/studies/extrusion-reconstructions/``,
``FINDINGS.md``) ran every reconstruction on the benchmarks of the sections
above. Recommendations by use, with the numbers behind them (the Z
weights, TENO and WENO-CU6 named here take the fixed :math:`\epsilon` by
default, see `Defaults`_):

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Use
     - Recommended
     - Evidence
   * - Smooth flows, energy budgets
     - ``Centered`` of order 2, 4 or 6 (with the same velocity order)
     - No numerical dissipation, an exact adjoint and energy-conserving
       advection; rates 3.97 and 5.94 in 1D. Oscillates at
       discontinuities.
   * - Smooth flows with some upwinding
     - WENO5-Z with the fixed :math:`\epsilon`; TENO6 with a fixed tiny
       :math:`\epsilon`
     - Full order at critical points (WENO5-Z 4.8e-10, a third of
       Jiang–Shu's error; TENO6 sixth order). TENO6 has no dissipation up
       to :math:`kh = 1.77` (WENO5-Z 0.88, Jiang–Shu 0.69).
   * - Discontinuous tracers in 1D and on pencils
     - TENO6 or TENO8 with a fixed tiny :math:`\epsilon`; WENO7-Z with the
       fixed :math:`\epsilon` where no overshoot is allowed
     - Jiang–Shu combination, 10 periods, L1 / overshoot: TENO8 2.77e-2 /
       0.6 %, TENO6 3.03e-2 / 0.08 %, WENO7-Z 3.09e-2 / none, MP5 3.67e-2 /
       0.02 %, WENO5-Z 4.40e-2 / 1.6 %, WENO5 (Jiang–Shu) 5.44e-2 / 3.5 %.
   * - Discontinuous tracers in 2D and 3D
     - MP5, or WENO5-Z with the fixed :math:`\epsilon` and THINC-BVD; TENO6
       with ``FaceBound::Positive``
     - Solid-body rotation, L1: WENO5-Z + BVD 0.097, TENO6 0.104
       (undershoot 14 % without a face bound), MP5 0.116, WENO7-Z 0.116,
       superbee 0.145, WENO5-Z 0.152, WENO5 (Jiang–Shu) 0.177. Split
       pencils are not bounded in 2D even with the MP clip.
   * - Positive densities, bounded mixing ratios
     - Any scheme with ``FaceBound::Positive`` for densities and
       a :cpp:struct:`declib::MixingRatio` with bounds for ratios; PPM for the cleanest mixing;
       TVD MC or superbee where no face bound is wanted. Which bound: `Choosing a limiter`_
     - The face bounds keep every scheme in range under the SSP CFL
       condition at a few per cent in L1 (MP5 0.116 to 0.127). PPM has the
       smallest real mixing without overshooting (:math:`l_r` 7.2e-5,
       :math:`l_o` 0).
   * - Bounded 0-forms
     - ``LieOptions::rate_limiter`` with an explicit step, strict or with
       ``RatioBounds::SmoothExtrema``; ``FaceBound::SmoothExtrema`` or
       ``FaceBound::Monotone`` without one; a mixing ratio of a density
       where there is one
     - :ref:`Local bounds of a 0-form <local-bounds-of-a-0-form>`: rotation
       L1 0.283 with the strict bounds of the rate, 0.310 and 0.358 with the
       face bounds, against 0.264 without a bound.
   * - Implicit time stepping
     - A differentiable rule (``is_differentiable_in_form()``): WENO5-Z or
       WENO7-Z with the fixed :math:`\epsilon` on pencils, the Z weights on
       ``Directional`` and ``Sector`` blocks
     - Implicit midpoint at CFL 1, mean Newton iterations per step 3–4
       against 11–28 for Picard; on sector and directional blocks Picard
       already needs only 3–7 with Z weights (8–18 with Jiang–Shu). MP5
       diverges at CFL 2 with Picard; the smooth TENO cutoff gains nothing
       from Newton.
   * - Vertex grids of irregular meshes
     - ``IndicatorSpace::Auto`` (the default); ``Directional`` blocks, or
       Barth–Jespersen blocks for a bounded scheme
     - Jittered grid, L1: directional 0.41, WENO5 block 0.46 (reference indicators), WENO5 with
       physical indicators 0.53 (reference 0.65), Barth–Jespersen block
       0.56, MC pencils 0.66. Every upwind-biased scheme loses the uniform
       state there by O(1) (a free-stream preserving reconstruction is in
       ``TODO.md``).

**Cost** (benchmark J.8, mode ``cost`` of ``tests/extrusion_study.cpp``,
``run_cost.sh``; one application of :math:`L_X` to a twisted
:math:`n`-form on :math:`256^2` and :math:`48^3` periodic cells, one
thread, relative to the ``WENO5`` preset, 43.6 ms in 2D and 109 ms in 3D):

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Scheme
     - 2D apply
     - 2D Picard Jacobian
     - 2D exact Jacobian
     - 3D apply
   * - Upwind, centered (orders 2 to 6)
     - 0.86–0.94
     - 2.3–3.4
     - 2.4–3.5
     - 0.86–0.92
   * - WENO3, WENO5, TVD limiters, MP5
     - 0.90–1.00
     - 2.4–3.3
     - –
     - 0.92–1.07
   * - WENO5-Z, WENO7-Z, WENO-CU6, TENO5/6, WENO-AO, CWENO-Z, PPM
     - 1.07–1.25
     - 2.9–4.3
     - 4.9–5.8
     - 1.03–1.27
   * - TENO8; WENO5-Z with the MP clip
     - 1.47; 1.32
     - 4.8; 4.0
     - –
     - 1.48; 1.31
   * - WENO5-Z with THINC-BVD
     - 2.52
     - 6.0
     - –
     - 2.26
   * - WENO5-Z with velocity order 6
     - 4.27
     - 14.6
     - 19.2
     - 10.9
   * - Barth–Jespersen ``Block``
     - 0.90
     - 3.4
     - –
     - 2.33
   * - WENO5(-Z) ``Block``
     - 3.4–3.6
     - 12.1–12.5
     - 16.4
     - 23.1–23.7
   * - ``Directional``, ``Sector`` (order 5)
     - 13.9–15.0
     - 45–51
     - 51–57
     - not run

Most of an application is independent of the reconstruction (the velocity
averages, the face loops and :math:`d`): upwind costs 0.86–0.94 of WENO5,
so among the pencil rules the choice is one of accuracy. An exact Jacobian
costs 1.3 to 1.6 times the frozen one and saves most of the Picard
iterations. What costs is velocity order 6, BVD, and the block stencils
(``FINDINGS.md`` section 9.1).

**Combining with a posteriori limiting.** Flux-corrected transport, which
blends the low- and high-order face fluxes with Zalesak's limiter, is
``LieOptions::flux_limiter`` (`Bounds inside a time step`_). Limiters that
look at a finished step, such as MOOD, live in the user's stepper, since the
library has no time stepping: the interior
product gives the face fluxes :math:`i_X \alpha` and :math:`L_X \alpha =
d\, i_X \alpha` (plus :math:`i_X d\alpha` for :math:`k < n`), so a stepper
can evaluate a high-order candidate, flag the cells that break a bound or
produce a non-finite value, and recompute the fluxes of their faces with a
low-order :cpp:class:`declib::InteriorProduct` (upwind or a limited
reconstruction) before applying :math:`d`.

Defaults
~~~~~~~~

The study set the defaults of :cpp:struct:`declib::ReconstructionOptions`
(``FINDINGS.md`` section 9.3):

- ``weights`` is ``WenoWeights::Z``: with the fixed epsilon WENO5-Z keeps
  order 5 at critical points with a third of Jiang–Shu's error and
  overshoots 1.6 % after ten periods (Jiang–Shu 3.5 %), WENO7-Z does not
  overshoot, and on directional and sector blocks the Z weights need 3 to
  7 Picard iterations per implicit step where Jiang–Shu needs 8 to 18.
- ``epsilon_scale`` is ``EpsilonScale::Auto``, which
  :cpp:func:`declib::resolved_epsilon_scale` turns into the fixed
  :math:`\epsilon = 10^{-40}` for the Z weights of orders 5 and 7,
  WENO-CU6, TENO and the adaptive-order family (on directional and sector
  candidates too), and into the domain mean for the Jiang–Shu and Z+
  weights, order 3 and the multi-resolution weights of ``Block``. With
  the fixed epsilon those rules keep their order, stop overshooting (TENO
  and WENO-CU6 by 6 to 12 %, CWENO-Z entirely) and become differentiable
  (`Exact Jacobians`_); with it the others lose an order at critical
  points (Z+ 4.1, WENO3-Z 2.1) or clip extrema (``Block``, :math:`L_1`
  11 to 34 % higher). Set ``EpsilonScale::DomainMean`` or
  ``EpsilonScale::Fixed`` to choose; names show the epsilon where it
  differs from the automatic choice (``-dm`` or ``-eps<epsilon>``).
- THINC-BVD after a rule of order 5 or 6 on the domain-mean epsilon throws
  ``Error`` unless the MP clip runs first (the THINC values amplify its
  oscillations: 52 % overshoot after ten periods); order 3 stays bounded
  with it.
- Unchanged: ``ExtrusionOptions`` defaults to ``Centered``, the presets
  ``WENO3`` and ``WENO5`` keep Jiang and Shu's weights and the domain mean,
  ``Limited`` keeps the monotonized central limiter and Barth–Jespersen on
  blocks.

Removed reconstructions
~~~~~~~~~~~~~~~~~~~~~~~

Six reconstructions that the study found dominated were removed (their
measurements stay in ``FINDINGS.md``, section 9.2 has the full reasons):

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Removed
     - Use instead
     - Why
   * - Mapped WENO weights (Henrick, Aslam and Powers)
     - ``WenoWeights::Z``
     - Same order and critical-point error as Z (4.8e-10), narrower
       resolved band (:math:`kh` 0.98 against 1.08), more overshoot for
       the same error (5.3 % against 4.4 % after one period; WENO5-Z with
       the fixed epsilon 1.6 % after ten), slower Picard iterations (15–19
       against 13–16 per implicit step), equal at order 3.
   * - WENO-ZQ and the one-dimensional multi-resolution WENO
       (``AdaptiveOrderScheme::WenoZQ``, ``MultiResolution``)
     - WENO-AO, CWENO-Z or WENO5-Z
     - Not scale invariant (their :math:`\tau` and :math:`\beta` enter at
       different powers); overshoot 4.5–5.2 % after ten periods with either
       epsilon (WENO5-Z 1.6 %, CWENO-Z none); erratic rates below 80 cells
       and 3.6–5.8 in the 3D Lie derivative; the most grid-scale
       dissipation of the order-5 rules. The multi-resolution weights of
       ``Block`` are Zhu and Shu's block rule and stay.
   * - TENO7
     - TENO6, TENO8 or WENO7-Z
     - After ten periods :math:`L_1` 3.25e-2 with 1.4 % overshoot and 3.1 %
       undershoot, where TENO6 gives 3.03e-2 / 0.08 % and WENO7-Z 3.09e-2
       without either; resolved band :math:`kh` 1.18 against 1.77 (TENO6);
       no THINC-BVD.
   * - Minmod and van Leer slope limiters
     - ``SlopeLimiter::MonotonizedCentral`` (default), Koren or superbee
     - The most diffusive TVD limiters at the same cost: ten-period
       :math:`L_1` 2.69e-1 and 1.77e-1 against MC 1.48e-1 and superbee
       3.99e-2; 2D rotation :math:`L_1` 0.49 and 0.33 (peak 0.77 and 0.93)
       against MC 0.28, superbee 0.145; minmod mixes almost four times as much as MC.
   * - Venkatakrishnan block limiter (and ``venkatakrishnan_k``)
     - Barth–Jespersen
     - More diffusive and not bounded: 2D rotation :math:`L_1` 0.388 with
       a 2.2 % undershoot against 0.309 bounded; larger :math:`K` gives
       8–12 % over- and undershoots; worse on mapped grids (jitter 0.598
       against 0.564) and in 3D (0.891 against 0.790).
   * - MLP-u1 block limiter (``BlockLimiter::MultiDimensional``)
     - Barth–Jespersen
     - Within 1–10 % of Barth–Jespersen and never better (rotation 0.310
       against 0.309, jitter 0.622 against 0.564, 3D 0.793 against 0.790),
       at 1.2 (2D) to 1.6 (3D) times its cost.

The Z and TENO weights on ``Directional`` and ``Sector`` candidates and
CWENO-Z were candidates too, and stay: the first converge in far fewer
Picard iterations than Jiang–Shu there (TENO on sectors is the most
accurate unbounded block scheme), CWENO-Z is the bounded order-5
adaptive-order rule.

Lie derivative
--------------

The Lie derivative is built by Cartan's formula,
:math:`L_X = d\, i_X + i_X\, d`, with the extrusion interior product of any
reconstruction. Both terms use the same :math:`i_X`, and
:math:`d \circ d = 0` holds exactly, so :math:`d\, L_X = L_X\, d = d\, i_X d`
exactly for every scheme: closed forms stay closed.

- :cpp:class:`declib::LieDerivative` works with every reconstruction:
  centered, upwind, WENO3 and WENO5. With WENO the weights depend on the
  form, so :math:`\alpha \mapsto L_X \alpha` is a
  :cpp:class:`declib::NonlinearOperator` for a fixed :math:`X`. Its
  ``jacobian(alpha)`` is exact when the scheme is differentiable in the form
  (`Exact Jacobians`_): centered, upwind, and the smooth rules with a fixed
  epsilon. Otherwise it is the Picard linearization, the reconstruction
  frozen at :math:`\alpha` (and at :math:`d\alpha` in the second term),
  built from ``InteriorProduct::linearization``; applied to :math:`\alpha`
  it gives :math:`L_X \alpha` exactly. ``approximate_jacobian(alpha)`` is
  always the Picard linearization. The Picard linearization leaves out the
  derivative of the weights, so Newton's method with it
  (:cpp:enumerator:`declib::JacobianMode::Approximate` in a
  :cpp:class:`declib::NonlinearSolver`) converges like a Picard iteration;
  the default, Jacobian-free Newton–Krylov preconditioned with it, converges
  faster (:doc:`solvers`).
  It is a composed operator (see `Composed operators`_), so its Jacobian
  products are forward and reverse sweeps.
- :cpp:func:`declib::lie_derivative` returns :math:`L_X` as a
  :cpp:class:`declib::LinearOperator`, with matrices, for the schemes that
  are linear in the form: centered and upwind
  (``InteriorScheme::is_linear_in_form``). It throws for WENO, and for upwind
  with a face bound above velocity order 2.

Both hold :math:`X` by reference and follow its changes; with upwind the
upwind side follows the sign of :math:`X`. On 0-forms, where
:math:`L_X q = X \cdot \nabla q`, a smooth velocity gives first order for
upwind and second order for centered and WENO with velocity order 2, as for
the interior product.

.. code-block:: cpp

   auto L  = LieDerivative::create(X, V, ExtrusionScheme::weno(5));
   Form Lq = V->zeros();
   L->apply(q, Lq);                                         // L_X q
   OpPtr J  = L->jacobian(q);                               // Picard linearization at q
   OpPtr Lu = lie_derivative(X, V, ExtrusionScheme::upwind()); // linear, assemblable

.. code-block:: python

   L = dl.LieDerivative(X, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5))
   Lq = L(q)
   J = L.jacobian(q)
   Lu = dl.lie_derivative(X, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))

Bundle-valued forms
~~~~~~~~~~~~~~~~~~~

Both accept forms valued in a bundle. Every geometry is a domain of
:math:`\mathbb{R}^n` and fibers are stored in the global Cartesian frame (see
:cpp:class:`declib::TrivialConnection`), so:

- for scalar and **trivial** bundles :math:`L_X` acts on each fiber
  component as on a scalar form (the WENO smoothness scale is computed per
  component, so the components are reconstructed independently);
- for the **tangent** and **cotangent** bundles the flow also drags the
  frame, which adds a term acting on the fiber with the velocity gradient
  :math:`G^a_b = \partial_b X^a`:

  .. math::

     (L_X T)^a = L_X (T^a) - G^a_b\, T^b, \qquad
     (L_X \omega)_a = L_X (\omega_a) + G^b_a\, \omega_b,

  so :math:`L_X Y = [X, Y]` for a vector field :math:`Y` and
  :math:`L_X\, df = d(L_X f)` for the covector-valued 0-form :math:`df`.

The discrete fiber term multiplies each cochain value by :math:`G` at the
cell center, from :cpp:class:`declib::VelocityGradient` (central differences
of the cell-center proxy of :math:`X`; one-sided through the three nearest
centers at a non-periodic boundary). It is exact for affine :math:`X`
(translations, rotations, uniform strains) and second order otherwise, so
for a non-affine :math:`X` it caps WENO at second order on tangent and
cotangent bundles. It needs a uniform grid; on a non-periodic one, give the
velocity and the form exterior values (inflow data) as for scalar forms.
Custom bundles have no Lie derivative and throw.

``LieOptions::gradient_order = 4`` lifts the cap: the gradient is then the
average over each target cell to fourth order (``VelocityGradient`` of
order 4, from the values of :math:`X` directly), and the product with the
form carries the correction for the average of a product,
:math:`\tfrac{1}{12} \partial_i G\, \partial_i T\, h_i^2` per axis along which
the cells extend, except in the cells next to a wall. The term converges at
order 4 on periodic uniform and smoothly mapped grids, for forms of every
degree on both complexes, and at 2.5 to 3 in the mean square with walls. It
needs at least five cells per axis and two ghost layers, and on a mapped
geometry a vector velocity: a flux is refused there.

.. code-block:: cpp

   auto T = M->space(FormType{1, Orientation::Straight, Bundle::tangent(2)});
   auto L = LieDerivative::create(X, T, ExtrusionScheme::weno(5)); // includes -grad X . T

Adjoint fiber term
~~~~~~~~~~~~~~~~~~

For a covector-valued volume form :math:`m` (a twisted :math:`n`-form with
straight cotangent fibers, such as a momentum density) and a velocity
:math:`u` given as a vector-valued 0-form in ``space->dual_space()``, the
fiber term can instead be built as the adjoint of the transport term
(``LieOptions::fiber = LieFiber::Adjoint``):

.. math::

   L_u m = d\, i_u m - K_m^\dagger u, \qquad K_m w = d\, i_w m,

with the reconstruction of :math:`K_m` frozen at :math:`(u, m)` (the upwind
side from :math:`u`, the WENO weights from :math:`m`) and
:math:`K_m^\dagger` the adjoint for the topological pairing. Then
:math:`d\, i_u m = K_m u`, so

.. math::

   \langle L_u m, u \rangle = \langle K_m u, u \rangle - \langle u, K_m u \rangle = 0

to round-off for every reconstruction and upwind switch: the discrete Lie
derivative does no work on :math:`u`, as in the continuum, where
:math:`-K_m^\dagger u = m_c\, \nabla u^c` is the velocity-gradient term
above. For the centered reconstruction :math:`K_m` does not depend on
:math:`u`, and :math:`(u, w) \mapsto \langle L_u m, w \rangle` is
antisymmetric. The term is linear in :math:`m` for the centered and upwind
reconstructions; for the others the Jacobian differentiates the WENO weights
too, and ``approximate_jacobian()`` freezes them. It converges at
second order for centered and WENO (first for upwind) and needs no uniform
grid.

With ``LieOptions::reference`` the reconstruction in :math:`K_m` is that of the
transport term: the face values of the deviation plus those of the reference
(centered of any ``face_order``, or supplied), limited together where a face
bound reads both. So the operator does no work on :math:`u` whatever the
reference, its face values and the limiter are, and at
:math:`m = m_{\mathrm{ref}}` without a limiter it is the centered operator for
every scheme. Its derivatives in :math:`m` are exact without a limiter that
reads the reference, else those of the active branch.
``tests/test_adjoint_fiber_reference.cpp`` checks this in 1D to 3D. Only on
block stencils of a grid with walls a face bound with a reference throws
``TypeError`` here.

On a grid with a non-periodic axis the form must be hosted on the primal
complex (``GridMapping::twisted_on_primal()``, no cut cells) and the scheme
must use second-order velocity interpolation. The frozen reconstruction
reads the exterior values of :math:`m` as inflow data, as the transport term
does, and each boundary face of the pairing, which also bounds a cell beyond
the boundary, reads :math:`u` there from the exterior values of :math:`u`;
without them the fiber term is inconsistent on the boundary cells. Without
exterior values of :math:`u` and :math:`m`, :math:`\langle L_u m, u \rangle = 0`
still holds; the data add boundary terms only. On an open box the term is
as accurate as the velocity-gradient one, up to the boundary.

.. code-block:: cpp

   auto V = M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
   Form u = V->dual_space()->from_function(u_fn, FieldKind::Components);
   LieOptions o;
   o.fiber = LieFiber::Adjoint;
   auto L = LieDerivative::create(u, V, ExtrusionScheme::weno(5), o); // <L_u m, u> = 0

.. code-block:: python

   L = dl.LieDerivative(u, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5), fiber="adjoint")

Derivative in the vector field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``LieDerivative::vector_field_jacobian(alpha)`` is the derivative of
:math:`L_X \alpha` in the vector field at fixed :math:`\alpha`, with the
reconstruction frozen at :math:`(X, \alpha)`: the linear map

.. math::

   w \mapsto d\, i_w \alpha + i_w\, d\alpha + (\text{fiber term})

from the space of :math:`X` to the space of :math:`\alpha`, built from
``InteriorProduct::approximate_jacobian_left`` (upwind side from :math:`X`,
WENO weights from the forms). The fiber term contributes
:math:`(\nabla w)^T \omega` for covectors (:math:`-\nabla w\, T` for
vectors) with ``LieFiber::Gradient``, and :math:`-K_m^\dagger` with
``LieFiber::Adjoint``, so that the map is then :math:`K_m - K_m^\dagger`,
skew in the pairing. Applied to :math:`X` (without exterior values) it gives
:math:`L_X \alpha` exactly for the centered reconstruction and for upwind and
WENO with the sign switch; a smooth upwind switch is differentiated as well,
and so are the clips of a face bound at velocity orders above 2, which the
adjoint fiber term of :math:`L_X` holds fixed.
Its pairing adjoint is the "diamond" term of Lie–Poisson brackets,
:math:`\langle L_w \alpha, \beta \rangle = \langle w, J^\dagger \beta \rangle`,
so a bracket built from the map and its adjoint is skew for every scheme.
It holds :math:`X` and :math:`\alpha` by reference, works on periodic and
open grids for forms without cut cells, and is not defined with a density.

.. code-block:: cpp

   auto L = LieDerivative::create(u, V, ExtrusionScheme::weno(3), o);
   OpPtr T = L->vector_field_jacobian(m);   // w -> L_w m, frozen at (u, m)
   OpPtr Td = T->pairing_adjoint();         // the diamond term

.. code-block:: python

   T = L.vector_field_jacobian(m)

Density-weighted velocity
~~~~~~~~~~~~~~~~~~~~~~~~~

A mass flux :math:`F` (a twisted scalar :math:`(n-1)`-form,
:math:`F(T) = \int_T \rho\, u \cdot n`) and a density :math:`\rho` (a twisted
scalar :math:`n`-form) give the velocity flux

.. math::

   X(T) = F(T) / \bar\rho(T),

with :math:`\bar\rho(T)` the average of the densities
:math:`\rho(\sigma)/|\sigma|` of the two cells beside the face
(:cpp:class:`declib::DensityWeightedVelocity`). That is the centered
reconstruction of the extrusion interior product, so for the centered
scheme with velocity order 2, :math:`i_X \rho = F` exactly and
:math:`L_X \rho = dF`: transport of :math:`\rho` by :math:`X` is the
continuity equation with mass flux :math:`F`. :math:`X` approximates the
flux of :math:`u` at second order. On a non-periodic boundary a face reads
the exterior values of :math:`\rho` if it has them and the inner density
otherwise. Exterior values of :math:`F` (inflow data for the velocity) give
exterior values of :math:`X`, divided by the densities outside the domain
interpolated to each face, so the velocity interpolation near the boundary
stays second order. ``LieOptions::density`` makes :cpp:class:`declib::LieDerivative`
take :math:`F` as its vector field and transport by :math:`F/\bar\rho`,
recomputed when :math:`F` or :math:`\rho` change; the Jacobians hold the
velocity fixed.

**Fourth-order face density.** With order 4
(``DensityWeightedVelocity::create(flux_space, density_space, 4)``,
``LieOptions::density_order = 4``), :math:`\bar\rho(T)` is the average of
:math:`\rho` over the face to fourth order, interpolated along its normal
from the four nearest cells with weights :math:`(-1, 7, 7, -1)/12`, and
:math:`X(T)` the average of :math:`u \cdot n` over the face to fourth order:

.. math::

   X(T) = \frac{1}{\bar\rho(T)} \Big( F(T) - \frac{1}{48} \sum_c
          \Delta_c \bar\rho\, \Delta_c \frac{F}{\bar\rho} \Big),

which removes the product term :math:`\tfrac{h^2}{12} \partial_c \rho\,
\partial_c u` of :math:`\langle \rho u \rangle` along each axis :math:`c`
tangent to the face, with :math:`\Delta_c` the central difference of the
neighbouring faces. Near a non-periodic boundary the interpolation shifts
to the four nearest cells on one side (reading cells beyond the boundary
only from the exterior values of :math:`\rho`) and the differences become
one-sided, so :math:`X` stays fourth order up to the boundary, with or
without exterior values; exterior values of :math:`X` are computed the same
way. It needs a rectilinear geometry, a topology stencil width of at least 2,
and on a grid with a non-periodic axis a density on the primal complex.
:math:`i_X \rho = F` then no longer holds exactly, only to fourth order.

**Advected density.** With ``LieOptions::advected_density`` the density is
the form being transported: on twisted scalar :math:`n`-forms the operator
is :math:`\rho \mapsto L_{F/\bar\rho}\, \rho`, nonlinear in :math:`\rho`
for every scheme and consistent with the mass flux (for the centered scheme
and order 2 it is :math:`dF` on a periodic grid). The velocity is a node of
the composed operator, so the Jacobians differentiate through
:math:`\bar\rho` (``DensityWeightedVelocity::jacobian()``). They are exact
for the centered scheme, and for the upwind scheme with a smooth upwind
switch. For the upwind-biased schemes the derivative of
:math:`i_X \rho` in :math:`X` keeps the reconstruction frozen
(``InteriorProduct::approximate_jacobian_left()``, which includes the
derivative of a smooth upwind switch): exact away from :math:`X = 0` for
upwind with the sign switch, Picard in the WENO weights. Not for densities hosted on the dual
complex of a grid with a non-periodic axis.

Applied to expressions, ``DensityWeightedVelocity`` is a node of
:math:`(F, \rho)` with exact first and second derivatives in both (see
:ref:`differentiation-density-velocity`), so a model can take the
velocity of a mass flux and a density as a node of its graph.

.. code-block:: cpp

   LieOptions o;
   o.density = &rho;                                          // held by reference
   auto L = LieDerivative::create(F, V, ExtrusionScheme::weno(5), o); // L_{F/rho_bar}
   Form X = (*DensityWeightedVelocity::create(F.space_ptr(), rho.space_ptr()))(F, rho);

   LieOptions a;
   a.advected_density = true;                                 // rho is the argument
   a.density_order = 4;
   auto Lrho = LieDerivative::create(F, rho.space_ptr(), ExtrusionScheme::weno(5), a);

.. code-block:: python

   L = dl.LieDerivative(F, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5), density=rho)
   X = dl.DensityWeightedVelocity(F.space, rho.space, order=4)(F, rho)
   Lrho = dl.LieDerivative(F, rho.space, dl.ExtrusionScheme(dl.Reconstruction.WENO5),
                           advected_density=True, density_order=4)

Inflow data
~~~~~~~~~~~

On a non-periodic grid the cells beyond the boundary carry no degrees of
freedom. A form can still hold values for them, *exterior values*
(:cpp:func:`declib::Form::set_exterior_values`): the de Rham map of a
continuous form over the cells of the ghost layers beyond each non-periodic
boundary, over the outer half of the dual cells cut by it, and over the
primal cells lying in a boundary plane. They are kept beside the ghosted
local vector, zero unless set, and never seen by solvers.

The extrusion interior product reads them as the densities of the cells
outside the domain, and :math:`X`'s as its values there:

- the upwind and WENO reconstructions use exterior densities only on the
  upwind side of a face, so they are **inflow data**. Where the flow leaves
  the domain the stencils stay inside: WENO5 keeps the substencils that do
  (its linear weights renormalized, third order at the last face), WENO3
  extrapolates linearly from the upwind cell and its upwind neighbour
  (second order), then the upwind cell is used;
- the centered reconstruction averages the two cells beside every face,
  whatever they are, so it stays bilinear and reads exterior values on
  both sides; give it the exact exterior (for example a manufactured
  solution) or use an upwind-biased scheme where the flow leaves;
- the velocity interpolation reads the exterior values of :math:`X` on both
  sides, so it keeps its order up to the boundary.

:cpp:class:`declib::LieDerivative` derives the exterior values of
:math:`d\alpha` from those of :math:`\alpha` (the exterior derivative of the
de Rham map is the de Rham map of :math:`d\omega`), so both Cartan terms get
inflow data. That needs one ghost layer more than the scheme reads: a
``stencil_width`` of ``scheme->stencil_width() + 1``. Applying the Lie
derivative is then affine in the form for schemes linear in it, and the
Jacobian is its linear part. ``lie_derivative`` and ``fix_left`` ignore the
form's exterior values.

A primal-hosted :math:`k`-form, :math:`k < n`, has cells in the boundary
itself, such as the wall vertices of a 0-form. They are degrees of freedom,
so :math:`d\alpha` on the first cells outside reads the form's own values
there, and the data only beyond the boundary: with upwind in 1D the vertex on
an inflow wall obeys :math:`\dot f_0 = -u\,(f_0 - g(-h))/h`. Wall values that
differ from the data are carried away, so a form that starts from another
state takes the data after a few cells' crossing time. The Jacobian holds this
dependence, which the linear operator ``lie_derivative`` (no data) leaves
out.

The cells next to an inflow wall follow the data at the times they are set.
In a Runge-Kutta method, moving data set at the stage times
:math:`t + c_i \Delta t` lower the order in time to two at a fixed Courant
number (measured with SSPRK3, for 0-forms on both complexes and for
primal-hosted 1-forms). Data that follow the stages of the method keep its
order: for SSPRK3 :math:`g`, :math:`g + \Delta t\, g'` and
:math:`g + \tfrac{\Delta t}{2} g' + \tfrac{\Delta t^2}{4} g''` at the start of
the step.

Forms hosted on the dual complex (straight forms with
``twisted_on_primal``, twisted forms with ``straight_on_primal``) have
cells cut in half by the boundary. Their boundary pieces in it close the
scheme:

- the pieces carry the flux :math:`i_X\alpha`. On inflow faces it comes
  from the inflow data (the outer half of the cut cell and the cells beyond
  it, extrapolated to the boundary); on outflow faces it is extrapolated
  from the faces parallel to the boundary at :math:`h/2, 3h/2, 5h/2`
  (quadratic; linear for upwind, which keeps the divergence on the half
  cell consistent). The outflow part is linear in :math:`\alpha` and part
  of the Jacobian;
- :math:`d\alpha` on a cut cell reads the trace of :math:`\alpha` on its
  piece, extrapolated from the inflow data beyond the boundary;
- where a face is cut along another axis too (near corners and edges), the
  densities beyond the boundary are interpolated to its part inside the
  domain.

On a half cell the flux through the inner face keeps the scheme's own
error, which no longer cancels against the boundary piece, so relative to
the values of :math:`k`-forms, :math:`k \ge 1`, the error on the cut cells is
first order (zeroth for upwind, whose cut-cell average sits a quarter cell
from the face; that is bounded, and first order once integrated in time).
0-forms have no cut cells and keep the order of the outflow closure (their
face bounds and the outflow trace: :ref:`Local bounds of a 0-form
<local-bounds-of-a-0-form>`). The
extrapolations read three cells beyond the boundary, so dual-hosted forms
need a ``stencil_width`` of at least 3. The
operators keep the velocities at the walls until the velocity field changes,
and leave these terms out for forms without exterior values.

Mixing ratios, local bounds and the flux limiter work on the cut cells too:
:ref:`Cells cut by walls <bounds-in-cut-cells>`. :cpp:class:`declib::WallFlux` gives
the fluxes through the boundary pieces of a density's cells by themselves.

Without exterior values the exterior is zero: upwind-biased schemes see
zero inflow. Time-dependent inflow data are set before each evaluation.

With uniform dual cells on a bounded axis (see :doc:`structured-grids`) the
primal cells against the walls are :math:`3h/2` wide and their dual vertices
lie :math:`h` from the wall. The roles of the two complexes swap:

- **primal-hosted forms** now have the irregular cells. Within a few faces
  of the wall the reconstructions are built from the cells' actual extents:
  the centered one from the polynomial through the cells around the face
  (matched so that differences of neighbouring faces stay second order),
  WENO3 and WENO5 from the non-uniform candidate polynomials, their linear
  weights and the Jiang-Shu smoothness indicators on the actual widths; the
  velocity interpolation of order 2, 4 or 6 uses Lagrange weights at the
  actual positions (shifted inwards where the centred stencil would leave
  the data); the fourth-order product correction uses the actual widths.
  Centered, WENO3 and WENO5 keep the rates they have with uniform primal
  cells. Upwind reads the piecewise constant density of a :math:`3h/2` cell
  at a face :math:`h/4` off its centre, so for :math:`k \ge 1` its Lie
  derivative has a bounded error next to the wall that does not shrink with
  :math:`h` (as on the half cells above; first order once integrated in
  time);
- **dual-hosted forms** see cells of width :math:`h` up to the wall: the
  inner part of a cut cell is a whole cell of width :math:`h`, and so is its
  outer part, which the reconstructions read before the cells beyond it.
  The boundary pieces extrapolate from the faces at :math:`h, 2h, 3h`. The
  trace of :math:`\alpha` now splits the cut cells of :math:`d\alpha` into
  two parts, so its extrapolation error enters 0-forms (second order rather
  than third for WENO5); :math:`k`-forms, :math:`k \ge 1`, stay first order
  next to the wall.

Everything else (the fixed-argument operators, adjoints, linearizations,
assembled matrices, :cpp:class:`declib::ProxyReconstruction`,
:cpp:class:`declib::VelocityGradient` and the fourth-order
:cpp:class:`declib::DensityWeightedVelocity`) reads the same positions, so
the layouts can be mixed freely across axes.

The shifted layouts (``ShiftedDual`` and ``ShiftedBoth``) move vertices
within two cells of each wall. The kernels read their positions the same
way, within three cells of the wall. Centered and WENO5 keep their rates on
both families. WENO3 approaches first order from below for :math:`k \ge 1`
(also for dual-hosted forms). Upwind behaves as with uniform primal cells on
``ShiftedDual``, whose primal cells stay uniform, and as with uniform dual
cells on ``ShiftedBoth``, whose primal cells next to the wall are
:math:`0.86h` and :math:`1.14h` wide.

.. code-block:: cpp

   // Open box, one ghost layer more than WENO5 reads.
   //   o.boundary.fill(stag::Boundary::Ghosted); o.stencil_width = 4;
   Form X = XS->from_vector_field(u, FieldKind::Components);
   X.set_exterior_values(u, FieldKind::Components);   // velocity outside
   Form a = V->from_function(g);
   a.set_exterior_values(g);                           // inflow data
   auto L = LieDerivative::create(X, V, ExtrusionScheme::weno(5));
   L->apply(a, out);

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
conserved to round-off. The test suite checks this; the program is
:download:`examples/advection.cpp <../../examples/advection.cpp>`.

.. literalinclude:: ../../examples/advection.cpp
   :language: cpp
   :start-at: // The skew advection operator
   :end-at: OpPtr A =

:cpp:class:`declib::SkewLieDerivative` builds this split form
:math:`S = \tfrac12 (A - M^{-1} A^\dagger M)` from the centered
:math:`L_X` for any degree on periodic grids. On a grid with a non-periodic
axis it supports 0-forms hosted on the primal complex (scalar or trivial
bundle) and adds the summation-by-parts boundary terms. With :math:`A_E`
the centered :math:`L_X` whose exterior values are extrapolated linearly
from the boundary vertex and the next one in, :math:`M A_E + A_E^T M = B`
is nonzero only on the boundary vertices, and diagonal for a constant
:math:`X`, where :math:`B_{ii} = X \cdot n` times the dual face of the
vertex: the classical SBP(2,1) closure, one-sided first-order differences
on the boundary rows and second order globally. The diagonal
:math:`B_{ii} = 2 M_{ii} (A_E)_{ii}` splits by sign into outflow and inflow
parts, and the inflow data :math:`g` are the exterior values of the
argument on the boundary vertices:

- ``SkewInflow::Sat``:
  :math:`L\alpha = S\alpha + \tfrac12 M^{-1}(B_\text{out}\alpha +
  B_\text{in}(2g - \alpha))`, whose energy rate is the outflow loss, the
  data's inflow and a dissipative penalty
  :math:`\tfrac12 (\alpha - g)^T B_\text{in} (\alpha - g) \le 0`
  (``boundary_energy_rate()``);
- ``SkewInflow::Strong``: :math:`S\alpha + \tfrac12 M^{-1} B_\text{out}\alpha`
  with zero rows on the inflow vertices, which the caller sets to the data
  with ``impose_inflow()`` after every stage.

The closure is assembled once, by probing :math:`L_X` with extrapolated
exterior values of a few colored sets of boundary vertices, so :math:`X` must
stay fixed. For forms whose cells extend along an axis the extrapolation
along it is constant, zeroth order locally, and a linear one makes
:math:`B` indefinite, so other degrees are refused on non-periodic grids.

The operator is affine in :math:`\alpha`, with exact derivatives in the
inflow data, so behind :cpp:func:`declib::with_exterior_values` (and
:cpp:func:`declib::impose_inflow` for the strong condition) the data are a
differentiable input. In Python:

.. code-block:: python

   L = dl.SkewLieDerivative(X, V, inflow=dl.SkewInflow.STRONG)
   L.impose_inflow(a)                  # in place, on a form
   rate = L.boundary_energy_rate(a)
   y = L(L.impose_inflow(dl.with_exterior_values(x, data)))   # as graph nodes

Pointwise operations
--------------------

A cochain value is a point value only for 0-forms (primal or dual, values
at vertices), and an integral of a density only for :math:`n`-forms.
Pointwise algebra and special functions are defined on exactly those: a
function :math:`f` acts on the values of a 0-form and on the densities of
an :math:`n`-form, with the result multiplied back by the cell measure,

.. math::

   F(x)_i = f(x_i) \quad (k = 0), \qquad
   F(x)_i = |\sigma_i|\, f\!\left(\frac{x_i}{|\sigma_i|}\right) \quad (k = n),

so that the de Rham map of a constant :math:`c` goes to that of
:math:`f(c)` on both. Two arguments combine the same way,
:math:`z_i = |\sigma_i|\, g(x_i / |\sigma_i|, y_i / |\sigma_i|)`; both must
have the same type. The measures (half and quarter dual cells at the
boundary included) are :cpp:func:`declib::pointwise::cell_measures`; a
space computes them once and keeps them, so pointwise operations on
:math:`n`-forms read a stored vector.
Vector-valued forms act componentwise. Every other degree, and spaces on the
boundary, raise ``TypeError`` when the operation is built: a product of
forms of other degrees is a wedge product. The result has no natural
boundary data or exterior values, and those of the arguments are not read.

The functions are :cpp:class:`declib::PointwiseMap` (one argument, a
:cpp:class:`declib::NonlinearOperator`) and
:cpp:class:`declib::PointwiseBinaryMap` (two arguments), each evaluated by
one Kokkos kernel over the owned values:

- built in, one argument: ``exp``, ``log``, ``sqrt``, ``sin``, ``cos``,
  ``tan``, ``asin``, ``acos``, ``atan``, ``sinh``, ``cosh``, ``tanh``,
  ``abs`` (:cpp:enum:`declib::PointwiseFunction`) and the power
  :math:`x^p` (:cpp:func:`declib::PointwiseMap::power`);
- built in, two arguments: sum, difference, product, quotient, power
  :math:`a^b`, ``atan2``, ``min`` and ``max``
  (:cpp:enum:`declib::PointwiseBinary`);
- your own: any Kokkos-callable functor with its derivative (or partial
  derivatives), ``PointwiseMap::create(space, f, df, name)``.

Domain errors are not checked (the logarithm of a negative density is NaN).
``abs`` uses the derivative 1 at 0, and ``min`` and ``max`` give the
derivative to the first argument where the arguments are equal.

**Jacobians.** The Jacobian of a pointwise map is the diagonal operator
:math:`\operatorname{diag}(f'(x_i / |\sigma_i|))` (the measures cancel),
and :cpp:func:`declib::PointwiseBinaryMap::jacobian` gives the diagonal
partial derivative with respect to either argument. They are exact,
diagonal, their own transposes, assemble to diagonal matrices, and hold
their arguments by reference like the frozen operators above.
:cpp:func:`declib::diagonal` builds such an operator from any form.

**On forms.** ``declib::pointwise`` has the same functions on forms,
returning new forms, and a scalar argument stands for the de Rham map of
that constant (:cpp:func:`declib::pointwise::constant`). The arithmetic
operators on :cpp:class:`declib::Form` follow the same rules: sums,
differences, negation and scalar multiples are the cochain operations and
accept any degree, while products and quotients of two forms and sums with a
scalar are pointwise.

.. code-block:: cpp

   using namespace declib;
   const auto V = M->space(0, Orientation::Straight);
   Form u = V->from_function(omega);
   Form r = u * (1.0 - u);                     // logistic reaction
   Form e = pointwise::exp(-2.0 * u) + 1.0;
   auto F = PointwiseMap::create(V, PointwiseFunction::Tanh);
   OpPtr J = F->jacobian(u);                   // diag(1 - tanh(u)^2)
   auto cube = PointwiseMap::create(
       V, KOKKOS_LAMBDA(Scalar s) { return s * s * s; },
       KOKKOS_LAMBDA(Scalar s) { return 3 * s * s; }, "cube");

.. code-block:: python

   from declib import pointwise as pw
   r = u * (1.0 - u)
   e = pw.exp(-2.0 * u) + 1.0
   J = dl.PointwiseMap(V, "tanh").jacobian(u)
   # A Python function, evaluated on the host with NumPy (slow):
   cube = dl.PointwiseMap(V, lambda s: s**3, lambda s: 3 * s**2)

Value-wise operations
---------------------

Some schemes weight their cochains one coefficient at a time on forms of
other degrees: a temperature averaged to the edges divides the edge values
of a flux, a conductivity per face multiplies the face values of a force, a
mask switches off the edges on a wall. A coefficient of a :math:`k`-form
for :math:`0 < k < n` is an integral over a :math:`k`-cell, not a point
value, so such an operation is not a function of the represented field. It
is still an operator on cochains, and as one it belongs in a graph
(:ref:`composed operators <composed-operators>`) with its derivative.
Value-wise operations provide it:

.. math::

   F(x)_i = f(x_i), \qquad z_i = g(x_i, y_i),

on forms of any degree, on the domain or on a boundary, with no cell
measures. They are :cpp:func:`declib::PointwiseMap::on_values`,
:cpp:func:`declib::PointwiseMap::power_on_values` and
:cpp:func:`declib::PointwiseBinaryMap::on_values`, the same built-in
functions, kernels, Jacobians and conventions as the pointwise maps above,
and the functions of ``declib::valuewise`` (Python
:mod:`declib.valuewise`) on forms and on expressions: ``exp``, ``log``,
``sqrt``, the trigonometric and hyperbolic functions, ``abs``,
``pow(x, p)``, ``pow(x, y)``, ``multiply``, ``divide`` (also ``divide(c,
x)``), ``atan2``, ``min``, ``max`` (also with a constant), ``plus(x, c)``
and ``constant(space, c)``. On 0-forms they agree with the pointwise
functions; on :math:`n`-forms they do not, since those act on densities.
The arithmetic operators ``*`` and ``/`` of forms and expressions stay
pointwise: a value-wise product is always written as one.

A function that is not built in is given as Kokkos-callable functors,
``PointwiseMap::on_values(space, f, df, name)`` in C++: the node's
derivative is exact. With the second derivative,
``on_values(space, f, df, d2f, name)``, the node's derivative is again a
value-wise map, so composed operators differentiate it twice (the
Jacobian of a gradient, as for an energy whose gradient is taken by the
reverse sweep). A cold curve interpolated from a table, for example:

.. code-block:: cpp

   struct Cold { /* table */ KOKKOS_FUNCTION Real operator()(Real rho) const; };
   auto e_cold = PointwiseMap::on_values(V, Cold{0}, Cold{1}, Cold{2}, "cold energy");

.. code-block:: cpp

   // Edge weights |star| C / T from a temperature averaged to the edges.
   const Expr Tbar = (*wedge)(T, Expr::constant(valuewise::constant(V1, 1)));
   const Expr k = valuewise::divide(Expr::constant(star_weights), valuewise::abs(Tbar));
   const Expr flux = valuewise::multiply(k, (*d0)(a));

.. code-block:: python

   from declib import valuewise as vw
   k = vw.divide(star_weights, vw.abs(Tbar))
   flux = vw.multiply(k, d0(a))

Two operators complete such schemes. :cpp:func:`declib::layout_identity`
(Python :py:func:`declib.operators.layout_identity`) maps the coefficients of one space
to another space with the same layout, :math:`y_i = x_i`: the dual faces
and the primal edges of a straight-on-primal grid, for example, which a
scheme may pair one to one. It is not a map of fields; it refuses spaces
whose global or local sizes differ. :cpp:func:`declib::transpose_left` and
:cpp:func:`declib::transpose_right` give the transpose of a bilinear
operator in one argument as a bilinear operator,
:math:`T(b, w) = B(\cdot, b)^T w`, so that a graph can apply the transpose
of an operator that depends on the state, as in the symmetric form
:math:`L(x)^T W L(x)\, a` of a dissipative bracket. When :math:`B` is
bilinear, so is :math:`T`, with exact partial derivatives; graphs
differentiate it like any other bilinear node.

Per-cell algebra of bundle-valued forms is a linear node too.
:cpp:func:`declib::fiber_map` (Python :py:func:`declib.operators.fiber_map`)
applies the same matrix to the fiber values of every cell,
:math:`y_{c,r} = \sum_k M_{rk} x_{c,k}`, between two spaces with the same
cells: a row of ones sums the components of a momentum density into a
scalar density on the same cells, its transpose copies a scalar density to
every component, and a constant square matrix rotates them (a Coriolis
term). With value-wise products, the kinetic energy of shallow water,
:math:`\tfrac12 \sum_c |m_c|^2 / h_c`, is one graph:

.. code-block:: cpp

   const OpPtr sum = fiber_map(Vm, Vh, {1, 1}), copy = fiber_map(Vh, Vm, {1, 1});
   const ScalarExpr K = 0.5 * sum_of((*sum)(valuewise::divide(valuewise::multiply(m, m), (*copy)(h))));

Schemes that freeze their upwinding or reconstruction weights at the state,
:math:`T(u, q)\, w` with :math:`T` linear in :math:`w`, are written with
:cpp:func:`declib::frozen_apply`. It takes an operator that reads forms it
holds by reference (an ``approximate_jacobian_left()`` or a
``vector_field_jacobian()``), the expressions of those coefficients, and
:math:`w`. Before each use the node copies the coefficients into the forms
(skipped, on all ranks alike, when a form already holds the same input
vector, by PETSc object id, at the same state), so :math:`T` and its pairing adjoint :math:`T^\dagger` built on the same
forms are evaluated at the same coefficients in one graph, and a bracket
written with them stays skew. The node is linear in :math:`w` with
derivative :math:`T`; its coefficients have no derivative, so exact
Jacobians name the node and approximate ones freeze them (a Picard
linearization). The linearizations of an interior product
(``linearization()``, ``approximate_jacobian_left()`` with the sign switch and
the derivative of a limiter's clips, and their pairing adjoints), ``LieDerivative::vector_field_jacobian()``, and
compositions, sums, scalings, transposes and pairing adjoints of them with
operators that read no forms (such as :math:`d P K`) are the exception:
``frozen_apply`` lowers them to nodes of the coefficient expressions (the
frozen extrusion node of :ref:`differentiation-frozen-transport` and the
nodes of :ref:`differentiation-lowered-transports`), differentiable in
them, and approximate Jacobians still freeze the coefficients. In Python,
:func:`~declib.composed.frozen_apply` takes the operator, a list of ``(form, expression)``
pairs and :math:`w`; the expression keeps the held forms alive:

.. code-block:: python

   Xh, ah = XS.zeros(), V.zeros()
   T = dl.LieDerivative(Xh, V, weno).vector_field_jacobian(ah)
   y = dl.frozen_apply(T, [(Xh, X), (ah, a)], w, "transport")

.. _composed-operators:

Composed operators
------------------

A :cpp:class:`declib::ComposedOperator` is an operator given by an
expression of other operators: linear, bilinear and nonlinear operators,
linear combinations and pointwise operations, combined freely. The
expression is a graph of :cpp:class:`declib::Expr` nodes. Its leaves are
*arguments*, the unknowns (``Expr::argument(space)``), and *parameters*,
forms held by reference (``Expr::parameter(form)``) or owned constants
(``Expr::constant(form)``). Calling an operator on expressions builds a
node instead of computing a form:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Expression
     - Node
   * - ``(*A)(x)``, ``(*B)(a, b)``, ``(*F)(x)``
     - a linear, bilinear or nonlinear operator applied
   * - ``x + y``, ``x - y``, ``-x``, ``2.0 * x``, ``x / 2.0``
     - linear combinations (any degree)
   * - ``x * y``, ``x / y``, ``x + 1.0``, ``pointwise::exp(x)``, ``pow(x, p)``
     - pointwise operations (0-forms and :math:`n`-forms only)
   * - ``valuewise::multiply(x, y)``, ``valuewise::exp(x)``, ...
     - value-wise operations (any degree; see above)

Spaces are checked when a node is built, which throws ``TypeError`` for a
mismatch, so a composed operator that exists is well typed. Using the same
expression twice shares its node: it is evaluated once per application.
``ComposedOperator::create(output, {arguments...})`` lists the arguments in
order; an argument the output does not depend on is allowed, and a node that
depends on an unlisted argument is a ``TypeError``.

**Structure.** The graph is analysed when the operator is built, tracking the
polynomial degree of every node in the arguments (linear operators keep the
degree, combinations take the union, bilinear operators and pointwise
products add degrees; anything else that depends on an argument is
nonlinear). :cpp:func:`declib::ComposedOperator::structure` reports
``Constant``, ``Linear``, ``Affine`` (linear plus a part independent of the
arguments), ``Bilinear`` (two arguments, linear in each, every term
depending on both) or ``Nonlinear``. The operator then has views:

- ``as_linear()``, a :cpp:class:`declib::LinearOperator` for a linear
  operator of one argument: its action evaluates the graph; transposes and
  assembly come from its Jacobian, which does not depend on the point.
- ``as_bilinear()``, a :cpp:class:`declib::BilinearOperator`, whose
  ``fix_left(a)`` and ``fix_right(b)`` are the partial derivatives at the
  fixed argument.
- ``as_nonlinear()``, a :cpp:class:`declib::NonlinearOperator` for any
  operator of one argument.

Interior products count as bilinear only when the scheme is
(``InteriorScheme::is_bilinear``, centered): the upwind side depends on the
sign of :math:`X`, and WENO weights also on the form, so those are
nonlinear in the corresponding argument
(:cpp:func:`declib::BilinearOperator::is_linear_in_left`,
:cpp:func:`declib::BilinearOperator::is_linear_in_right`).

**Jacobians.** The partial derivative with respect to argument :math:`j` is
built by the chain rule from the local derivative of every node: the
operator itself for a linear node, ``fix_right(b)`` and ``fix_left(a)`` for a
bilinear node, ``jacobian(x)`` for a nonlinear node, the diagonal partial
derivatives for a pointwise node. It is available three ways, which agree:

- :cpp:func:`declib::ComposedOperator::apply_jacobian`, a forward sweep
  through the graph (Jacobian-vector product);
- :cpp:func:`declib::ComposedOperator::apply_jacobian_transpose`, a reverse
  sweep (vector-Jacobian product, the adjoint used for reverse-mode
  differentiation), which accumulates over shared nodes and gives the
  transposed partial derivatives for every argument at once;
- :cpp:func:`declib::ComposedOperator::jacobian`, an
  :cpp:type:`declib::OpPtr` holding the point by reference, whose action and
  transpose are the sweeps and whose matrix is assembled from the algebra of
  the local operators (sums and products of their matrices). It follows later
  changes of the arguments and parameters, and ``assemble_into`` refills a
  matrix after such a change.

**Exact and approximate linearizations.** ``jacobian(x, kind)`` takes a
:cpp:enum:`declib::Linearization`. ``Exact`` (the default) is the true
derivative and throws ``TypeError`` naming a node that has none, such as an
interior product with WENO weights in its form argument;
:cpp:func:`declib::ComposedOperator::has_exact_jacobian` says whether every
node has one. ``Approximate`` uses the exact derivative where a node has one
and otherwise the node's cheaper linearization:
``NonlinearOperator::approximate_jacobian`` or
``BilinearOperator::approximate_jacobian_left`` and
``approximate_jacobian_right`` (for the interior product, the
reconstruction frozen at the current form,
``InteriorProduct::linearization``; a nonlinear dependence with no
approximation is dropped). A node can override this choice for approximate
Jacobians with ``expr.linearized(rule)``; ``expr.frozen()`` drops the
node's derivative entirely, treating it as a constant, which gives Picard
linearizations and preconditioners. Rules do not affect exact Jacobians or
the value of the operator.

**Several outputs.** ``ComposedOperator::create({G0, G1, ...}, {arguments...})``
builds an operator with several outputs, evaluated together in one pass over
the graph so that shared nodes are computed once. It maps a
:cpp:class:`declib::MultiForm` of the arguments
(:cpp:func:`declib::ComposedOperator::domains`) to one of the outputs
(:cpp:func:`declib::ComposedOperator::ranges`). Its Jacobian at a multi-form
:math:`x` is a :cpp:class:`declib::MultiOperator` with block
:math:`(i, j) = \partial G_i / \partial x_j`, null where output :math:`i`
does not depend on argument :math:`j` in the graph. Its action is one forward
sweep for all blocks, its transpose one reverse sweep, and its blocks
assemble from the operator algebra as above, so the ``MATNEST`` of a coupled
system comes straight from the expressions. ``apply_jacobian`` and
``apply_jacobian_transpose`` take multi-forms too, and ``as_multi_linear()``
turns a linear operator of any number of arguments and outputs into a block
operator. The views of one form (``as_linear``, ``as_bilinear``,
``as_nonlinear``, ``jacobian(x, j)``) need a single output. A block of an
approximate Jacobian is null also when the approximation drops every path
from the argument to the output (frozen nodes, or a dependence with no
approximation), so the ``MATNEST`` holds no zero blocks.

.. code-block:: cpp

   // A coupled system in (p, u): G0 = p p + p/2, G1 = p ^ u + d p, G2 = d u.
   Expr p = Expr::argument(V0, "p"), u = Expr::argument(V1, "u");
   auto G = ComposedOperator::create({p * p + 0.5 * p, (*w)(p, u) + (*d0)(p), (*d1)(u)}, {p, u});
   MultiForm x(G->domains()), y(G->ranges());
   G->apply(x, y);
   MultiOpPtr J = G->jacobian(x);         // 3x2; blocks (0, 1) and (2, 0) are null
   Mat K = J->assemble();                 // MATNEST

.. code-block:: python

   p, u = dl.Expr.argument(V0, "p"), dl.Expr.argument(V1, "u")
   G = dl.ComposedOperator([p * p + 0.5 * p, w(p, u) + d0(p), d1(u)], [p, u])
   x = G.domain_space.zeros()
   y, J = G(x), G.jacobian(x)

Natural boundary data and exterior values are data of the argument forms:
nodes that read the arguments directly see them, and the Jacobians are the
linear part, as for the operators they are built from.
:cpp:class:`declib::LieDerivative` is a composed operator
(``LieDerivative::composed``) with the form as argument and :math:`X` as a
parameter.

.. code-block:: cpp

   using namespace declib;
   // G(f) = exp(f) f and H(f) = f ^ d f, on straight 0-forms.
   auto w = Wedge::create(V0, V1, CupProduct::create());
   auto d0 = ExteriorDerivative::create(V0);
   Expr f = Expr::argument(V0, "f");
   auto G = ComposedOperator::create(pointwise::exp(f) * f, {f});
   auto H = ComposedOperator::create((*w)(f, (*d0)(f)), {f});

   // L(a) = d i_X a + i_X d a + nu a, upwind, as a linear operator.
   Expr a = Expr::argument(V1, "a"), X = Expr::parameter(flux, "X");
   auto L = ComposedOperator::create((*d1)((*ip1)(X, a)) + (*ip2)(X, (*dV)(a)) + nu * a, {a});
   OpPtr A = L->as_linear();            // assemble, transpose, pairing adjoint
   OpPtr J = G->jacobian(u);            // exact, assemblable
   G->apply_jacobian_transpose(u, r, z); // reverse sweep: z = DG(u)^T r

.. code-block:: python

   from declib import pointwise as pw
   f = dl.Expr.argument(V0, "f")
   G = dl.ComposedOperator(pw.exp(f) * f + 2.0 * f, [f])
   J = G.jacobian(u)                      # exact
   Jp = G.jacobian(u, kind=dl.Linearization.APPROXIMATE)
   G.apply_jacobian_transpose(u, r, z)   # reverse sweep: z = DG(u)^T r
   F = G.as_nonlinear()

**Evaluation.** Chains of pointwise operations and linear combinations on
0-forms or :math:`n`-forms of one type run as one fused Kokkos kernel: in
:math:`e^{2u + 1} - u` the scaling, the shift, the exponential and the
difference are one pass over the values, and its Jacobian a diagonal
operator computed in one pass by forward-mode differentiation of the chain.
A chain of linear combinations only runs on the coefficients, so it needs
no cell measures and fuses on every geometry (an annulus too, where the
diagonal Hodge star that gives pointwise values is refused). Chains of
value-wise operations fuse the same way on forms of any degree, with the
linear combinations between them; a chain holds pointwise or value-wise
operations, not both, and on :math:`n`-forms an expression that mixes them
runs as consecutive chains. A value read twice, an output, or a node with its own linearization rule
ends a chain, so the shared node and the rules keep their meaning;
:cpp:func:`declib::ComposedOperator::num_nodes` counts the nodes evaluated.
Intermediate forms are taken from a pool and returned as soon as their last
reader has run, so a long expression needs about as many temporaries as its
widest level, not one per node. Assembled Jacobians are built once as an
operator expression whose local derivatives are refilled at each new point,
and ``assemble_into`` keeps the symbolic phase of the matrix products (see
:cpp:func:`declib::LinearOperator::symbolic_products`): a Newton step redoes
only the numeric phase.

**Generated kernels.** With
``ComposedOptions{Evaluation::Compiled}`` (Python:
``evaluation="compiled"``), the default, the operator lowers its graph to the stencil
representation (:doc:`../developer/stencil-representation`), writes
Kokkos kernels for it and compiles them at run time on first use, with the
compiler, flags and Kokkos that built the library. Consecutive lowered
nodes run as one kernel: an intermediate value that only later nodes of
the same kernel read is recomputed where it is read instead of being
stored (inlined), and a kernel ends where reading such values would need
more ghost layers than the grid has (give the topology a larger
``stencil_width`` to fuse more), where a cost model finds that
recomputing a value at each offset it is read at costs more than storing
it and reading it back (materializing it: :math:`e^u` or a reconstructed
flux read by d at every neighbour, while :math:`d u` inside a Laplacian
stays inlined), or at a node that reads one of its values and has no
lowering (the inverses of the non-diagonal stars, the TRiSK closures, the
extrusion on mapped grids, ...; the list is in
:doc:`../developer/stencil-representation`), which still runs node by
node. The collocation stars, a product of sparse factors with a fixed
number of Chebyshev sweeps, run as a sequence of kernels of their own,
also apart from their neighbours; on host backends in 3D with walls, where
their matrices are faster, those run instead (the PETSc option
``-declib_chains always`` runs the kernels there too, ``never`` the
matrices everywhere). A node without a lowering that reads none of the
kernel's values runs before it and does not end it.

On host backends the cost model has a third choice: a value read at a
few offsets, such as a reconstructed face value read by the two cells
that share the face, is computed once per point into a rolling buffer of
the loop that reads it (buffered), without a form of its own or a second
kernel. The values inside a Lie derivative composite and the TRiSK PV
flux's edge values are buffered or inlined the same way.

The transpose of a derivative with a wide stencil (WENO, limited
reconstructions) first stores the partial derivatives of every face, then sums
them against the covector. The stored partials do not depend on the covector and
are kept until the state changes, so further applications at one state, as in a
Krylov solve or an adjoint sweep, run the sums alone: 0.2 in place of 1.6 ms for
WENO5-Z between walls on :math:`128^2` cells. What counts as a change is the
state counter that PETSc keeps for each vector. Code that writes into the
memory of a vector through a pointer it kept has to raise it
(``PetscObjectStateIncrease``). ``explain()`` lists what is stored and whether it
is kept.

The derivative itself, and the transposes that could do without, store their
partials at the first application at a state in the same way. A Krylov solve at one
state then takes 0.16 in place of 1.5 ms for each further application of the
derivative in the density of WENO5-Z between walls on :math:`128^2` cells, and
1.1 in place of 8.3 ms on :math:`32^3`. The first application costs about what
one without stored partials does between walls, up to 1.7 times as much on
periodic grids, and up to twice as much with boundary data. The stored partials
take the memory of a form per point of the stencil (6 values per face for
WENO5). Where each state sees one application, as in a tangent-linear run
along a trajectory, the PETSc option ``-declib_keep_partials false`` is faster:
these derivatives then store nothing. Derivatives of a few operations never do.

``ComposedOptions::schedule`` (Python: ``schedule=``) overrides the cost
model for chosen nodes with :cpp:enumerator:`declib::Schedule::Inline`,
:cpp:enumerator:`declib::Schedule::Materialize` or
:cpp:enumerator:`declib::Schedule::Buffer`. Inlining a node makes the
values that hold it more expensive in turn, so inlining a whole chain
means naming each of its nodes:

.. code-block:: cpp

   const Expr e = pointwise::exp(u), de = (*d0)(e);
   ComposedOptions o{Evaluation::Compiled};
   o.schedule = {{e, Schedule::Inline}, {de, Schedule::Inline}};
   auto G = ComposedOperator::create((*s0)((*d1)((*s1)(de))), {u}, "schedule", o);

.. code-block:: python

   G = dl.ComposedOperator(s0(d1(s1(de))), [u], "schedule", schedule={e: "inline", de: "inline"})

On one thread the cost model's choice runs within 3 % of the faster of the
two schedules for 17 of the 18 graphs of ``benchmarks/schedule_benchmark``
(2D :math:`512^2` and 3D :math:`64^3` cells), and 1.4 to 4.4 times faster
than inlining everything where it materializes
(``tools/studies/stencil-dsl/results-step6a.txt``).
The results agree with node-by-node evaluation to round-off. For
:math:`\star d \star d u + u^3` on 0-forms the generated kernel runs within
1.2 times the time of a hand-written fused kernel on one thread (3D,
:math:`128^3` cells) and about 7 times faster than node-by-node
evaluation (``tools/studies/stencil-dsl/``). On host backends the loops
run over grid rows; ``ComposedOptions::row_tile`` (Python: ``row_tile``)
groups rows and planes into larger tiles of work. The default, :cpp:enumerator:`declib::Evaluation::Compiled`,
can be changed for a whole run with the PETSc option ``-declib_kernels
pernode``. Kernels are cached on disk by a hash of their source and the
build (``$DECLIB_KERNEL_CACHE``, else ``$XDG_CACHE_HOME/declib/kernels``,
else ``~/.cache/declib/kernels``), so a later run, and every operator with
the same program, loads them (an index in the same directory finds the
kernels of a known program without writing their source); on several ranks rank 0 compiles and the
others load its file (each rank compiles its own when they share no file
system). On the host they are compiled for the instruction set of the machine
that runs, and machines that differ keep kernels of their own in a shared
cache; ``DECLIB_KERNEL_FLAGS`` replaces the flags. If a kernel cannot be compiled or loaded, every rank falls back to
node-by-node evaluation and prints why once. It does the same for kernels
whose source is longer than ``-declib_kernels_max_source <bytes>`` (default:
100 MB; 0: no limit). The derivatives of limited reconstructions in 3D have the
longest sources, up to 17 MB. Such a source is compiled in parts at the same
time, in about half a minute on four cores.

Compiling takes seconds the first time a graph runs on a machine: 0.9 to
5 s for the graphs of ``benchmarks/derivative_benchmark -part startup``
(2D, :math:`128^2` cells, one thread), and up to 23 s more for their
tangent and adjoint operators. The exterior derivatives and the diagonal
and high-order Hodge stars applied by themselves run generated kernels too,
which compile in a fraction of a second each the first time. The kernels of
single nodes, which the
evaluations that keep every node's value run (the sweeps of Jacobian
products with the approximate rule, the products behind assembled
Jacobians of nodes that do not lower), compile separately, the first time
one of those needs them. For transport operators and shallow-water
tendencies that is repaid after about 30 to 400 evaluations; with the
kernels cached, the compiled first result is usually as fast as the
node-by-node one and pays off within a few evaluations
(``tools/studies/stencil-dsl/results-step5e-n6.txt`` and
``results-step6a.txt``).

Kernels can also be linked into an application ahead of time, for machines
without a compiler at run time or to avoid compiling at start-up: run the
application once with ``DECLIB_KERNEL_COLLECT=<directory>`` (or the PETSc
option ``-declib_kernels_collect <directory>``), which writes the source of
every compiled operator's kernels there, those of single operators (``d``,
the stars) too (also when compilation fails), and
add them to the application's CMake target:

.. code-block:: cmake

   find_package(DecLib 0.1 REQUIRED)
   add_executable(app main.cpp)
   target_link_libraries(app PRIVATE DecLib::declib)
   declib_add_kernels(app ${CMAKE_SOURCE_DIR}/kernels)

Linked kernels come first, then the cache, then compilation. A kernel is
found by a hash of its code, so it serves any grid size and number of
ranks, and an operator that has changed since the collection compiles at
run time as before. For Python programs, configure DecLib++ with
``-DDECLIB_KERNELS=<directory>`` and rebuild the extension.
:cpp:func:`declib::ComposedOperator::explain` prints the lowered program,
which steps have kernels, whether they were linked, compiled, found in the
cache or already loaded (and the node kernels separately), why a step has
none, the kernels' groups of nodes, what each inlines with the cost
model's account of it, the nodes without kernels that run before a group,
and why a group ends.

The matrices of a compiled operator are generated too: ``as_linear()``,
``fix_left()`` and ``fix_right()`` of ``as_bilinear()``, Jacobians and
their blocks, their transposes and the Jacobians of the derivative graphs
are assembled by a kernel that evaluates the derivative of the lowered
statements with respect to each value read and writes it straight into a
COO pattern built once, instead of multiplying the matrices of the nodes.
``assemble_into()`` reruns only that kernel. The values agree with the
products to round-off; the Jacobian of :math:`\star^{-1} d \star d u + u^3 +
e^u u` on :math:`512^2` cells assembles about 12 times faster on one
thread. A block with a node on its paths that does not lower (or that a
Picard linearization approximates) is assembled from the products as
before (see :doc:`../developer/stencil-representation`).

.. code-block:: cpp

   auto L = ComposedOperator::create((*s0)((*d1)((*s1)((*d0)(u)))) + pointwise::pow(u, 3), {u}, "laplacian",
                                     ComposedOptions{Evaluation::Compiled});
   Form y = (*L)(x);                 // compiles (or loads) the kernels on first use
   std::cout << L->explain();        // the program and "kernels: 5 of 5 steps, compiled in ..."

.. code-block:: python

   L = dl.ComposedOperator(s0(d1(s1(d0(u)))) + pw.pow(u, 3), [u], "laplacian", evaluation="compiled")
   y = L(x)
   print(L.explain())

In Python every operator class builds nodes when called on an ``Expr``,
including Python subclasses of ``LinearOperator`` and ``NonlinearOperator``
(called back from C++ for their action, Jacobian and transposes), and the
functions of ``declib.pointwise`` accept ``Expr`` arguments.

Stencil operators
-----------------

A :cpp:class:`declib::StencilOperator` is an operator written directly as
statements on the grid: the value of each stratum of the result at each
element is a scalar expression of the inputs' values at nearby elements and
of coefficient forms. The statements are those of the stencil
representation that composed operators lower to
(:doc:`../developer/stencil-representation`), so everything else is derived
from them:

- the action, through a generated kernel (``Evaluation::Compiled``) or the
  host evaluator of the statements (``Evaluation::PerNode``; the
  ``-declib_kernels`` option chooses when the options leave it unset);
- the derivative in each input, a linear operator whose action is the
  statement-level tangent and whose transpose is the gather form of the
  statements' adjoint (matrix-free), assembled by the generated assembly of
  composed operators;
- the second derivatives of every pair of inputs, the tangents of those;
- the structure: whether it reads each input, is linear in it (for fixed
  other inputs), and whether it is linear or affine in all of them together,
  read off the polynomial degree of the statements;
- the quality of the derivatives: exact, except in an input that a
  ``select()`` condition, ``abs()``, ``min()`` or ``max()`` depends on (or a
  called function that says it is piecewise), where they are the derivative
  of the active branch (``Linearization::Piecewise``).

The definition receives a :cpp:class:`declib::Stencil` and writes the
statements with it. Strata are axis masks: bit :math:`a` is set when the
stratum's cells extend along axis :math:`a` (in 2D, 0 the vertices, 1 the
edges along :math:`x`, 2 those along :math:`y`, 3 the faces), and
``strata(s)`` lists those input ``s`` carries. ``read(s, stratum, offset,
component)`` is the value of input ``s`` on ``stratum`` at the element at
``offset`` (whole elements along the axes) from the point: the vertex at
offset :math:`(0, 0)` of an :math:`x`-edge is its low end, the one at
:math:`(1, 0)` its high end. ``coefficient(k, ...)`` reads the coefficient
forms the operator holds (their current values at each application), and
``assign(stratum, value, component)`` writes the result; a stratum or
component left unassigned is zero. Values combine with ``+ - * /``, numbers,
and the functions of namespace ``declib::stencil_math`` (Python
``declib.stencil``): ``exp``, ``log``, ``sqrt``, ``sin``, ``cos``,
``tanh``, ``abs``, ``pow``, ``min``, ``max`` and ``select(c, a, b)``
(``a`` where :math:`c \ge 0`). ``where_defined(c, a)`` is ``a`` where
:math:`c \ge 0` and NaN elsewhere: the domain of definition of ``a`` (a
positive temperature), which is not a branch and keeps the derivatives
exact. Signs are the definition's own: the statements do not consult the orientation
conventions, so a stencil that should agree with :math:`d` takes its signs
from them (cells oriented by their sorted axes).

Reads beyond a wall are zero, including a read on a stratum with one plane
fewer than the stratum it is assigned to (the cell at the index of the last
vertex); periodic axes wrap. ``read(..., Beyond::NaturalData)`` (Python
``beyond="natural"``) reads the natural boundary data of the form there
instead, and ``exterior(s, ...)`` its exterior values, with
``has_exterior(s)`` 1 where the form carries some and 0 otherwise;
``coefficient_exterior(k, ...)`` reads those of a coefficient. The
derivatives then carry these data: a transpose writes the data part of the
covector, as that of :math:`d` does.
Offsets must stay within the grid's ghost layers (``TypeError`` otherwise;
raise the stencil width of the manifold).
The inputs, the range and the coefficients are forms on the same structured
grid.

The operator is a ``NaryOperator``, so it is a node of composed operators,
where it lowers like any other node and fuses with the nodes around it; its
own graphs are built with the ``ComposedOptions`` given to ``create()``. The
definition runs when the operator is created (to check it and read its
structure) and again each time a graph that holds it is lowered, so it must
write the same statements every time; a Python definition runs under the
GIL. The generated kernels and the host evaluator agree to round-off, and
the stencil of :math:`d` agrees with ``ExteriorDerivative`` exactly
(tests ``StencilOperator.*``).

.. code-block:: cpp

   // The 1D Laplacian of a 0-form, and a reaction term with a coefficient c.
   auto L = StencilOperator::create({V0}, V0, [](Stencil& s) {
       s.assign(0, s.read(0, 0, {1, 0, 0}) - 2.0 * s.read(0, 0) + s.read(0, 0, {-1, 0, 0}));
   }, "laplacian");
   auto R = StencilOperator::create({V0, V0}, V0, [](Stencil& s) {
       const auto u = s.read(0, 0), q = s.read(1, 0);
       s.assign(0, s.coefficient(0, 0) * u * stencil_math::exp(q) - stencil_math::pow(u, 3.0));
   }, "reaction", {c});
   L->is_linear();                            // true, from the statements
   OpPtr J = R->derivative(0, {&u, &q});      // tangent, gather-form transpose, generated assembly
   const Expr x = Expr::argument(V0, "u");
   auto G = ComposedOperator::create((*L)({x}) + (*R)({x, Expr::parameter(q)}), {x});

.. code-block:: python

   from declib import stencil as st

   @dl.stencil_operator([V0], V0)
   def laplacian(s):
       s.assign(0, s.read(0, 0, (1,)) - 2 * s.read(0, 0) + s.read(0, 0, (-1,)))

   @dl.stencil_operator([V0, V0], V0, coefficients=[c])
   def reaction(s):
       u, q = s.read(0, 0), s.read(1, 0)
       s.assign(0, s.coefficient(0, 0) * u * st.exp(q) - u**3)

   J = reaction.derivative(0, u, q)
   x = dl.Expr.argument(V0, "u")
   G = dl.ComposedOperator(laplacian(x) + reaction(x, q_expr), [x])

**Boundary data of the result.** ``write_data(axis, side, stratum, value,
component)`` gives a result hosted on the dual complex natural boundary data
at one wall: ``value`` on the elements of ``stratum`` just beyond it, for a
stratum that extends along ``axis``. The point is the element beyond the
wall, so its neighbour in the domain is at offset :math:`+1` along the axis
on the low side and :math:`-1` on the high side, and
``Beyond::NaturalData`` reads the data of an input at offset 0. Walls the
definition does not name get zero, the elements beyond two walls follow from
the others as ``Form::set_boundary_values()`` derives them, and on a
periodic axis the call does nothing. The operator cannot write exterior
values. A closure for the value at a wall is a few lines:

.. code-block:: cpp

   // At the low wall of the x axis the value of the cell next to it, at the high one that of the data of g.
   auto close = StencilOperator::create({T0, T0}, T0, [](Stencil& s) {
       const unsigned cell = s.range_strata().front();
       s.assign(cell, s.read(0, cell));
       s.write_data(0, Side::Low, cell, s.read(0, cell, {1, 0, 0}));
       s.write_data(0, Side::High, cell, s.read(1, cell, {0, 0, 0}, 0, Beyond::NaturalData));
   });
   auto G = ComposedOperator::create((*d)((*close)({x, g})), {x, g});   // d reads what close writes

.. code-block:: python

   @dl.stencil_operator([T0, T0], T0)
   def close(s):
       cell = s.range_strata[0]
       s.assign(cell, s.read(0, cell))
       s.write_data(0, dl.Side.LOW, cell, s.read(0, cell, (1,)))
       s.write_data(0, dl.Side.HIGH, cell, s.read(1, cell, beyond="natural"))

The derivatives carry these data, and the Jacobian of a graph holds the
values that reach its result through them: in the example the row of the low
wall is zero, since the two values that :math:`d` subtracts there are equal.

**Tables, combinations and sums over the grid.** ``table(axis, values,
shift)`` is a coefficient that varies along one axis only, given as one
number per element of the grid (widths, quadrature weights, closures near a
wall). ``combine(M, v)`` gives the linear combinations of the values ``v``
with the rows of ``M`` as coefficients; the generated code loops over them,
so a wide one stays short to compile. ``grid_sum(terms)`` is the sum over
the whole grid of values on given strata, a number that the statements and
later sums use like a constant, and ``grid_max()`` and ``grid_min()`` the
extrema:

.. code-block:: cpp

   // The deviation from the mean over the standard deviation.
   auto Z = StencilOperator::create({V0}, V0, [](Stencil& s) {
       const auto n = s.grid_sum({{0u, s.constant(1)}});
       const auto r = s.read(0, 0) - s.grid_sum({{0u, s.read(0, 0)}}) / n;
       s.assign(0, r / stencil_math::sqrt(s.grid_sum({{0u, r * r}}) / n));
   });

The derivatives through a sum are exact, of both orders. Such a Jacobian is
dense (``has_dense_derivative()``): applied matrix-free it costs a few more
sums, but assembled it holds every entry. There is no derivative in an input that
an extremum depends on (``TypeError``; ``Linearization::Approximate``
freezes it). A sum reads no natural boundary data
or exterior values.

**Functions called at each point.** Some computations at a point are not
statements: an iteration until convergence (the temperature that belongs to
an internal energy, for a general equation of state) or an adaptive
quadrature. A :cpp:class:`declib::PointFunction` is such a computation as
C++ code, a few values in and a few values out, and ``Stencil::call(f,
args)`` is its values at the arguments ``args``. The loops of the generated
kernels call it at every point. The function also gives its derivative and
its second derivative along directions, which one templated code provides
through dual numbers, and the operator that calls it then has all the
derivatives, transposes and assembled Jacobians of other stencil operators.
Third derivatives do not exist: evaluating one throws.

.. code-block:: cpp

   struct Temperature final : PointFunction { ... };   // T(e, rho), by Newton's method
   auto T = StencilOperator::create({V0, V0}, V0, [f = std::make_shared<Temperature>()](Stencil& s) {
       s.assign(0, s.call(f, {s.read(0, 0), s.read(1, 0)})[0]);
   }, "temperature");

A function may throw at a point where it has no value. The loop finishes,
and the evaluation then throws the first message on every rank. The class is for C++
only, since a Python function called at every point would hold the GIL in
the innermost loop.

The members of a ``PointFunction`` run on the host: on device backends an operator that
calls one is evaluated on the host, outside the generated kernels, unless the function
hands over its code. :cpp:class:`declib::KernelFunction` makes such a function from one
template over the number type, in a header of its own:

.. code-block:: cpp

   // pressure.hpp
   #include "declib/kernel/dual.hpp"

   namespace model {
   struct Pressure { // p(rho, e) of an ideal gas
       static constexpr int inputs = 2, outputs = 1;
       declib::Real gamma;
       template <class S>
       DECLIB_KERNEL_FUNCTION int operator()(const S* in, S* out) const
       {
           if (!(declib::kernel::value(in[0]) > 0)) return 1; // the number of an error
           out[0] = (gamma - 1) * in[0] * in[1];
           return 0;
       }
   };
   } // namespace model

.. code-block:: cmake

   declib_embed_kernel_headers(my_model NAMESPACE model OUTPUT model_kernels.hpp HEADERS pressure.hpp CHECK)

.. code-block:: cpp

   #include "model_kernels.hpp" // model::pressure_header(), the text of pressure.hpp
   #include "pressure.hpp"

   KernelFunctionOptions o;
   o.headers = {model::pressure_header()};
   o.type = "model::Pressure";
   o.message = [](int, const Scalar* x) { return "density " + std::to_string(x[0]); };
   auto p = std::make_shared<KernelFunction<model::Pressure>>("pressure", model::Pressure{1.4}, o);

The template runs in ``Real`` for the values and in the dual numbers of
``declib/kernel/dual.hpp`` for both derivatives, on the host as in the generated kernels, which
contain its text and a copy of the object. The members of the object are the parameters: one
kernel serves all their values. The code branches on ``value(x)``,
takes elementary functions without ``std::`` (``sqrt(x)`` with ``using namespace
declib::kernel``), allocates nothing and throws nothing; ``CHECK`` adds a test for that. In place
of an exception it returns the number of an error, for which ``message`` gives the
text on the host. A :cpp:class:`declib::KernelTable` holds numbers it reads (a tabulated curve), in
the memory of the host and of the device. For code that iterates until convergence set ``iterates``:
kernels for the host then call it, since such a loop does not vectorize, and kernels for a device
contain it.

Scalar expressions and composed functionals
-------------------------------------------

A :cpp:class:`declib::ScalarExpr` is a number computed from expressions:
the scalar nodes of the graph. Its leaves reduce forms to numbers,

.. list-table::
   :header-rows: 1

   * - Expression
     - Value
   * - ``pair(a, b)``
     - :math:`\langle a, b \rangle`, the :cpp:class:`declib::TopologicalPairing`
       (:math:`b` in the dual space of :math:`a`)
   * - ``inner(a, b, scheme)``
     - :math:`(a, b) = \langle a, M b \rangle`, the
       :cpp:class:`declib::InnerProduct` of the Hodge star ``scheme``
   * - ``integral(a)``
     - :math:`\int_M a` of an :math:`n`-form, :math:`\int_M a \star 1` of a 0-form
   * - ``sum_of(a)``, ``max_of(a)``, ``min_of(a)``
     - sum, maximum and minimum of the coefficients

each reading the cells of the domain as the topological pairing does (on a
bounded grid the extended dual cells in the boundary do not count). Scalar
expressions combine with ``+``, ``-``, ``*``, ``/``, numbers and the
functions of ``declib::scalar`` (``exp``, ``log``, ``sqrt``, ``abs``,
``pow``, ``tanh``, ``max``, ``min``); in Python with ``**``, ``abs()`` and
the methods ``exp()``, ``log()``, ``sqrt()``, ``tanh()``, ``maximum()`` and
``minimum()``.

A :cpp:class:`declib::ComposedFunctional` is a
:cpp:class:`declib::Functional` given by a scalar expression and its
arguments. The forms its leaves read are the outputs of one composed
operator, evaluated once; the gradient is reverse mode: the scalar sweep
seeds a covector per leaf (:math:`s \circ b` and :math:`s \circ a` for
:math:`\langle a, b \rangle`, :math:`s \circ M b` and
:math:`M^T (s \circ a)` for :math:`(a, b)`, with :math:`s` the signs of
the pairing), and one reverse sweep of the form graph pulls them back to
every argument
(:cpp:func:`declib::ComposedOperator::apply_and_pullback`). The gradient
costs one evaluation and one reverse sweep, whatever the number of unknowns.

There are two forms of it. ``covector`` gives the coefficient covectors
:math:`c_j = \partial\mathcal{F} / \partial x_j`, with
:math:`d\mathcal{F}[v] = \sum_j c_j \cdot v_j`, the form an optimizer that
acts on coefficients uses. ``gradient`` gives the dual forms
:math:`g_j = s \circ c_j` in ``domain(j)->dual_space()``, with
:math:`d\mathcal{F}[v] = \sum_j \langle v_j, g_j \rangle` as for every
functional; :math:`M^{-1} g_j` is the :math:`L^2` (Riesz) gradient. The
gradient of :math:`\tfrac12 (u, u)` is :math:`M u`. ``value_and_gradient``
returns both with one evaluation, and ``check_gradient`` gives the Taylor
remainders :math:`|\mathcal{F}(x + h v) - \mathcal{F}(x) - h \langle v, g \rangle|`.
The linearization kind is that of the composed operator: exact by default,
``Linearization::Approximate`` for the nodes' own rules, so a frozen node
(``Expr::frozen()``) gives the gradient with that node held fixed.
Maxima and minima (of coefficients or of two scalars) give subgradients: the
unit covector at the first coefficient that attains the extremum.

.. code-block:: cpp

   using namespace declib;
   Expr u = Expr::argument(V1, "u");
   Expr q = pointwise::exp((*d1)(u));
   auto F = ComposedFunctional::create(0.5 * inner(u, u) + scalar::pow(integral(q), 2), {u});
   Form g = V1->dual_space()->zeros();
   Scalar e = F->value_and_gradient({&u0}, {&g});   // g = M u0 + ...
   auto r = F->check_gradient(u0, v);               // falls by 4 per halving

.. code-block:: python

   u = dl.Expr.argument(V1, "u")
   F = dl.ComposedFunctional(0.5 * dl.inner(u, u) + dl.integral(pw.exp(d1(u))) ** 2, [u])
   g = V1.dual_space().zeros()
   e = F.value_and_gradient(u0, g)

A functional of several arguments takes one form per argument or a
multi-form in ``domains()``, and its gradient goes to the multi-form space
``domains()->dual_space()``. The constants of a functional (such as the
weights of ``integral``) are built once, with the functional's expression.
The last argument of ``create`` is a :cpp:struct:`declib::ComposedOptions`
(Python: ``evaluation="compiled"``): with compiled evaluation the graph of
forms under the scalar nodes runs generated kernels, the gradient pulls
back through the compiled adjoint operator of that graph (exact and
active-branch rules), and the Hessian actions are compiled operators too.

Derivative graphs
-----------------

Differentiation is also a transformation of the graph:
:cpp:func:`declib::tangent` and :cpp:func:`declib::adjoint` return the
derivatives of expressions as expressions, which can go into other graphs
(a bracket with an adjoint term, the gradient of a functional inside a
tendency) or be differentiated again.

- ``tangent(outputs, {{z, zdot}, ...})`` gives
  :math:`\sum_l \partial G_i / \partial z_l\, \dot z_l` for every output;
  the leaves :math:`z_l` are arguments or parameters and the directions
  any expressions in their spaces, usually new arguments.
- ``adjoint(outputs, weights, leaves)`` gives
  :math:`\bar z_l = \sum_i (\partial G_i / \partial z_l)^T w_i`, the
  coefficient covectors of
  :cpp:func:`declib::ComposedOperator::apply_jacobian_transpose`; a node
  read twice gets the sum of its consumers' contributions.

The result shares the nodes of the outputs, so a composed operator of
``{G, tangent of G}`` evaluates each shared node once. Each node is replaced
by its local derivative: a linear operator by itself or its transpose, a
linear combination by its coefficients, an exactly bilinear operator by
its partial applications, products, quotients and the built-in pointwise
functions by pointwise expressions (:math:`(e^x)' = e^x`,
:math:`(\sin x)' = \cos x`, ...), and every other node (nonlinear and
WENO-type operators, ``abs``, ``min``, ``max``, ``atan2``, powers of two
forms) by a node that applies its Jacobian or the Jacobian's transpose at
the point. The derivative graphs are themselves differentiable: linear,
bilinear and pointwise nodes to any order, the Jacobian nodes once (their
second derivative is not available, so the Jacobian of a graph containing
one is approximate). ``Linearization::Approximate`` uses each node's own
rule and drops frozen nodes, as ``jacobian()`` does: the Picard adjoint of
a WENO Lie derivative is ``adjoint(L(a), w, {a}, Linearization::Approximate)``.
``Linearization::Piecewise`` takes the derivative of the active branch of
piecewise-smooth nodes (sharp TENO, limiters, the upwind side). The quality
of the derivatives of a graph, the tangent, adjoint and second-order adjoint
operators that a :cpp:class:`declib::ComposedOperator` builds from these
graphs, and the checks of adjoints and second derivatives are described in
:ref:`differentiation`.

.. code-block:: cpp

   Expr a = Expr::argument(V1, "a"), w = Expr::argument(V1, "w");
   Expr y = (*L)(a) + pointwise::exp(f) * a;
   Expr abar = adjoint(y, w, {a, f}, Linearization::Approximate)[0];
   auto A = ComposedOperator::create(abar, {a, w});   // (a, w) -> DG(a)^T w

**Operators of several inputs.** A :cpp:class:`declib::NaryOperator` is a
node of any number of inputs: it gives ``apply``, its partial derivative
per input as a linear operator, and which inputs it is linear in
(``is_linear_in``) or reads at all (``depends_on``), from which the
structure analysis multiplies degrees. The Jacobian nodes of the derivative
graphs are NaryOperators.

**Scalars scaling forms.** ``s * x`` with a :cpp:class:`declib::ScalarExpr`
``s`` and an expression ``x`` is a node of the form graph whose inputs are
the forms ``s`` reads and ``x``, with exact derivatives (``s`` times the
identity in ``x``, rank-one operators in the forms). A constant ``s`` is a
plain scaling.

**Gradients as expressions.**
:cpp:func:`declib::ComposedFunctional::covector_expression` and
:cpp:func:`declib::ComposedFunctional::gradient_expression` are the
reverse sweep of a functional as a graph: the scalar adjoints are scalar
expressions, the covector of each leaf a form expression scaled by one,
and the form graph is transposed by ``adjoint``. The Jacobian of the
covector expression is the Hessian of the functional, exact and symmetric
where every node has an exact second derivative.

.. code-block:: python

   F = dl.ComposedFunctional(0.5 * dl.inner(d0(f), d0(f)) + dl.integral(f * f) ** 2, [f])
   H = dl.ComposedOperator(F.covector_expression(0), [f]).jacobian(x)   # the Hessian at x
   T = dl.ComposedOperator(dl.tangent(y, [(f, df)]), [f, df])
   A = dl.ComposedOperator(dl.adjoint(y, w, [f])[0], [f, w])

Boundary data in graphs
-----------------------

Arguments and parameters carry their boundary data into a graph, but
intermediate forms carry only what the operators write. The nodes of
``declib/operators/boundary_nodes.hpp`` put data on a form inside the graph,
so data that change in time are a parameter that the caller refills:

- :cpp:func:`declib::with_exterior_values` ``(x, data)``: ``x`` with the
  exterior values of ``data`` (inflow data that the extrusion interior
  product and :cpp:class:`declib::LieDerivative` read on the upwind side);
- :cpp:func:`declib::with_boundary_values` ``(x, g)``: a dual-hosted ``x``
  with the natural data ``g``, a form of its boundary space;
- :cpp:func:`declib::boundary_values` ``(x)``: ``x`` read on the boundary, a
  form of its boundary space: the trace of a primal-hosted form, the natural
  data of a dual-hosted one (the inverse of ``with_boundary_values``), so a
  graph can go on with wall values that an operator wrote into its result;
- :cpp:func:`declib::with_natural_values` ``(x)``: the data that the space
  of ``x`` declares (:cpp:func:`declib::FormSpace::with_natural`);
- :cpp:func:`declib::with_essential_values` ``(x, g)``: :math:`P x + (I - P) g`
  with :math:`P` the :cpp:func:`declib::boundary_projection` of the essential
  regions, and ``(x)`` with the values the conditions prescribe;
- :cpp:func:`declib::impose_inflow` ``(L, alpha)``: the strong inflow
  condition of a :cpp:class:`declib::SkewLieDerivative`, which reads the
  exterior values of ``alpha``.

Boundary data are data, not degrees of freedom: as for every operator, the
derivatives hold the linear part. ``with_exterior_values`` and
``with_boundary_values`` have the identity as derivative in ``x`` and none in
the data, so a graph whose data depend on an argument has no exact Jacobian
(``TypeError``) and the approximate one freezes the data. Essential values
are owned values: ``with_essential_values`` is linear in ``x`` and ``g``.

.. code-block:: cpp

   Form data = V->zeros();
   data.set_exterior_values(inflow_at_t);                 // refilled each step
   Expr a = Expr::argument(V, "a");
   Expr tendency = -(*L)(with_exterior_values(a, Expr::parameter(data, "inflow")));

:cpp:func:`declib::boundary_pair` and :cpp:func:`declib::boundary_inner` are
the boundary pairing and boundary inner product as scalar nodes, on forms of
a boundary space or on primal-hosted forms through their trace (a
:cpp:class:`declib::Trace` node); natural data of dual-hosted forms enter
as forms of the boundary space (``boundary_values``).

A :cpp:class:`declib::NaryOperator` that is linear in all its inputs together
(``is_linear``) joins the structure analysis as a sum, its tangent is the node
itself applied to the tangents of its inputs, and its derivative graphs can be
differentiated again.

Nonlinear operators and functionals
-----------------------------------

Subclass :cpp:class:`declib::NonlinearOperator` with ``apply`` and
``jacobian``. Every nonlinear operator then also provides

- the Jacobian-vector product
  :cpp:func:`declib::NonlinearOperator::apply_jacobian`,
  :math:`y = DF(x)\, v`;
- the vector-Jacobian product
  :cpp:func:`declib::NonlinearOperator::apply_jacobian_transpose`,
  :math:`z = DF(x)^T w`, the building block of reverse-mode (adjoint)
  differentiation, matrix-free for the operators of the library;
- the Jacobian and its adjoint assembled, through ``jacobian(x)->assemble()``
  and ``jacobian(x)->assemble_transpose()``;
- :cpp:func:`declib::NonlinearOperator::has_exact_jacobian`, false when
  ``jacobian`` is an approximation (the Picard linearization of a
  :cpp:class:`declib::LieDerivative` with the WENO presets), and
  :cpp:func:`declib::NonlinearOperator::approximate_jacobian`, a cheaper
  linearization for preconditioning (by default ``jacobian`` itself). The
  adjoint of an approximate Jacobian is the adjoint of the approximation.

- :cpp:func:`declib::NonlinearOperator::check_jacobian`, the Taylor
  remainders :math:`|F(x + h v) - F(x) - h\, DF(x) v|` for halving
  :math:`h`, which fall by about 4 per halving for an exact Jacobian; for
  debugging Jacobians.

Python subclasses get the same methods, defaulting to the transpose of
their ``jacobian``.

:cpp:class:`declib::NonlinearProblem` and :cpp:class:`declib::NonlinearSolver`
solve :math:`\sigma x + \tau F(x) = b` with PETSc ``SNES`` for any nonlinear
or composed operator, with coefficients and right-hand side that change
between solves, such as the stages of an implicit time step (see
:doc:`solvers`). A :cpp:class:`declib::Functional` returns its
gradient in the dual space, through the metric-free pairing.

Bounds inside a time step
-------------------------

A density :math:`\tilde a` that moves with the mass :math:`\tilde h` by one
mass flux :math:`\tilde F` (integrated over the step),

.. math::

   \tilde h_1 = \tilde h_0 - \tilde d \tilde F, \qquad
   \tilde a_1 = \tilde a_0 - \tilde d (\sigma \odot \tilde F),
   \qquad \sigma = c_{up} + \theta \odot (\sigma^H - c_{up}),

keeps its ratio :math:`\tilde a_1 / \tilde h_1` within any bounds that
enclose the ratios :math:`c_0 = \tilde a_0 / \tilde h_0` of a cell and its
neighbours, for every high-order ratio :math:`\sigma^H`. Three operators
give the pieces; all act on scalar twisted :math:`n`- and
:math:`(n-1)`-forms of structured grids in 1D to 3D, with either grid
mapping, and none divides by a measure (``FaceValue`` reads the volumes as the
widths of the WENO cells):

- :cpp:class:`declib::FaceValue`: the values of cells at the faces between
  them: the mean, the donor cell (the side the flux comes from), or from the
  line of cells across the face WENO3/WENO5, TENO5 or the donor cell with a
  limited slope (monotonized central, Koren or superbee), which stays between the
  two cells beside the face. Next to walls WENO and TENO fall back to WENO3
  and then to the mean, a limited slope to the donor cell; cells that a wall cuts count with their own
  widths. A face in a wall takes the value of its cell, or what flows in
  (below). The donor cell of :math:`c_0` is :math:`c_{up}`.
- :cpp:class:`declib::NeighbourExtremum`: the smallest or largest value among
  a cell and the cells that share a face with it, for local bounds.
- :cpp:class:`declib::FluxLimiter`: ``factors()`` gives the largest factors
  of Zalesak's limiter :math:`\theta \in [0, 1]` with
  :math:`l \le \tilde a - \tilde d(\theta \odot \tilde A) \le u`, for the
  donor-cell state :math:`\tilde a = \tilde a_0 - \tilde d(c_{up} \odot \tilde F)`,
  the bounds :math:`l = c_{\min} \tilde h_1`, :math:`u = c_{\max} \tilde h_1`
  (either may be left out) and the fluxes
  :math:`\tilde A = (\sigma^H - c_{up}) \odot \tilde F`. ``outflow()`` is what a
  mass flux takes out of each cell. The donor-cell state is within the
  bounds when the outflow is at most :math:`\tilde h_0`; beyond that the
  bounds can fail, so a time step is limited by it.

.. code-block:: cpp

   const auto limiter = FluxLimiter::create(h0.space_ptr());
   const auto upwind = FaceValue::create(h0.space_ptr());
   upwind->apply({&c0, &F}, c_up);                     // the ratio of the donor cells
   // low = a0 - d(c_up F), A = (sigma_H - c_up) F, lower = c_min h1
   theta.fill(1);                                      // the largest factors allowed
   limiter->factors(low, &lower, &upper, A, theta);

.. code-block:: python

   limiter = dl.FluxLimiter(h0.space)
   c_up = dl.FaceValue(h0.space)(c0, F)
   theta = limiter.factors(low, A, lower=lower, upper=upper)

**What flows in.** Where the cells of the density end at the walls (the mapping ``twisted_on_primal``), the faces in the walls are
open to a mass flux that enters. With ``FaceValueOptions::inflow`` the operator takes a density and its carrier as two more inputs and uses the ratio of their
exterior values (``Form::set_exterior_values()``) on those faces where the flux enters; for a concentration the carrier
is the density 1 with exterior values 1. ``NeighbourExtremum`` takes the same data, so that the local bounds admit what
enters, and ``DonorCellFlux`` (below) does so whenever its density has exterior values. Without them a face in a wall takes the value of its
cell. Cells that the walls cut (``straight_on_primal``) have no faces there: :cpp:class:`declib::WallFlux` has what enters them.

.. code-block:: cpp

   FaceValueOptions o;
   o.reconstruction = FaceReconstruction::Teno;
   o.inflow = true;
   a0.set_exterior_values(tracer_outside, FieldKind::Components);
   h0.set_exterior_values(mass_outside, FieldKind::Components);
   FaceValue::create(h0.space_ptr(), o)->apply({&c0, &F, &a0, &h0}, c_high);
   NeighbourExtremum::create(h0.space_ptr(), Extremum::Maximum, true)->apply({&c0, &F, &a0, &h0}, c_max);

.. code-block:: python

   a0.set_exterior_values(tracer_outside)
   h0.set_exterior_values(mass_outside)
   c_high = dl.FaceValue(h0.space, dl.FaceReconstruction.TENO, inflow=True)(c0, F, a0, h0)
   c_max = dl.NeighbourExtremum(h0.space, dl.Extremum.MAXIMUM, inflow=True)(c0, F, a0, h0)

In a Hamiltonian system where the ratio :math:`\sigma` multiplies the mass
flux in the density's equation and, by the pairing adjoint, the gradient of
the density's potential in the momentum equation, energy is conserved for
every :math:`\sigma`, so limiting it costs no energy (the ratio
:math:`r` of ``MassFluxRatio`` above enters the same way). The operators are
stencils (``StencilOperator``): ``FaceValue`` and ``NeighbourExtremum`` are
nodes of expression graphs, with the derivative of the active branch
(exact for ``FaceValue`` in the cell values, but for TENO and limited slopes), and ``FluxLimiter::factors()`` on
expressions is such a node too. Tests: ``FluxLimiter.*``, ``FaceValues.*``.

.. _shared-budget:

**Sources and fluxes with one budget.** A cell that loses a density through its faces and to a source at the same time,
cloud that is carried away and evaporates, can lose it twice when the two are limited one by one.
``FluxLimiter::limit()`` counts them together: with a loss :math:`\tilde L \ge 0` and a gain :math:`\tilde G \ge 0` per cell,
all for the whole step,

.. math::

   l \le \tilde a - \tilde d(\theta \odot \tilde A) - R^- \odot \tilde L + R^+ \odot \tilde G \le u, \qquad
   R^-_c = \min\Big(1, \frac{(\tilde a - l)_c}{P^-_c + \tilde L_c}\Big), \quad
   R^+_c = \min\Big(1, \frac{(u - \tilde a)_c}{P^+_c + \tilde G_c}\Big),

with :math:`P^\mp` the fluxes of :math:`\tilde A` out of and into the cell and :math:`\theta` the smaller factor of the two cells of a
face, as before. The bounds hold for any step size and any size of the sources, so sources
need no step of their own and no split.

.. code-block:: cpp

   // in a graph: cloud c and vapour v, the cloud's flux A and its evaporation E per unit of time
   const LimitedExchange r = limiter->limit(c, zero, {}, dt * A, {dt * E, {}});   // {losses, gains}
   const Expr cloud = c - (*d)(r.flux) - r.losses, vapour = v + r.losses;

.. code-block:: python

   r = limiter.limit(c, dt * A, lower=zero, losses=dt * E)
   cloud, vapour = c - d(r.flux) - r.losses, v + r.losses

Give the limited loss to the density that gains it, and the sum of the two is conserved. Where a source must also stop at an
equilibrium, take the smaller amount first: the limiter only keeps bounds. The result holds the factors too, for statistics or for the same
face values elsewhere. The derivatives are those of the active branch in every input. The factors have large ones
in nearly empty cells, the limited amounts do not (no share is above 1), so differentiate the flux and the losses,
not the factors. ``Linearization::Approximate`` holds the factors.
Tests: ``SharedBudget.*``.

**Steps beyond the full CFL number.** The donor-cell step keeps its bounds only while no cell gives away more of the
mass than it holds. :cpp:class:`declib::DonorCellFlux` splits it into :math:`m` substeps and returns one flux,
:math:`F^L = \hat\sigma \odot G` with the mean :math:`\hat\sigma` of the donor cells' ratios over the substeps,

.. math::

   \tilde\alpha_{k+1} = \tilde\alpha_k - \tfrac{\Delta t}{m}\, \tilde d(\hat\sigma_k \odot G), \qquad
   \tilde\mu_{k+1} = \tilde\mu_k - \tfrac{\Delta t}{m}\, \tilde d G .

.. code-block:: cpp

   const int m = DonorCellFlux::create(density)->substeps_needed(G, dt, &mu);   // a collective reduction
   const auto donor = DonorCellFlux::create(density, m);
   const Expr low = (*donor)(alpha, step, {G, mu});                              // without mu: the volume

.. code-block:: python

   m = dl.DonorCellFlux(V).substeps_needed(G, dt, mu)
   low = dl.DonorCellFlux(V, m)(alpha, step, G, mu)

The ratio :math:`\tilde\alpha / \tilde\mu` after the step then lies between the smallest and the largest within :math:`m` faces. The number
of substeps is part of the graph: a step that needs another one needs another graph, and derivatives are
those for the number given. The cost grows with it, by one donor-cell step each. Exterior values of the density and its carrier enter
through walls that bound whole cells, in every substep, and their ratio counts for the range. As the low-order flux of ``LimitedFlux`` with
several substeps set ``low_order_range``. Tests: ``DonorCellFlux.*``.

**A limited flux in one operator.** :cpp:class:`declib::LimitedFlux` puts the
pieces together for a plain density :math:`\tilde\alpha` and two fluxes of it, a
low-order one that keeps bounds and an accurate one:

.. math::

   F = F^L + \theta \odot (F^H - F^L), \qquad
   m_c \le \frac{(\tilde\alpha - \Delta t\, \tilde d F)_c}{|c|} \le M_c ,

with :math:`\theta` the factors of ``FluxLimiter`` for the state
:math:`\tilde\alpha - \Delta t\, \tilde d F^L` and the fluxes
:math:`\Delta t\, (F^H - F^L)`, and :math:`[m_c, M_c]` the range of
:math:`\tilde\alpha / |c|` before the step over the cell and its neighbours. The two
fluxes can come from anything: extrusions with an upwind and a WENO scheme,
block stencils, the sixth-order product, a centered flux.

.. code-block:: cpp

   const auto limited = LimitedFlux::create(density);          // LimitedFluxOptions: the bounds
   limited->apply(alpha, low, high, dt, F);                    // on forms
   // in a graph: X the velocity, a the density, dt a number of a GlobalSpace or a ScalarExpr
   const Expr step = a - component(dt, 0) * (*d)((*limited)(a, (*upwind)(X, a), (*weno)(X, a), dt));

.. code-block:: python

   limited = dl.LimitedFlux(V)
   F = limited(alpha, low, high, dt)
   step = a - dt * d(limited(a, upwind(X, a), weno(X, a), dt))

For the transport of a density by a given flux the Lie derivative does it all:
``LieOptions::flux_limiter`` takes the ``LimitedFlux`` and ``LieOptions::time_step``
the step, a number held by reference. The accurate flux is that of the scheme,
whichever it is, the low-order one the upwind flux of the physical
densities, and the bounds are relative to the volume that :math:`X` moves (``moving_volume``,
see below).

.. code-block:: cpp

   Form dt = limited->steps()->form(std::array<Scalar, 1>{0.01});
   LieOptions o;
   o.flux_limiter = limited;
   o.time_step = &dt;
   const auto L = LieDerivative::create(X, density, ExtrusionScheme::weno(5), o);

.. code-block:: python

   L = dl.LieDerivative(X, V, weno, flux_limiter=limited, time_step=0.01)
   L.time_step.fill(0.005)                                    # a new step

*What it guarantees.* The step keeps the range wherever the low-order step
does. With the donor-cell flux of a velocity without divergence that is the
case as long as no cell loses more than its volume,

.. math::

   \Delta t \sum_{f\ \text{out}} u_f^+ |f| \le |c| ,

the full upwind CFL number, where the interval limiters above need half of it
(:math:`c = 1`). It holds for forward Euler steps of the given size and their
convex combinations: in an SSP Runge-Kutta method every stage calls the
operator with the size of its Euler step. With other steps the result is still a
conservative blend of the two fluxes.

*Close to the full CFL number* the range before the step leaves little room for the
accurate flux: on a line at 1 the donor-cell step is a shift, and monotone data
get no correction at all. ``low_order_range = true`` adds the values after the low-order
step to the range, as Zalesak's paper does, and the room is back. The bounds are
then wider in a single step, but values stay between the smallest and
the largest of the data as long as the low-order steps do. Measured
(``tools/studies/local-bounds/FINDINGS.md`` section 4, WENO5, SSP-RK3): up to half the full number
the strict range adds 3 to 5% to the error of WENO5 in rotation and
deformation, where the limiter without a time step adds 15 to 19%; near the full
number in the deformation it adds 42% and the wider range 10%, and on a line at 0.8 its
error is six times that of WENO5, with the wider range 1.35 times. Take ``low_order_range``
above half the full number.

On a mapped grid an upwind extrusion takes the densities of the reference grid,
whose step does not keep the range of :math:`\tilde\alpha / |c|`. Build
:math:`F^L` there with ``ExtrusionOptions::geometric_carrier``, which moves the physical
densities (``LieOptions::flux_limiter`` does), or from the donor cells, ``FaceValue`` of
:math:`\tilde\alpha / |c|` times the volume flux of the velocity; the accurate
flux can be any.

*Which bounds.* ``LimitedFluxOptions`` takes the rules of the mixing ratios:
``RatioBounds::Local``, ``Relaxed`` and ``SmoothExtrema`` (widened
by second differences along the axes, a cell by the largest of its axes) and
``Global``, over ``RatioNeighbourhood::Star`` (default) or ``Block``; ``lower``
and ``upper`` bound all values and cut the local range. ``SmoothExtrema`` keeps the
order of the scheme on resolved smooth data; add ``lower`` and ``upper`` where
values must stay in an interval, as at jumps it lets them leave it a little.

*More passes.* ``passes = 2`` runs the limiter again on what the first pass
took away, from the state it reached, and the bounds hold after every pass (Schär
and Smolarkiewicz, 1996). ``prelimit = true`` drops corrections that would flatten the
low-order update, equation (14) of Zalesak's paper. Up to half the full CFL number each changes the
errors by about 1%, so both are off by default; near the full number a second pass
gains 16% with the strict range, less than ``low_order_range``.

*Tracers and flows that compress.* A density that a compressive flow squeezes
rightly grows beyond its neighbours, and what a tracer has to keep is the range of its
mixing ratio, not of its density. Give the operator a carrier for both: a density
:math:`\tilde\mu` and its flux :math:`G` in the same step. The bounds are then those
of the ratio,

.. math::

   m_c \le \frac{(\tilde\alpha - \Delta t\, \tilde d F)_c}{(\tilde\mu - \Delta t\, \tilde d G)_c}
   \le M_c , \qquad [m_c, M_c] \text{ the range of } \sigma = \tilde\alpha / \tilde\mu
   \text{ before the step.}

- For a *tracer*, :math:`\tilde\mu` is the mass and :math:`G` the mass flux that the model uses,
  limited or not. A uniform mixing ratio stays uniform.
- For a *plain density* leave the carrier out and give the volume flux of the velocity as :math:`G`:
  the density may then grow as the volume that carries it shrinks, and no more.

.. code-block:: cpp

   // mass h with its flux G, tracer q; face = FaceValue::create(density), weno the same with WENO
   const Expr sigma = valuewise::divide(q, h);
   const Expr low = valuewise::multiply((*face)({sigma, G}), G), high = valuewise::multiply((*weno)({sigma, G}), G);
   const Expr Q = (*limited)(q, low, high, dt, {G, h});        // {U} alone: the volume, moved by the flux U

.. code-block:: python

   flux = limited(q, low, high, dt, carrier_flux=G, carrier=h)
   flux = limited(alpha, low, high, dt, carrier_flux=U)        # the volume

The low-order flux of the donor cells, :math:`\sigma_{\mathrm{up}} \odot G`, keeps the bounds as long as no
cell gives away more of the carrier than it holds,
:math:`\Delta t \sum_{f\ \text{out}} G_f^+ \le \tilde\mu_c`, whatever the divergence of :math:`G`. A mass flux
limited to a positive mass does not meet that by itself, because a cell may pass on what it receives in the same step:
scale it by the factors of ``FluxLimiter`` for the lower bound zero and a part of the mass before the step, as
``LimitedFlux.TracersFollowALimitedMassFlux`` does. :download:`examples/limited_transport.cpp
<../../examples/limited_transport.cpp>` and :download:`limited_transport.py
<../../examples/limited_transport.py>` move a mass and a tracer in one graph and check every bound in
every stage. Where the condition fails, the step may leave the range,
and a mass that a step empties leaves no ratio to bound. Cells without a positive carrier bound nothing.

Without a carrier, in a flow that compresses, a cell whose low-order step leaves the
range gets no flux that moves it further out, which can clip more than wanted;
``low_order_range`` widens the bounds by what the low-order flux does.

*Walls.* A cell at a wall has fewer neighbours. Where the flow enters through the wall the
exterior value of the density, over that of the carrier where there is one, is one of them, so
data that continue the density inside are not clipped at the wall and a new extremum in the data comes in with
the accurate flux. The side is that of the carrier's flux, or of the low-order flux without a carrier. A density with
exterior values needs a carrier that has them too (``TypeError``). ``apply()`` refuses natural boundary data and
exterior values of the fluxes. Dual cells that a wall cuts have fluxes through it that are no values of
:math:`F`: see :ref:`below <bounds-in-cut-cells>`.

*Reference states.* A stratified or balanced state :math:`\bar\alpha` has extrema of its own that a limiter
would clip. :cpp:struct:`declib::FluxReference` gives the limiter that state and the flux :math:`\bar F` that moves it. The
bounds are then those of the deviation: with :math:`\delta = \alpha - \bar\alpha`,

.. math::

   \min_{N(c)} \frac{\delta}{\mu} \le
   \frac{\delta_c - \Delta t\, (d (F - \bar F))_c}{\mu_c - \Delta t\, (d G)_c} \le \max_{N(c)} \frac{\delta}{\mu} ,

so :math:`F^L` has to be :math:`\bar F` plus the upwind flux of :math:`\delta`. In a Lie derivative
``LieOptions::reference`` beside the limiter does this; :math:`L_X \bar\alpha` is then that of the scheme with
the reference and no limiter, to round-off. ``lower`` and ``upper`` still bound the density, not the deviation.

.. code-block:: python

   L = dl.LieDerivative(X, V, weno, reference=ref, flux_limiter=dl.LimitedFlux(V), time_step=dt)
   flux = limited(alpha, low, high, dt, carrier_flux=X, reference=ref, reference_flux=balanced)

*Derivatives.* The operator expands into stencil statements, so it compiles with
the graph around it, and it is differentiable in all its arguments, the carrier and its
flux included, to second order, on the active branch (``Linearization::Piecewise``).
``Linearization::Approximate`` holds :math:`\theta` fixed: the linearization is
the blend of those of the two fluxes and its pairing adjoint the blend of their
adjoints, so a bracket built with it stays antisymmetric. ``blend()`` returns
:math:`\theta`, one number per face, to use the same face values elsewhere.
A ``LieDerivative`` with a flux limiter has the same two linearizations,
``piecewise_jacobian()`` and ``jacobian()``, and ``vector_field_jacobian()`` is the blend of
those of the two fluxes; for derivatives in the time step, or through the limiter in the vector field, write
the graph with ``LimitedFlux``. Tests: ``LimitedFlux.*``, ``LieFluxLimiter.*``.

.. _bounds-in-cut-cells:

**Cells cut by walls.** Densities on the dual complex of a bounded grid (twisted
:math:`n`-forms with ``straight_on_primal``) have half cells at the walls. The
piece of such a cell that lies in the wall is no face of the fluxes, so
:math:`\tilde d F` lets nothing pass there. :cpp:class:`declib::WallFlux` gives
what passes as densities :math:`W_b`, one per bounded axis :math:`b`: in each cell beside a
wall across :math:`b` what leaves it there, negative for what enters.
The transport with open walls is

.. math::

   L_X \tilde\alpha = \tilde d F + \sum_b W_b , \qquad
   W_b = \begin{cases}
     F \text{ extrapolated from the parallel faces inside} & \text{where } X \text{ leaves,}\\
     X \text{ at the wall times the exterior density} & \text{where } X \text{ enters,}\\
     0 & \text{without exterior values.}
   \end{cases}

This is the closure of `Inflow data`_, as stencil statements: a node of graphs that
is differentiable in :math:`X`, :math:`\tilde\alpha` and :math:`F`, exterior values included.

The ratio of a cut cell is its content over the carrier it holds, :math:`\tilde\alpha_c / |c|` with
the volume of the half cell, and the bounds follow as in any other cell once the
fluxes through the wall are limited with the others. The range of a cell that inflow enters
covers the ratio of the exterior values too. In a Lie derivative nothing
changes in the call: a carrier, ``MixingRatio::volume()``, and
``LieOptions::flux_limiter`` work on cut cells as elsewhere, on mapped grids too. There the scheme runs with
the :ref:`geometric carrier <geometric-carrier>` even where that is not set, because the ratios are those of physical
densities.

.. code-block:: cpp

   // V: twisted n-forms on dual cells, walls on every side; stencil width 4
   alpha.set_exterior_values(outside, FieldKind::Components);
   LieOptions o;
   o.mixing_ratio = MixingRatio::volume();                        // or o.flux_limiter and o.time_step
   const auto L = LieDerivative::create(X, V, ExtrusionScheme::weno(5), o);

.. code-block:: python

   L = dl.LieDerivative(X, V, weno, volume=True)
   L = dl.LieDerivative(X, V, weno, flux_limiter=dl.LimitedFlux(V), time_step=dt)

In a graph of your own, ``WallFlux::fluxes()`` collects the fluxes of the density
and of the carrier and what enters, and the limiters return a flux through the faces and one
through the walls:

.. code-block:: cpp

   const auto walls = WallFlux::create(V);
   const Expr F = (*weno)(X, a), low = (*upwind)(X, a);
   const WallFluxes w = walls->fluxes(X, a, F);                   // with the volume as the carrier
   const LimitedFluxes f = (*limited)(a, low, F, dt, {X, {}}, w);
   const Expr rate = (*d)(f.flux) + f.walls;

.. code-block:: python

   w = dl.WallFlux(V).fluxes(X, a, F)
   f = limited(a, low, F, dt, carrier_flux=X, walls=w)
   rate = d(f.flux) + f.walls

:cpp:class:`declib::RatioLimitedFlux` is the interval limiter of the mixing ratios for
given fluxes and with no time step: the flux of the density is replaced by :math:`G\, \mathrm{clip}(F / G; l, h)`, :math:`G` that of the carrier and
:math:`[l, h]` the interval of the extrusion. It takes the same ``WallFluxes``, and a ``LieDerivative``
with a mixing ratio on cut cells is this graph. Inside, at velocity order 2, it gives the same numbers as
the extrusion with a ``MixingRatio``; at higher orders that one limits the face value and the
correction of the product one after the other.

*What it guarantees.* While no cell gives away more of its carrier than the limiter allows (all of it with
``LimitedFlux``, the part :math:`1 / (1 + c)` with a mixing ratio), what leaves through the walls included, every Euler step keeps the ratios
in the range of the cell, its neighbours and what enters. A half cell
holds half as much, so next to an outflow wall that condition is up to twice as strict as inside.
A uniform ratio with the same exterior values stays uniform. Measured: squares of density 1 in a constant
velocity, one leaving through two walls while another enters through the others (:math:`48^2` vertices, WENO5,
SSP-RK3), stay between 0 and 1 to round-off with ``MixingRatio::volume()`` at half the full CFL number and with
``LimitedFlux`` up to 0.98 of it; without a limiter the values reach -0.8 and 1.8.

*An interior product alone* with a mixing ratio returns the limited flux through the faces inside. The fluxes through the
walls enter its bounds, but they are no part of its result, so :math:`d` of it closes the walls: take the Lie
derivative, or ``RatioLimitedFlux`` with ``WallFlux``, for a step with open walls. The vector field has to be a flux here,
and ``frozen_extrusion()``, ``fix_left()`` and the smooth switch of ``held_jacobian_left()`` throw ``TypeError``.

.. _references-in-cut-cells:

*Reference states.* A Lie derivative takes a reference state (`Reference states`_) on cut cells as elsewhere,
for forms of every degree: at :math:`\tilde\alpha = \tilde\alpha_{\mathrm{ref}}` it is the centered transport
of the reference, through open walls too. Give the reference exterior values where the form has them. For
densities the limits go with it:

- finite bounds of a ratio reference, ``MixingRatio::lower`` or ``upper``, clip the ratio of the whole flux to that of the
  carrier into the interval of the ratios. ``FaceBound::Positive`` then bounds the face values of the carrier: where it reduces
  one, the deviation is blended toward its upwind value by the same factor, as on whole cells;
- ``FaceBound::Positive`` keeps the flux between zero and :math:`\kappa` times the density that leaves, whatever the
  reference is: a step that takes at most :math:`1 / \kappa` of a cell, through its walls included, leaves no negative density;
- ``LieOptions::flux_limiter`` keeps the *deviation* in its range. The reference passes the walls with its own fluxes,
  :math:`\bar W_b`, and the low-order flux through a wall is :math:`\bar W_b` plus the upwind flux of the deviation there. What
  bounds a cell that inflow enters is the difference of the exterior values. The reference state itself moves as without the limiter,
  to the last digit.

Supplied face values (``ReferenceFace::Supplied``) go with all of these. They are numbers on the faces inside the domain: a
wall that cuts cells has no face of its own, so what the reference sends out there is extrapolated from the fluxes inside, and
what enters is its exterior value. At the reference state every face passes its value times the volume that crosses it, or times
the flux of the carrier:

.. code-block:: cpp

   ExtrusionOptions o;                       // WENO, and a carrier that stays positive
   o.bound = FaceBound::Positive;
   LieOptions options;
   options.reference = ReferenceState{&S_ref, ReferenceFace::Supplied, &h_ref, &secant};
   options.mixing_ratio = MixingRatio{&h, 0.0};
   const auto L = LieDerivative::create(X, V, ExtrusionScheme::create(o), options);

.. code-block:: python

   L = dl.LieDerivative(X, V, scheme, carrier=h, lower=0.0, reference=S_ref, reference_carrier=h_ref,
                        reference_face_values=secant)

In a graph ``WallFlux::reference()`` gives :math:`\bar W_b`, through the walls that are open to the density:

.. code-block:: cpp

   const auto walls = WallFlux::create(V);
   const Expr r = Expr::parameter(ref, "ref"), balanced = (*centered)(X, r);
   const Expr F = (*with_reference)(X, a);                        // InteriorProduct::create(W, V, weno, ReferenceState{&ref})
   const WallFluxes w = walls->fluxes(X, a, F);
   const FluxReference reference = walls->reference(X, a, {r, balanced}, w);
   const LimitedFluxes f = (*limited)(a, low, F, dt, {X, {}}, w, reference);

.. code-block:: python

   walls = dl.WallFlux(V)
   w = walls.fluxes(X, a, F)
   f = limited(a, low, F, dt, carrier_flux=X, walls=w, reference=r, reference_flux=balanced,
               reference_walls=walls.reference(X, a, r, balanced, w))

All of them are stencil statements with the derivatives of the active branch in the density and its exterior values, and in
such a graph in the velocity, the reference and the time step. On layouts with irregular cells next to the walls the extrusion
interpolates the velocity between the faces, and the step that keeps a density nonnegative is that of the interpolated velocity.
Where walls meet on those layouts the limited closure takes the velocity of the cut faces themselves, so there it differs
from the closure without a limiter.

*Limits.* ``WallFlux`` needs a
stencil width of 3, and three cells along each bounded axis; ``FaceBound::Monotone`` on a density with a carrier
is ``Positive`` here. Tests: ``WallFlux.*``, ``RatioLimitedFlux.*``, ``CutCellBounds.*``, ``CutCellReferences.*``.

.. _choosing-a-limiter:

Choosing a limiter
------------------

The reconstruction decides how accurate a transport is, and the limiter which values it cannot
produce. Start from the field that has to stay in bounds:

.. list-table::
   :header-rows: 1
   :widths: 32 38 30

   * - Field
     - Limiter
     - Options
   * - Mass or layer thickness that must not turn negative
     - ``FaceBound::Positive``; in TRiSK models ``MassFluxRatioOptions::bound = EdgeBound::Positive``
     - none
   * - Tracer, entropy or moisture carried by a mass
     - ``MixingRatio`` with the mass as the carrier (and ``FaceBound::Positive`` for it)
     - ``RatioBounds::SmoothExtrema``, with ``lower`` and ``upper`` where the ratio has physical limits
   * - The same, only the physical limits matter
     - ``MixingRatio`` with a carrier
     - ``RatioBounds::Global``, ``lower``, ``upper``
   * - Density without a carrier
     - ``MixingRatio::volume()``
     - ``RatioBounds::SmoothExtrema``, ``lower = 0`` if it must not turn negative
   * - Either of these, explicit SSP method, long steps or the smallest error
     - ``LieOptions::flux_limiter`` or :cpp:class:`declib::LimitedFlux`
     - ``low_order_range = true`` above half the full CFL number
   * - No value outside those around it, in every step
     - Any of the above
     - ``RatioBounds::Local``
   * - 0-form, explicit SSP method
     - ``LieOptions::rate_limiter`` or :cpp:class:`declib::LimitedRate`
     - ``RatioBounds::SmoothExtrema``, ``lower`` and ``upper`` where the values have limits
   * - 0-form without a time step
     - ``FaceBound::SmoothExtrema``; ``FaceBound::Monotone`` for the strict bound
     - none
   * - Potential vorticity of a TRiSK model
     - ``TriskQOptions::bound = EdgeBound::Local`` with ``QScheme::Accurate``
     - none
   * - Thin layers of a rotating TRiSK model
     - ``MassFluxRatioOptions::bound = EdgeBound::Positive`` and ``TriskQOptions::depth_ratio`` with
       ``QScheme::EnergyConserving``
     - ``depth_ratio = 2``
   * - Steady states and implicit steps
     - ``MixingRatio`` or an ``EdgeBound``: they know no time step
     - ``RatioBounds::Local`` or ``Global``
   * - Fluxes of your own in a graph
     - :cpp:class:`declib::LimitedFlux`, or :cpp:class:`declib::RatioLimitedFlux` without a time step
     - as above
   * - Velocities, momenta, forms of degree :math:`1 \le k < n`
     - none: they have no maximum principle
     -

The defaults are ``RatioBounds::Local`` over ``RatioNeighbourhood::Star`` for every limiter: the strict
principle, for the smallest neighbourhood that the proof can use. ``Local`` clips smooth extrema, so ask for
``SmoothExtrema`` where accuracy at extrema matters more than the strict bound.
``RatioNeighbourhood::Block`` suits block stencils, which reconstruct from those cells.

**What holds after a step.** The statements are about a forward Euler step and pass to strong-stability-preserving
Runge-Kutta methods, whose stages are averages of such steps. :math:`C_i` is the part of its volume (of its carrier for a ratio) that the cell :math:`i` gives away
in the step, :math:`\kappa` = ``bound_kappa`` (default 2) and :math:`c` = ``ratio_band`` (default 1). Proofs:
:doc:`../theory/bound-preserving-limiting`.

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Limiter
     - Guarantee
     - Time step
   * - ``FaceBound::Positive``, ``EdgeBound::Positive``
     - nonnegative
     - :math:`\kappa\, C_i \le 1`
   * - ``MixingRatio::volume()``, ``EdgeBound::Local``
     - in the range of the neighbourhood, up to compression
     - :math:`(1 + c)\, C_i \le 1`
   * - ``MixingRatio`` with a carrier
     - the ratio in the range of the neighbourhood
     - :math:`(1 + c)\, C_i \le 1` with the mass flux; :math:`(1 + c)\, \kappa\, C_i \le 1` with the volume
       flux and ``FaceBound::Positive``
   * - ``LimitedFlux``, ``LieOptions::flux_limiter``
     - in the range of the neighbourhood; with ``low_order_range`` in that of the neighbours' neighbours
     - :math:`C_i \le 1`
   * - ``LimitedRate``, ``LieOptions::rate_limiter``
     - in the range of the neighbourhood
     - any; consistent for :math:`\Delta t \sum_b |u^b| / h_b \le 1`
   * - ``FaceBound::Monotone``
     - in the range of the vertex and its upwind neighbours
     - :math:`\kappa\, \Delta t \sum_b |u^b| / h_b \le 1`

``SmoothExtrema`` and ``Relaxed`` widen the range by their amount, and ``lower`` and ``upper`` hold strictly with every choice.
A converged backward Euler step with a ``MixingRatio`` or ``EdgeBound::Local`` makes no new extrema, whatever its size
(``VolumeCarrier.BackwardEulerStepsMakeNoNewExtrema``).

**What it costs.** Milliseconds for one :math:`L_X` of a density, or of a 0-form in the last rows, on one core with compiled
kernels: WENO5-Z with a fixed :math:`\epsilon`, velocity order 2, :math:`256^2` and :math:`48^3` cells
(``tools/studies/local-bounds/run_conclusions.sh``, section 5 of ``FINDINGS.md``). The error is the relative L1 error of WENO5
for LeVeque's shapes on :math:`100^2` cells after one rotation at about half the full CFL number.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Limiter
     - 2D
     - 3D
     - Relative cost
     - Error
   * - No limiter
     - 2.7
     - 6.9
     - 1.0, 1.0
     - 0.177
   * - ``FaceBound::Positive``
     - 2.8
     - 7.6
     - 1.1, 1.1
     -
   * - ``Global`` in [0, 1]
     - 5.8
     - 15.6
     - 2.2, 2.3
     - 0.177
   * - ``Local``, ``Axis``
     - 6.0
     - 15.5
     - 2.2, 2.3
     - 0.229
   * - ``Local``, ``Star``
     - 6.9
     - 20.6
     - 2.6, 3.0
     - 0.204
   * - ``Local``, ``Block``
     - 8.1
     - 59.2
     - 3.0, 8.6
     - 0.195
   * - ``SmoothExtrema``, ``Star``
     - 10.4
     - 29.8
     - 3.9, 4.3
     - 0.187
   * - ``SmoothExtrema``, ``Block``
     - 12.1
     - 70.1
     - 4.5, 10.2
     - 0.183
   * - ``LimitedFlux``
     - 8.4
     - 25.8
     - 3.1, 3.7
     - 0.183
   * - ``LimitedFlux``, ``SmoothExtrema``
     - 11.0
     - 35.4
     - 4.1, 5.1
     - 0.175
   * - ``LimitedFlux``, ``low_order_range``
     - 9.7
     - 30.1
     - 3.6, 4.4
     - 0.183
   * - ``LimitedFlux``, two passes
     - 11.3
     - 33.7
     - 4.2, 4.9
     - 0.182
   * - 0-form, no limiter
     - 2.4
     - 6.7
     - 1.0, 1.0
     - 0.264
   * - 0-form, ``Monotone``
     - 2.4
     - 6.3
     - 1.0, 0.9
     - 0.358
   * - 0-form, ``SmoothExtrema``
     - 3.9
     - 10.1
     - 1.6, 1.5
     - 0.310

(The interval limiters have the volume form as their carrier.) A bound over the 27 cells of a block is dear in 3D, and ``Star`` costs
1.1 times ``Axis`` in 2D and 1.3 times in 3D. The flux limiter evaluates the upwind flux as well and still costs only 1.2
times the interval limiter with ``Star``. In TRiSK models a ``Local`` bound over ``Star`` makes ``MassFluxRatio`` and ``TriskQ`` 2.0 and 2.2 times
as expensive.
