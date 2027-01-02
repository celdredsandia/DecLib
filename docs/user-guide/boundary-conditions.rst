Boundary conditions
===================

Every axis of a structured grid is periodic or not. A non-periodic axis has
two boundary planes, and how a form takes boundary data there depends on the
complex that hosts it:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Form hosted on the primal complex
     - Form hosted on the dual complex
   * - Boundary cells
     - primal cells lying in a boundary plane; they are degrees of freedom
     - the extended dual cells lying in a boundary plane; they are not
       degrees of freedom
   * - Kind of condition
     - essential: the boundary values are constrained degrees of freedom
     - natural: the boundary values are data that operators read
   * - Interface
     - :cpp:func:`declib::FormSpace::with_essential`,
       :cpp:func:`declib::apply_essential`
     - :cpp:func:`declib::Form::set_boundary_values`,
       :cpp:func:`declib::Form::boundary_lift`,
       :cpp:func:`declib::FormSpace::with_natural`
   * - Default
     - no constraint
     - zero data

Under ``GridMapping::straight_on_primal()`` straight forms take essential
conditions and twisted forms natural ones; under
``GridMapping::twisted_on_primal()`` it is the other way round. The
condition the data expresses depends on the form and the operator. For a
0-form, both kinds prescribe the boundary values :math:`u = g`: on the primal
complex at the boundary vertices, on the dual complex at the boundary dual
vertices, which sit at the centres of the primal :math:`(n-1)`-cells in the
boundary. For a twisted
:math:`(n-1)`-form (a flux), the boundary dual cells carry the normal flux
through the boundary.

Boundary regions
----------------

A :cpp:class:`declib::BoundaryRegion` names where a condition holds:
``BoundaryRegion::all()`` for the whole boundary, or
``BoundaryRegion::face(axis, Side::Low)`` (``Side::High``) for one boundary
plane. A region may only name non-periodic axes. Regions marked by a
``DMLabel`` are reserved for unstructured grids.

Essential conditions
--------------------

An :cpp:struct:`declib::EssentialCondition` is a region and a prescribed form
(empty for zero). :cpp:func:`declib::FormSpace::with_essential` returns a copy
of a space with the conditions attached; operators built on it work as
before. :cpp:func:`declib::apply_essential` then imposes them on an assembled
system :math:`A x = b`: it writes the prescribed values (the de Rham map of
the given form on the boundary cells) into :math:`x`, eliminates the
constrained rows and columns of :math:`A` with ``MatZeroRowsColumns`` and a
unit diagonal, and moves the known values to :math:`b`. A symmetric
:math:`A` stays symmetric, and the remaining degrees of freedom form the
relative cochain space :math:`C^k(M, \partial M)`. This is also why the high-order Hodge stars
keep the primal boundary cells decoupled from their neighbours (see
:doc:`linear-operators`): eliminating them must not change the other rows.

.. code-block:: cpp

   auto V0 = M->space(0, Orientation::Straight);          // primal vertices
   auto V  = V0->with_essential({EssentialCondition{BoundaryRegion::all(), g}});
   Mat  A  = hodge_laplacian(V)->assemble();
   Form b  = V->from_function(f);
   Form x  = V->zeros();
   apply_essential(*V, A, x, b);                           // x holds g on the boundary
   // ... solve A x = b with KSP

.. code-block:: python

   V = V0.with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), g)])
   A = dl.hodge_laplacian(V).assemble()
   b, x = V.from_function(f), V.zeros()
   dl.apply_essential(V, A, x, b)

:cpp:func:`declib::FormSpace::boundary_indices` gives the constrained global
indices as a PETSc ``IS`` for other uses. A space hosted on the dual complex
has no boundary degrees of freedom, so ``with_essential`` throws
:cpp:class:`declib::TypeError` there.

The prescribed values can also be given as a form on the boundary (see
:ref:`forms-on-the-boundary`): a form :math:`g` of ``V->boundary_space()``,
one value per primal boundary cell, as :cpp:class:`declib::Trace` gives.
The condition then fixes the constrained values on its region to those of
:math:`g`, for instance boundary data computed by another solver or by the
boundary operators below:

.. code-block:: cpp

   Form g  = (*Trace::create(V0))(u_previous);            // or any boundary form
   auto Vg = V0->with_essential({EssentialCondition::from_boundary_form(BoundaryRegion::all(), g)});

.. code-block:: python

   g = dl.Trace(V0)(u_previous)
   Vg = V0.with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), g)])

Essential conditions on mixed systems
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The components of a :cpp:class:`declib::MultiFormSpace` keep their own
essential conditions. ``apply_essential(W, A, x, b)`` imposes all of them on
a system assembled from a :cpp:class:`declib::MultiOperator`, as a
``MATNEST`` or a monolithic matrix, with the same result as for a single
space: the prescribed values in :math:`x`, the constrained rows and columns
of :math:`A` eliminated with a unit diagonal, and the known values moved to
:math:`b`, also across blocks (:math:`b_k \mathrel{-}= A_{kc}\, x_c` for
every block column :math:`c`). PETSc cannot zero rows and columns of a
``MATNEST`` in one call, so a nest is eliminated block by block, and a null
diagonal block of a constrained component becomes a unit diagonal on the
constrained values. :cpp:func:`declib::MultiFormSpace::essential_is` gives
the constrained monolithic indices. A :cpp:class:`declib::FormSpace` converts
to a one-component multi-form space wherever one is expected
(:cpp:class:`declib::MultiSpacePtr`), so the functions on multi-forms also
take a single space, as in ``MultiForm x(V)``.

.. code-block:: cpp

   auto W = MultiFormSpace::create({V_with_bc, Q}, {"u", "p"});
   auto A = MultiOperator::create({{L, G}, {D, nullptr}}, W, W);
   Mat  K = A->assemble();
   MultiForm x(W), b(W);
   apply_essential(*W, K, x, b);

.. code-block:: python

   W = dl.MultiFormSpace([V_with_bc, Q], ["u", "p"])
   K = dl.MultiOperator([[L, G], [D, None]], W, W).assemble()
   x, b = W.zeros(), W.zeros()
   dl.apply_essential(W, K, x, b)

Essential conditions on :math:`k`-forms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a :math:`k`-form with :math:`k \ge 1`, the essential problem prescribes
the trace of :math:`u` and asks the trace of :math:`\sigma = \delta u` to
vanish on the essential faces :math:`\Gamma_E`:

.. math::

   \operatorname{tr} u = g, \qquad \operatorname{tr} \delta u = 0 \quad \text{on } \Gamma_E,

the eliminated form of the mixed problem with
:math:`\sigma \in C^{k-1}(M, \Gamma_E)`. Fixing the boundary dofs of
:math:`u` is not enough for this: the codifferential reads the extended dual
boundary cells, whose zero data would impose
:math:`\operatorname{tr}\star u = 0` as well, and the solution would not
converge. On a space with essential conditions,
:cpp:func:`declib::hodge_laplacian` is therefore the Laplacian of the
relative cochain complex :math:`C^\bullet(M, \Gamma_E)`,

.. math::

   \Delta_E = d_{k-1} P_{k-1} \delta_k + \delta_{k+1} d_k,

where :math:`P_{k-1}` zeroes the dofs of :math:`\delta u` in the condition
regions. :cpp:func:`declib::boundary_projection` builds such a projection:
a diagonal operator, :math:`P^2 = P = P^T`, with zeros on the dofs that
``boundary_indices`` lists for the given regions. For 0-forms
:math:`\Delta_E` is the usual Laplacian. With ``apply_essential`` the
solution converges at second order for every degree in 1D, 2D and 3D, under
both grid mappings, with essential conditions on every face or on some faces
and natural conditions on the others.

.. code-block:: cpp

   auto V1 = M->space(1, Orientation::Straight)
                 ->with_essential({EssentialCondition{BoundaryRegion::face(0, Side::Low), {}}});
   Mat A = hodge_laplacian(V1)->assemble();               // d P delta + delta d
   OpPtr P = boundary_projection(M->space(0, Orientation::Straight), {BoundaryRegion::face(0, Side::Low)});

.. code-block:: python

   V1 = M.space(1, dl.Orientation.STRAIGHT).with_essential(
       [dl.EssentialCondition(dl.BoundaryRegion.face(0, dl.Side.LOW))])
   A = dl.hodge_laplacian(V1).assemble()
   P = dl.boundary_projection(M.space(0, dl.Orientation.STRAIGHT), [dl.BoundaryRegion.face(0, dl.Side.LOW)])

The prescribed form is read like the argument of
:cpp:func:`declib::FormSpace::from_function`: by its components unless the
condition's ``kind`` says otherwise. A degree-1 form in 2D must say whether
the function is a 1-form (tangential values) or an :math:`(n-1)`-form
(normal fluxes), as for the de Rham map (see :ref:`vector-fields-on-cells`):

.. code-block:: cpp

   auto V1 = M->space(1, Orientation::Straight);
   auto Vc = V1->with_essential({EssentialCondition{BoundaryRegion::all(), u, FieldKind::OneForm}});

.. code-block:: python

   Vc = V1.with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), u, dl.FieldKind.ONE_FORM)])

Boundary data of the Hodge Laplacian on spaces
----------------------------------------------

The Hodge Laplacian problem of a :math:`k`-form has four traces: on an
essential face :math:`\operatorname{tr} u` and
:math:`\operatorname{tr}\delta_w u`, on a natural face
:math:`\operatorname{tr}\star_w u` and :math:`\operatorname{tr}\star_w du`.
They can all be declared on the space of :math:`u`, with essential
conditions and with natural conditions
(:cpp:struct:`declib::NaturalCondition`,
:cpp:func:`declib::FormSpace::with_natural`), and the Hodge Laplacian of an
expression, :cpp:func:`declib::hodge_laplacian` with an
:cpp:class:`declib::Expr` argument, reads them:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Trace
     - :math:`u` hosted on the primal complex
     - :math:`u` hosted on the dual complex
   * - :math:`\operatorname{tr} u`
     - ``EssentialCondition::value`` (constrained dofs)
     - ``NaturalCondition::value`` (boundary data of :math:`u`)
   * - :math:`\operatorname{tr}\delta_w u`
     - ``EssentialCondition::codifferential_value`` (dofs of :math:`\delta u`)
     - ``NaturalCondition::codifferential_value`` (boundary data of :math:`\delta u`)
   * - :math:`\operatorname{tr}\star_w u`
     - ``NaturalCondition::star_value`` (boundary data of :math:`\star u`)
     - not implemented yet; solve for :math:`v = \star u`
   * - :math:`\operatorname{tr}\star_w du`
     - ``NaturalCondition::star_derivative_value`` (boundary data of :math:`\star du`)
     - not implemented yet

A natural condition is always data on extended dual boundary cells, as in
the table at the top of this page: of the intermediate forms :math:`\star u`
and :math:`\star du` for a form hosted on the primal complex, of :math:`u`
and :math:`\delta u` for one hosted on the dual complex. Each function is
read as a form of the type of the form whose cells it fills
(:math:`\star u` is an :math:`(n-k)`-form of the opposite orientation,
:math:`\delta u` a :math:`(k-1)`-form), with a
:cpp:enum:`declib::FieldKind` where a degree-1 form in 2D needs one. With a
:cpp:struct:`declib::MaterialSet` the data are the weighted traces: the
weighted flux :math:`\operatorname{tr}\star_w u` and
:math:`\operatorname{tr}\delta_w u`. A region carries essential or natural
conditions, not both, and a field that does not fit the complex or the
degree throws :cpp:class:`declib::TypeError`.

``hodge_laplacian(u, materials)`` for an expression :math:`u` is

.. math::

   L_w u = d\big(P\,\delta_w u + g_\sigma\big) + \delta_w d u

on the primal complex, with :math:`g_\sigma` the prescribed
:math:`\operatorname{tr}\delta_w u` on the essential faces, and both
codifferentials reading the data of :math:`\star_w u` and
:math:`\star_w du`. Each data term enters as :math:`d` of the lift of the
data, a constant node (:cpp:func:`declib::Expr::constant`), so the
expression is affine and its linear part is the assembled
``hodge_laplacian(space)``. :cpp:class:`declib::LinearProblem` moves the
constant part to the right-hand side, and :cpp:class:`declib::LinearSolver`
writes ``NaturalCondition::value`` into the solution and its lift
(:cpp:func:`declib::set_natural_values`), so a solve needs no hand-built
right-hand side terms:

.. code-block:: cpp

   auto V = M->space(1, Orientation::Straight)
                ->with_essential({EssentialCondition{.region = BoundaryRegion::face(0, Side::Low),
                                                     .value = g, .kind = FieldKind::OneForm,
                                                     .codifferential_value = g_delta}})
                ->with_natural({NaturalCondition{.region = BoundaryRegion::face(0, Side::High),
                                                 .star_value = g_star, .star_kind = FieldKind::OneForm,
                                                 .star_derivative_value = g_star_d}});
   auto u = Expr::argument(V);
   auto problem = LinearProblem::create(ComposedOperator::create(hodge_laplacian(u, materials), {u}), f);
   LinearSolver solver;
   solver.set_problem(problem);
   Form x = V->zeros();
   solver.solve(x);

.. code-block:: python

   V = (M.space(1, dl.Orientation.STRAIGHT)
        .with_essential([dl.EssentialCondition(dl.BoundaryRegion.face(0, dl.Side.LOW), g, dl.FieldKind.ONE_FORM,
                                               codifferential_value=g_delta)])
        .with_natural([dl.NaturalCondition(dl.BoundaryRegion.face(0, dl.Side.HIGH), star_value=g_star,
                                           star_kind=dl.FieldKind.ONE_FORM, star_derivative_value=g_star_d)]))
   u = dl.Expr.argument(V)
   problem = dl.LinearProblem(dl.ComposedOperator(dl.hodge_laplacian(u), [u]), f)

A mixed formulation, with :math:`\sigma = \delta_w u` as an unknown, takes
the codifferential and the :math:`\delta_w d` term with the same data from
:cpp:func:`declib::hodge_laplacian_terms`; the space of :math:`\sigma` then
carries :math:`\operatorname{tr}\delta_w u` itself, as an essential value
(primal complex) or a natural ``value`` (dual complex). The plain
``hodge_laplacian(space)`` and ``codifferential(space)`` stay linear and
ignore the data.

Natural data in weak forms, for every Hodge star
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A weak or mixed form can also be built from the mass matrices :math:`M_j` of
a star, which works for every scheme and needs no inverse of one. Integration
by parts then leaves boundary integrals of the star's own basis functions
:math:`W_i`:

.. math::

   \langle d\tau, u\rangle_w = \langle\tau, \delta_w u\rangle
   + \int_{\partial M} \tau\wedge\star_w u .

:cpp:func:`declib::natural_load` gives the vector
:math:`\int_\Gamma W_i\wedge\omega`, computed face by face with the mass matrix
of the star on that face, so the data may jump at edges and corners. The mixed
Hodge Laplacian of a :math:`k`-form with natural data is

.. math::

   -M_{k-1}\sigma + D^T M_k u &= \ell_0(\operatorname{tr}\star_w u), \\
   M_k D\sigma + D^T M_{k+1} D u &= M_k f + \ell_1(\operatorname{tr}\star_w du).

.. code-block:: cpp

   const HodgeOptions h = HodgeOptions::mgd(4);
   // u and omega = *du of a 0-form: D^T M_1 D u = M_0 f + load
   Form load = natural_load(V0, BoundaryRegion::face(0, Side::High), star_du, FieldKind::OneForm, h);

.. code-block:: python

   load = dl.natural_load(V0, dl.BoundaryRegion.face(0, dl.Side.HIGH), star_du,
                          dl.HodgeOptions.mgd(4), dl.FieldKind.ONE_FORM)

The data of ``hodge_laplacian_terms`` are integrals of :math:`\omega` over dual
boundary cells instead. They agree with this load to second order for the
diagonal star, but for the Galerkin stars of order 4 and 6 and the collocation
stars they are wrong by :math:`O(1)` in the rows next to a wall, and the largest
error of a mixed 1-form problem does not fall with the grid. With ``natural_load``
those stars have the rates they have with essential data, on curved walls too.
The weight is part of the data, so coefficients need nothing more. The ``Pam``
and ``Full`` high-order stars take natural data too, on rectilinear grids only,
as their stars of the domain.

With nonzero data the solution converges at second order in the
:math:`L^2` and max norms for forms hosted on the primal complex with
natural data on one axis, in 1D, 2D and 3D under both grid mappings. Two
effects of the diagonal star on the half and quarter dual cells at the
boundary show with nonzero data: natural data on two or more axes leave a
first-order max-norm error at the corners for :math:`k \ge 1` (the
:math:`L^2` rate stays 2), and on the dual complex the data of
:math:`\delta u` (:math:`k \ge 1`) bring the :math:`L^2` rate to
:math:`3/2` and the max rate to 1 (in 2D the :math:`L^2` rates of a 1-form
are 1.34, 1.42 and 1.46 from 16 to 128 cells). Dual 0-forms converge at
second order.

Natural conditions
------------------

On a non-periodic axis, the dual complex is closed with extended dual cells.
Dual cells crossing primal cells in a boundary plane end at the boundary (half cells, unless the
axis has uniform dual cells; see :doc:`structured-grids`), and further dual cells lie in the
boundary itself: in 1D a boundary dual vertex at each end, in 2D a dual
vertex at the centre of each boundary edge and a dual edge along the
boundary around each boundary vertex, and so on.

.. figure:: figures/dual-boundary.svg
   :alt: The lower-left corner of a grid, twice. Left: the corner vertex
         with the quarter dual face around it, a boundary vertex with a
         half dual face, a boundary edge with the half dual edge crossing
         it, an interior edge with the dual edge crossing it, and an element
         with the dual vertex at its centre. Right: a boundary edge with the
         boundary dual vertex at its midpoint, a boundary vertex with the
         boundary dual edge around it, and the corner vertex with two half
         boundary dual edges, one along each side.
   :align: center

   Left: the pairs of the domain, each primal :math:`k`-cell and the dual
   :math:`(n-k)`-cell crossing it; both are degrees of freedom of their
   spaces. Right: the pairs of the boundary, each primal boundary
   :math:`k`-cell and the extended boundary dual :math:`(n-1-k)`-cell lying
   in the boundary with it; the dual ones hold natural boundary data and are
   not degrees of freedom. A primal cell on several faces (the corner
   vertex) has one boundary dual piece in each face.

The boundary dual cells are stored in the ghost layer of the form's local
vector, outside the owned values, so ghost exchanges keep them. Setting
boundary data also copies them into the ghost region along the other axes
(periodic images and neighbouring ranks), so a stencil that reads boundary
data next to a cell owned by another rank sees the same values.

.. _dual-boundary-corner-values:

Where two or three walls meet, the ghost layer also has cells outside the
box along two or three axes at once (on the box edges and vertices). No
boundary dual cell lives there, but products such as the cup product read
them, so setting the boundary data of a dual :math:`k`-form with
:math:`k \le n-2` fills them too: each such cell gets the value that makes
the dual exterior derivative of the padded form agree, on the boundary
pieces that meet it, with the split of the merged boundary dual cell by
measure, the same split that ``set_boundary_values(g)`` uses. A value on a
box vertex in 3D comes from the three box-edge segments around it (their
mean for 0-forms, the smallest values consistent with the three faces for
1-forms). These cells are not data of their own: they follow from the
boundary data on the faces, except where the collocation star writes them
(below).

Their values
are zero unless they are set with :cpp:func:`declib::Form::set_boundary_values`,
which applies the de Rham map of a given form on the boundary dual cells of a
region (with a :cpp:enum:`declib::FieldKind` for degree-1 forms in 2D). Operators read them wherever their stencils reach the boundary, and
the dual exterior derivative then satisfies the discrete Stokes theorem with
boundary terms, :math:`d R(\omega) = R(d\omega)` on every dual cell. By
default the Laplacian of a 0-form on the dual complex therefore imposes
:math:`u = 0` on the boundary. The Galerkin Hodge stars of order 4 and 6
read them too: their dual basis has its wall nodes on the boundary dual
cells, so a dual-sourced star multiplies the natural data there, and its
inverse direction uses the natural data of its result
(:ref:`mgd-hodge-star`). The cross-paired MGD star reads them the same way
in both directions, from the dual form of the pair, argument or result
(:ref:`mgd-cross-paired-star`); a result without data reads zero there,
which is what limits the nested primal-hosted Poisson problem with this
star to first order.

The summation-by-parts variant of the high-order star
(``HighOrderVariant::Sbp``, :ref:`sbp-hodge-star`) reads dual cochains as
norm-weighted point values, so its natural data are those values too, not
the de Rham map. ``set_boundary_values(region, omega, kind, options)``
(Python ``set_boundary_values(region, omega, kind=..., scheme=h)``) gives
them: for every other scheme it is the de Rham map, for ``Sbp`` the face's
point reduction (:cpp:func:`declib::star_reduction`). The Hodge Laplacian
of an expression passes its options there for the ``star_value``,
``star_derivative_value`` and ``codifferential_value`` conditions, so
Neumann problems of primal-hosted forms need nothing more. Two places still
use the de Rham map: ``NaturalCondition::value`` and
:cpp:func:`declib::set_natural_values`. For the Dirichlet data of a
dual-hosted ``Sbp`` problem, set them on the solution form before solving,

.. code-block:: cpp

   Form x = W->zeros();
   x.set_boundary_values(BoundaryRegion::all(), g, FieldKind::Components, h);
   solver.solve(x);          // LinearSolver lifts the data of x

and give the right-hand side with :cpp:func:`declib::star_reduction`. With
de Rham data an ``Sbp`` 1-form problem is wrong by :math:`O(1)` and a
dual-hosted 0-form problem first order.

The collocation star (:ref:`collocation-hodge-star`) collocates the
continuum star at points that include the walls. Its forward direction, from
primal-hosted forms, **writes the natural data of its result**: the values
at the wall points, which are the de Rham map of :math:`\star\alpha` on the
boundary dual cells to the order, and the values on the cells beyond two or
more walls, the edges and corners of the box (dual 0-forms in 2D, for
example, have a point at each corner). Those edge and corner cells lie in the
same ghost layer as the values derived from the faces above, but here they
are data of their own: the form records that, so ``copy()``,
``copy_boundary_values_from`` and ``boundary_lift`` carry them instead of
deriving them again, ``clear_boundary_values`` zeroes them, and setting
boundary data with the plain overloads derives them from the faces again.
``boundary_values()`` does not gather them. The dual-sourced direction and the
cross pairing read all of these values, which keeps
:math:`\star\star = \pm 1` from the primal side and the star symmetric in
its pairing. For data of an argument, ``set_boundary_values(region, omega,
kind, options)`` with the collocation options writes the de Rham map and the
edge and corner values (:cpp:func:`declib::Geometry::de_rham_boundary_corners`);
with the plain overload the corners hold the values derived from the faces,
which costs the order at order 6 (rate 2.2 to 2.5 instead of 3).

With the metric on the dual side of a pair (:ref:`metric on the dual side <collocation-dual-side>`)
the roles turn: the star from dual-hosted forms **reads the natural data of
its argument** (the wall points of its point grid, through the cross terms
of the metric only: nothing is read on rectilinear grids, in 1D or for
:math:`k = 0, n`), and the star from primal-hosted forms, a solve,
**reads the natural data of its result**: ``star->apply(x, y)`` keeps the
data already set on ``y`` and finds the interior values (zero data, as in
``(*star)(x)``, are a homogeneous natural condition). Neither direction
writes data. Give them with ``set_boundary_values(region, omega, kind,
options)`` as above.

Boundary data can also be given as a form on the boundary. The boundary
form space of a dual-hosted space (:cpp:func:`declib::FormSpace::boundary_space`)
has one value per boundary dual cell, and
``set_boundary_values(g)`` with a form :math:`g` of that space sets the data,
while :cpp:func:`declib::Form::boundary_values` reads them back. The boundary
Hodge star turns the trace of a primal-hosted :math:`k`-form
(:cpp:class:`declib::Trace`) into such boundary values of degree
:math:`n-1-k`, and the boundary pairing and inner product read them (see
:ref:`boundary-pairings`). With the boundary pairing, summation by parts
keeps its boundary term exactly,
:math:`\langle d\alpha, \beta \rangle = (-1)^{k+1} \langle \alpha, d\beta \rangle + \langle \operatorname{tr}\alpha, \beta|_\partial \rangle_\partial`.

Applying an operator to a form with boundary data is affine. Assembled and
shell matrices hold the linear part, and forms that wrap PETSc vectors carry
no boundary data until :cpp:func:`declib::Form::copy_boundary_values_from`
gives them the data of another form (keeping their own values), which is how
a nonlinear residual evaluated inside ``SNES`` stays affine. To solve :math:`A x = b` with boundary data :math:`g`,
solve :math:`A x_0 = b - A\,\mathrm{lift}(g)` with the matrix, where
:cpp:func:`declib::Form::boundary_lift` gives :math:`\mathrm{lift}(g)`, a form
with zero owned values and the boundary data:

.. code-block:: cpp

   Form lift = V->zeros();
   lift.set_boundary_values(BoundaryRegion::all(), g);
   Form rhs = V->from_function(f);
   rhs.axpy(-1, (*L)(lift));
   inverse(L)->apply(rhs, u);              // u has boundary values g

.. code-block:: python

   lift = V.zeros()
   lift.set_boundary_values(dl.BoundaryRegion.all(), g)
   rhs = V.from_function(f)
   rhs.axpy(-1.0, L(lift))
   dl.inverse(L).apply(rhs, u)

:cpp:class:`declib::LinearSolver` does this lift itself: it reads the
boundary data of the solution form and moves :math:`A(\mathrm{lift})` to the
right-hand side (:doc:`solvers`).

Changing the boundary data of a form changes :cpp:func:`declib::Form::state`,
so operators that hold the form as a frozen argument rebuild their cached
matrices.

Products give their dual-hosted results boundary data of their own
(``BoundaryValues::Trace``, the default of the wedge schemes): the cup
product on the dual complex evaluates its formula on the extended cells, the
straight × twisted product uses the boundary pairing of traces, and the
product of two twisted forms evaluates its Whitney construction in each face
from the arguments' values there. This keeps the Leibniz rule exact next to
walls; see :ref:`straight-twisted-products`, :ref:`twisted-twisted-products`
and the wedge product section of :doc:`products`.

Degrees of freedom on the dual complex
--------------------------------------

A space hosted on the dual complex holds only the dual cells inside the
domain, half and quarter cells included; the extended boundary cells are
not part of it. On a non-periodic 4 × 4 grid with
``GridMapping::straight_on_primal()``, for example, twisted 0-forms have 16
degrees of freedom (the element centres), twisted 1-forms 40 (the dual edges
crossing the 40 primal edges, 16 of them halves), and twisted 2-forms 25
(the dual faces around the 25 primal vertices, 12 halves and 4 quarters).
:doc:`structured-grids` shows where each cell is stored.

The boundary data belongs to each form, not to the space: every form
carries values on the extended boundary cells, zero until
``set_boundary_values`` sets them, kept by copies, and dropped by forms that
wrap a PETSc vector. What reads them:

- The exterior derivative on the dual complex. The boundary of a dual cell
  crossing a primal boundary cell includes the extended boundary cell next
  to it, so :math:`d` reads its value, and Stokes' theorem holds with the
  boundary term. Everything built on that :math:`d` sees the data too: the
  codifferential and Hodge Laplacian of forms hosted on the primal complex
  (:math:`\delta = \pm\star d \star`, whose dual intermediate form has zero
  boundary data, hence the condition :math:`\operatorname{tr}\star u = 0`
  discussed above), and the Lie derivative.
- The boundary pairing and inner product, and ``boundary_values()``.

What does not read them: Hodge stars, pairings and inner products of the
domain, ``ProxyReconstruction``, and the interior product. The extrusion
reconstructions (centered, upwind, WENO) only use the form's own degrees of
freedom: along an axis normal to the boundary, the cells next to a target
are the half cells, whose densities are their values divided by their half
measures. Centered reconstruction averages them; WENO stencils that would
reach past the half cells fall back to WENO3 and then to first-order
upwinding. Boundary data enters advection through Cartan's formula,
:math:`L_X \alpha = i_X\, d\alpha + d\, i_X \alpha`, in the
:math:`d\alpha` term: the interior product returns a form without boundary
data, so the outer :math:`d` of the second term reads zeros. Assembled
matrices hold the linear part of every operator, as described above.

.. _forms-on-the-boundary:

Forms on the boundary
---------------------

:cpp:func:`declib::FormSpace::boundary_space` (or
``DiscreteManifold::boundary_space(k, orientation, bundle)``) gives the
:cpp:class:`declib::BoundaryFormSpace` of a space: forms of the same type
on :math:`\partial M`, for degrees :math:`0` to :math:`n-1`, with one value
per primal boundary :math:`k`-cell:

- for a space hosted on the primal complex, the value on the primal boundary
  cell itself: the trace;
- for a space hosted on the dual complex, the value on the extended boundary
  dual cells paired with it, summed over its pieces when the cell lies on
  several faces (the corner vertex in the figure above), with each piece
  oriented to agree with the primal cell.

Both kinds are indexed by the same primal boundary cells in the same order,
which is why the boundary Hodge star between them is diagonal. Boundary
forms are ordinary forms: create them empty, from a function, or with an
operator, and read or write their values through their PETSc vector.

.. code-block:: cpp

   auto V  = M->space(0, Orientation::Twisted);           // hosted on the dual complex
   auto B  = V->boundary_space();
   Form g  = B->from_function(f);                         // de Rham map on the boundary
   Form u  = V->zeros();
   u.set_boundary_values(g);                              // natural boundary data of u
   Form g2 = u.boundary_values();                         // g again
   auto S0 = M->space(1, Orientation::Straight);
   Form t  = (*Trace::create(S0))(w);                     // trace of a primal-hosted form
   Form s  = (*BoundaryHodgeStar::create(t.space_ptr()))(t);

.. code-block:: python

   V = M.space(0, dl.Orientation.TWISTED)
   B = V.boundary_space()
   g = B.from_function(f)
   u = V.zeros()
   u.set_boundary_values(g)
   g2 = u.boundary_values()
   t = dl.Trace(M.space(1, dl.Orientation.STRAIGHT))(w)
   s = dl.BoundaryHodgeStar(t.space)(t)
   g.vec.getArray()          # the values, in the boundary space's order

``from_function`` on a boundary space is the trace of the de Rham map for a
primal-hosted space, and the integrals over the boundary dual pieces for a
dual-hosted one. ``set_boundary_values(g)`` splits each value of :math:`g`
among the pieces of its cell in proportion to their measures. The boundary
Hodge star (:cpp:class:`declib::BoundaryHodgeStar`) maps the trace of a
primal-hosted :math:`k`-form to boundary values of degree :math:`n-1-k`,
and the boundary pairing and inner product read boundary forms (see
:ref:`boundary-pairings`). :cpp:class:`declib::CheckpointFile` saves and
loads boundary forms like any other (see :doc:`checkpointing`).

The values are numbered rank by rank. On each rank the order follows the
boundary faces (low then high side of :math:`x`, then of :math:`y` and
:math:`z`), then the strata of the cells, then the cells element by element
(:math:`x` fastest); a cell on several faces comes once, at its first face.
Like the numbering of domain forms, this depends on the decomposition;
:cpp:class:`declib::CheckpointFile` stores boundary forms sorted by cell,
independent of it.

The boundary of a box is a closed :math:`(n-1)`-manifold, and
:cpp:class:`declib::BoundaryExteriorDerivative` is its exterior derivative
:math:`d_\partial`, from boundary :math:`k`-forms to boundary
:math:`(k+1)`-forms (:math:`k \le n-2`). On a space hosted on the primal
complex it is the incidence of the primal boundary cells, with the signs of
the domain's :math:`d`, so it commutes with the trace exactly,
:math:`d_\partial \operatorname{tr} = \operatorname{tr} d`. On a space hosted
on the dual complex it is fixed by summation by parts on the closed
boundary,
:math:`\langle d_\partial a, b \rangle_\partial = (-1)^{k+1} \langle a, d_\partial b \rangle_\partial`
for a primal-hosted :math:`k`-form :math:`a`, with no boundary term. Both
satisfy :math:`d_\partial d_\partial = 0` and Stokes' theorem on their cells:
:math:`d_\partial` of the de Rham map of :math:`\omega` is the de Rham map of
:math:`d\omega`, including on the boundary dual cells that bend around edges
and corners of the box.

.. code-block:: cpp

   auto B0 = M->boundary_space(0, Orientation::Straight);
   auto dB = BoundaryExteriorDerivative::create(B0);      // boundary 0-forms -> boundary 1-forms
   Form g  = B0->from_function(f);
   Form dg = (*dB)(g);                                     // de Rham map of df on the boundary edges

.. code-block:: python

   B0 = M.boundary_space(0, dl.Orientation.STRAIGHT)
   dg = dl.BoundaryExteriorDerivative(B0)(B0.from_function(f))

:cpp:class:`declib::BoundaryMean` averages a boundary 0-form over the two ends
of every boundary 1-cell, which makes it a coefficient for boundary 1-forms,
:math:`a\, db = (A_\partial a)\,(d_\partial b)` cell by cell. The values of a
0-form hosted on the dual complex carry the orientation of the boundary (the
de Rham map of the constant 1 is :math:`-1` on some faces of a box), which a
plain mean would cancel at the corners; :math:`A_\partial` takes it out, so
the mean of the constant 1 is 1 on every cell, and
:math:`d_\partial(ab) = A_\partial a\, d_\partial b + A_\partial b\, d_\partial a`
holds exactly for the product :math:`ab` of the functions.

.. code-block:: cpp

   auto A = BoundaryMean::create(B0);                      // boundary 0-forms -> coefficients on boundary 1-cells

.. code-block:: python

   a_mean = dl.BoundaryMean(B0)(a)

The domain operators (the exterior derivative, the Hodge star of the
domain, interior products) do not accept boundary spaces. Boundary spaces
on unstructured grids are not implemented yet.
