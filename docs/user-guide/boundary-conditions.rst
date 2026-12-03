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
       :cpp:func:`declib::Form::boundary_lift`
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
relative cochain space :math:`C^k(M, \partial M)`.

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

Natural conditions
------------------

On a non-periodic axis, the dual complex is closed with extended dual cells
(``DualBoundary::Extended``, the default). Dual cells crossing primal cells
in a boundary plane are half cells, and further dual cells lie in the
boundary itself: in 1D a boundary dual vertex at each end, in 2D a dual
vertex at the centre of each boundary edge and a dual edge along the
boundary around each boundary vertex, and so on.

.. figure:: figures/dual-boundary.svg
   :alt: In 1D, a grid of four elements whose dual complex has half dual
         edges at both ends and a boundary dual vertex on each end point.
         In 2D, the lower-left corner of a grid, with quarter and half dual
         faces at the boundary, boundary dual vertices at the midpoints of
         the boundary edges and boundary dual edges along the boundary.
   :align: center

   The extended dual complex. Boundary dual cells hold natural boundary data
   and are not degrees of freedom.

The boundary dual cells are stored in the ghost layer of the form's local
vector, outside the owned values, so ghost exchanges keep them. Their values
are zero unless they are set with :cpp:func:`declib::Form::set_boundary_values`,
which applies the de Rham map of a given form on the boundary dual cells of a
region (with a :cpp:enum:`declib::FieldKind` for degree-1 forms in 2D). Operators read them wherever their stencils reach the boundary, and
the dual exterior derivative then satisfies the discrete Stokes theorem with
boundary terms, :math:`d R(\omega) = R(d\omega)` on every dual cell. By
default the Laplacian of a 0-form on the dual complex therefore imposes
:math:`u = 0` on the boundary.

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
no boundary data. To solve :math:`A x = b` with boundary data :math:`g`,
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

Changing the boundary data of a form changes :cpp:func:`declib::Form::state`,
so operators that hold the form as a frozen argument rebuild their cached
matrices.
