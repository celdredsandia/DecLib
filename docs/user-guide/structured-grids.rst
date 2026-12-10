Structured grids (DMStag)
=========================

:cpp:class:`declib::stag::Topology` builds a logically Cartesian complex in
1, 2 or 3 dimensions on PETSc ``DMStag``. A staggered grid stores values on
vertices, edges, faces and elements, which are exactly the strata of the
cubical complex. The dual of a cubical complex is cubical too, and every dual
cell is stored on the stratum of the primal cell it crosses, so one ``DMStag``
decomposition serves every form type.

.. code-block:: cpp

   using namespace declib;
   auto topo = stag::Topology<3>::create(PETSC_COMM_WORLD,
       {.cells = {64, 64, 64},
        .boundary = {stag::Boundary::Periodic, stag::Boundary::Periodic, stag::Boundary::Ghosted}});
   auto geom = stag::RectilinearGeometry<3>::create(topo, {.lengths = {1.0, 1.0, 0.5}});

Storage
-------

``DMStag`` numbers elements by :math:`(i, j, k)` and stores, with each
element, one slot per location on its low sides: the vertex, the edges and
the faces that touch its lower-left corner, and the element itself. A primal
cell of a stratum at element :math:`(i, j, k)` spans :math:`[x_i, x_{i+1}]`
along each of its axes and sits on the plane :math:`x_i` along the others. On
a non-periodic axis with :math:`N` elements, ``DMStag`` adds the extra layer
of vertices, edges and faces at :math:`x_N`.

The dual of a cubical complex is cubical too. Dual vertices sit at element
centres, and every dual cell is stored in the slot of the primal cell it
crosses, so one ``DMStag`` decomposition serves every form type. The dual
cell crossing a primal cell spans the complementary axes.

.. figure:: figures/stag-layout-1d.svg
   :alt: One element of a 1D grid. The vertex at x_i is stored at LEFT and
         the edge from x_i to x_i+1 at ELEMENT. The dual edge around x_i is
         stored at LEFT and the dual vertex at the centre at ELEMENT.
   :align: center

   1D: element :math:`i` stores the vertex :math:`x_i` (``LEFT``) and the
   edge :math:`[x_i, x_{i+1}]` (``ELEMENT``), and with them the dual edge
   :math:`[x_{i-1/2}, x_{i+1/2}]` and the dual vertex :math:`x_{i+1/2}`.

.. figure:: figures/stag-layout-2d.svg
   :alt: One element of a 2D grid. Primal cells: vertex at DOWN_LEFT, x-edge
         at DOWN, y-edge at LEFT, face at ELEMENT. Dual cells: the dual face
         around the vertex at DOWN_LEFT, the vertical dual edge crossing the
         x-edge at DOWN, the horizontal dual edge crossing the y-edge at
         LEFT, and the dual vertex at the element centre at ELEMENT.
   :align: center

   2D: the slots of element :math:`(i, j)`. The x-edge on the bottom of the
   element is crossed by a dual edge along :math:`y`, and the y-edge on its
   left by a dual edge along :math:`x`.

.. figure:: figures/stag-layout-3d.svg
   :alt: One element of a 3D grid drawn as a cube with x to the right, y up
         and z toward the viewer. The vertex at the back-bottom-left corner
         is BACK_DOWN_LEFT; the x-, y- and z-edges from it are BACK_DOWN,
         BACK_LEFT and DOWN_LEFT; the xy-, xz- and yz-faces are BACK, DOWN
         and LEFT; the cell is ELEMENT.
   :align: center

   3D: the slots of element :math:`(i, j, k)`. ``DMStag`` names locations by
   the low sides they touch: ``LEFT`` is low :math:`x`, ``DOWN`` low
   :math:`y` and ``BACK`` low :math:`z`.

.. list-table::
   :header-rows: 1

   * - Primal cell
     - 1D
     - 2D
     - 3D
     - Dual cell stored there
   * - vertex
     - ``LEFT``
     - ``DOWN_LEFT``
     - ``BACK_DOWN_LEFT``
     - dual :math:`n`-cell
   * - edges
     - ``ELEMENT``
     - x: ``DOWN``, y: ``LEFT``
     - x: ``BACK_DOWN``, y: ``BACK_LEFT``, z: ``DOWN_LEFT``
     - dual :math:`(n-1)`-cell
   * - faces
     -
     - ``ELEMENT``
     - xy: ``BACK``, xz: ``DOWN``, yz: ``LEFT``
     - dual :math:`(n-2)`-cell
   * - element
     -
     -
     - ``ELEMENT``
     - dual vertex

Strata are numbered by dimension, then by the bit mask of the axes they span
(x = 1, y = 2, z = 4), as in :cpp:func:`declib::stag::Topology::all_strata`;
in 3D: vertex, x-, y-, z-edge, xy-, xz-, yz-face, element. Form components of
a :math:`k`-form use the same order for the basis
:math:`dx^{i_1} \wedge \dots \wedge dx^{i_k}`.

Each :cpp:class:`declib::stag::FormSpace` has its own compatible ``DMStag``
(``DMStagCreateCompatibleDMStag``) with dofs only on its strata, and vectors of
type ``VECKOKKOS``. Kernels read values through
:cpp:class:`declib::stag::FormView`.

.. _orientation-conventions:

Orientation conventions
-----------------------

Straight forms are integrated over cells with an *inner* orientation (a
direction along the cell), twisted forms over cells with an *outer*
orientation (a direction across it). Every cell, primal or dual, gets both
from two rules:

1. **Inner orientation.** A cell spanning the axes
   :math:`q_1 < \dots < q_k` carries the orientation of
   :math:`dx^{q_1} \wedge \dots \wedge dx^{q_k}`. Edges point along the
   positive axis, faces turn as xy, xz and yz, and vertices and elements are
   positive. A dual cell spans the axes complementary to the primal cell it
   crosses and is oriented the same way, by its own sorted axes.
2. **Outer orientation.** The outer orientation of a cell with inner
   orientation :math:`t` is the transverse orientation :math:`T` with
   :math:`T \wedge t = dx^1 \wedge \dots \wedge dx^n`, the standard
   orientation of :math:`\mathbb{R}^n`. This identifies twisted forms with
   straight forms: the value of a twisted form on a cell is the integral of
   its straight proxy over the cell with its inner orientation.

The complex that hosts straight forms uses the inner orientations, and the
complex that hosts twisted forms the outer ones. Under
``GridMapping::straight_on_primal()`` these are the top-left and bottom-right
panels of the figures below; under ``GridMapping::twisted_on_primal()`` the
top-right and bottom-left.

.. figure:: figures/stag-orientation-1d.svg
   :alt: Orientations in 1D. Primal vertex: inner plus, outer arrow along x.
         Primal edge: inner arrow along x, outer plus. Dual edge: inner arrow
         along x, outer plus. Dual vertex: inner plus, outer arrow along x.
   :align: center

   1D: an outer orientation of a vertex is a direction through it, and an
   outer orientation of an edge is a sign.

.. figure:: figures/stag-orientation-2d.svg
   :alt: Orientations in 2D. Primal inner: vertex plus, x-edge points along
         plus x, y-edge along plus y, face counterclockwise. Primal outer:
         vertex counterclockwise, x-edge crossed toward minus y, y-edge
         crossed toward plus x, face plus. Dual inner: dual face
         counterclockwise, vertical dual edge along plus y, horizontal dual
         edge along plus x, dual vertex plus. Dual outer: dual face plus,
         vertical dual edge crossed toward plus x, horizontal dual edge
         crossed toward minus y, dual vertex counterclockwise.
   :align: center

   2D: the outer orientation of an edge is its direction turned clockwise by
   90°, so an x-edge is crossed toward :math:`-y` and a y-edge toward
   :math:`+x`.

.. figure:: figures/stag-orientation-3d.svg
   :alt: Orientations in 3D. Primal inner: edges along plus x, y and z, the
         xy-, xz- and yz-faces turning x to y, x to z and y to z, vertex
         plus, element a right-handed triad. Primal outer: each edge
         encircled by the right-hand rule, the xy-face crossed toward plus
         z, the xz-face toward minus y, the yz-face toward plus x, vertex a
         right-handed triad, element plus. Dual: the dual vertex, the dual
         z-edge through the xy-face and the dual yz-face across the x-edge,
         with their inner and outer orientations.
   :align: center

   3D: inner and outer orientations are related by the right-hand rule. The
   xz-face turns from :math:`x` to :math:`z`, so it is crossed toward
   :math:`-y`. The dual panels show one cell of each dimension; the others
   follow by symmetry.

Consequences that are easy to get wrong:

- A twisted :math:`(n-1)`-form on a cell is the flux through it in the
  direction of its outer orientation. The flux form of a vector field
  :math:`u` is :math:`i_u\,\mathrm{vol} = \sum_b (-1)^b u^b\, dx^{b^c}`, so
  in 2D an x-edge holds the flux toward :math:`-y` (the integral of
  :math:`-u^y`), and in 3D an xz-face holds the flux toward :math:`-y`.
  See :ref:`vector-fields-on-cells`.
- The dual cell crossing a primal cell :math:`\sigma` spanning :math:`A` has
  outer orientation :math:`s_A` times the inner orientation of
  :math:`\sigma`, with :math:`s_A` the sign of
  :math:`dx^A \wedge dx^{A^c}`. That is the sign of the topological pairing
  on :math:`\sigma` (see :doc:`pairings`); in 2D it is :math:`-1` for
  y-edges only, in 3D for y-edges and xz-faces only.

With these conventions

- :math:`(d\omega)_\sigma = \sum_m (-1)^m (\omega_{\sigma^+_{b_m}} - \omega_{\sigma^-_{b_m}})`
  on either complex, where :math:`\sigma^\pm_b` are the faces at the high and
  low end of the :math:`m`-th axis :math:`b_m` of :math:`\sigma`;
- the diagonal star is :math:`\star dx^A = s_A\, dx^{A^c}` times the ratio of
  measures;
- the pairing of a cell and its dual cell carries the same sign :math:`s_A`,
  so :math:`\langle a, \star a \rangle > 0`.

All signs come from ``declib/stag/orientation.hpp``. The figures are drawn
by ``docs/user-guide/figures/make_figures.py`` from the same two rules.

.. _vector-fields-on-cells:

Tangents, normals and the de Rham map of vector fields
------------------------------------------------------

A vector field :math:`u` is stored as a 1-form by integrating its tangent
component along edges, and as an :math:`(n-1)`-form by integrating its
normal component across :math:`(n-1)`-cells. Both directions come from the
orientation rules above:

- the **tangent** :math:`t` of an edge is the unit vector along its inner
  orientation, the positive direction of the axis it spans;
- the **normal** :math:`\nu` of an :math:`(n-1)`-cell is the unit vector
  along its outer orientation, so :math:`\nu \wedge t = dx^1 \wedge \dots \wedge dx^n`
  with :math:`t` its inner orientation. In 2D an edge's normal is its
  tangent turned clockwise by 90°, orthogonal to it; in 3D a face's normal
  follows the right-hand rule from its sorted axes.

.. list-table::
   :header-rows: 1
   :widths: 14 22 22 42

   * - Cell
     - Tangent :math:`t`
     - Normal :math:`\nu`
     - Value of a constant :math:`u`
   * - 2D x-edge
     - :math:`+x`
     - :math:`-y`
     - 1-form :math:`u_x h_x`, :math:`(n-1)`-form :math:`-u_y h_x`
   * - 2D y-edge
     - :math:`+y`
     - :math:`+x`
     - 1-form :math:`u_y h_y`, :math:`(n-1)`-form :math:`u_x h_y`
   * - 3D xy-face
     -
     - :math:`+z`
     - :math:`u_z h_x h_y`
   * - 3D xz-face
     -
     - :math:`-y`
     - :math:`-u_y h_x h_z`
   * - 3D yz-face
     -
     - :math:`+x`
     - :math:`u_x h_y h_z`

The rules are the same for primal and dual cells and for straight and
twisted forms: the orientation of a form only decides which complex holds
it. The :math:`(n-1)`-form values are the integrals of the flux form
:math:`i_u\,\mathrm{vol} = \sum_b (-1)^b u^b\, dx^{b^c}` and the 1-form
values those of :math:`u^\flat = \sum_b u^b\, dx^b`.

In 2D, 1-forms and :math:`(n-1)`-forms are both forms on edges, and the same
field gives different values under the two readings. A degree-1 form in 2D
therefore has to say which it is, with :cpp:enum:`declib::FieldKind`:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``FieldKind``
     - The function gives
   * - ``Components``
     - the coefficients :math:`\omega_I` of :math:`\sum_I \omega_I\, dx^I`;
       not allowed for degree-1 forms in 2D
   * - ``OneForm``
     - a vector field, stored as :math:`\int_e u \cdot t`; degree 1
   * - ``NMinusOneForm``
     - a vector field, stored as :math:`\int_f u \cdot \nu`; degree
       :math:`n-1`

:cpp:func:`declib::FormSpace::from_function` reads components by default,
and throws for a degree-1 space in 2D unless it is given a kind.
:cpp:func:`declib::FormSpace::from_vector_field` takes a vector field and
infers the reading from the space where it can: components for a
vector-valued 0-form, ``OneForm`` for 1-forms and ``NMinusOneForm`` for
:math:`(n-1)`-forms when :math:`n \ne 2`. In 2D it needs the kind. The same
kind goes to :cpp:struct:`declib::EssentialCondition` and
:cpp:func:`declib::Form::set_boundary_values` (see :doc:`boundary-conditions`).

.. code-block:: cpp

   auto u   = [](std::span<const Real> x, std::span<Scalar> v) { v[0] = -x[1]; v[1] = x[0]; };
   auto S1  = M->space(1, Orientation::Straight);
   auto T1  = M->space(1, Orientation::Twisted);
   Form c   = S1->from_vector_field(u, FieldKind::OneForm);        // circulations along edges
   Form f   = T1->from_vector_field(u, FieldKind::NMinusOneForm);  // fluxes across edges
   Form f2  = S1->from_function(u, FieldKind::NMinusOneForm);      // same field, straight flux
   auto V0u = M->space(FormType{0, Orientation::Straight, Bundle::tangent(2)});
   Form p   = V0u->from_vector_field(u);                           // point values

.. code-block:: python

   u = lambda x, y: (-y, x)
   c = M.space(1, dl.Orientation.STRAIGHT).from_vector_field(u, dl.FieldKind.ONE_FORM)
   f = M.space(1, dl.Orientation.TWISTED).from_vector_field(u, dl.FieldKind.N_MINUS_ONE_FORM)
   w = M.space(1, dl.Orientation.STRAIGHT).from_function(lambda x, y: (x, y), kind=dl.FieldKind.ONE_FORM)

Since the readings are exact linear maps, the flux of :math:`u` equals the
circulation of :math:`u` turned counterclockwise, :math:`(-u_y, u_x)`, to
round-off; the tests check this on both complexes.

Boundaries
----------

Every axis is periodic or not. The figure overlays the primal and dual grids
in both cases.

.. figure:: figures/primal-dual-grids.svg
   :alt: Two 4 by 4 grids with their dual grids drawn dashed through the
         element centres. On the periodic grid, opposite sides are
         identified and the dual cell around the corner vertex is made of
         four quarters at the four corners. On the non-periodic grid, dual
         cells along the boundary are halves and the one at the corner is a
         quarter, and a frame of boundary dual edges and boundary dual
         vertices runs along the boundary.
   :align: center

   Primal grid (blue) and dual grid (orange). (a) Periodic: the vertex
   planes :math:`x_N` and :math:`x_0` are the same, so there are :math:`N`
   of each kind of cell per axis and every dual cell is a full cell; the
   dual cells around vertices on :math:`x_0` wrap around the domain. (b)
   Non-periodic: there are :math:`N+1` vertex planes, the dual cells crossing
   the boundary planes are half (or quarter) cells, and the extended dual
   complex adds cells lying in :math:`\partial M`.

On a non-periodic axis the dual complex is closed with extended dual cells:
dual cells crossing primal cells in a boundary plane end at the boundary (half cells with uniform
primal cells, see `Geometries`_), and further dual cells lie in the
boundary itself. Each primal :math:`k`-cell inside the domain or on its
boundary is paired with the dual :math:`(n-k)`-cell crossing it, and each
primal :math:`k`-cell in a boundary face is also paired with an extended
boundary dual :math:`(n-1-k)`-cell in that face (see the figure in
:doc:`boundary-conditions`). Forms hosted on the dual complex take natural
boundary data on the extended cells; forms hosted on the primal complex take
essential conditions on their boundary degrees of freedom. See
:doc:`boundary-conditions`.

Where cells are stored
~~~~~~~~~~~~~~~~~~~~~~

A form's degrees of freedom are the entries of its global vector, one per
cell (times the fiber rank):

- along a non-periodic axis, cells that do not span the axis sit on the
  :math:`N+1` planes :math:`x_0, \dots, x_N`, and cells that span it fill
  the :math:`N` layers between them; along a periodic axis there are
  :math:`N` of each;
- a form hosted on the dual complex stores each dual cell inside the domain,
  half and quarter cells included, in the slot of the primal cell it
  crosses, so its degrees of freedom are exactly the slots of the primal
  cells of the complementary degree.

The extended boundary cells are not degrees of freedom. Each one is stored
in the ghosted local vector, in a slot just outside the domain: the boundary
dual cell paired with a primal boundary cell :math:`\sigma` that spans the
axes :math:`A` and lies in the face normal to axis :math:`b` is stored on the
stratum :math:`A \cup \{b\}`, at the element index of :math:`\sigma` with
the index along :math:`b` replaced by :math:`-1` (low face) or :math:`N`
(high face). Element :math:`-1` is a ghost element, and on a stratum that
spans :math:`b` element :math:`N` is ``DMStag``'s ghost layer beyond the
last element, so neither is in the global vector. In 2D, for example, the
boundary dual vertex at the midpoint of the boundary edge
:math:`[x_i, x_{i+1}] \times \{y_0\}` is in the ``ELEMENT`` slot of element
:math:`(i, -1)`, and the boundary dual edge around the boundary vertex
:math:`(x_i, y_N)` is in the ``LEFT`` slot (a :math:`y`-edge) of element
:math:`(i, N)`.

.. figure:: figures/dual-storage-1d.svg
   :alt: A 1D grid of four elements with one ghost element on each side,
         and four rows of storage slots. Primal vertices are in the LEFT
         slots of elements 0 to 4, primal edges in the ELEMENT slots of
         elements 0 to 3, dual edges in the LEFT slots of elements 0 to 4
         with half cells at both ends, and dual vertices in the ELEMENT
         slots of elements 0 to 3. The boundary dual vertices at x_0 and
         x_4 are in the ELEMENT slots of elements -1 and 4.
   :align: center

   Storage in 1D. Element 4 is the extra layer that ``DMStag`` adds on a
   non-periodic axis: its ``LEFT`` slot (the vertex :math:`x_4`) is a
   degree of freedom, its ``ELEMENT`` slot only exists in the local vector,
   where the boundary dual vertex at :math:`x_4` is stored.

The global vector is numbered by PETSc rank by rank; on each rank element
by element (:math:`x` fastest), and within an element in ``DMStag``'s slot
order, with only the strata the form uses. This numbering depends on the
decomposition, so code should not rely on it: read values by element and
stratum with :cpp:class:`declib::stag::FormView` (which also reaches the
boundary dual cells at element :math:`-1` and :math:`N`), or save the form
with :cpp:class:`declib::CheckpointFile`, which writes every stratum in
natural order (see :doc:`checkpointing`). Boundary form spaces have their
own numbering, described in :doc:`boundary-conditions`.

Geometries
----------

:cpp:class:`declib::stag::RectilinearGeometry` is a tensor-product geometry
with its own uniform spacing :math:`h_a` along each axis, independent of the
other axes, so interior cells are boxes :math:`h_x \times h_y \times h_z`.
Equal spacings give the uniform grid. It is orthogonal: every dual vertex
lies inside its primal element, and the primal and dual cells that cross meet
at right angles.

Every metric quantity is a product of one-dimensional ones. Along each axis a
:cpp:struct:`declib::stag::AxisGrid` gives the primal vertex planes
:math:`x_i`, the dual vertex planes :math:`c_i` (one inside each element), the
width of each primal cell :math:`[x_i, x_{i+1}]` and of each dual cell
:math:`[c_{i-1}, c_i]` crossing vertex :math:`i` (cut at the walls of a
non-periodic axis). A primal cell's measure is the product of its widths over
the axes it spans, and so is a dual cell's. Kernels read the axis grids
through :cpp:func:`declib::stag::axis_grids`.

The option ``layout`` (:cpp:enum:`declib::stag::AxisLayout`, Python
:class:`declib.geometry.AxisLayout`) chooses, per non-periodic axis, how
the cells next to the walls are laid out; on a periodic axis both complexes
are uniform and the option is ignored. With :math:`N` elements on
:math:`[x_0, x_0 + L]`, the two uniform layouts are:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - ``UniformPrimal`` (default)
     - ``UniformDual``
   * - spacing
     - :math:`h = L / N`
     - :math:`h = L / (N + 1)`
   * - primal vertices :math:`x_i`
     - :math:`x_0 + i h`
     - :math:`x_0`, then :math:`x_0 + (i + \tfrac12) h` for
       :math:`0 < i < N`, and :math:`x_0 + L`
   * - dual vertices :math:`c_i`
     - :math:`x_0 + (i + \tfrac12) h`, the element midpoints
     - :math:`x_0 + (i + 1) h`
   * - primal cell widths
     - :math:`h`
     - :math:`h`, and :math:`3h/2` for the two boundary elements
   * - dual cell widths
     - :math:`h`, and :math:`h/2` for the half cells at the walls
     - :math:`h` everywhere, a distance :math:`h` from the wall to the
       first dual vertex

The two shifted layouts start from ``UniformPrimal`` (:math:`h = L / N`)
and move a few vertices next to each wall, mirrored at the other wall:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - ``ShiftedDual``
     - ``ShiftedBoth``
   * - moved dual vertices
     - :math:`c_0 = x_0 + \tfrac{\sqrt3}{6} h \approx x_0 + 0.289 h`,
       :math:`c_1 = x_0 + (\tfrac{47}{24} - \tfrac{\sqrt3}{6}) h \approx x_0 + 1.670 h`
     - :math:`c_0 = x_0 + \tfrac{\sqrt3}{6} h`
   * - moved primal vertices
     - none
     - :math:`x_1 = x_0 + \tfrac{25 (9 + \sqrt3)}{312} h \approx x_0 + 0.860 h`
   * - fewest cells
     - 6
     - 6

.. figure:: figures/rectilinear-layouts.svg
   :alt: One bounded axis with six elements in the four layouts: half dual cells at the walls with uniform primal cells, boundary primal cells of three halves of h with uniform dual cells, and the moved dual and primal vertices of the two shifted layouts.

   One bounded axis with :math:`N = 6` in the four layouts, with the widths
   of the first three cells of each family. With uniform dual cells no dual
   cell is cut by a wall, but the dual vertex of a boundary element is off
   its centre; the shifted layouts move vertices off the midpoints too.

The shifted positions are chosen for symmetric high-order Hodge star
closures at the walls: with them the dual cell widths integrate the linear
functions exactly at the primal vertices next to the wall, and the primal
cell widths at the dual vertices (see ``tools/generate_hodge_closures.py``).
``HodgeScheme::HighOrder`` uses those closures on them, which makes the
Poisson problem third order on bounded grids (see :doc:`linear-operators`);
it needs at least 10 cells per shifted axis at order 4 and 12 at order 6.

Ghost layers mirror the interior across each wall in every layout. Uniform
dual cells suit forms hosted on the dual complex, which then have no half
cells at the walls; the off-centre dual vertex of the boundary elements makes
the diagonal Hodge star locally first order in one layer of cells per wall,
and solutions stay second order (measured in ``tests/test_geometry.cpp``;
convergence is approached from below for forms hosted on the primal complex
with uniform dual cells, and at full rate on the shifted layouts).
The axes can be mixed freely: for example uniform dual cells along a bounded
:math:`z` and uniform primal cells along :math:`x` and :math:`y`.

.. code-block:: cpp

   // 2:1:0.5 box with 32 x 16 x 8 cells: h = 1/16 along every axis.
   auto topo = stag::Topology<3>::create(PETSC_COMM_WORLD, {.cells = {32, 16, 8}});
   auto geom = stag::RectilinearGeometry<3>::create(topo, {.lengths = {2.0, 1.0, 0.5}});
   Real hz = geom->spacing(2);

.. code-block:: python

   topo = dl.StagTopology((32, 16, 8))
   geom = dl.RectilinearGeometry(topo, lengths=(2.0, 1.0, 0.5))
   hz = geom.spacing(2)

Every operator works on every layout. The ones that read cell positions
near a wall (the interior product, the Lie derivative,
:cpp:class:`declib::ProxyReconstruction`, :cpp:class:`declib::VelocityGradient`
and the fourth-order :cpp:class:`declib::DensityWeightedVelocity`) build
their weights from the actual positions within a few cells of a wall on
the uniform dual and shifted layouts, and use the uniform weights elsewhere; see
:doc:`products` for the rates on each layout.

.. code-block:: cpp

   // Periodic x and y, bounded z with uniform dual cells: h_z = 0.5 / 9.
   auto topo_b = stag::Topology<3>::create(
       PETSC_COMM_WORLD, {.cells = {32, 16, 8},
                          .boundary = {stag::Boundary::Periodic, stag::Boundary::Periodic, stag::Boundary::Ghosted}});
   auto geom_d = stag::RectilinearGeometry<3>::create(
       topo_b, {.lengths = {2.0, 1.0, 0.5},
                .layout = {stag::AxisLayout::UniformPrimal, stag::AxisLayout::UniformPrimal, stag::AxisLayout::UniformDual}});

.. code-block:: python

   topo_b = dl.StagTopology((32, 16, 8), boundary=(dl.Boundary.PERIODIC, dl.Boundary.PERIODIC, dl.Boundary.GHOSTED))
   geom_d = dl.RectilinearGeometry(topo_b, lengths=(2.0, 1.0, 0.5),
                                   layout=("uniform_primal", "uniform_primal", dl.AxisLayout.UNIFORM_DUAL))

The Hodge Laplacian converges at second order on anisotropic grids, for
every degree and on both mappings, like on uniform ones (measured in
``tests/test_geometry.cpp``). For stretched spacing along an axis, use a
mapped geometry with a separable map (below).

Mapped (curvilinear) geometries
-------------------------------

:cpp:class:`declib::stag::GridMappedGeometry` is the image of a rectilinear
*reference* grid under a map :math:`\Phi : \hat x \mapsto x`. The
reference grid is exactly the grid a
:cpp:class:`declib::stag::RectilinearGeometry` with the same ``lengths``,
``origin`` and ``layout`` options would build (one
:cpp:struct:`declib::stag::AxisGrid` per axis, read with
``reference_axis()``), and every primal cell is the image of its
reference cell. The base class :cpp:class:`declib::MappedGeometry` gives the
batched map and its Jacobian :math:`J = \partial x / \partial \hat x`.
The map comes from one of:

* :cpp:class:`declib::stag::AnalyticGeometry`: a smooth function (and
  optionally its Jacobian);
* :cpp:class:`declib::stag::PolynomialGeometry`: continuous
  piecewise-polynomial (CG) coordinates of degree 1 to 5 (equispaced nodes
  for degrees 1 and 2, Gauss–Lobatto nodes from degree 3), given by their
  nodes or interpolated from a function;
* :cpp:struct:`declib::stag::VertexGeometry`: the vertex coordinates of the
  grid, a :cpp:class:`~declib::stag::PolynomialGeometry` of degree 1.

.. figure:: figures/mapped-grid.svg
   :alt: A rectilinear reference grid with its primal and dual cells, and its image under a smooth map, where edges and faces are curved and the normal of a curved edge changes along it.

   A reference grid (left) and its image under :math:`\Phi` (right), primal
   cells in blue and dual cells in orange. Edges and faces are curved, so
   their tangents and normals change from point to point.

Everything metric is an integral over reference cells:

* the measure of a :math:`k`-cell :math:`A` is
  :math:`\int_{\hat A} \sqrt{\det (J_A^T J_A)}\, d\hat x`, with
  :math:`J_A` the columns of :math:`J` along the axes of :math:`A`; the
  extended dual boundary cells are measured in the boundary (their reference
  cells lie in the wall plane), so they are pieces of the curved boundary;
* the de Rham map integrates the pullback :math:`\Phi^* \omega` over the
  reference cell, :math:`(\Phi^*\omega)_I = \sum_K \omega_K \det J[K, I]`
  (the minor of :math:`J` with rows :math:`K` and columns :math:`I`), at
  ``Quadrature.order`` Gauss points per axis. The tangent of a curved edge,
  and the normal of a curved face in the (n-1)-form reading of
  :cpp:enum:`declib::FieldKind`, are the columns and minors of :math:`J`, so
  they follow the cell. The boundary and exterior de Rham maps work the same
  way;
* the dual vertex of each element is the image of its reference centre
  (:cpp:enumerator:`declib::DualPlacement::ReferenceCentre`, the default),
  and dual cells are images of reference dual cells; or, with
  :cpp:enumerator:`declib::DualPlacement::Barycentric`, the dual cells are
  built from barycentres (below). Coordinates are images of reference
  positions (barycentres for barycentric dual vertices);
* the interpolant of a 0-form maps each physical point back to reference
  coordinates (Newton's method on :math:`\Phi`, started at the nearest dual
  vertex) and interpolates multilinearly there. It reads dual-hosted values
  at the reference centres, also with barycentric dual vertices (an
  :math:`O(h^2)` offset).

Because cells are images of reference cells, primal cells tile the domain
and so do dual cells, and :math:`d` commutes with the de Rham map exactly
(Stokes on each curved cell). An analytic map must be defined beyond the
domain, since ghost cells are images of reference cells too (a polynomial
map is extended by reflection, below). On a periodic axis
:math:`a` it must be *shift periodic*,
:math:`\Phi(\hat x + L_a e_a) = \Phi(\hat x) + s_a`, with :math:`s_a`
zero for a closed map (the angle of an annulus) and :math:`L_a e_a` for a
periodic perturbation of the identity. ``create()`` checks shift
periodicity and :math:`\det J > 0` at every reference cell centre. Without
a Jacobian, a sixth-order central difference of the map is used.

The map is called in batches of points (a whole row of cells at a time), so
a Python map receives a ``(P, n)`` array and returns a ``(P, n)`` array; a
Jacobian returns ``(P, n, n)`` with ``J[p, i, a]`` :math:`= \partial x_i /
\partial \hat x_a`.

**Orthogonal maps.** A map whose Jacobian has orthogonal columns, such as
polar coordinates or a separable stretching :math:`x_a = f_a(\hat x_a)`,
keeps primal and dual cells perpendicular. Declare it with
``orthogonal = true``; ``create()`` checks it, and the diagonal Hodge star
then works, with the curved measures and with materials, like on a
rectilinear grid (see :ref:`orthogonal-maps` below). On any other map
:cpp:func:`declib::Geometry::is_orthogonal` is false and the diagonal star
throws :cpp:class:`declib::TypeError`; use the Galerkin star
(``HodgeScheme::Galerkin``, :ref:`galerkin-hodge-star`), the discrete
geometric star (``HodgeScheme::DiscreteGeometric``,
:ref:`discrete-geometric-hodge-star`) or the metric-averaged star
(``HodgeScheme::MetricAveraged``, :ref:`metric-averaged-hodge-star`, on
grids that are not too skewed), which work on every map, with or without a
material. Metric-free operators (:math:`d`,
the wedge product, pairings, the de Rham maps, checkpointing) work on every
map.

**Proxies.** :cpp:class:`declib::ProxyReconstruction` reconstructs the
pulled-back cochain on the reference grid, dividing by reference measures,
and maps the reference proxy to physical space with the Piola map of its
reading: :math:`u = J^{-T} \hat u` for a 1-form,
:math:`F = J \hat F / \det J` for a flux, and in general the inverse
transpose of the :math:`k`-th compound matrix of :math:`J` on the
coefficients in the basis :math:`dx^I` (:math:`1/\det J` for an
:math:`n`-form). :math:`J` is taken at the reference centre (cells), or
averaged over the elements around a vertex inside the domain (vertices, where
a piecewise map has one Jacobian per element). Constant fields on an affine
map come back exactly; on curved maps the proxies are second order.

The high-order Hodge star runs on mapped geometries only as the
summation-by-parts variant on orthogonal maps (see :ref:`orthogonal-maps`);
the ``Pam`` and ``Full`` variants throw :cpp:class:`declib::TypeError`
there. The interior product, the Lie derivative and
:cpp:class:`declib::VelocityGradient` run on the reference grid (see
:doc:`products`).

.. code-block:: cpp

   // Quarter annulus 1 <= r <= 2, 0 <= theta <= pi/2: polar coordinates are orthogonal.
   auto topo = stag::Topology<2>::create(
       PETSC_COMM_WORLD, {.cells = {16, 24}, .boundary = {stag::Boundary::Ghosted, stag::Boundary::Ghosted}});
   auto polar = [](std::span<const Real> xi, std::span<Real> x) {
       for (std::size_t p = 0; p < xi.size(); p += 2) {
           x[p] = xi[p] * std::cos(xi[p + 1]);
           x[p + 1] = xi[p] * std::sin(xi[p + 1]);
       }
   };
   auto geom = stag::AnalyticGeometry<2>::create(
       topo, {.map = polar, .lengths = {1.0, std::numbers::pi / 2}, .origin = {1.0, 0.0}, .orthogonal = true});

.. code-block:: python

   topo = dl.StagTopology((16, 24), boundary=dl.Boundary.GHOSTED)
   polar = lambda xi: np.stack([xi[:, 0] * np.cos(xi[:, 1]), xi[:, 0] * np.sin(xi[:, 1])], axis=1)
   geom = dl.AnalyticGeometry(topo, polar, lengths=(1.0, np.pi / 2), origin=(1.0, 0.0), orthogonal=True)

   # A periodic perturbation of the unit square: shift periodic with s_a = e_a.
   tp = dl.StagTopology((32, 32), boundary=dl.Boundary.PERIODIC)
   wavy = lambda xi: xi + 0.05 * np.sin(2 * np.pi * xi[:, ::-1])
   geom_w = dl.AnalyticGeometry(tp, wavy)

.. _orthogonal-maps:

Orthogonal and separable maps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On an orthogonal map the Jacobian factors as :math:`J = R\,\mathrm{diag}(h_1,
\dots, h_n)`, with :math:`R` the *grid frame* (the unit tangents of the
coordinate lines) and :math:`h_a` the Lamé coefficients. The images of the
reference dual cells (reference-centre duals) are then perpendicular to the
primal cells, and the geometry uses this:

- **Declared and checked.** Orthogonality is never detected: the map is
  declared orthogonal (``orthogonal = true``) and ``create()`` throws if the
  largest cosine between Jacobian columns at the quadrature points exceeds
  :math:`10^{-8}`. Only an :cpp:class:`declib::stag::AnalyticGeometry` can
  be orthogonal. A :cpp:class:`declib::stag::PolynomialGeometry` is not,
  even when it interpolates an orthogonal map, since its cells are not
  orthogonal (the Jacobian of the interpolant has :math:`O(h^p)` cosines),
  and :cpp:struct:`declib::stag::VertexGeometry` throws
  :cpp:class:`declib::TypeError` on a declared orthogonality.
- **Diagonal star with materials.** The diagonal star weighs each
  primal–dual pair with the diamond averages of :ref:`material-hodge-star`
  over the curved diamond (reference-space quadrature weighted by
  :math:`\det J`, the material read at the image point).
- **Tensors in the grid frame.** The components of a diagonal tensor act
  along the coordinate lines, :math:`K = R\,\mathrm{diag}(K_1, \dots,
  K_n)\,R^T` (radial and azimuthal conductivities on an annulus), in every
  star. The diagonal star also takes a full tensor that is diagonal in the
  grid frame (:math:`R^T K R` diagonal to :math:`10^{-8}` relative at every
  quadrature point; :cpp:class:`declib::TypeError` otherwise).
- **Closed-form metric.** The reference velocities of the interior product
  and the Lie derivative (:math:`J^{-1}X`), the chain rule of
  :cpp:class:`declib::VelocityGradient` and the Piola matrices of
  :cpp:class:`declib::ProxyReconstruction` use
  :math:`J^{-1} = \mathrm{diag}(h)^{-2}J^T`, :math:`\det J = \prod_a h_a` and
  the compound matrices of :math:`J^{-T}` instead of solving with
  :math:`J`; the results agree with the general path to round-off.
- **High-order stars.** ``HighOrderVariant::Sbp`` puts the Lamé
  coefficients into its summation-by-parts norms, for the domain star, the
  boundary star, ``star_reduction`` and its natural data, and stays
  symmetric positive definite on every orthogonal map
  (:ref:`SBP stars on orthogonal maps <sbp-orthogonal-maps>`). Poisson problems on the annulus converge at
  order 3 (order 4) and 4 (order 6), as on rectilinear boxes.

With these, Poisson problems with a variable scalar material or the
radial–azimuthal tensor converge at second order with the diagonal star
on the polar annulus (1.9–2.0 from 8 to 16 cells per axis in 2D, 1.7–2.0
from 6 to 12 cells in 3D, the cylindrical shell), like with the Galerkin
star, and at 1.9–2.0 (2D) and 1.9 (3D) on stretched boxes
(``test_orthogonal_maps.cpp``).

**Separable maps.** A map :math:`x_a = f_a(\hat x_a)` with every
:math:`f_a` increasing (a stretched rectilinear grid) is built from its
axis maps with :cpp:func:`declib::stag::AnalyticGeometry::separable`: the
grid frame is the identity, primal measures and reference-centre dual
measures are exact products of one-dimensional lengths
:math:`f_a(\hat x_1) - f_a(\hat x_0)` (no quadrature), checkpoints save the
vertex planes and XDMF writes a rectilinear grid (``2DRectMesh`` or
``3DRectMesh``). The derivatives :math:`f_a'` are optional (a sixth-order
central difference otherwise).

.. code-block:: cpp

   // A smooth increasing stretching of [0, 1] along both axes.
   using AG = stag::AnalyticGeometry<2>;
   auto f = [](Real t) { return t + 0.15 * std::sin(2 * std::numbers::pi * t) / (2 * std::numbers::pi); };
   auto geom = AG::separable(topo, {AG::AxisMap{f}, AG::AxisMap{f}});

.. code-block:: python

   f = lambda t: t + 0.15 * np.sin(2 * np.pi * t) / (2 * np.pi)
   geom = dl.AnalyticGeometry.separable(topo, (f, f))
   geom.is_separable, geom.vertex_planes(0)

Polynomial (CG) coordinates and vertex grids
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:cpp:class:`declib::stag::PolynomialGeometry` holds the coordinates as a
continuous piecewise-polynomial field of degree :math:`p \in \{1, 2, 3\}`:
on each primal :math:`n`-cell the map is the tensor-product Lagrange
interpolant of its :math:`(p+1)^n` nodes, at local positions
:math:`\{0, 1\}`, :math:`\{0, \tfrac12, 1\}` or the Gauss–Lobatto points
:math:`\{0, \tfrac12 \mp \tfrac{1}{2\sqrt5}, 1\}` of each reference cell
(``reference_nodes()`` lists them per axis). Neighbouring cells share the
nodes on their common faces, so the grid is watertight. The node grid has
:math:`pN_a + 1` nodes along axis :math:`a`, :math:`x` fastest, and every
rank holds all of them. Nodes are given directly or by interpolating a
function at the reference node positions (``interpolate()``), which
reproduces maps that are polynomials of degree :math:`p` in each reference
coordinate exactly.

:cpp:struct:`declib::stag::VertexGeometry` builds degree 1 from the
:math:`\prod_a (N_a + 1)` vertex coordinates: cells are multilinear in
reference coordinates, with straight edges and bilinear faces in 3D.

*Periodic seams.* On a periodic axis the last node plane must be the first
one shifted by a constant vector :math:`s_a` (zero for a closed grid such as
an annulus, :math:`L_a e_a` for a periodic grid in a box); the map wraps with
it, :math:`\Phi(\hat x + L_a e_a) = \Phi(\hat x) + s_a`. ``create()``
throws if the shift is not constant or if :math:`\det J \le 0` at a
reference cell centre. It is never orthogonal (see :ref:`orthogonal-maps`).

*Ghost cells.* Beyond a wall the map is extended by point reflection through
the wall, :math:`\Phi(\hat x) = 2\Phi(\hat x_w) - \Phi(\hat x^*)`, with
:math:`\hat x^*` the mirror image of :math:`\hat x` and :math:`\hat x_w`
its projection on the wall; the extension and its Jacobian are continuous
across the wall.

*Quadrature.* Measures and de Rham maps integrate over each primal cell
separately (a dual cell is split at the primal planes it crosses), since the
map is only continuous across cells. A form that is a polynomial in
reference coordinates on such a grid is integrated exactly with enough
points.

Barycentric dual cells
~~~~~~~~~~~~~~~~~~~~~~

With :cpp:enumerator:`declib::DualPlacement::Barycentric` (on every mapped
geometry) the dual vertex of an element is its barycentre
:math:`b(\tau) = \int_\tau x / |\tau|`, and a dual :math:`k`-cell is the union
of one multilinear patch per primal :math:`n`-cell it crosses: the patch
inside element :math:`K` has as corners the barycentres of the primal faces
:math:`\tau` between the dual cell's primal partner :math:`\sigma` and
:math:`K` (:math:`\sigma \subseteq \tau \subseteq K`), the same corners a
reference dual cell has at the reference centres. Patches of neighbouring
elements meet on their common faces, so barycentric dual cells still tile
the domain, and :math:`d` still commutes with the de Rham map on them.

.. figure:: figures/barycentric-dual.svg
   :alt: A distorted vertex grid with its dual cells: on the left the dual vertices are the images of the reference centres, on the right they are the element barycentres; one dual 2-cell is shaded.

   A vertex grid (blue) and its dual (orange) for both placements. With
   straight edges the edge barycentres are the midpoints in both, and only
   the dual vertices move.

.. code-block:: cpp

   // An annulus 1 <= r <= 2 from cubic (Gauss-Lobatto) coordinates, periodic in the angle.
   auto topo = stag::Topology<2>::create(
       PETSC_COMM_WORLD, {.cells = {8, 48}, .boundary = {stag::Boundary::Ghosted, stag::Boundary::Periodic}});
   auto annulus = [](std::span<const Real> xi, std::span<Real> x) {
       for (std::size_t p = 0; p < xi.size(); p += 2) {
           x[p] = xi[p] * std::cos(xi[p + 1]);
           x[p + 1] = xi[p] * std::sin(xi[p + 1]);
       }
   };
   auto geom = stag::PolynomialGeometry<2>::interpolate(
       topo, annulus,
       {.degree = 3, .lengths = {1.0, 2 * std::numbers::pi}, .origin = {1.0, 0.0},
        .dual_placement = DualPlacement::Barycentric});

   // A grid from vertex coordinates: (N_x + 1) (N_y + 1) points of 2 coordinates, x fastest.
   std::vector<Real> vertices = my_vertex_coordinates();
   auto vgeom = stag::VertexGeometry<2>::create(topo, vertices, {.lengths = {1.0, 2 * std::numbers::pi}});

.. code-block:: python

   topo = dl.StagTopology((8, 48), boundary=(dl.Boundary.GHOSTED, dl.Boundary.PERIODIC))
   annulus = lambda xi: np.stack([xi[:, 0] * np.cos(xi[:, 1]), xi[:, 0] * np.sin(xi[:, 1])], axis=1)
   geom = dl.PolynomialGeometry(topo, map=annulus, degree=3, lengths=(1.0, 2 * np.pi), origin=(1.0, 0.0),
                                dual_placement=dl.DualPlacement.BARYCENTRIC)
   geom.nodes.shape                     # (25, 145, 2): 3 N + 1 nodes per axis, indexing="ij"

   # Vertex coordinates of shape (N_x + 1, N_y + 1, 2), indexing="ij".
   rx, ry = dl.PolynomialGeometry.reference_nodes(topo, 1)
   V = np.stack(np.meshgrid(rx, ry, indexing="ij"), axis=-1)
   V[..., 0] += 0.02 * np.sin(2 * np.pi * V[..., 1])
   vgeom = dl.VertexGeometry(topo, V)

Measures, coordinates, :math:`d`-commutation for both placements, the
interpolant, periodic seams, reflection, polynomial reproduction, Piola
proxies, checkpoints and the checks in ``create()`` are tested in
``tests/test_mapped_geometry.cpp``; the Galerkin star on mapped geometries in
``tests/test_galerkin_star.cpp``, the discrete geometric star in
``tests/test_discrete_geometric_star.cpp`` and the metric-averaged star in
``tests/test_metric_averaged_star.cpp``.
