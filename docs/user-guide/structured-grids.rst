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
   auto geom = stag::UniformGeometry<3>::create(topo, {.lengths = {1.0, 1.0, 0.5}});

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

Boundaries
----------

Every axis is periodic or not. On a non-periodic axis the dual complex is
closed with extended dual cells (``DualBoundary::Extended``): dual cells
crossing boundary-plane primal cells are half cells, and dual cells lying in
the boundary itself carry the natural boundary data of forms hosted on the
dual complex. Forms hosted on the primal complex take essential conditions as
constrained degrees of freedom instead. See :doc:`boundary-conditions`.

Geometries
----------

:cpp:class:`declib::stag::UniformGeometry` is the only geometry so far.
Rectilinear (tensor-product spacing) and mapped (curvilinear) geometries are
not implemented yet and will share its interface.
