Post-processing and plotting
============================

:mod:`declib.post` reads the HDF5 files written by
:cpp:class:`declib::CheckpointFile` (see :doc:`checkpointing`) and turns the
cochains in them into NumPy arrays of point values. It needs only NumPy and
`h5py <https://www.h5py.org>`_: no MPI, PETSc or compiled extension, so a
file written on a cluster can be read on a laptop where DecLib++ itself is
not built. ``import declib.post`` works there; the rest of the ``declib``
package then raises ``ImportError`` when used.

``pip install`` installs the Python package without building anything, so
``declib.post`` can be used without DecLib++ or PETSc; the extra ``plot``
adds the plotting packages (matplotlib, pyvista, imageio, pillow):

.. code-block:: bash

   pip install "./python[plot]"                  # from a DecLib++ checkout
   pip install "declib[plot] @ git+https://github.com/celdredsandia/DecLib.git#subdirectory=python"

The rest of ``declib`` needs the compiled extension, which only the CMake
build makes (see :doc:`/getting-started/installation`); with a build, use the
package in place (``PYTHONPATH=<DecLib>/python``) and install only the
dependencies of ``declib.post``:

.. code-block:: bash

   pip install -r python/requirements-post.txt   # h5py, matplotlib, pyvista, imageio, pillow

Loading forms
-------------

:func:`~declib.post.hdf5.list_forms` lists what a file holds, and
:func:`~declib.post.hdf5.load_form` reads one form into a
:class:`~declib.post.hdf5.FormData`:

.. code-block:: python

   from declib import post

   post.list_forms("heat.h5")        # {"u": {"degree": 0, "steps": 11, ...}, ...}
   u = post.load_form("heat.h5", "u")            # every step of the series
   u_end = post.load_form("heat.h5", "u", step=-1)
   u_half = post.load_form("heat.h5", "u", time=0.5)
   u.values["vertex"].shape                       # (steps, Nx + 1, Ny + 1, 1) on a bounded 2D grid
   x, y = u.coordinates("vertex")

``FormData.values`` maps each stratum (``vertex``, ``edge_x``, ...,
``element``, named after the primal cells that store the values, as in the
file) to an array of shape ``(steps, n_x[, n_y[, n_z]], components)``:

- the file's (z, y, x) order is turned around to (x, y, z), so
  ``values["edge_x"][s, i, j, c]`` is the edge that starts at vertex
  :math:`(i, j)` and the arrays match ``np.meshgrid(..., indexing="ij")``;
- the step axis is always there (length 1 for a form saved without a time),
  and so is the component axis (the fiber rank, 1 for a scalar form);
  :meth:`~declib.post.hdf5.FormData.array` drops axes of length 1;
- a form hosted on the dual complex is stored on the primal cells its dual
  cells cross (see :doc:`structured-grids`), so its strata are those of the
  primal cells of the complementary degree.

On a periodic axis the files repeat plane 0 as a last plane (see
:doc:`checkpointing`). ``load_form`` drops it (``trim_periodic=True``, the
default), checking that it does repeat plane 0, so a stratum has :math:`N`
entries along an axis it spans or that is periodic, and :math:`N+1` along a
non-periodic axis it does not span. ``trim_periodic=False`` keeps the
datasets as saved.

Meshes with a mapped geometry load too (see :doc:`structured-grids`). A
:class:`~declib.post.hdf5.MeshData` of a mapped mesh (``mesh.mapped``)
describes the rectilinear *reference* grid with its usual fields and adds the
CG coordinate nodes and their degree: the saved nodes of a
:cpp:class:`declib::stag::PolynomialGeometry`, or, for an
:cpp:class:`declib::stag::AnalyticGeometry`, the interpolant of its checkpoint
degree (degree 2 through the saved coordinates unless it was saved with a
higher ``checkpoint_degree``: the geometry a reload without the map gives).
:meth:`~declib.post.hdf5.MeshData.map` and
:meth:`~declib.post.hdf5.MeshData.jacobian` evaluate the coordinates with
NumPy (:mod:`declib.post.curvilinear`), as the library does: periodic seams
wrap with their shift and the map is reflected beyond the walls. On a mapped
mesh, coordinates are physical points, measures are those of the curved
cells (by Gauss quadrature on each part of a cell between primal planes),
:func:`~declib.post.fields.proxy` applies the Piola maps of
:cpp:class:`declib::ProxyReconstruction`, and every plot draws the curved
grid: pseudocolour plots and pyvista grids use the mapped vertices
(``StructuredGrid`` in 3D), and mesh plots draw curved edges and faces as
polylines and small patches. Dual cells are always read as the images of the
reference dual cells, also for a mesh with barycentric dual vertices (an
:math:`O(h^2)` difference in coordinates and measures).

:meth:`~declib.post.hdf5.FormData.coordinates` gives the point that
represents each value: the centre of the primal cell named by the stratum,
which is where the dual cell stored there crosses it (an element centre for
a dual vertex, a face centre for the dual edge through that face).
:meth:`~declib.post.hdf5.FormData.measures` gives the measure of each cell
behind a value, primal or dual; dual cells crossing a boundary plane of a
non-periodic axis end at the boundary (half cells along that axis, unless it
has uniform dual cells, whose boundary elements are :math:`3h/2` wide, or a
shifted layout, whose cells next to the wall follow the moved vertices;
meshes of every layout load (:attr:`~declib.post.hdf5.MeshData.layout`),
and :func:`~declib.post.fields.proxy` interpolates from the actual positions
on the irregular ones, as the C++ reconstruction does).

Only the requested steps are read from disk. For series too large for
memory, :func:`~declib.post.hdf5.open_series` keeps the file open and reads
one step per access:

.. code-block:: python

   with post.open_series("advection.h5", "rho") as series:
       for t, frame in zip(series.times, series):
           ...   # frame is a FormData with one step

Natural boundary data saved with a dual-hosted form is read with
``load_form(..., boundary_data=True)`` into ``FormData.boundary``, and forms
saved from a :cpp:class:`declib::BoundaryFormSpace` with
:func:`~declib.post.hdf5.load_boundary_form`; both give a
:class:`~declib.post.hdf5.BoundaryData` with one row per primal boundary cell
(its stratum mask and element index, as in the file) and the centre of each
cell from :meth:`~declib.post.hdf5.BoundaryData.coordinates`.
:func:`~declib.post.hdf5.load_mesh` reads a mesh into a
:class:`~declib.post.hdf5.MeshData`, and
:meth:`MeshData.from_manifold <declib.post.hdf5.MeshData.from_manifold>`
describes a live :class:`~declib.manifold.DiscreteManifold` the same way.

Densities and vector proxies
----------------------------

A :math:`k`-cochain holds integrals over cells. Two functions turn it into
point values:

- :func:`~declib.post.fields.density` divides each value by the measure of
  its cell, giving the mean of the form over the cell (mean tangential
  component on an edge, mean flux density through a face, cell average);
- :func:`~declib.post.fields.proxy` is the NumPy version of
  :cpp:class:`declib::ProxyReconstruction`, with the same result to
  round-off (the tests compare them in 1D–3D, on both grid mappings, for
  every degree, reading and location, on periodic, bounded and mixed grids).
  It reads the cochain as the vector :math:`u` of a 1-form
  (``kind="one_form"``), the flux vector :math:`F` of an :math:`(n-1)`-form
  (``kind="n_minus_one_form"``) or its coefficients in the basis
  :math:`dx^I` (``kind="components"``), and evaluates it at element centres
  (``location="cells"``) or vertices (``location="vertices"``). It is exact
  for constant fields, second order on uniform grids and first order in the
  layer next to a non-periodic boundary. A degree-1 form in 2D has both
  vector readings, so ``kind`` is required there.

:func:`~declib.post.fields.vector_field` accepts a 1-form, an
:math:`(n-1)`-form or a vector proxy saved from ``ProxyReconstruction`` (a
0-form whose fiber rank is :math:`n`), and
:func:`~declib.post.fields.magnitude` and
:func:`~declib.post.fields.vector_components` take it apart:

.. code-block:: python

   F = post.load_form("heat.h5", "flux", step=-1)      # a 1-form in 2D
   v = post.vector_field(F, kind="n_minus_one_form")   # at the element centres
   vx, vy = post.vector_components(v)
   speed = post.magnitude(v).array()

Norms and comparisons
---------------------

:func:`~declib.post.fields.norms` gives one value per step and component:
the discrete :math:`L^2` norm of the diagonal Hodge star
(:math:`\big(\sum_\sigma \omega_\sigma^2 |\star\sigma|/|\sigma|\big)^{1/2}`),
the discrete :math:`L^1` norm (:math:`\sum_\sigma |\omega_\sigma|\,|\star\sigma|`),
the largest density, or the integral of a 0-form or an :math:`n`-form.
:func:`~declib.post.fields.time_series` applies a norm, or any function of a
one-step ``FormData``, to every step of a form or of an
:func:`~declib.post.hdf5.open_series`, for conservation checks:

.. code-block:: python

   t, mass = post.time_series(post.load_form("advection.h5", "rho"), "integral")
   drift = abs(mass[-1, 0] - mass[0, 0]) / abs(mass[0, 0])

:func:`~declib.post.fields.difference` subtracts two forms on the same
mesh, and :func:`~declib.post.fields.restrict` restricts a primal-hosted
cochain to a coarser mesh whose cells are unions of fine cells by summing
the fine values, which is exact for cochains. Together they measure
convergence from the files of runs at several resolutions:

.. code-block:: python

   coarse = post.load_form("run32.h5", "u", step=-1)
   fine = post.load_form("run64.h5", "u", step=-1)
   err = post.norms(post.difference(post.restrict(fine, coarse.mesh), coarse))

Mesh plots
----------

:func:`~declib.post.mesh.plot_mesh` draws a mesh with matplotlib in 1D and
2D and with pyvista in 3D. It takes a :class:`~declib.post.hdf5.MeshData`,
the mesh of a ``FormData``, a checkpoint file with one mesh, or a live
:class:`~declib.manifold.DiscreteManifold`:

.. code-block:: python

   post.plot_mesh("heat.h5")                                  # primal and dual, dual dashed
   post.plot_mesh(M, which="dual", part="boundary")           # extended boundary dual cells only
   post.plot_mesh(M, which="primal", quadrature=2, tangents=True, normals=True)
   post.plot_mesh(M, labels="ijk", labels_on=("edges",), entities=("edges",))
   post.plot_mesh(M3, off_screen=True, screenshot="mesh.png")  # 3D with pyvista

The primal complex is blue and the dual complex orange, as in the diagrams
of :doc:`structured-grids`. ``which`` picks ``"primal"``, ``"dual"`` or
``"both"``; in the overlay the dual complex is dashed (pyvista has no
dashed lines, so 3D dual edges are split into dashes; in 1D the dual line is
also drawn just below the primal one). ``entities`` picks the families of
cells drawn (``"vertices"``, ``"edges"``, ``"faces"``, ``"cells"``).

.. figure:: figures/post-mesh-parts.png
   :alt: Three plots of a 4 by 3 bounded grid. Left: the primal grid in
         solid blue with dots at its vertices and the dual grid in dashed
         orange with squares at its vertices, including half cells along the
         boundary and dual vertices at the midpoints of the boundary edges.
         Middle: only the interior cells of both. Right: only the boundary
         cells, which are the primal edges and vertices on the boundary and
         the extended dual cells lying in it.
   :align: center

   ``part`` splits each complex into interior and boundary cells.

``part`` keeps the interior cells, the boundary cells or both, in either
complex and in the overlay. Primal boundary cells are those lying in a
boundary plane of a non-periodic axis. Dual boundary cells are the extended
boundary dual cells, which lie in the boundary (see
:doc:`boundary-conditions`); the dual half cells crossing a boundary plane
count as interior, or as boundary with ``include_half_cells=True``. Boundary
cells are drawn with a heavier line. A periodic mesh has no boundary. Along
a periodic axis the dual cells around plane 0 wrap around the domain and are
drawn as two halves, one at each end.

.. figure:: figures/post-mesh-details.png
   :alt: Left: a primal 4 by 3 grid with two quadrature points marked on
         every edge, a short arrow along each edge at those points pointing
         in the positive axis direction, and a normal arrow across each edge
         pointing to plus x for y-edges and minus y for x-edges. Right: a
         grid periodic in x with primal and dual edges labelled with their
         element indices; the dual edges at the bottom and top boundaries
         carry indices -1 and 3 along y.
   :align: center

   Quadrature points with tangents and normals, and labels.

``quadrature=order`` marks the points of the tensor Gauss rule the de Rham
map uses for that polynomial order (``max(1, (order + 2) // 2)`` points per
axis the cell spans; ``True`` means the default order 4) on the families
in ``quadrature_on``, primal and dual, half and boundary cells included.
``tangents=True`` draws the unit tangent of each edge along its inner
orientation, which is the positive axis for primal and dual edges alike.
``normals=True`` draws the unit normal of each :math:`(n-1)`-cell along its
outer orientation, :math:`(-1)^c e_c` for the missing axis :math:`c`: the
normal of the flux reading ``FieldKind.N_MINUS_ONE_FORM``. In 2D this is
:math:`+x` across :math:`y`-edges and :math:`-y` across :math:`x`-edges;
in 3D :math:`+x`, :math:`-y` and :math:`+z` across the :math:`yz`,
:math:`xz` and :math:`xy` faces. The signs come from
:mod:`declib.post.orientation`, a port of
``include/declib/stag/orientation.hpp``. Without ``quadrature`` the arrows
are drawn at cell centres.

``labels`` writes, on the families in ``labels_on``, the element index of
the slot that stores each cell (``"ijk"``; dual cells carry the index of the
primal cell they cross, extended boundary dual cells their :math:`-1` or
:math:`N` slot, as in :doc:`structured-grids`), the flat index into the
stratum's dataset in the file with :math:`x` fastest (``"natural"``), or the
``DMStag`` slot name with the element index (``"stratum"``).

.. figure:: figures/post-mesh-3d.png
   :alt: A 3 by 2 by 2 bounded grid in 3D: blue primal edges and vertices,
         dashed orange dual edges with dual vertices at the element centres
         and on the boundary faces.
   :align: center

   A 3D mesh drawn with pyvista.

:func:`~declib.post.cells.mesh_entities` returns the same geometry as
arrays for one family of cells (corners of every box piece, centres, storage
indices, interior/half/boundary kind, and with ``quadrature`` the points,
weights, tangents and normals), for plots of one's own. The figures on this
page are drawn by ``docs/user-guide/figures/make_post_figures.py``.

Field plots
-----------

The plot functions take a ``FormData`` and a step (the last by default),
and pick where to draw each value from the form's degree and complex.
:math:`k`-forms with :math:`k > 0` are drawn as densities
(``density=True``, the default; dual half cells count with half their
measure), and fields with several fiber components take ``component=``. A
function given a form it does not plot raises ``TypeError`` naming the
function that does.

.. code-block:: python

   u = post.load_form("heat.h5", "u")
   post.plot_1d(u)                                  # 1D 0- and 1-forms
   post.plot_scalar_2d(rho, style="contourf")       # 2D 0- and 2-forms
   post.plot_vector_2d(F, kind="n_minus_one_form")  # 2D degree-1 forms (quiver)
   post.plot_vector_2d(F, kind="n_minus_one_form", style="magnitude", arrows=True)
   post.plot_scalar_3d(p, style="isosurface", levels=5, off_screen=True, screenshot="p.png")
   post.plot_vector_3d(B, style="glyphs")           # 3D 1- and 2-forms

1D (matplotlib)
~~~~~~~~~~~~~~~

:func:`~declib.post.plot1d.plot_1d` draws 0-forms as lines through their
point values (primal: at the vertices; dual: at the element centres,
extended flat to both ends of a bounded domain) and 1-forms as one constant
per cell (primal edges, or dual edges with half cells at a bounded end).
``style="points"`` marks every value at its point instead. On a periodic
domain lines and stairs cover the whole interval, and natural boundary data
loaded with the form is marked at the ends.

.. figure:: figures/post-fields-1d.png
   :alt: Left: a primal 0-form drawn through ten vertex values and a dual
         0-form through the element centres, both approximating the same
         wave. Right: the densities of a primal 1-form as steps over the
         ten edges, and of a dual 1-form as steps over the dual edges, with
         half-width steps at both ends.
   :align: center

   0-forms and 1-forms on a bounded 1D grid.

2D (matplotlib)
~~~~~~~~~~~~~~~

:func:`~declib.post.plot2d.plot_scalar_2d` shades a primal 0-form smoothly
between its vertex values, fills the primal elements with the values of a
dual 0-form or a primal 2-form, and fills the dual cells around the
vertices (with half and quarter cells along a bounded edge) with a dual
2-form. ``style="contourf"`` draws filled contours through the points that
represent the values instead. A periodic axis is covered entirely.

:func:`~declib.post.plot2d.plot_vector_2d` draws a degree-1 form or a saved
vector proxy. A cochain is reconstructed with
:func:`~declib.post.fields.proxy` at the element centres (or the vertices,
``location="vertices"``); ``kind`` says whether it is a 1-form (``u`` with
:math:`u \cdot t` integrated along edges) or an :math:`(n-1)`-form (``F``
with :math:`F \cdot \nu` integrated across edges), since both exist in 2D.
``style="quiver"`` draws arrows, every ``stride``-th along each axis (about
32 per axis by default), with the longest arrow 0.9 of the arrow spacing
unless ``scale`` is given; ``style="magnitude"`` colours by :math:`|v|`,
with unit arrows on top with ``arrows=True``.

.. figure:: figures/post-fields-2d.png
   :alt: Four panels on a grid bounded in x and periodic in y: a smoothly
         shaded primal 0-form, the same function as a dual 2-form filling
         dual cells with half cells along the left and right edges, arrows
         of a 1-form's vector proxy, and the magnitude of that vector field
         as coloured cells with white unit arrows on top.
   :align: center

   Scalars and a vector field in 2D.

3D (pyvista)
~~~~~~~~~~~~

The 3D functions draw on a ``pyvista.ImageData`` whose points are the
vertices and whose cells are the elements: vertex values (primal 0-forms,
dual 3-forms) are point data, with plane 0 repeated along periodic axes,
and element values (dual 0-forms, primal 3-forms) are cell data.
:func:`~declib.post.plot3d.plot_scalar_3d` draws three orthogonal slices
(``style="slices"``, through ``slices`` or the centre), a volume rendering
(``"volume"``), isosurfaces at ``levels`` (``"isosurface"``) or the half of
the domain on the high-:math:`x` side of a plane (``"clip"``); volume
rendering and isosurfaces average cell data to the points.
:func:`~declib.post.plot3d.plot_vector_3d` reads a 1-form as :math:`u` and a
2-form as the flux vector :math:`F` (or takes a saved proxy) and draws
arrows scaled and coloured by magnitude (``style="glyphs"``, about 16 per
axis by default) or :math:`|v|` with any of the scalar styles
(``style="magnitude"``, ``magnitude_style=...``). Both return the
``pyvista.Plotter``: call ``show()`` on it, or pass ``off_screen=True`` and
``screenshot=`` to write an image without a window. They draw into a given
``plotter`` to combine several plots.

.. list-table::
   :widths: 50 50

   * - .. figure:: figures/post-fields-3d-s.png
          :alt: Three orthogonal coloured slices through a cube showing a
                0-form, with the outline of the domain and faint grid lines.

          ``plot_scalar_3d(s, show_mesh=True)``
     - .. figure:: figures/post-fields-3d-F.png
          :alt: Arrows in a cube swirling around the vertical axis with an
                upward component, coloured by their length.

          ``plot_vector_3d(F, stride=2)`` for a 2-form

Animations
----------

:func:`~declib.post.animation.animate` turns any of the field plots into an
animation of a time series. It reads one step at a time and updates the
artists of the first frame in place, so series larger than memory work.

.. code-block:: python

   post.animate("heat.h5", "q", "q.gif")                       # 2D scalar, all steps
   post.animate("heat.h5", "grad_q", "grad.mp4", fps=20)       # saved proxy: arrows
   post.animate("run.h5", "u", "u.gif", kind="one_form", style="magnitude", steps=slice(0, None, 5))
   post.animate("run3d.h5", "rho", "rho.gif", style="isosurface", levels=4)
   anim = post.animate("run1d.h5", "u")                         # 1D/2D without a file
   anim.to_jshtml()                                             # in a notebook

The plot function is chosen from the dimension and the form
(:func:`~declib.post.animation.default_plot`: degree-1 forms,
:math:`(n-1)`-forms and vector proxies are vectors) or given with
``plot=``; other keywords go to it. ``clim="global"`` (the default) fixes
the colour limits, the y range in 1D and the arrow scale to the range over
all shown steps, which costs one extra pass over the file; ``"per_frame"``
rescales every frame (1D and 2D) and a pair of floats fixes them. ``title``
is a format string with ``t``, ``step`` and ``name``, or a function of the
time. ``.gif`` files are written with pillow and ``.mp4`` files with
ffmpeg (matplotlib's writer in 1D and 2D, imageio-ffmpeg in 3D). Without
``output``, 1D and 2D animations are returned as a
``matplotlib.animation.FuncAnimation``; 3D animations need a file.

A complete example
------------------

``examples/plot_checkpoint.py`` reads the file written by
``examples/checkpoint.py`` (the heat equation on the periodic unit square),
prints the norms of every step, plots the mesh, the last step and the
gradient, and writes an animation. It runs as part of the test suite.

.. literalinclude:: ../../examples/plot_checkpoint.py
   :language: python
