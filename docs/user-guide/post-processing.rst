Post-processing and plotting
============================

:mod:`declib.post` reads the HDF5 files written by
:cpp:class:`declib::CheckpointFile` (see :doc:`checkpointing`) and turns the
cochains in them into NumPy arrays of point values. It needs only NumPy and
`h5py <https://www.h5py.org>`_: no MPI, PETSc or compiled extension, so a
file written on a cluster can be read on a laptop where DecLib++ itself is
not built. ``import declib.post`` works there; the rest of the ``declib``
package then raises ``ImportError`` when used.

.. code-block:: bash

   pip install -r python/requirements-post.txt   # h5py, matplotlib, pyvista, ...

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

:meth:`~declib.post.hdf5.FormData.coordinates` gives the point that
represents each value: the centre of the primal cell named by the stratum,
which is where the dual cell stored there crosses it (an element centre for
a dual vertex, a face centre for the dual edge through that face).
:meth:`~declib.post.hdf5.FormData.measures` gives the measure of each cell
behind a value, primal or dual; dual cells crossing a boundary plane of a
non-periodic axis are half cells along that axis.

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
