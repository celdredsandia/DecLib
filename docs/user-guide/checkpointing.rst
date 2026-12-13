Checkpointing and plotting output
=================================

:cpp:class:`declib::CheckpointFile` (Python :class:`declib.io.CheckpointFile`)
saves meshes and forms to HDF5 files and loads them back, through PETSc's
HDF5 viewer. A file holds named meshes and named forms; a form is saved once
or as a time series with one step per save. Files do not depend on the
number of MPI ranks: a file written on 4 ranks loads on 1 and the other way
around. For plotting, :cpp:class:`declib::ProxyReconstruction` turns
cochains into point values, and :cpp:func:`declib::CheckpointFile::write_xdmf`
writes an XDMF file that ParaView and VisIt open.

Checkpointing needs a PETSc configured with HDF5 (``--download-hdf5``); see
:doc:`../getting-started/installation`. ``CheckpointFile::available()``
tells whether the build has it. Without HDF5 everything else works and
``CheckpointFile::open`` throws.

Saving and loading
------------------

A form is saved on a mesh in the same file, so save the mesh first. Loading
rebuilds the mesh, then loads each form into a space of that mesh:

.. code-block:: cpp

   #include <declib/declib.hpp>
   using namespace declib;

   auto out = CheckpointFile::open(PETSC_COMM_WORLD, "state.h5", FileMode::Write);
   out->save(*M, "mesh");
   out->save(u, "u");   // a straight 1-form, say
   out->close();

   auto in = CheckpointFile::open(PETSC_COMM_WORLD, "state.h5", FileMode::Read);
   auto M2 = in->load_manifold("mesh");
   Form u2 = in->load(M2->space(1, Orientation::Straight), "u");

.. code-block:: python

   from declib import CheckpointFile, Orientation

   with CheckpointFile("state.h5", "w") as f:
       f.save(M, "mesh")
       f.save(u, "u")

   with CheckpointFile("state.h5") as f:
       M2 = f.load_manifold("mesh")
       u2 = f.load(M2.space(1, Orientation.STRAIGHT), "u")

The space passed to ``load`` must have the saved form's type (degree,
orientation and bundle) and be a boundary space exactly when the saved form
came from one; ``form_type(name)`` and ``is_boundary_form(name)`` tell which.
The mesh must equal the saved one (same cells, lengths, boundaries and
mapping), but it need not be the object loaded from the file: a form can
also load onto a mesh the program built itself. Mismatches throw
``TypeError``.

``load_manifold`` reuses the saved decomposition when the communicator has
as many ranks as the run that wrote the file, so a restart on the same
number of ranks puts every cell on the same rank. On a different number of
ranks PETSc chooses a decomposition. ``load_manifold(name, ranks)`` sets the
ranks per axis explicitly. A form saved from a space with essential
conditions loads into a space with or without them: conditions belong to
spaces and are not saved. The natural boundary data of a form hosted on the
dual complex (:cpp:func:`declib::Form::boundary_values`) is saved with the
form when it has any, and loaded with it.

A mesh with a :cpp:class:`declib::stag::PolynomialGeometry` (or a
:cpp:struct:`declib::stag::VertexGeometry`, see :doc:`structured-grids`)
saves its reference grid, degree, dual placement and coordinate nodes, and
``load_manifold`` rebuilds the same geometry. A mesh with an
:cpp:class:`declib::stag::AnalyticGeometry` saves its reference grid, the
physical coordinates of its cells and a fingerprint of the map, but not the
map itself, which is code. Pass the map (and its Jacobian, if any) to
``load_manifold`` again to get the analytic geometry back; it throws if the
map does not reproduce the saved mesh. Without the map, the mesh comes back
as the degree-2 :cpp:class:`~declib::stag::PolynomialGeometry` interpolating
the saved coordinates (the images of the reference midpoints of every primal
cell), with the same reference grid and dual placement. An analytic geometry
built with a ``checkpoint_degree`` of 3 to 5 also saves the nodes of its
interpolant of that degree, and comes back as that polynomial geometry
instead, so that a reloaded mesh keeps the accuracy of the order-6 Galerkin
star (:ref:`mgd-hodge-star`). Either way a file can be
read without the code that wrote it (forms load into it unchanged; the
geometry differs from the map by the interpolation error). Passing a map for
a non-analytic mesh, or a Jacobian without a map, throws ``TypeError``.
``mesh_geometry(name)`` returns ``"rectilinear"``, ``"analytic"`` or
``"polynomial"`` and ``mesh_dimension(name)`` the dimension, so a program can
tell which it has:

.. code-block:: python

   with CheckpointFile("run.h5", "r") as f:
       if f.mesh_geometry("mesh") == "analytic":
           M = f.load_manifold("mesh", map=wavy)
       else:
           M = f.load_manifold("mesh")

Saving a mesh under a name that already holds the same mesh does nothing,
which is what a restart in append mode needs; a different mesh under that
name throws.

Time series
-----------

``save(f, name, t)`` appends ``f`` as the next step of the series ``name``
at time ``t``. ``load(space, name, step)`` reads a step back: steps count
from 0, negative steps count from the end, and the default is the last
step. ``load_at_time`` finds a step by its time, ``steps(name)`` and
``times(name)`` describe the series. Several forms can share their steps
with ``begin_step`` / ``end_step``, a context manager in Python:

.. code-block:: cpp

   auto f = CheckpointFile::open(PETSC_COMM_WORLD, "run.h5", FileMode::Write);
   f->save(*M, "mesh");
   for (int n = 0; n < nsteps; ++n) {
       // ... advance u and p to time t ...
       f->begin_step(t);
       f->save(u, "u");
       f->save(p, "p");
       f->end_step();
   }

.. code-block:: python

   with CheckpointFile("run.h5", "w") as f:
       f.save(M, "mesh")
       for n in range(nsteps):
           # ... advance u and p to time t ...
           with f.step(t):
               f.save(u, "u")
               f.save(p, "p")

A restart opens the file in append mode (``FileMode::Append``, ``"a"``),
loads the step to restart from, and keeps saving: new steps continue the
series. To restart from an earlier step, ``truncate(name, steps)`` first
drops the steps after it:

.. code-block:: python

   with CheckpointFile("run.h5", "a") as f:
       M = f.load_manifold("mesh")
       V = M.space(1, Orientation.STRAIGHT)
       u = f.load(V, "u", step=40)
       t = f.times("u")[40]
       f.truncate("u", 41)
       # ... continue from (u, t), saving with f.save(u, "u", t) ...

Point values and vector proxies
-------------------------------

A :math:`k`-cochain with :math:`0 < k < n` lives on edges or faces, which
plotting tools do not understand. :cpp:class:`declib::ProxyReconstruction`
evaluates the cubical Whitney form of the cochain at the centres of the
primal :math:`n`-cells (``ProxyLocation::Cells``, the default) or at the
primal vertices (``ProxyLocation::Vertices``), and returns a 0-form there:
hosted on the dual complex for cells, on the primal complex for vertices.
The :cpp:enum:`declib::FieldKind` says how to read the cochain:

- ``FieldKind::Components``: the :math:`\binom{n}{k}` coefficients of the
  form in the basis :math:`dx^I`, for any degree except 1-forms in 2D;
- ``FieldKind::OneForm``: the vector :math:`u` of a 1-form :math:`u^\flat`;
- ``FieldKind::NMinusOneForm``: the flux vector :math:`F` of an
  :math:`(n-1)`-form :math:`i_F \mathrm{vol}`.

The range takes values in ``Bundle::trivial(m * r)`` for :math:`m` components
and a fiber of rank :math:`r` (index ``b * r + c``), or is scalar when
:math:`m r = 1`. The reconstruction averages the two neighbouring cell
values along each axis of the cell, so it is exact for constant fields,
second order on uniform grids, and first order in the layer next to a
non-periodic boundary. On a mapped geometry the reconstruction runs on the
reference grid and the result is mapped with the Piola map of the reading
(see :doc:`structured-grids`). The operator is linear and assemblable; its
transpose maps point values back to cochains.

**Orders 4 and 6.** The last argument, ``order`` (default 2), set to 4 or 6
evaluates the cochain in the mimetic Galerkin difference (MGD) basis of
degree :math:`p = \text{order} - 1` that the Galerkin star of that order
uses (see :ref:`mgd-hodge-star`) in place of the Whitney forms: a tensor
product of the 1D nodal functions (axes the cell does not span) and edge
functions (axes it spans), evaluated at the target point, with the two
pieces averaged where the point sits on a breakpoint. Next to walls the
shifted stencils of the basis apply and the extended dual wall nodes are
extrapolated at degree :math:`p`, so no natural data are needed. It is
exact for polynomials of degree :math:`p - 1`, needs :math:`p + 1` cells
along each bounded axis, and throws ``TypeError`` for dual-hosted forms
with barycentric dual cells. Measured in ``tests/test_proxy.cpp`` (max norm):
the full order on periodic grids (3.8 to 4.0, 5.9 to 6.0); next to walls
about :math:`p + 1` for 0-forms (3.5 to 4.5, 6.1 to 6.4) and :math:`p` for
the other degrees (2.9 to 3.9, 4.8 to 5.9), as the edge functions reproduce
degree :math:`p - 1` only.

.. code-block:: cpp

   auto R = ProxyReconstruction::create(V1, FieldKind::OneForm);   // at the cells
   Form u_cells(R->range());
   R->apply(u, u_cells);
   Form F_vertices = reconstruct_proxy(F, FieldKind::NMinusOneForm, ProxyLocation::Vertices);

.. code-block:: python

   from declib import FieldKind, ProxyLocation, ProxyReconstruction, reconstruct_proxy

   u_cells = ProxyReconstruction(V1, FieldKind.ONE_FORM)(u)
   F_vertices = reconstruct_proxy(F, FieldKind.N_MINUS_ONE_FORM, ProxyLocation.VERTICES)
   u4 = reconstruct_proxy(u, FieldKind.ONE_FORM, ProxyLocation.CELLS, order=4)   # MGD basis

Proxies are ordinary forms: save them with ``CheckpointFile::save`` like any
other.

Plotting with ParaView and VisIt
--------------------------------

``write_xdmf(path)`` writes an XDMF file next to the HDF5 file that
describes its meshes and the forms a plotting tool can show, referencing
the datasets of the HDF5 file without copying them:

- every 2D or 3D mesh becomes a co-rectilinear grid (``2DCoRectMesh`` or
  ``3DCoRectMesh``), or a rectilinear grid listing its vertex planes
  (``2DRectMesh`` or ``3DRectMesh``) when an axis has uniform dual cells
  or the map is separable (:cpp:func:`declib::stag::AnalyticGeometry::separable`),
  or, for any other mapped geometry, a curvilinear grid (``2DSMesh`` or
  ``3DSMesh``) whose points are the saved vertex coordinates (curved cells
  are drawn with straight edges between their vertices), with a temporal
  collection when any of its forms is a time series;
- forms stored on vertices become node data and forms stored on primal
  :math:`n`-cells become cell data: 0-forms, :math:`n`-forms and the
  proxies above;
- a fiber of rank 3 becomes a vector, other ranks one scalar per component
  (``u_0``, ``u_1``, ...).

Forms of degree :math:`0 < k < n` are left out: reconstruct their proxies
and save those. 1D meshes are not written. Call ``write_xdmf`` after the last
save (or after every save, to plot a running simulation):

.. code-block:: python

   with CheckpointFile("run.h5", "w") as f:
       f.save(M, "mesh")
       for n in range(nsteps):
           # ... advance u ...
           with f.step(t):
               f.save(u, "u")
               f.save(reconstruct_proxy(u, FieldKind.ONE_FORM), "u_cells")
       f.write_xdmf("run.xmf")

Open ``run.xmf`` in ParaView with the *XDMF Reader*. The legacy *XDMF2*
reader of VTK places 2D grids in its :math:`y`-:math:`z` plane (DecLib++
:math:`x` along VTK :math:`y`); the data is correct, only the view is
rotated. 3D grids are placed as expected.

Complete examples
-----------------

``examples/advection.cpp`` saves its solution every 10 steps and writes
``advection.xmf``. :download:`examples/checkpoint.py
<../../examples/checkpoint.py>` runs the heat equation, saves the solution
and the vector proxy of its gradient as time series, restarts from the last
step in append mode, and writes ``heat.xmf``:

.. literalinclude:: ../../examples/checkpoint.py
   :language: python
   :start-at: def save_step

File layout
-----------

The file layout is documented in the reference of
:cpp:class:`declib::CheckpointFile` and versioned by the root attribute
``declib_format_version`` (currently 2). A file with a newer version than
the library knows is refused; files of version 1, which predate the
``uniform`` attribute, load with uniform primal cells. In short:

- ``/meshes/<mesh>`` is a group whose attributes describe the mesh: cells,
  boundaries, lengths, origin, the layout of each axis (``uniform``:
  ``primal``, ``dual``, ``shifted_dual`` or ``shifted_both``; a reader that
  meets a value it does not know reports it), mapping, and the decomposition that wrote it; a mapped
  mesh adds ``orthogonal``, ``map_checksum``, ``dual_placement``
  (``"reference_centre"`` or ``"barycentric"``) and a subgroup
  ``coordinates`` with the physical coordinates of every primal cell's
  reference midpoint, one dataset per stratum (on a periodic axis its
  last plane is the image of plane :math:`N`, not a copy of plane 0); a
  polynomial mesh also has ``degree`` and a dataset ``nodes`` of shape
  (:math:`pN_z+1`, :math:`pN_y+1`, :math:`pN_x+1`, n) with all its
  coordinate nodes; a separable analytic map adds ``separable`` (1) and
  ``vertex_planes_x``, ``vertex_planes_y``, ``vertex_planes_z``, the
  physical coordinates of its vertex planes (it reloads as any analytic
  mesh: the map passed to ``load_manifold()`` is not known to be separable);
- ``/forms/<form>`` is a group whose attributes give the form's mesh and
  type, with one dataset per stratum named after the primal cells that
  store the values (``vertex``, ``edge_x``, ..., ``face_xy``, ...,
  ``element``), in natural order with shape (Nz, Ny, Nx[, r]);
- a time series adds a leading step dimension to every dataset and a
  ``time`` dataset;
- boundary spaces store their values in a dataset ``values`` sorted by the
  boundary cells listed in the dataset ``cells``.

Every dataset has :math:`N+1` entries along every axis its stratum does not
extend along. On a periodic axis the last plane repeats plane 0, as in a
closed periodic array, and ``load`` ignores it. This repeated plane is a
known limitation, kept because it lets PETSc's DMDA viewer do all the I/O:
tools that read the files directly must drop it. :mod:`declib.post` reads
the files with h5py alone and drops it (see :doc:`post-processing`).
Datasets without it are not implemented yet (see ``TODO.md``).

Restrictions
------------

Only structured grids with a rectilinear, analytic or polynomial geometry
are saved; saving another manifold throws ``TypeError``. Unstructured grids (DMPlex) are not
implemented yet. Every member function is collective on the file's
communicator.
