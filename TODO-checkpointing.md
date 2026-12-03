# TODO: checkpointing and plotting output

A plan for a `CheckpointFile` class. It saves meshes and forms to an HDF5 file
and loads them back: a user opens a file, loads a saved mesh, then loads saved
forms on that mesh, possibly on a different number of MPI ranks. It also covers
time series, where the same form is saved at many time steps, and a
reconstruction of point values and proxy vectors from cochains, so that k-forms
with 0 < k < n can be plotted and saved through the same file.

The plan follows the format of `TODO.md`: each item says what is missing and
how to know it is done. When an item is finished, update this file, `TODO.md`
and the status list in `README.md` in the same pull request (see `AGENTS.md`).

## What PETSc already provides

The design uses PETSc's HDF5 viewer (`PETSCVIEWERHDF5`) for every read and
write, and leaves file handling, parallel I/O and time steps to it.

- **DMStag has no HDF5 support.** There is no HDF5 `DMView`/`DMLoad` for
  DMStag, and `VecView` on a DMStag vector falls back to the generic MPI
  writer, which stores the vector in PETSc's global ordering. That ordering
  depends on the parallel decomposition, so the file could only be read back
  on the same rank layout.
- **DMDA has natural-ordered HDF5 I/O.** `VecView` and `VecLoad` on a DMDA
  vector with an HDF5 viewer write and read an n-dimensional dataset in
  natural (lexicographic) order. The file does not depend on the
  decomposition, and the datasets open directly in h5py, ParaView and VisIt.
- **DMStag converts to DMDA.** `DMStagVecSplitToDMDA(dm, vec, loc, c, &da,
  &vda)` copies one location (a stratum such as `DMSTAG_LEFT` or
  `DMSTAG_ELEMENT`) of a DMStag vector into a DMDA vector, one component or
  all of them. The DMDA has the same decomposition as the DMStag, and its
  extent is N+1 along non-periodic axes (DMStag's dummy points included).
  PETSc has no inverse of the split, but since the decompositions match, the
  values can be copied back rank-locally with `DMStagGetLocationSlot`.
- **Time series.** `PetscViewerHDF5PushTimestepping`, `SetTimestep`,
  `IncrementTimestep` and `GetTimestep` make `VecView`/`VecLoad` write and
  read one slice of an extendable dataset per step.
- **Metadata.** `PetscViewerHDF5WriteAttribute`, `ReadAttribute`,
  `HasAttribute`, `HasDataset`, `HasGroup` and `PushGroup`/`PopGroup` store
  scalars, strings and arrays as attributes of groups and datasets.
- **Build.** The cached PETSc build (`.github/workflows/petsc-cache.yml`)
  already configures parallel HDF5 (`--download-hdf5=1`), but the PETSc that
  the CI workflow builds (`.github/workflows/ci.yml`) does not, and older
  local installs may lack it. See "Build and CI" below.

## Public interface

- `declib::CheckpointFile` in `include/declib/io/checkpoint.hpp`, built on a
  `PetscViewer` of type `PETSCVIEWERHDF5`:
  - `static std::shared_ptr<CheckpointFile> open(MPI_Comm comm, const std::string& path, FileMode mode)`,
    with `FileMode::Read`, `FileMode::Write` (truncate) and `FileMode::Append`.
    Opening is collective. `close()`, and the destructor closes.
  - `void save(const DiscreteManifold& M, const std::string& name)`.
  - `std::shared_ptr<const DiscreteManifold> load_manifold(MPI_Comm comm, const std::string& name, std::optional<std::array<int, Dim>> ranks = {})`
    (the rank array is per axis, as in `Topology::Options::ranks`):
    rebuilds the topology, geometry, grid mapping and manifold. When the
    communicator has as many ranks as the run that saved the mesh, the saved
    decomposition (ranks per axis and ownership ranges) is reused, so the
    reloaded mesh is laid out exactly as before. Otherwise PETSc chooses the
    decomposition. An optional `ranks` argument overrides both (see "File
    layout").
  - `void save(const Form& f, const std::string& name)` for a single value.
  - `void save(const Form& f, const std::string& name, Real time)` appends one
    step of a time series (see "Time series").
  - `Form load(const SpacePtr& space, const std::string& name, std::optional<int> step = {})`
    and `void load(Form& out, const std::string& name, std::optional<int> step = {})`.
    The space must match the saved form type and mesh, or the call throws
    `TypeError`. A form without steps is loaded with no `step`; a time series
    defaults to its last step.
  - Queries: `manifolds()`, `forms()`, `form_type(name)`, `mesh_of(name)`,
    `steps(name)` and `times(name)`.
  - `PetscViewer viewer()` for users who want to add their own datasets or
    attributes.
- Python: `declib.CheckpointFile`, usable as a context manager:
  ```python
  with dl.CheckpointFile("run.h5", "w") as f:
      f.save(M, "mesh")
      f.save(u, "u", time=0.0)

  with dl.CheckpointFile("run.h5", "r") as f:
      M = f.load_manifold("mesh")
      u = f.load(M.space(0, dl.Orientation.STRAIGHT), "u", step=-1)
  ```
  Negative steps count from the end, as in Python.
- A form saved with a name that already exists in `Write`/`Append` mode
  throws unless it is a time series being extended.
- Forms reference their mesh by name. Saving a form whose manifold was not
  saved to the file throws, with a message that names `save(M, name)`.

Done when: the interface is declared, documented in Doxygen and Python
docstrings, and every member is covered by a test.

## File layout

A file is a set of HDF5 groups written through the viewer, with a format
version so that later layouts can still read old files.

```
/                                  attrs: declib_format_version, declib_version
/meshes/<mesh>/                    attrs: backend = "stag", dim, cells[dim],
                                          boundary[dim] (periodic|ghosted|none),
                                          dual_boundary (extended|truncated),
                                          stencil_width, mapping (straight_on_primal|
                                          twisted_on_primal), geometry = "uniform",
                                          lengths[dim], origin[dim]
/forms/<form>/                     attrs: mesh, degree, orientation, complex,
                                          bundle_kind, bundle_rank, fiber_orientation,
                                          time_dependent, dataset_shape_note
/forms/<form>/<location>           one dataset per DMStag location (stratum) that
                                   holds dofs, e.g. "vertex", "edge_x", "face_xy",
                                   "element"; shape (steps?, Nz+1?, Ny+1?, Nx+1?, r)
/forms/<form>/time                 one value per step (time series only)
```

- **Mesh attributes.** Everything needed to call `Topology::create`,
  `UniformGeometry::create` and `DiscreteManifold::create` again: the
  members of `stag::Topology<Dim>::Options`, the members of
  `stag::UniformGeometry<Dim>::Options`, and the `GridMapping`. The
  decomposition is stored too, as `ranks[dim]` (from `DMStagGetNumRanks`)
  and one ownership-range array per axis (from `DMStagGetOwnershipRanges`).
  `load_manifold` passes them back to `DMStagCreate*d` when the rank count
  matches, and ignores them otherwise, since the datasets themselves do not
  depend on the decomposition. Connections are not saved: only trivial
  connections exist, and `create` builds them by default. When non-trivial
  connections and mapped geometries exist (`TODO.md`), they need their own
  groups; the geometry kind attribute leaves room for that.
- **Form attributes.** The `FormType` (degree, orientation, bundle kind,
  rank and fiber orientation) and the complex it is hosted on, so that
  `load` can check the space and `forms()` can describe each entry.
- **Datasets.** For each DMStag location that holds the form's dofs, the
  form's DMStag global vector is split with `DMStagVecSplitToDMDA` (all `r`
  fiber components at once, `c = -r`) and the DMDA vector is written with
  `VecView`, under the dataset name of the location. The dataset is in
  natural order, has extent N+1 along non-periodic axes, and the dummy
  entries are written as zero. This is a known limitation, kept for now
  because it lets the DMDA `VecView`/`VecLoad` do all the I/O: the user
  guide, the `CheckpointFile` Doxygen comment and the Python docstring say
  which entries are dummies and that readers outside DecLib must drop them
  (the XDMF output does this with a hyperslab). Removing them is a later
  item, see "Datasets without dummy points, and post-processing tools". The
  layout is documented in
  `docs/user-guide/checkpointing.rst` with the stratum names and the
  orientation of each component, matching the DMStag diagrams on the
  Structured grids page.
- **Location names.** One table maps `(degree, axis set)` to a DMStag
  location and a dataset name, using `location_of` in `src/stag/layout.cpp`
  so that the file and the in-memory layout cannot drift apart.

Done when: the layout is documented, `h5dump` of a saved 2D and 3D file shows
the groups and attributes above, and an h5py test reads a dataset and finds
the de Rham values of a known function at the expected natural indices.

## Saving and loading forms

- `save`: for each location, split, `VecView` inside `PushGroup("/forms/<form>")`
  with the dataset name set through `PetscObjectSetName` on the DMDA vector,
  then destroy the temporary DMDA vector. The DMDA itself is cached per
  `(space, location)` on the `CheckpointFile`, so that a time series does not
  rebuild it every step.
- `load`: create a DMDA compatible with the target space's DMStag at each
  location (`DMStagCreateCompatibleDMDA`), `VecLoad` the dataset into it,
  then copy the owned entries back into the DMStag global vector with
  `DMStagGetLocationSlot` and `DMStagVecGetArray`, in a Kokkos-compatible
  way (host copy, then `VecKokkos` sync). This is the inverse of the split
  and lives in `src/io/stag_split.cpp` with its own unit test.
- Boundary spaces (`BoundaryFormSpace`): their values sit in a `DMShell`
  layout that depends on the decomposition. Save them as one dataset in a
  natural order built from the owned primal boundary cells (sorted by
  global cell index), with the cell indices stored alongside, and load them
  by matching indices. Natural boundary data of domain forms
  (`Form::boundary_values()` on dual-hosted forms) goes through the same
  path.
- Essential conditions are a property of the space, not of the values, and
  are not saved. A form saved from a space with conditions loads into a
  space with or without them.

Done when: save → load is bit-for-bit for every degree, both orientations,
both complexes and scalar and tangent-bundle forms, in 1D, 2D and 3D, with
periodic, ghosted and unbounded axes; on 1, 2 and 4 ranks; a file saved
on 1 rank loads on 4 and vice versa; and a mesh saved on 4 ranks with
uneven ownership ranges reloads on 4 ranks with the same ranges.

## Time series

Time-dependent runs save the same form many times. The viewer's
timestepping does the work:

- `save(f, name, time)` pushes timestepping on the viewer, sets the step to
  the number of steps already in `/forms/<form>` (read from an attribute),
  writes the datasets, appends `time` to `/forms/<form>/time` and updates
  the step count. The first call creates the datasets as extendable.
- `load(space, name, step)` sets the timestep before `VecLoad`.
  `load_at_time(space, name, t)` picks the step whose time is closest to
  `t`, and throws if it is farther than a relative tolerance.
- Several forms can be saved per step, each with its own step count. A
  helper `begin_step(time)` / `end_step()` pair records one time per step for
  a group of forms, so that they stay aligned and the time is stored once.
- `Append` mode reopens a file and continues every time series, which is
  what a restart needs: load the mesh and the last step of each form,
  continue the run, and keep saving to the same file.
- `truncate(name, step)` drops the steps after `step`, for a restart from an
  earlier step. If the viewer cannot shrink a dataset, this rewrites the
  form's group.

Done when: a test saves 10 steps of two forms, reopens the file in append
mode, adds 5 steps, and loads steps 0, 9 and 14 (and step -1) bit-for-bit
on 1 and 4 ranks; `times(name)` returns the 15 times; a restart from step 9
with `truncate` leaves 10 steps.

## Plotting output (XDMF)

HDF5 alone is not opened as a mesh by ParaView or VisIt. A small XDMF file
next to the HDF5 file describes the datasets, without copying them.

- `CheckpointFile::write_xdmf(path)` (rank 0) writes one grid per mesh as a
  `2DCoRectMesh` or `3DCoRectMesh` (origin and spacing from the uniform
  geometry), a temporal collection for time series, and an attribute for
  each 0-form, n-form and reconstructed proxy (see below) that lives on
  vertices or cells. The dummy entries along non-periodic axes are excluded
  with a `HyperSlab` data item.
- Cochains of 0 < k < n are not attributes of a point or cell, so they are
  plotted through the reconstruction in the next section.

Done when: ParaView opens the XDMF file of the quickstart and the advection
example and shows the fields and the time series (checked by hand once and
recorded in the docs with a screenshot), and a test checks the XDMF file
against a stored reference.

## Point values and proxy vectors from cochains

A k-cochain with 0 < k < n holds integrals over edges or faces, which
cannot be plotted directly. A reconstruction turns it into point values: a
vector proxy for 1-forms and (n-1)-forms, and the components in the basis
dx^I in general.

- Interface: `declib::Reconstruction` in
  `include/declib/operators/reconstruction.hpp`, a `LinearOperator` from a
  k-form space to a space of vector-valued (`Bundle::trivial` of rank
  binomial(n, k)) 0-forms or n-forms, built with
  `Reconstruction::create(SpacePtr domain, FieldKind kind, Location at = Location::Cells)`:
  - `at = Location::Cells` (cell centers, the default) or
    `Location::Vertices`: the
    range is a vector-valued 0-form on vertices or a vector-valued n-form
    space read as cell-center values. The range lives in an ordinary
    `FormSpace`, so `CheckpointFile::save` and `write_xdmf` handle it like
    any other form.
  - `kind` chooses the reading, with the same meaning as in
    `FormSpace::from_vector_field`: `OneForm` gives the vector u with
    u · t = the 1-form, `NMinusOneForm` gives the flux vector F with
    F · ν = the (n-1)-form, and `Components` gives the components in dx^I
    (for 2-forms in 3D these are the components of the axial vector with
    the same convention as `NMinusOneForm`).
  - A convenience function `reconstruct(const Form& f, FieldKind kind, Location at = Location::Cells)`
    returns the proxy as a `Form`, for plotting without building an operator.
- Scheme: cubical Whitney forms evaluated at the target points. At a cell
  center the x-component of a 1-form proxy is the average of the cochain
  over the 2^(n-1) x-edges of the cell divided by the edge length, and
  similarly for faces divided by their area. At vertices, average the
  Whitney form values from the 2^n adjacent cells (on uniform grids this is
  the average of the cochain over the edges or faces that meet at the
  vertex, divided by their measure). Twisted forms use the dual cells, in the same way.
  Both are second-order accurate at the target points on uniform grids.
- Orientation: twisted 1-forms in 3D and straight 2-forms in 3D give
  pseudo-vectors. The documentation says which proxy is a true vector and
  which an axial one, and how the GridMapping changes that.
- Boundary handling: on ghosted and unbounded axes the vertex
  reconstruction uses the cells that exist (one-sided averages at the
  boundary), which keeps it first order there; the docs state this.
- Optional: a higher-order variant (fourth-order averages, reusing the
  velocity averaging stencils of the interior product) as a scheme option.

Cell centers are the default because Whitney-form reconstruction is
natural there and needs no boundary treatment; vertices are offered because
most plotting workflows expect them.

Done when: for k = 1 and n-1 in 2D and k = 1, 2 in 3D, both orientations,
the reconstruction of R(ω) of a smooth field converges at second order to
the exact proxy at vertices and cell centers (a new convergence test in the
style of `declib_interior_convergence`); `reconstruct` round-trips through
`CheckpointFile` with time steps; and the reconstructed vectors appear as
vector attributes in the XDMF output.

## Build and CI

- Add `--download-hdf5=1` to the PETSc configure line in
  `.github/workflows/ci.yml` and bump its PETSc cache key, so CI builds
  against the same packages as the cached build. Check that the published
  `petsc-cache` tarball used by `tools/cloud-setup.sh` lists `hdf5` in
  `declib-petsc-cache.txt`, and re-run the cache workflow if it does not.
- Detect HDF5 in CMake from `PETSC_HAVE_HDF5` in `petscconf.h`. Add an
  option `DECLIB_ENABLE_HDF5` (default `AUTO`): when PETSc has HDF5, build
  `src/io/` and its tests; when it does not, `CheckpointFile::open` throws
  `Error("DecLib was built without HDF5")` and its tests are skipped with a
  message (CTest `SKIP_RETURN_CODE`, pytest `skipif`). The reconstruction
  does not depend on HDF5 and is always built.
- Python tests that inspect files use h5py, an optional test dependency
  (skipped when missing).

Done when: CI builds with HDF5 and runs the checkpoint tests on 1, 2 and 4
ranks plus pytest; a build against a PETSc without HDF5 still passes with
the checkpoint tests reported as skipped.

## Documentation and tests

Following `AGENTS.md`:

- Doxygen comments on `CheckpointFile`, `FileMode` and `Reconstruction`, and
  Python docstrings on their bindings.
- A new user-guide page `docs/user-guide/checkpointing.rst` ("Checkpointing
  and plotting output") with C++ and Python examples: saving a mesh and a
  form, loading them on another rank count, a time series with restart,
  reconstruction of a 1-form proxy, and opening the result in ParaView. It
  documents the file layout and the format version policy.
- `examples/advection.cpp` (and a Python counterpart) saves its state every
  few steps, so the time-series path is exercised by the examples.
- `docs/testing.rst` entries for the round-trip, rank-change, time-series,
  layout (h5py) and reconstruction convergence tests.
- README status list and `TODO.md` updated when the work lands.

Done when: the docs build without warnings, and every item above is ticked.

## Datasets without dummy points, and post-processing tools

Later work, after `CheckpointFile` lands. The first version keeps DMStag's
dummy points in the datasets (see "File layout"), which readers outside
DecLib must trim by hand.

- Write datasets of the true extent (N along non-periodic axes for strata
  that do not reach the upper boundary) with a writer that selects the owned,
  non-dummy entries through HDF5 hyperslabs, instead of the DMDA `VecView`.
  Bump `declib_format_version`, and keep reading files of the first version.
- A post-processing and analysis package (`declib.post`, Python) that opens
  a checkpoint file without MPI or PETSc (h5py only), returns each saved
  form as NumPy arrays per stratum with coordinates, reconstructs proxies
  offline, and plots slices and time series with matplotlib.

Done when: new files have no dummy entries and old files still load;
`declib.post` reads the quickstart and advection outputs and plots them, with
tests and a user-guide section.

## Suggested order

1. Build and CI (HDF5 in PETSc, CMake detection, skip logic).
2. The DMStag ↔ DMDA copy-back and its unit test.
3. `CheckpointFile` for meshes and single forms, with the rank-change tests.
4. Time series, append mode and restart.
5. `Reconstruction` and its convergence test.
6. XDMF output, boundary spaces, docs and examples.
7. Later: datasets without dummy points, and post-processing tools.

## Decisions

Chris's answers to the questions in the first draft of this plan
(2026-12-03):

- **Decomposition on load.** Reuse the saved decomposition when the rank
  count matches; let PETSc choose otherwise.
- **Dummy points in datasets.** Keep them for now, document the limitation,
  and fix it later together with post-processing and analysis tools.
- **Reconstruction location.** Offer both cell-center and vertex
  reconstruction, defaulting to cell centers.
