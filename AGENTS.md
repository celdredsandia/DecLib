# AGENTS.md

Guidance for coding agents working on DecLib++. Read `README.md` for what the
library does and `docs/developer/architecture.rst` for how it is put together.

## Project at a glance

- C++20 library for discrete exterior calculus on PETSc (data, layouts,
  solvers) and Kokkos (kernels), with a Python interface through pybind11.
- Structured grids use PETSc `DMStag` (namespace `declib::stag`).
  Unstructured grids (`DMPlex`) are not implemented yet; keep
  backend-specific code out of the generic layers (`core`, `topology`,
  `mapping`, `geometry`, `manifold`, `forms`, `operators`).
- Covariant derivatives and non-diagonal Hodge stars throw on purpose
  until they are designed. Do not remove those errors without implementing
  the feature.
- `TODO.md` lists the remaining work. Read it before starting a feature,
  and update it in the same pull request when you finish, start or discover
  an item. Items are grouped by category and urgency (Now, Next, Later),
  each tagged New (unlocks a capability) or Fix (improves an existing
  one); the top of the file defines them and keeps a count table, which
  you update with the item.
- Implementation plans live in `plans/` as `plans/TODO-<topic>.md`, one
  file per plan. Put every new plan there, never at the repository root or
  under `docs/`; the docs build does not read `plans/`, so a plan never
  needs to pass the strict docs build. Never delete a plan, even when it
  is finished or a plan says its last step deletes it: keep the file in
  `plans/`, mark it finished at the top, and move any work still left into
  `TODO.md`.

## Layout

| Path | What lives there |
|---|---|
| `include/declib/` | Public headers, each fully documented with Doxygen |
| `include/declib/stag/detail/` | Internal layout helpers shared by sources and `FormView` |
| `src/` | Implementations; `src/detail/petsc.hpp` has `DECLIB_PETSC` |
| `src/stag/stencil.*` | The rows of d and the diagonal star, which `ir::lower_stencil()` writes as statements; d on exterior values; COO assembly |
| `src/operators/own_statements.*` | A linear operator run by its own statements: `LinearOperator::apply_statements()` and its transpose and matrix (generated kernels of that one operator, `ir::evaluate` where they cannot be built). d, the diagonal and the high-order stars, the cup products (`BilinearOperator::apply_statements()`, `with_fixed_argument()`) and the TRiSK operators; new operators that lower should use it instead of a kernel of their own |
| `src/operators/statement_node.*` | Graph nodes of several inputs that are nothing but their statements (`StatementNode`: value, derivatives, matrices), the pieces of operators lowered as small graphs (TRiSK), and the map or derivative a graph gives in one argument (`graph_argument()`) |
| `src/ir/` | The stencil representation (`declib::ir`): programs of fields, accesses, a hash-consed scalar DAG and statements, the lowering of composed operator graphs (operators override the internal `lower(ir::NodeBuilder&)`), a host evaluator for the tests, and the generated Kokkos kernels (`group.*` groups consecutive steps into one kernel and holds the cost model that chooses between inlining and materializing a value, `emit.*` writes them, `compile.*` compiles, caches and loads them or finds them linked ahead of time (`include/declib/core/linked_kernels.hpp`, `cmake/DecLibKernels.cmake`), `kernel_abi.hpp` is their interface, `derivative.*` differentiates statements (tangents, gather-form adjoints), `assemble.*` assembles the matrices of composed operators with a generated fill kernel into a COO pattern; `matrix.*` writes host-assembled matrices (the TRiSK operators) as stencil rows with their weights as constants or coefficient fields; `ComposedOptions{Evaluation::Compiled}`, the default, turns them on; CTest sets `PETSC_OPTIONS=-declib_kernels pernode` so the suites compile only single operators and the graphs that ask for it; `-DDECLIB_TEST_KERNELS=compiled` drops that, as CI does); see `docs/developer/stencil-representation.rst`. `src/operators/composed_impl.hpp` holds the graph nodes it reads, `src/operators/pointwise_functions.hpp` the built-in functions every evaluator shares |
| `src/operators/stencil.cpp` | `StencilOperator`: user-written statements (`Stencil`, `StencilValue`), its own one-node graph for the action (compiled, or `ir::evaluate` when per node), the derivatives from that graph's tangent and adjoint operators, structure from a degree analysis of the statements; Python in `python/declib/stencil.py` |
| `src/stag/interior.*` | Extrusion interior product kernel (reconstructions, linearization, assembly) |
| `src/stag/block_tables.*` | Least-squares maps and smoothness matrices of the block-stencil reconstructions |
| `src/stag/cup.*` | Cubical cup product, its pairing adjoint (straight × twisted) and the Whitney product of twisted forms: one row kernel with domain masks and rows on extended boundary cells, and fiber products |
| `src/stag/trisk.*` | TRiSK weights on 2D grids: kite areas (rectilinear and mapped), host COO assembly (global indices) of R, W (Thuburn rule cell by cell, walls as zero-weight corners), the Phi weights (combinatorial, metric, blended) and the Hollingsworth cross average; `trisk_grid.hpp` holds the cell geometry they share (incidences, kites, twisted cells, wall loops); `src/operators/trisk.cpp` wraps them as operators that run their own statements (the kinetic energies and mass fluxes as small graphs), `src/operators/trisk_q.cpp` builds the PV flux Q as a graph of two `StatementNode`s, the edge values and the flux on W's entries with the wall rules, `src/operators/trisk_closure.cpp` the upwinded mass flux ratio (a graph too) and the `twisted_on_primal` wall closure (closed walls and open faces: port data, radiation, PV flux of open edges; `OpenFaces` in `trisk_grid.hpp` marks the open wall edges), `src/operators/trisk_open.cpp` the open boundaries of `straight_on_primal` (`TriskOpenBoundary`; the slot columns of W and Q come from `trisk_w_slot_entries` and act on natural data as a lift); `trisk_weno.hpp` holds the WENO weights both use |
| `src/stag/reference_grid.hpp` | Quadrature loops over a rectilinear reference grid, shared by the rectilinear and mapped geometries (de Rham maps, interpolant) |
| `src/stag/grid_mapped_geometry.cpp` | Shared code of the mapped geometries: batched quadrature on curved cells, barycentric dual patches, inverse map |
| `src/stag/galerkin.*` | Galerkin Hodge star: Whitney and MGD mass matrices on primal or dual cells (sum-factorized cell integrals in a coloured Kokkos kernel, COO assembly with global indices, natural-data columns at walls on the host) and the matrix-free `GalerkinMassKernel` |
| `src/stag/cross_pairing.*` | Cross pairing of the primal and dual MGD bases (tensor product of 1D cross matrices, host COO assembly, natural-data columns); `src/operators/cross_matrix.hpp` wraps it as an operator |
| `src/stag/mgd_basis.hpp` | Per-axis tables of the mimetic Galerkin difference basis (nodal and edge functions, shifted wall stencils) |
| `src/stag/global_index.hpp` | Global indices of any DMStag point from the ownership ranges, for assembly beyond the ghost layers |
| `src/stag/discrete_geometric.*` | Discrete geometric Hodge star: piecewise-uniform cell matrices with zero-sum corrections, host COO assembly |
| `src/stag/metric_averaged.*` | Metric-averaged Hodge star: point stencil from the compound inverse metric, positivity check, host COO assembly |
| `src/stag/collocation.*` | Collocation Hodge star: all pieces assembled on the extended point space (points of `S` incl. the walls, global COO indices): `G`, the point stencil `T`, `M = G^T (H T) G` by `MatPtAP`, the forward star `T G` followed by Chebyshev solves with `S~` per dual axis (writes the wall points as natural data, also edges and corners), and the cross pairing `P^T = G^T H S~` (wall columns read from natural data); with the metric on the dual side (`Complex side`) the same space with `G~ = S~` per non-spanned axis, the wall rows `Gw` that read the dual argument's natural data, `M~`, its data columns (`mass_boundary()`) and the dual forward star (`T~ G~`, then Chebyshev solves with the interior rows of `S`); `collocation_tables.hpp` holds its periodic stencils, wall rows and Chebyshev data (generated by `tools/generate_sbp_star.py --collocation`); `src/operators/collocation_pairing.hpp` wraps them as operators |
| `src/stag/boundary_star.*` | Galerkin (Whitney and MGD bases), discrete geometric and metric-averaged boundary stars: per-face surface-metric mass matrices, host COO assembly with gathered global indices |
| `src/stag/measure_reader.hpp` | Host read access to a structured measure field |
| `src/stag/small_matrix.hpp` | Minors, volume elements and small solves for Jacobians |
| `python/src/core.cpp` | pybind11 extension `declib._core` (thin handles) |
| `python/declib/` | Pure-Python API mirroring the C++ classes |
| `tests/`, `python/tests/` | GoogleTest and pytest suites |
| `examples/` | Quickstarts, run as tests and included in the docs |
| `cmake/` | `DecLibConfig.cmake.in` and `DecLibKernels.cmake` (`declib_add_kernels()`); `tests/package/` builds separate projects against them |
| `plans/` | Implementation plans (`TODO-<topic>.md`), finished ones included; not part of the docs build |
| `docs/` | Sphinx sources; `docs/theory/` holds background theory pages (Markdown), `docs/design/` the original design document |

## Build and test

Needs PETSc 3.22 or later (tested with 3.22 and 3.26) configured with MPI, real scalars and Kokkos
(`--with-kokkos=1 --download-kokkos=1 --download-kokkos-kernels=1`). Do not
pass `--with-cxx-dialect=20` to PETSc; its Kokkos is capped at C++17, which is
fine. For Python, petsc4py 3.22 needs `cython<3.1` and `setuptools<80`.

```bash
export PKG_CONFIG_PATH=$PETSC_PREFIX/lib/pkgconfig
export Kokkos_DIR=$PETSC_PREFIX/lib/cmake/Kokkos
cmake -S . -B build -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc \
      -DDECLIB_BUILD_PYTHON=ON -DPython_EXECUTABLE=$(which python) \
      -DDECLIB_MPIEXEC_PREFLAGS="--oversubscribe --bind-to none"
cmake --build build -j
ctest --test-dir build -j 4 --output-on-failure # C++ suites on 1, 2, 4 ranks + pytest + examples
tools/test-summary.sh build                     # tests run/passed/skipped inside each CTest entry
```

- Run one C++ test: `./build/tests/declib_tests --gtest_filter='HodgeStar.*'`.
- Run pytest directly: `PYTHONPATH=python:$PETSC_PREFIX/lib python -m pytest python/tests`.
- Python tests also run on 4 MPI ranks (`python_tests_np4`), so every pytest
  must pass in parallel: follow the rules in `docs/developer/testing.rst`
  (Python tests) and use the helpers in `python/tests/parallel.py`.
- `python/pyproject.toml` lets `pip install ./python` install the package
  without the compiled extension, for `declib.post` alone (CI checks this in
  a clean venv). Keep its `plot` extra the same as `python/requirements-post.txt`.
- Set `OMP_NUM_THREADS=1` when running several MPI ranks on a small machine.
  As root, OpenMPI also needs `OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.
- If GoogleTest cannot be downloaded, install it (`libgtest-dev`); CMake
  prefers an installed copy.
- In a fresh Ubuntu 24.04 container (such as a cloud agent session), run
  `sudo tools/cloud-setup.sh` instead of building PETSc. It installs the
  system packages, a venv in `/opt/venv` and the prebuilt PETSc + Kokkos +
  petsc4py from the `petsc-cache` release into `/opt/petsc`
  (`PETSC_PREFIX=/opt/petsc`, Python 3.13). The cache also carries SLEPc,
  MUMPS/ScaLAPACK, METIS/ParMETIS, hypre and HDF5 for downstream codes such
  as GEMINA-DEC (DecLib++ itself does not use them). It also installs the
  plotting packages of `python/requirements-post.txt` (h5py, matplotlib, pyvista) and the system
  libraries pyvista needs to render off screen (`libegl1`, `libosmesa6`)
  plus `ffmpeg`; CI installs the same list, keeping the wheels in its pip
  cache. The `.github/workflows/petsc-cache.yml` workflow
  rebuilds that tarball from the latest PETSc release on the 1st and 15th of
  each month, and publishes it only if DecLib++ builds and passes its tests
  against it and a smoke test of the extra packages
  (`tools/petsc-cache-smoke.c`) passes.
- Docs only: `cmake -S . -B build-docs -DDECLIB_BUILD_LIBRARY=OFF -DDECLIB_BUILD_DOCS=ON`
  then `cmake --build build-docs --target docs`. Add `DECLIB_DOCS_OFFLINE=1`
  without network access.

Before pushing, the full CTest run and the strict docs build must both pass.
CI (`.github/workflows/ci.yml`, `docs.yml`) runs the same commands.

## Conventions

- **Documentation is part of the API.** Every public class, function and
  member gets a Doxygen comment, and the docs build runs with warnings as
  errors (`nitpicky = True`). When you change a public interface, update its
  Python mirror, the Sphinx pages that describe it, and the examples. See
  [Documenting new operators and capabilities](#documenting-new-operators-and-capabilities).
- **Signs come from one place.** Orientation conventions live in
  `include/declib/stag/orientation.hpp`: cells are oriented by their sorted
  axes, dual cells by their sorted complementary axes, and strata are numbered
  by dimension and then by axis bit mask. The stencils for d, the Hodge star
  and the pairing all derive their signs from it; do not hard-code signs
  elsewhere.
- **Dual cells are indexed by primal cells.** A dual k-cell is stored on the
  stratum of the primal (n−k)-cell it crosses. `GridMapping::storage_cells`
  gives the strata for a form type.
- **PETSc calls** in library code are wrapped in `DECLIB_PETSC(...)`, which
  throws `declib::PetscException`. Do not name anything `PetscError` inside
  `namespace declib`; it hides PETSc's function and breaks `PetscCall`. PETSc
  callbacks that use `PetscCall`/`SETERRQ` live outside `namespace declib`.
- **PETSc versions:** code must build against 3.22 and the latest release.
  Guard API differences with `PETSC_VERSION_GE`. Since 3.23, context destroy
  callbacks (`PetscCtxDestroyFn`) receive the address of the context pointer,
  although their parameter is still declared `void*`, so a callback written
  for 3.22 compiles and then crashes.
- **Header order:** a source file that uses `VecGetKokkosView` must include
  `<petscvec_kokkos.hpp>` before any other PETSc header.
- **Type errors** throw `declib::TypeError` when an operator is built, not when
  it is applied. Python sees them as `TypeError`.
- **Ownership:** factories return `std::shared_ptr<const T>`; spaces hold their
  manifold, and the manifold caches spaces weakly. Functions that return a
  PETSc object (`assemble`, `shell`, `boundary_indices`) hand ownership to
  the caller.
- **Non-periodic axes** are always `DM_BOUNDARY_GHOSTED`. Local vectors start
  at zero, so reads outside the domain see zero (homogeneous natural data).
  `Form::set_boundary_values` writes natural data into those ghost cells;
  applying an operator to such a form is affine, and matrices hold only the
  linear part (`Form::boundary_lift` gives the rest).
- **Frozen arguments** (`fix_left`, `fix_right`, Jacobians) hold the form by
  reference and override `LinearOperator::cache_key()` with `Form::state()`,
  so a cached matrix is rebuilt when the form changes. The Python bindings
  keep such forms alive.
- **Kokkos initialization:** call `PetscKokkosInitializeCheck()` before
  creating a Kokkos `View` in code that may run before any Kokkos vector
  exists (for example an operator constructor).
- **Assembling in a Kokkos type:** build the matrix in the target type
  (`MatComputeOperator(shell, MATAIJKOKKOS, ...)` or COO assembly), not with
  `MatConvert` afterwards; converting an MPI matrix leaves its blocks in the
  wrong type.
- **Style:** match the surrounding code: 4-space indent, braces on the next
  line for functions, `snake_case` functions, `PascalCase` types, comments
  only where the reason is not obvious.

## Documenting new operators and capabilities

A feature is not finished until it is documented. Every new operator,
scheme, option or capability ships, in the same pull request, with:

- **Doxygen comments** on every public declaration: what it computes (with
  the formula), the form types it accepts and returns, the errors it throws
  and when, and the discrete identities it satisfies exactly.
- **Python docstrings** (NumPy style) on the mirror in `python/declib/`,
  cross-referencing the C++ entity with `:cpp:class:` or `:cpp:func:`.
- **A user-guide section** on the page that covers its kind of object:
  `linear-operators.rst` (d, ⋆, derived operators), `pairings.rst`
  (pairings, inner products, adjoints), `products.rst` (bilinear and
  nonlinear operators), `boundary-conditions.rst`, `structured-grids.rst`
  (layouts, orientations, geometries). Add a page, and an entry in the
  `docs/index.rst` toctree, only when no page fits. The section states the
  definition, the conventions and signs it uses, its accuracy (with the
  measured convergence rates where it has them), and a short C++ and Python
  example.
- **Diagrams** where a layout, stencil or sign convention is easier to see
  than to read. Draw them in `docs/user-guide/figures/make_figures.py`, not
  by hand (see `docs/developer/writing-docs.rst`).
- **Test documentation**: describe new test files in
  `docs/developer/testing.rst`.
- **Status updates**: keep `README.md` short: its "What it does" list has
  one entry per area, linking to the user-guide page, so add a few words
  there only when a capability changes what an area covers (the details
  belong on the user-guide page). Remove the item from `TODO.md`, and update the concepts and architecture pages
  if it changes how the pieces fit together.

Describe what the library does now. Do not refer to development phases,
stages or milestones in the README, the docs, docstrings or code comments;
remaining work belongs in `TODO.md`. A declared but unimplemented interface
says "not implemented yet" in its documentation and throws when it is built.

## Operator capability contract

Every operator provides, where relevant, its action, adjoint action
(`apply_transpose`, and `pairing_adjoint` through it), assembly
(`assemble`, `assemble_into`), adjoint assembly (`assemble_transpose`),
and for nonlinear operators the Jacobian (`jacobian`, `apply_jacobian`,
assembled through the Jacobian) and the Jacobian adjoint
(`apply_jacobian_transpose`, `assemble_transpose` of the Jacobian). The
adjoints matter for future differentiability work, so:

- An adjoint action must be matrix-free whenever the action is: write a
  transposed kernel (scatter the forward stencil with atomics and sum ghost
  contributions with `DMLocalToGlobal(..., ADD_VALUES, ...)`), do not rely on
  the default `apply_transpose`, which multiplies by the cached assembled
  matrix.
- A nonlinear operator whose `jacobian` is not exact says so through
  `has_exact_jacobian()`; its adjoints are those of the approximation.
- A nonlinear or bilinear operator declares the quality of its
  derivatives (`differentiability()`: exact, piecewise for the active
  branch of a piecewise-smooth map, approximate, none) and gives the
  active-branch derivative through `piecewise_jacobian()` where it has one.
- A nonlinear operator (or `NaryOperator`) with second derivatives says so
  through `has_second_derivative()` and provides both
  `apply_second_derivative()` and `apply_second_derivative_transpose()`;
  `check_nonlinear_contract` runs `check_second_derivative` on it and
  checks that an operator without them refuses them.
- Add every new operator to `tests/test_contract.cpp`
  (`check_linear_contract`, `check_nonlinear_contract`,
  `check_bilinear_contract`) in the pull request that adds it, and expose
  the same methods in Python.

## Tests

- Every change comes with tests. Prefer checking a discrete identity
  (d∘d = 0, Stokes, ⋆⋆ = ±1, adjointness, apply/assemble/shell agreement)
  over comparing numbers.
- C++ tests run on 1, 2 and 4 ranks, so they must be correct in parallel and
  use grids with at least 4 cells per axis.
- Loop new tests over dimensions 1–3, both grid mappings, both orientations,
  and periodic and bounded grids where that makes sense.
- Never weaken, skip or delete a test to make CI pass.
- CI runs every 7th combination of the contract sweeps on pushes to a pull
  request (`DECLIB_TEST_SWEEP=reduced`, `tests/sweep.hpp`) and the full
  sweeps nightly on `main`, weekly, when a pull request is marked ready for
  review, and when it carries the `full-tests` label. Local runs are full by
  default; `-DDECLIB_TEST_SWEEP=reduced` matches the push runs. Draft pull
  requests and changes to only `docs/`, `plans/` or Markdown run no tests.

## Git

- Work on a feature branch and open a pull request against `main`.
- Give every pull request its own new branch, named for its work (for
  example `claude/galerkin-hodge-star`), created from the current `main`.
  Never reuse a branch name after its pull request merged or closed: GitHub
  ties pull requests to branch names, and a reused name confuses its
  pull request views.
- Keep commits focused, with a message that says what changed and why.
