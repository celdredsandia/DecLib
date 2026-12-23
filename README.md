# DecLib++

A C++ library for discrete exterior calculus (DEC) on
[PETSc](https://petsc.org) and [Kokkos](https://kokkos.org), with a Python
interface.

DecLib++ represents differential forms as cochains on a cell complex and its
dual, and builds the operators of exterior calculus on them: the exterior
derivative, the Hodge star, the topological pairing, and operators derived from
them such as the codifferential and the Hodge Laplacian. Form data lives in
PETSc vectors, kernels are written with Kokkos for CPUs and GPUs, and every
linear operator can be handed to PETSc as a matrix-free shell or an assembled
sparse matrix, so `KSP`, `SNES` and `TS` work on it directly.

## What it does

Tested on CPUs (OpenMP backend), on 1, 2 and 4 MPI ranks, in C++ and Python.
Each area links to its user-guide page, which has the details, accuracy and
examples.

- **Grids and geometry** ([structured grids](docs/user-guide/structured-grids.rst)):
  structured grids in 1D to 3D on `DMStag`, periodic or bounded; straight and
  twisted forms on either complex; rectilinear grids with several wall
  layouts; mapped (curvilinear) grids from an analytic map or polynomial
  coordinates of degree 1 to 5.
- **Linear operators** ([linear operators](docs/user-guide/linear-operators.rst),
  [pairings](docs/user-guide/pairings.rst)): exterior derivative,
  codifferential, Hodge Laplacian, covariant exterior derivative, pairings
  and inner products, and Hodge
  stars: diagonal, high order (orders 4 and 6, including summation by
  parts), Galerkin (Whitney and MGD bases of orders 4 and 6), collocation,
  discrete geometric and metric-averaged, with scalar and tensor materials.
- **Products and transport** ([products](docs/user-guide/products.rst)):
  cup products of straight and twisted forms, the TRiSK operators, and the
  extrusion interior product and Lie derivatives with centered, upwind,
  WENO, TENO and limited reconstructions, bound-preserving limiters and
  well-balanced reference states.
- **Boundary conditions** ([boundary conditions](docs/user-guide/boundary-conditions.rst)):
  essential conditions as constrained dofs, natural conditions through the
  extended dual cells, inflow data, and boundary spaces with their own
  stars and pairings.
- **Expressions and solvers** ([solvers](docs/user-guide/solvers.rst)):
  composed operators compiled to fused Kokkos kernels, user-written stencil
  operators, mixed systems, and linear, nonlinear and eigenvalue solvers on
  PETSc `KSP`, `SNES` and SLEPc `EPS`.
- **Derivatives** ([differentiation](docs/user-guide/differentiation.rst)):
  tangents, adjoints and second derivatives of operators, composed
  operators and functionals, with boundary data and materials as inputs.
- **Output** ([checkpointing](docs/user-guide/checkpointing.rst),
  [post-processing](docs/user-guide/post-processing.rst)): HDF5
  checkpoints with XDMF for ParaView, and `declib.post` for loading,
  analysis, plots and animations in Python without PETSc.

The test suite checks the discrete identities (d∘d = 0, Stokes, ⋆⋆ = ±1,
adjointness, Leibniz) and the convergence rates of every scheme.

Not implemented yet: GPU verification, unstructured grids on `DMPlex`, and
connections with non-identity transport. [`TODO.md`](TODO.md) lists the
remaining work by category and urgency.

## Example

The Laplacian ∇²u = ⋆⁻¹ d ⋆ d u of a 0-form on the periodic unit square:

```cpp
#include <declib/declib.hpp>

using namespace declib;
auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, {.cells = {64, 64}});
auto geom = stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 1.0}});
auto M    = DiscreteManifold::create(topo, geom);

auto V0  = M->space(0, Orientation::Straight);   // values on primal vertices
auto V1  = M->space(1, Orientation::Straight);   // primal edges
auto tV1 = M->space(1, Orientation::Twisted);    // dual edges

OpPtr lap = inverse(HodgeStar::create(V0)) * ExteriorDerivative::create(tV1)
          * HodgeStar::create(V1) * ExteriorDerivative::create(V0);

Form u = V0->from_function([](auto x, auto v) { v[0] = std::sin(2 * M_PI * x[0]); });
Form f = (*lap)(u);          // apply matrix-free
Mat  A = lap->assemble();    // or as a PETSc matrix
```

```python
import declib as dl

topo = dl.StagTopology((64, 64))
M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
S, T = dl.Orientation.STRAIGHT, dl.Orientation.TWISTED
V0, V1, tV1 = M.space(0, S), M.space(1, S), M.space(1, T)

lap = (dl.inverse(dl.HodgeStar(V0)) @ dl.ExteriorDerivative(tV1)
       @ dl.HodgeStar(V1) @ dl.ExteriorDerivative(V0))
A = lap.assemble()           # petsc4py.PETSc.Mat
```

Complete programs are in [`examples/`](examples/) and run as part of the tests.

## Concepts

- **`DiscreteManifold`** joins a `Topology` (the cell complex and its dual), a
  `GridMapping` (which complex hosts straight forms and which twisted ones)
  and a `Geometry` (measures and coordinates). Metric-free operators such as d
  and the pairing never read the geometry.
- **`FormSpace`** is the space of forms of one `FormType` (degree,
  orientation, bundle). Spaces are cached by the manifold; each has its own
  PETSc `DM` layout.
- **`Form`** holds the values: a `VECKOKKOS` vector plus a ghosted local copy
  for kernels.
- **`LinearOperator`** maps one space to another. It can apply itself, its
  transpose and its adjoint under the duality pairing, and present itself to
  PETSc as a `MATSHELL` or an assembled matrix.

The design and the reasons behind it are in
[`docs/design/declibpp-design.html`](docs/design/declibpp-design.html) and
[`docs/developer/architecture.rst`](docs/developer/architecture.rst).

## Repository layout

| Path | Contents |
|---|---|
| `include/declib/` | Public headers: `core`, `topology`, `mapping`, `geometry`, `manifold`, `forms`, `operators`, and the structured backend `stag` |
| `src/` | Implementation; `src/stag/stencil.*` holds the Kokkos stencil engine |
| `python/declib/` | Python package (pure Python, wrapping the extension) |
| `python/src/core.cpp` | pybind11 extension `declib._core` |
| `tests/`, `python/tests/` | GoogleTest and pytest suites |
| `examples/` | Quickstart programs in C++ and Python |
| `benchmarks/` | Timing programs (`hodge_star_benchmark`, `derivative_benchmark`) |
| `cmake/` | Template of the CMake package configuration (`DecLibConfig.cmake`) |
| `docs/` | Sphinx documentation, the design document, Doxygen config |
| `.github/workflows/` | CI (build and test) and docs (build and deploy) |
| `TODO.md` | Remaining work, with what marks each item done |

## Building

You need a C++20 compiler, CMake 3.24+, MPI, and PETSc 3.22 or later built
with Kokkos and real scalars (for Python: Python 3.10+, petsc4py, pybind11).

```bash
export PKG_CONFIG_PATH=$PETSC_PREFIX/lib/pkgconfig
export Kokkos_DIR=$PETSC_PREFIX/lib/cmake/Kokkos
cmake -S . -B build -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc \
      -DDECLIB_BUILD_PYTHON=ON -DPython_EXECUTABLE=$(which python)
cmake --build build -j
ctest --test-dir build -j 4 --output-on-failure
```

Other projects use it through `find_package(DecLib)` and the target
`DecLib::declib`. [Installation](docs/getting-started/installation.rst)
covers building PETSc, the CMake options, installing, and the Python
package. `pip install "./python[plot]"` installs `declib.post` alone, without
PETSc, for reading and plotting checkpoints.

## Documentation

The Sphinx documentation in [`docs/`](docs/) (user guide, C++ and Python API,
theory) is built by CI with warnings as errors and deployed to GitHub Pages
from `main`. To build it locally, see
[writing docs](docs/developer/writing-docs.rst).

## Contributing

See [`docs/developer/contributing.rst`](docs/developer/contributing.rst) and
[`docs/developer/testing.rst`](docs/developer/testing.rst). Coding agents
should read [`AGENTS.md`](AGENTS.md) first. [`TODO.md`](TODO.md) lists what is
still to be done.
