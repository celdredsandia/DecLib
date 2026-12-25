# Plan: extruded grids

This file is a plan, not documentation. It says what an extruded grid is
for discrete exterior calculus, what PETSc and DecLib++ have today, the
design of an extruded `DMStag` for PETSc, the extruded form spaces, forms
and operators of DecLib++, how they are tested and documented, the order
of work, and the questions that are Chris's to decide (section M, each
with a suggested default). The file stays in `plans/` as a record when the
work is done.

Scope, as requested (Chris, 2026-12-25): add extruded grids to DecLib++.
Add an extruded `DMStag` to PETSc that follows the approach of the DMPlex
extrusion, with fields that live on mixed strata (for example only the
horizontal faces in 3D), for 1+1, 2+1 and 3+1 dimensional grids. DecLib++
gets the matching extruded form spaces and forms, and then the operators:
exterior derivatives, interior products and Lie derivatives, wedge
products, Hodge stars, topological pairings, inner products and the rest,
fully differentiable like the other operators and expressed in the stencil
language.

**Status: proposed** (pull request #230). Nothing is decided; section M
lists 20 questions. The steps of section L run one at a time on Chris's
go.

**Requirement for every step** (the standing rule of the stencil plan,
repeated in the request): every new operator and option is written as
statements of the stencil language, or lowered to it, and is
differentiable in all its inputs, with its tangent, adjoint and second
derivative taken from the statements. A step that cannot meet this for
some case says which one and why, and adds it to `TODO.md`.

**How the request is read.** Three readings matter, and section M asks
about each:

- *"Follows the same approach as DMPlex extrusion"* is read as: the
  extruded grid is made from a base `DMStag` and a number of layers; every
  base point makes a column of copies of itself (in the levels) and of
  tensor cells over it (in the layers); the columns belong to the rank of
  their base point; the cells that lie in a level and the cells that span
  a layer are different kinds of point, so that a field can sit on either
  kind alone; and the interface mirrors `DMExtrude()` and
  `DMPlexExtrude()` (layers, thickness, per-layer thicknesses, periodic).
  It is *not* read as "grow `DMStag` itself to four dimensions" (C.7).
- *"1+1, 2+1 and 3+1"* is read as a base of dimension 1, 2 or 3 plus one
  extruded axis, so total dimensions 2, 3 and 4. The fourth dimension is
  new for both PETSc (`DMStag` and the DMPlex extrusion both stop at three)
  and DecLib++ (the structured backend is written for three axes).
- *"Fields on mixed strata"* is read as: a form on an extruded grid splits
  into the part on cells lying in the levels and the part on cells spanning
  a layer (its bidegree, section B), and each part is a form space of its
  own. "Only horizontal faces in 3D" is the level part of a 2-form.

**A name to keep apart.** The library already uses *extrusion* for the
interior product (`ExtrusionScheme`, `ExtrusionOptions`: the sweep of a
cell along the velocity, after Mullen et al.). This plan uses *extruded
grid*, *column*, *level* and *layer* for the grid, and never calls a grid
object an extrusion (question M.10).

The statements marked "checked" come from two small prototypes and a
script written for this plan, in `tools/studies/extruded-grids/` (copies
in the project files folder, `extruded-grids-study/`):

- `extruded_stag.c`: the layout of an extruded `DMStag` built on a base
  `DMStag` with the public PETSc interface only (PETSc 3.26.2): local and
  global numbering, the local-to-global map and the scatter, with values on
  any mix of tensor strata. `run_layout.sh` runs it for base dimensions
  1, 2 and 3 on 1, 2 and 4 ranks, periodic and walled bases and columns,
  four patterns of values and two ghost widths: 432 runs, all correct
  (`results-layout.txt`).
- `register_check.c`: a `DM` type registered from outside PETSc with the
  installed private header, the way DecLib++ would carry the new `DM`
  until a PETSc release has it (`results-register.txt`).
- `split_identities.py` (NumPy): d, the diagonal star of a product metric
  and the cubical cup product in 2, 3 and 4 dimensions, built from
  one-dimensional pieces with the conventions of
  `include/declib/stag/orientation.hpp`; it checks the split formulas of
  section B to round-off (`results-identities.txt`).

PETSc was read at `main` of 2026-12-25 (commit `11f34c3c`, version 3.26.2
plus development).

Contents

- A. What exists now
- B. What an extruded grid is for DEC
- C. PETSc: an extruded DMStag
- D. DecLib++ backend: two layouts, four axes
- E. Extruded manifolds, form types, spaces and forms
- F. Geometry
- G. Operators
- H. Differentiability and the stencil language
- I. Interface
- J. Output
- K. Tests, studies and documentation
- L. Order of work
- M. Questions for Chris
- N. Not in this plan
- O. References

---

## A. What exists now

### A.1 DecLib++

- **Grids.** `stag::Topology<Dim>` (`Dim` 1 to 3) owns one `DMStag` with
  one value on every stratum. Cells are named by an element index and an
  axis mask (`Stratum::axes`); dual cells are stored on the primal cell
  they cross. Non-periodic axes are `DM_BOUNDARY_GHOSTED`, and the ghost
  cells of local vectors hold natural boundary data.
- **Spaces.** `stag::FormSpace<Dim>` builds a compatible `DMStag` with the
  fiber rank on *every* stratum of one dimension
  (`Topology::create_compatible_dm(k, dof)`), because `DMStag` counts
  values per stratum dimension (`dof0` to `dof3`). A 2-form in 3D always
  has values on the xy, xz and yz faces together. There is no space on a
  subset of the strata of a dimension.
- **Form types.** `FormType` is degree, orientation and bundle. Where a
  form is stored follows from its type through the `GridMapping`.
- **Three axes everywhere.** The internal layouts are padded to three axes
  (`stag::detail::LocalLayout`, `OwnedLayout`, `Box`), an offset of the
  stencil language is `std::array<int, 3>` (`ir::Offset`), the interface of
  generated kernels carries `g0[3]`, `gn[3]`, `N[3]` (`kernel_abi.hpp`,
  version 8), and `max_strata` is 8. `orientation.hpp` (signs of d, star
  and pairing) is written for any number of axes.
- **The stencil language already speaks of strata by axis mask.** A field
  records the set of axis masks that carry values, and an access is
  `field[stratum, component](p + offset)`. Nothing in the language says
  that a field has all strata of a dimension; that restriction lives in
  the spaces and in `DMStag`.
- **Operators.** d, the Hodge stars (diagonal, high-order tensor-product,
  Galerkin, discrete geometric, metric-averaged, collocation), cup
  products, the extrusion interior product with its reconstructions and
  limiters, Lie derivatives, pairings, inner products, TRiSK (2D), boundary
  operators. With step 8 of the stencil plan (pull requests #225 and #226
  open at the time of writing, the audit after them) every operator runs
  its own lowered statements; the parts that stay hand-written are listed
  by that step's audit.
- **Options are per operator, not per axis.** `HodgeOptions` has one
  `order` and variant for all axes; `ExtrusionOptions` one reconstruction
  for all swept directions. High-order tensor-product stars are built from
  per-axis factors internally (tables along one axis).
- **Geometry.** `RectilinearGeometry<Dim>` is a product of one `AxisGrid`
  per axis: uniform cells, with four layouts at walls. Stretched spacing
  along an axis is not implemented. Mapped geometries
  (`AnalyticGeometry`, `PolynomialGeometry`) are images of a rectilinear
  reference grid of the same dimension. Embedded surfaces, multi-block
  grids and the cubed sphere are out of scope (curvilinear plan).
- **Unstructured grids** (`Backend::Plex`) are not implemented.

### A.2 PETSc

- **`DMStag`** has at most three dimensions (`DMSTAG_MAX_DIM 3`), 27
  locations (`DMStagStencilLocation`), a stencil with indices `i, j, k`,
  and values counted per stratum dimension (`DMStagSetDOF(dm, dof0, dof1,
  dof2, dof3)`). Its set-up, scatters and matrices are written out once per
  dimension (`stag1d.c`, `stag2d.c`, `stag3d.c`; the last is 3672 lines).
  It has no extrusion: `DMExtrude()` on a `DMStag` fails (no `extrude`
  method), and nothing in `src/dm/impls/stag` mentions one.
- **The DMPlex extrusion** (`DMExtrude()`, `DMPlexExtrude()`, the
  `DMPlexTransform` of type `extrude`, `plextrextrude.c`):
  - every base point of cell type `ct` makes `layers + 1` copies of `ct`
    (`layers` when periodic) and `layers` prisms over it; with tensor cells
    the prisms have their own cell types (`POINT_PRISM_TENSOR`,
    `SEG_PRISM_TENSOR`, `TRI_PRISM_TENSOR`, `QUAD_PRISM_TENSOR`), so a
    vertical face (`SEG_PRISM_TENSOR`) and a horizontal face (a triangle
    or quadrilateral) are told apart although both have dimension 2;
  - the new points of one type are numbered base point by base point, the
    layer innermost (`rp * rsize + r` in `DMPlexTransformGetTargetPoint`),
    and stay on the rank of their base point;
  - values go on any mix of points through a `PetscSection`;
  - options: layers, total thickness, per-layer thicknesses, symmetric
    about the base, periodic, a normal (or a function for it), an active
    label; `-dm_plex_transform_extrude_*`, and `-dm_extrude <layers>`;
  - coordinates are the base's plus the layer position along the normal;
  - the extruded mesh has at most three dimensions
    (`PetscCheck(ex->dimEx <= 3, ...)`), so it has no 3+1 either;
  - the result is an ordinary `DMPlex`: the column structure is in the
    numbering and the cell types, not in the interface.
- **Firedrake** is the reference for extruded meshes in practice: a base
  mesh and a layer count, values numbered column by column so that kernels
  walk a column with a constant stride (Bercea et al. 2016), and tensor
  product elements whose spaces split into horizontal and vertical parts
  (McRae et al. 2016). Its H(div) space on a 3D extruded mesh is the sum of
  a part on vertical faces and a part on horizontal faces, which is the
  split of section B for 2-forms.

## B. What an extruded grid is for DEC

### B.1 The complex

A base complex `B` of dimension `m` (1, 2 or 3; here the cubical complex
of a `DMStag`) and a column `I`: `L` layers (edges) between `L + 1` levels
(vertices), or `L` of each when the column is periodic. The extruded grid
is the product `K = B x I`, of dimension `n = m + 1`. Its cells are

- `sigma x level`: a copy of the base cell `sigma` in a level, and
- `sigma x layer`: the prism over `sigma` through a layer.

A cell has a *bidegree* `(p, q)`: `p` the dimension of its base cell,
`q = 0` in a level and `q = 1` across a layer. The `k`-cells are those
with `p + q = k`, so every degree has at most two kinds of cell, and a
`k`-form splits into two *parts*:

    omega = omega^(k,0) + omega^(k-1,1)       (level part + layer part)

In the continuum, with `zeta` the column coordinate, the level part is the
part without `d zeta` and the layer part the part with it. A *tensor
stratum* is a base stratum (axis mask over the base axes) times level or
layer. With the extruded axis as the last axis, a tensor stratum is an
axis mask over `n` axes, the one the library already uses.

| 2+1 D, primal cells | Bidegree | Usual name |
|---|---|---|
| vertices | (0,0) | |
| edges in a level | (1,0) | horizontal edges |
| edges across a layer | (0,1) | vertical edges |
| faces in a level | (2,0) | horizontal faces |
| faces across a layer | (1,1) | vertical faces |
| cells | (2,1) | |

1+1 D has (0,0), (1,0), (0,1), (1,1); 3+1 D has eight kinds, (0,0) to
(3,1), on 16 strata.

### B.2 The dual complex and where parts are stored

The dual of a product is the product of the duals: the dual cell of a
primal cell of bidegree `(p, q)` has bidegree `(m - p, 1 - q)`. The
library stores a dual cell on the primal cell it crosses, so a form hosted
on the dual complex has its part `(p, q)` stored on the primal tensor
stratum `(m - p, 1 - q)`. A part is named by the form's *own* cells, and
its storage follows from the mapping, as everywhere in the library:

| A 2-form in 2+1 D | Level part (2,0): the vertical flux | Layer part (1,1): the horizontal flux |
|---|---|---|
| hosted on the primal complex | stored on horizontal faces | stored on vertical faces |
| hosted on the dual complex | stored on vertical edges | stored on horizontal edges |

"A field on horizontal faces only" is the level part of a 2-form hosted on
the primal complex (the vertical mass flux of a finite-volume layout, with
`GridMapping::twisted_on_primal()`).

### B.3 The operators split with the cells

With the extruded axis last and cells oriented by their sorted axes
(`orientation.hpp`), all of the following are *the existing formulas in
`n` dimensions read stratum by stratum*; no new sign convention is needed.
Checked to round-off in 1+1, 2+1 and 3+1 D, with periodic and walled bases
and columns (`split_identities.py`).

- **Exterior derivative.** `d = d_h + d_v`, with
  `d_h = d_B (x) 1` from `(p, q)` to `(p + 1, q)` and
  `d_v = (-1)^p 1 (x) d_I` from `(p, 0)` to `(p, 1)`.
  `d_h d_h = 0`, `d_v d_v = 0`, `d_h d_v + d_v d_h = 0`.
  `d` of a level part has both parts; `d` of a layer part is a layer part.
- **Hodge star of a product metric** `g = g_B + d zeta^2` (lengths along
  the column from the column's own grid):
  `star (alpha (x) beta) = (-1)^(q (m - p)) star_B alpha (x) star_I beta`.
  It maps the part `(p, q)` of a straight `k`-form to the part
  `(m - p, 1 - q)` of a twisted `(n - k)`-form on the same primal cell.
  The two factors are independent: the base star and the column star can
  be different discretizations.
- **Topological pairing.** A straight part `(p, q)` pairs with the twisted
  part `(m - p, 1 - q)`, stored on the same cells, with the sign
  `complement_sign` of the stratum, which factors as
  `complement_sign_B * (-1)^(q (m - p))`. The pairing partner of a level
  part is a layer part.
- **Wedge product (cup).** `(p, q) ^ (p', q')` has bidegree
  `(p + p', q + q')` and vanishes for `q = q' = 1`. The cubical cup product
  is the base cup times the column cup with the sign `(-1)^(q p')`; the
  Leibniz rule holds for the whole `d` and separately for `d_h` and `d_v`.
- **Interior product.** A velocity given as a twisted `(n - 1)`-form `F`
  has a layer part `F^(m-1,1)` (the flux through cells across a layer: the
  horizontal flux, `U`) and a level part `F^(m,0)` (the flux through cells
  in a level: the flux along the column, `W`). The extrusion interior
  product is a sum over the swept axes, so `i_X = i_U + i_W`, where `i_U`
  sweeps the base axes (lowers `p`) and `i_W` sweeps the column axis (maps
  layer parts to level parts).
- **Lie derivative.** `L_X = d i_X + i_X d = L_U + L_W` with
  `L_U = d i_U + i_U d` and `L_W = d i_W + i_W d`, each with the whole `d`
  (the cross terms `d_v i_U + i_U d_v` do not vanish unless `U` is the same
  on every level).

So an extruded grid adds no new calculus. It adds (1) a storage layout
with columns, (2) spaces on one kind of cell, (3) operators restricted to
parts and to directions, each with its own discretization choices, and (4)
the fourth dimension.

## C. PETSc: an extruded DMStag

### C.1 Approach

A new `DM` type, working name `DMSTAGEXTRUDED` (`"stagextruded"`), made
from a base `DMStag` and a column, with the DMPlex extrusion as the model:

| | DMPlex extrusion | Extruded DMStag (this plan) |
|---|---|---|
| Made by | `DMExtrude(dm, layers, &edm)`, `DMPlexExtrude(...)` | `DMExtrude(dm, layers, &edm)` on a `DMStag`, `DMStagExtrude(...)` |
| Points | Copies of each base point in the levels, tensor prisms over it in the layers | The same: (base element, base location, layer, level or layer) |
| Kinds of point | Cell types, tensor prisms apart from flat cells | Tensor strata `(p, q)` |
| Numbering | Base point by base point, layer innermost | Base element by base element, layer innermost (C.3) |
| Parallel | Columns stay with their base point | The same: the decomposition is the base's |
| Values | Any mix of points (`PetscSection`) | `dof[p][q]` per tensor stratum |
| Options | layers, thickness, thicknesses, symmetric, periodic, normal, label | layers, thickness, thicknesses, symmetric, boundary type of the column; no normal (the column is a new coordinate axis), no label (`DMStag` has none) |
| Coordinates | Base coordinates plus the layer position along the normal | Base coordinates (product or explicit) plus the layer positions |
| Dimensions | Up to 3 | Base 1, 2, 3, so 2, 3 and 4 |
| Result | A `DMPlex` | A `DMSTAGEXTRUDED` that holds its base `DMStag` |

The one place where it departs from DMPlex is the result type. A `DMPlex`
can hold the extruded mesh because it holds any mesh; a `DMStag` cannot
hold a 4D grid or values on some strata of a dimension, and its interface
(`i, j, k`, 27 locations, `dof0..dof3`) has no room for either. The new
type keeps the base `DMStag` for everything horizontal and adds the column
(question M.1).

### C.2 Interface (working names)

Creation and options, mirroring `DMPlexExtrude()`:

```c
PetscErrorCode DMStagExtrude(DM base, PetscInt layers, PetscReal thickness,
                             DMBoundaryType columnBoundary, const PetscReal thicknesses[], DM *edm);
/* DMExtrude(base, layers, &edm): DM_BOUNDARY_NONE, thickness 1, and the base's
   values on both the level and the layer stratum over each base stratum. */

DMStagExtrudedGetBaseDM(edm, &base);
DMStagExtrudedSetLayers / GetLayers
DMStagExtrudedSetBoundaryType / GetBoundaryType      /* PERIODIC, GHOSTED or NONE along the column */
DMStagExtrudedSetStencilWidth / GetStencilWidth      /* ghost layers along the column */
DMStagExtrudedSetDOF(edm, p, q, dof) / GetDOF        /* values on tensor stratum (p, q) */
DMStagExtrudedSetThickness / SetThicknesses / SetSymmetric / GetLayerPositions
```

Options `-dm_stag_extrude_layers`, `_thickness`, `_thicknesses`,
`_symmetric`, `_periodic`, read by `DMStagExtrude()` as
`-dm_plex_transform_extrude_*` are by `DMPlexExtrude()`.

Access, mirroring `DMStag`:

```c
typedef enum {DMSTAGEXTRUDED_LEVEL, DMSTAGEXTRUDED_LAYER, DMSTAGEXTRUDED_NEXT_LEVEL} DMStagExtrudedLocation;
typedef struct {DMStagStencil base; PetscInt l; DMStagExtrudedLocation cloc;} DMStagExtrudedStencil;

DMStagExtrudedGetCorners(edm, &lstart, &nl, &nExtra);  /* layers; the base's corners come from the base */
DMStagExtrudedGetGhostCorners(edm, &lstart, &nl);
DMStagExtrudedGetLocationSlot(edm, baseLoc, cloc, c, &slot);
DMStagExtrudedGetEntriesPerElement / GetEntries / GetEntriesLocal
DMStagExtrudedCreateCompatible(edm, dof /* [4][2] */, &other);   /* same base, column and decomposition */
DMStagExtrudedVecGetArray / Read / Restore             /* arr[k][j][i][l][slot], fewer indices for smaller bases */
DMStagExtrudedVecGetValuesStencil / VecSetValuesStencil / MatSetValuesStencil / StencilToIndexLocal
```

`DM` methods: global and local vectors, global-to-local, local-to-global
(insert and add), local-to-local, the local-to-global mapping,
`DMCreateMatrix` (AIJ, preallocated for the box stencil of the base times
the column's ghost width), the coordinate `DM`, compatibility, a field
decomposition by tensor stratum (for `PCFIELDSPLIT`), clone, view, and
`extrude` on `DMStag` itself so that `DMExtrude()` works.

### C.3 Layout (checked)

- **Local (ghosted).** The base's ghosted elements in `DMStag` order, then
  the layer index, then the values of all tensor strata of that (element,
  layer): `index = (e_local * n_layers_ghosted + (l - l_0)) * epe + slot`.
  It is the layout of a `DMStag` with one more, innermost, element index.
  As in `DMStag`, the top level of a walled column is one more "layer" whose
  layer strata are unused, and ghost layers below and above hold periodic
  images or, for `DM_BOUNDARY_GHOSTED`, room for boundary data.
- **Global.** The same order restricted to the points that exist and are
  owned: no layer strata in the top level, no ghost layers, and at the high
  wall of a base axis only the base strata `DMStag` keeps there.
- **Columns are never split** between ranks. A column of a base element is
  contiguous in both layouts, with stride `epe`.
- **How it is built, for any base dimension.** One helper `DMStag`
  compatible with the base, with `dof_p` equal to the number of values in
  the whole column over a base point of dimension `p`. Its local-to-global
  map gives, for every local base element (ghosts included), where the
  owner's block of that element starts and which base strata exist there;
  inside the block the position is arithmetic in the layer. No code is
  written per dimension, which is what makes 3+1 affordable: `DMStag`'s
  hand-written 3D set-up is not repeated in 4D.
- A detail the prototype met: inside a 3D `DMStag` element the canonical
  order of the strata is not by dimension (the z edge comes after the xy
  face). Slots must come from `DMStagGetLocationSlot()`, never from an
  assumed order.

The prototype (`extruded_stag.c`, about 330 lines) builds exactly this, creates
the scatter, and compares every ghosted local value with a function of its
global point and the transpose with the count of copies: 432 runs over
base dimension, ranks, boundaries, ghost widths and value patterns
(including "horizontal faces only"), all correct.

### C.4 Coordinates, matrices, what is left out

- Coordinates: a product coordinate `DM` when the base has one (one more
  one-dimensional array, the layer positions), explicit coordinates
  otherwise. DecLib++ does not read PETSc coordinates (its geometries own
  them), so this is for PETSc users and viewers.
- `DMCreateMatrix`: generic preallocation from the local-to-global map
  (the neighbours of an element are index arithmetic in the helper's
  ghosted box, for any dimension). DecLib++ assembles with COO and global
  indices and needs only the numbering.
- Left for later in PETSc: refinement, coarsening and interpolation
  (`DMRefine`, `DMCreateInterpolation`), `DMStagMigrateVec`, splitting to
  `DMDA` beyond three dimensions, GPU-specific paths beyond what `Vec`
  types give.

### C.5 Tests and documentation in PETSc

PETSc-style tests under the new directory (the checks of the prototype as
`ex*.c` with reference output, on 1, 2 and 4 ranks, plus matrices,
stencil access, options, views and a field split), manual pages for every
function, a section in the `DMStag` chapter of the manual, a tutorial
example (a 2+1 D staggered Stokes or advection problem with different
values on horizontal and vertical faces), and a changes entry.

### C.6 Where the code lives until a PETSc release has it

The implementation uses the public `DMStag` interface plus
`petsc/private/dmimpl.h` (installed with PETSc), so the same C sources
build in two places:

1. in a PETSc fork, as the merge request to `petsc/petsc` (GitLab);
2. inside DecLib++ (`petsc/stagextruded/`), compiled into the library and
   registered with `DMRegister()` when the PETSc it builds against has no
   `DMStagExtrude` (a CMake symbol check). Checked: a `DM` type registers
   and works from outside PETSc with the installed headers
   (`register_check.c`).

DecLib++ therefore never depends on a patched PETSc: CI keeps building
against 3.22 and the latest release, and the vendored copy is dropped when
the oldest supported PETSc has the type. The copy in DecLib++ follows the
merge request while review changes it (questions M.6, M.7). Opening the
merge request needs a GitLab account: this session can read GitLab but
cannot push there.

### C.7 Alternatives considered

- **Grow `DMStag` to four dimensions with per-stratum values.** 81
  locations, a `stag4d.c` written by hand in the style of `stag3d.c`, a
  fourth index in `DMStagStencil` and in every function that takes
  `x, y, z` triples: an interface break for every `DMStag` user, and still
  no column structure. Not suggested.
- **A `DMShell` inside DecLib++ only.** It would work (the prototype is
  nearly that), but the request is a PETSc feature, and other staggered
  codes get nothing. C.6 gets the same independence without giving up the
  contribution.
- **The DMPlex extrusion of a box mesh.** Loses the structured kernels,
  and stops at three dimensions.
- **`DMPRODUCT` or `DMCOMPOSITE` of a `DMStag` and a `DMDA`.** No
  staggering along the column.

## D. DecLib++ backend: two layouts, four axes

### D.1 One description of a structured layout

Today the sources query `DMStag` directly in about 125 places
(`DMStagGetBoundaryTypes` 29 times, `DMStagGetGlobalSizes` 21,
`DMStagGetCorners` 14, ...). The first DecLib++ step routes all of them
through one internal description, built from either kind of `DM`:

- axes (up to four): cells, boundary type, owned and ghosted ranges, the
  ranks' ownership ranges;
- strata: the axis masks that carry values, their slots and components;
- index maps: the ghosted local index (`LocalLayout`), the owned part of
  the global vector (`OwnedLayout`), the global index of any point
  (`global_index.hpp`, for COO assembly);
- which axis, if any, is the column.

For a `DMStag` it reproduces today's numbers; for an extruded `DMStag` the
column is the last axis and the innermost index. This step changes no
behaviour and is checked by the whole test suite.

### D.2 Four axes

- `ir::Offset` and every padded triple become four entries; axis masks
  have four bits and there are up to 16 strata (`max_strata`).
  `orientation.hpp` needs no change.
- Generated kernels: one more loop, the column innermost; the kernel
  interface (`DeclibIn`, `DeclibOut`, `DeclibBox`, `DeclibArgs::N`) grows
  to four axes and to the column's strides, as version 9. Cached and
  linked kernels of version 8 are rebuilt.
- The host evaluator, guards (`inside_x(...)` gains the column axis),
  regions (owned, outside, exterior) and tables (a table along the column
  axis is the existing table with `axis = n - 1`) follow the layout.
- Scheduling (tiling, rolling buffers, the cost model of step 6 of the
  stencil plan) was tuned for `k, j, i` loops. With the column innermost
  the choices are measured again (K.3); the defaults for `DMStag` grids
  do not change.
- The parts that are not generated (geometry measures and de Rham maps,
  natural-data writers, host COO assemblies, boundary spaces, checkpoints)
  are made generic in the number of axes where the plan needs them, and
  throw `TypeError` on an extruded grid where it does not (each case
  listed in `TODO.md` when its step lands).

The size of this change is the main uncertainty of the plan: 19 source
and header files use the dimension template parameter, and about 780
lines hold a three-entry array or `max_strata`. It is mechanical, and
step 8 of the stencil plan removes most hand-written kernels first, which
is why this plan starts after it.

### D.3 The extruded topology

`stag::ExtrudedTopology<BaseDim>` is a `declib::Topology` of dimension
`BaseDim + 1` and `Backend::Stag`. It holds a base `stag::Topology<BaseDim>`
(grid, boundaries, decomposition, stencil width) and the column (layers,
boundary type, ghost layers), and owns the extruded `DMStag` with one value
on every tensor stratum. Everything the operators ask of a structured
topology (strata of a cell set, boxes, periodicity, compatible layouts with
values on a given set of strata) comes through a small common base class of
`stag::Topology` and `stag::ExtrudedTopology`, so the operators are written
once.

Consequence: every operator that runs its own statements runs on an
extruded grid of total dimension up to three as soon as D.1 and D.3 are in,
with no operator code, because its statements speak of axis masks and
offsets and only the layout under them changed. The test for this is
direct: a 1+1 or 2+1 D extruded grid and the 2D or 3D `DMStag` grid with
the same cells give the same numbers for every operator (K.1).

### D.4 Ordinary grids stay as they are

`stag::Topology<Dim>` keeps `DMStag`, its layout and its defaults. Parts
exist only on extruded grids (question M.13).

## E. Extruded manifolds, form types, spaces and forms

### E.1 The part of a form is in its type

`FormType` gains one field:

```cpp
/// Which cells of an extruded grid a form has values on.
enum class ExtrudedPart {
    Whole, ///< every k-cell; the only value on grids that are not extruded
    Level, ///< the k-cells lying in a level: bidegree (k, 0), no d-zeta factor
    Layer  ///< the k-cells spanning a layer: bidegree (k - 1, 1), with the d-zeta factor
};
struct FormType { int degree; Orientation orientation; Bundle bundle; ExtrudedPart part = ExtrudedPart::Whole; };
```

It belongs in the type, unlike `FieldKind` (which was kept out because it
is not closed under the operators): the bidegree is a grading of the whole
calculus, and every operator has a definite effect on it (B.3). Types are
checked when an operator is built, as now:

| Operator | Level part of degree k | Layer part of degree k |
|---|---|---|
| `d` | Whole, degree k+1 | Layer, degree k+1 |
| `d_h` | Level, degree k+1 | Layer, degree k+1 |
| `d_v` | Layer, degree k+1 | zero (`TypeError`) |
| star, pairing partner, `dual_type` | Layer, degree n-k | Level, degree n-k |
| wedge with a Level part | Level | Layer |
| wedge with a Layer part | Layer | zero (`TypeError`) |
| `i_U` | Level, degree k-1 | Layer, degree k-1 |
| `i_W` | zero (`TypeError`) | Level, degree k-1 |

0-forms have only a level part and `n`-forms only a layer part; their
`Whole` and that part are the same space.

### E.2 Spaces

`M->space(k, orientation, bundle, part)` returns

- for a part: a space whose layout is an extruded `DMStag` with values on
  the tensor strata of that part only (the mixed strata of the request);
- for `Whole`: one layout with both parts, one vector.

Between them, linear operators that are copies in the stencil language and
each other's transposes: `PartRestriction` (whole to part) and
`PartInjection` (part to whole), with `Expr::part(ExtrudedPart)` and
`join(level, layer)` on expressions. A whole form is also available as a
`MultiFormSpace` of its two parts when a solver wants blocks; the whole
space is the default because it keeps `d`, the star and every existing
operator on one vector (question M.12).

Boundary: the boundary of `B x I` is the bottom and the top (two copies of
the base) and the lateral part (the boundary of the base times the
column). `BoundaryRegion::face(axis, side)` already names them with
`axis = n - 1` for bottom and top; `BoundaryRegion::bottom()`, `top()` and
`lateral()` are added as names. Essential conditions, natural data (in the
ghost levels below and above, and in the base's ghost cells),
`BoundaryFormSpace`, `Trace` and the boundary operators keep their meaning;
their index arithmetic moves to the layout description of D.1. A boundary
space of the bottom or top is a space on a copy of the base; a boundary
space of a lateral face is itself extruded, with parts.

### E.3 Forms

`Form` is unchanged. `from_function` and `from_vector_field` take the
components of a form in `n` dimensions as now (ordered by axis mask), and a
part keeps its own components; `FieldKind` keeps its meaning (in 1+1 D a
degree-1 form must still say whether it is read as a 1-form or an
`(n-1)`-form). `FormView` gains the layer index. The de Rham maps of a
product geometry are products of the base's and the column's
one-dimensional quadratures.

### E.4 The manifold

`DiscreteManifold::create(topology, geometry, mapping, connections)` is
unchanged; an extruded topology and geometry make an extruded manifold.
`manifold.base()` returns the manifold of the base (same mapping), for
operators that are lifted from it (G.7).

## F. Geometry

### F.1 Product geometries

`stag::ExtrudedGeometry<BaseDim>`: a base geometry and a column grid, with
the product metric. All measures are products, the geometry is orthogonal
when the base is, and every star factorizes (B.3).

- **Base:** any geometry of the base topology: `RectilinearGeometry`, or a
  mapped one (`AnalyticGeometry`, `PolynomialGeometry`).
- **Column grid** (`ColumnGrid`), following the DMPlex options:
  - uniform: a thickness and `L` layers, with the wall layouts of
    `AxisLayout` (half dual cells at the bottom and top by default);
  - given thicknesses, layer by layer (the last one repeated, as DMPlex
    does), or a function for the level positions: a *stretched* column.
    The dual levels sit at the middle of the layers unless given. This is
    the stretched axis that `RectilinearGeometry` lacks; it is added for
    the column and written so that base axes can take it later;
  - symmetric about the base (positions from `-T/2` to `T/2`), for parity
    with DMPlex.

### F.2 Terrain-following and other mapped columns

A grid whose levels are not flat (`z = Z(x, zeta)` over a flat base, the
terrain-following and hybrid coordinates of atmosphere models) has a
metric that is not a product and not orthogonal. It is a mapped geometry
of the `n`-dimensional reference grid, which the library has
(`AnalyticGeometry`, `PolynomialGeometry` with the Galerkin, discrete
geometric, metric-averaged and collocation stars): the existing classes
run on the extruded layout once their assemblies go through D.1. A helper
builds the map from a surface height and a decay profile (Gal-Chen and
Somerville, hybrid). Total dimension up to three; the bidegree split of
the *spaces* is topological and stays, while the *star* now couples the
two parts.

### F.3 3+1

Product geometries only: base rectilinear or mapped, column uniform or
stretched. A mapped four-dimensional geometry (4D quadrature, 4D mapped
stars) is not planned. The metric is Riemannian; if the fourth axis is
time and a Lorentzian star is wanted, it is a sign on the column factor of
the star and of the inner product (question M.8).

### F.4 Out of scope

Shells over curved surfaces (a sphere extruded along its normal) need
base geometries on embedded surfaces, which are out of scope for the
library today (curvilinear plan).

## G. Operators

Each operator below is listed with what it needs beyond running its
existing statements on the new layout (D.3): parts, per-direction options,
the product structure, or the fourth axis.

### G.1 Exterior derivatives

- `ExteriorDerivative` on whole and part spaces (range per E.1), and the
  two directional pieces through an option:
  `ExteriorDerivative(space, Direction::Base)` is `d_h` and
  `Direction::Column` is `d_v`. Their rows are subsets of the rows of `d`
  (the terms along the base axes, or along the column), so the signs still
  come from `orientation.hpp`.
- `CovariantExteriorDerivative` the same way.
- `BoundaryExteriorDerivative`, `Trace`, `BoundaryMean` on the three kinds
  of boundary (E.2).
- Identities tested: `d d = 0`, `d_h d_h = 0`, `d_h d_v + d_v d_h = 0`,
  Stokes on every boundary part, `d = d_h + d_v` on whole spaces.

### G.2 Hodge stars

| Geometry | Stars | What is new |
|---|---|---|
| Rectilinear base, uniform or stretched column | Diagonal; high-order tensor-product stars (`Pam`, `Full`, `Sbp`) | Options per direction: the column's order and variant separate from the base's (`HodgeOptions::column`). The column factor is diagonal on any column, high order on a uniform one, and on a stretched one through the one-dimensional map (the route of `Sbp` on orthogonal maps; orders to be measured). |
| Mapped base, straight column (product metric) | The base's star of any scheme times a column star: a *product star* | New. Rows are base rows times column rows: the base weights become coefficient fields on the base (H.2), the column weights tables along the column. The inverse is a base solve and a banded column solve, not a 3D solve. |
| Terrain-following or any map of the `n`-dimensional grid | The mapped stars in `n` dimensions | Their host assemblies run on the extruded layout. The star couples level and layer parts. |
| 3+1 | Diagonal and tensor-product stars, product stars | The fourth axis. |

- A star on a part space maps to the partner part (E.1). With a metric
  that is not a product the part-to-part blocks exist but the star of a
  part is no longer a part; the operator then needs whole spaces
  (`TypeError` otherwise).
- `MaterialHodgeStar` and tensor materials: a material that is diagonal
  along the grid lines keeps the product form with separate base and
  column weights (anisotropic diffusion with different horizontal and
  vertical coefficients is the common case); a full tensor couples the
  parts like a non-product metric.
- `BoundaryHodgeStar` on bottom, top and lateral boundary spaces.
- Identities tested: `star star = (-1)^(k (n - k))` for the diagonal star,
  symmetry and positivity of every mass matrix, the product formula of
  B.3 against the `n`-dimensional star on product geometries, and the
  measured orders on stretched columns and with terrain.

### G.3 Pairings and inner products

`TopologicalPairing`, `InnerProduct`, `CrossPairing` and their boundary
versions on whole and part spaces. A whole pairing is the sum of the two
part pairings (tested). `pair`, `inner`, `integral` and the reductions of
`ScalarExpr` follow.

### G.4 Wedge products

`Wedge` with `CupProduct`, `AdjointCup` and `WhitneyCup` on whole and
part spaces, with the type rules of E.1. Their rows on parts are the
subsets of the existing rows whose strata belong to the parts. In 3+1 the
cup rows are needed for four axes; the cubical cup is a product of
one-dimensional cups in any dimension (checked: Leibniz in 4D,
`split_identities.py`), and the row generator is extended from three axes
to four. The TRiSK-related products stay two-dimensional (G.7).

### G.5 Interior products and Lie derivatives

- **Velocity parts.** A flux velocity (twisted `(n-1)`-form) may be whole
  or a part: the layer part is `U`, the level part is `W`.
  `InteriorProduct` with a part velocity is `i_U` or `i_W`;
  `LieDerivative` likewise gives `L_U` or `L_W`. A vector-valued 0-form
  velocity splits by components (the first `m`, the last).
- **Options per swept direction.** `ExtrusionOptions::column` overrides
  the reconstruction, its order and options, the limiter and the face
  bound for the sweep along the column; the base axes keep the main
  options. Pencil reconstructions are already one-dimensional per swept
  direction, so this is a choice of table, not a new kernel. Typical use:
  WENO5 in the base, a third-order or limited scheme on a stretched
  column.
- **Stretched columns.** The reconstructions assume uniform cells along
  their pencil; on a stretched column they run on the reference column
  with the reference densities, as on mapped grids
  (`geometric_carrier` and the mapped path), with orders measured.
- **Block stencils** (`Block`, `Directional`, `Sector`) span the base axes
  and combine with a pencil along the column; blocks that include the
  column are not planned (question M.17).
- **Bounds and limiters.** `FaceBound`, `MixingRatio` (stored and volume
  carriers), `RatioNeighbourhood`, `FluxLimiter` and `LimitedFlux` run on
  the extruded layout; the neighbourhoods and the Courant numbers of the
  bounds count the column faces like any others. Thin layers make the
  column Courant number the restrictive one, which is the reason for
  implicit treatment of `L_W` (G.8).
- **Reference states.** `ReferenceState` (well-balanced reconstruction)
  matters most along the column: a hydrostatic rest state varies along it
  and not along the base. The per-direction options let a reference apply
  to the column sweep only.
- **Walls and inflow.** No flux through the bottom and top is `W = 0` on
  the boundary levels: an essential condition on the level part of the
  flux, or natural data, depending on the mapping; open tops and inflow
  use the existing boundary nodes.
- **3+1.** Pencil reconstructions for four swept axes. The fourth-order
  product corrections for cells spanning three axes are derived and
  measured in that step; second-order velocity interpolation needs
  nothing new.
- Identities tested: `i_X = i_U + i_W`, `L_X = L_U + L_W`, Cartan's
  formula per part, exact adjointness of `i_X` and its pairing adjoint,
  conservation and energy conservation of the skew form
  (`SkewLieDerivative`), the bounds of the limiters, well-balancedness of
  a rest state over terrain.

### G.6 Derived and pointwise operators

`codifferential`, `hodge_laplacian` (with `MaterialSet`), the pointwise
maps (their cell measures are the product measures), `ProxyReconstruction`
(components split into base and column components), `VelocityGradient`,
`DensityWeightedVelocity`, and directional versions where they make sense:
the Laplacian splits into `delta_h d_h + d_h delta_h` and the column part
when the star is a product.

### G.7 Lifting base operators

`lift(A, space)`: the operator of the base manifold applied in every
level or layer (`A (x) 1`), for any operator of the base that has
statements. Its statements are the base operator's, with the layer index
carried along and the base weights as base fields (H.2). This is how the
2D-only operators reach 2+1 D: TRiSK `R`, `W`, `Q`, `Phi`, the kinetic
energies and the mass flux act level by level or layer by layer on the
horizontal parts, which is the C-grid of layered atmosphere and ocean
models. `column(B, space)` is the same for an operator of the column
(`1 (x) B`), and `lift(A) column(B)` a product. Derivatives of a lifted
operator are lifts of the derivative statements.

### G.8 Column solves

An operator that only couples values within a column (the column star,
`d_v`, the linearization of `L_W` and of the vertical pressure terms) has
a matrix that is block diagonal by base element, with banded blocks,
because columns are contiguous and never split (C.3). `LinearSolver` gets
a column solve for such operators (a batched banded factorization, exact,
no Krylov iterations), usable as a preconditioner for the full operator.
With it, horizontally explicit, vertically implicit time stepping in user
codes is one operator split (`L_U` and `L_W`) and one solver choice
(question M.18).

## H. Differentiability and the stencil language

### H.1 How each operator is expressed

| Kind | Operators | Statements |
|---|---|---|
| Runs as it is | everything on whole spaces, total dimension up to 3 | the existing lowering, new layout |
| A subset of rows | `d_h`, `d_v`, part restrictions and injections, operators on part spaces, `i_U`, `i_W` | the existing rows, filtered by stratum or by swept axis |
| A product of rows | product stars, lifted and column operators | base rows (base fields) times column tables |
| Four axes | every operator in 3+1 | the same generators with four axes |
| New statements | column options of the reconstructions on stretched columns | the reconstruction tables along the column |

Every row filter and product acts on statements, so tangents, gather-form
adjoints, second derivatives, generated assembly and transposes come from
`ir::derivative` and `ir::assemble` as for every other operator. Each
operator on extruded spaces enters `tests/test_contract.cpp`
(`check_linear_contract`, `check_bilinear_contract`,
`check_nonlinear_contract`).

### H.2 What the stencil language gains

- **The column index.** A point is `(p, l)`: the base element and the
  layer. Accesses, offsets, guards and regions take the column like any
  axis; it is kept as a named axis (not just "axis 3") so that a base that
  is not a structured grid can come later without changing the statements
  of column and lifted operators (N).
- **Base fields.** A coefficient field with values on the base only, read
  at any layer: the weights of a base star or of a lifted operator are
  stored once per base point instead of once per layer.
- **Strata of parts.** Already expressible (a field's set of axis masks);
  the spaces now produce them.
- **User statements.** `StencilOperator` and its Python mirror take the
  column offset and the tensor strata, so user-written stencils work on
  extruded grids.
- Printed programs name the column axis `l` and print tensor strata as
  axis sets, for example `t2[xl](p)` for the layer part over x edges.

### H.3 What may not be differentiable in the stencil language at first

Listed so the audit of the last step can check them: host-assembled
mapped stars with terrain (as on `DMStag` grids today: applied forward
from assembled rows, inverses are solves), block stencils at walls,
closure sites of TRiSK boundaries when lifted. Each is recorded in
`TODO.md` by the step that meets it.

## I. Interface

C++ (names are working names):

```cpp
auto base = declib::stag::Topology<2>::create(comm, {.cells = {64, 64}});
auto topo = declib::stag::ExtrudedTopology<2>::create(
    base, {.layers = 30, .boundary = declib::stag::Boundary::Ghosted, .stencil_width = 3});

auto bgeom = declib::stag::RectilinearGeometry<2>::create(base, {.lengths = {Lx, Ly}});
auto geom  = declib::stag::ExtrudedGeometry<2>::create(
    topo, bgeom, {.column = declib::stag::ColumnGrid::thicknesses(dz)});
auto M = declib::DiscreteManifold::create(topo, geom, declib::GridMapping::twisted_on_primal());

using enum declib::ExtrudedPart;
auto V2 = M->space(2, declib::Orientation::Twisted);         // every face
auto Wsp = M->space(2, declib::Orientation::Twisted, Level); // horizontal faces only
auto Usp = M->space(2, declib::Orientation::Twisted, Layer); // vertical faces only
auto V3 = M->space(3, declib::Orientation::Twisted);         // cells

declib::ExteriorDerivative d(V2);                                   // V2 -> V3
declib::ExteriorDerivative dv(Wsp, declib::Direction::Column);      // W -> V3
declib::HodgeStar star(V2, {.order = 4, .column = {.order = 2}});   // per direction
declib::ExtrusionScheme scheme({.reconstruction = declib::Reconstruction::WENO5,
                                .column = {.reconstruction = declib::Reconstruction::Limited}});
declib::LieDerivative LW(V3, scheme, declib::VelocityPart::Column); // L_W
auto R = declib::lift(declib::TriskR(M->base()), ...);              // TRiSK in every layer
```

Python mirrors every name (`declib.ExtrudedTopology`,
`declib.ExtrudedGeometry`, `M.space(2, TWISTED, part=LEVEL)`,
`ExteriorDerivative(W, direction=COLUMN)`, `lift(...)`), with the rules of
`AGENTS.md` for docstrings and parallel tests.

## J. Output

- `CheckpointFile` saves and loads extruded topologies, product and
  mapped geometries, and forms on whole and part spaces. The `DMStag` to
  `DMDA` route it uses stops at three dimensions, so extruded data is
  written as `(m + 1)`-dimensional datasets directly.
- XDMF: 1+1 and 2+1 D as ordinary 2D and 3D meshes; 3+1 D as one 3D grid
  per level (a time series if the column is time).
- `declib.post`: loading, mesh and field plots for 1+1 and 2+1 D,
  including stretched and terrain-following columns and a column profile
  plot; level slices for 3+1 D.

## K. Tests, studies and documentation

### K.1 Tests

- **PETSc:** the tests of C.5, run in DecLib++'s CTest against the
  vendored build on 1, 2 and 4 ranks, and in PETSc's harness for the merge
  request.
- **Same numbers as `DMStag`.** For every operator that exists on both: a
  1+1 or 2+1 D extruded grid and the 2D or 3D `DMStag` grid with the same
  cells, boundaries and geometry give results equal to round-off. This is
  the main guard of D.
- **Identities** (G.1 to G.5), looped over base dimensions 1 to 3, both
  mappings, both orientations, whole and part spaces, periodic and walled
  bases and columns, on 1, 2 and 4 ranks, with at least 4 cells per axis
  and 4 layers.
- **Contract tests** for every operator on extruded spaces: action,
  transposes, assembly, Jacobians, tangents, adjoints, second derivatives,
  compiled and per node.
- **Convergence:** Hodge Laplacian and Poisson problems on product grids
  with uniform and stretched columns and with terrain; transport in a
  vertical plane and in 2+1 D (solid-body rotation, a deformation flow,
  flow over a hill), with the column options.
- **3+1:** every identity above, and convergence of the Hodge Laplacian
  and of transport on a small 4D product grid.
- **Python:** the mirrors, on 1 and 4 ranks.

### K.2 Documentation

- A new user-guide page, `extruded-grids.rst` (no existing page fits):
  the complex, bidegrees and parts with diagrams for 1+1 and 2+1 D drawn
  in `make_figures.py`, the layout, geometry, and where each operator's
  extruded form is documented.
- Sections on the existing pages: `linear-operators.rst` (`d_h`, `d_v`,
  product stars, per-direction options), `pairings.rst`, `products.rst`
  (velocity parts, column options, lifts), `boundary-conditions.rst`
  (bottom, top, lateral), `structured-grids.rst` (column grids),
  `solvers.rst` (column solves), `checkpointing.rst`,
  `post-processing.rst`, `differentiation.rst`.
- Developer pages: `stencil-representation.rst` (the column index, base
  fields, kernel interface 9), `architecture.rst` (the backend row),
  `testing.rst` (new suites and the study).
- `README.md`: one entry in "What it does". `AGENTS.md`: the layout table
  (the vendored PETSc sources, the layout description) and the rule that
  no source outside the layout description calls `DMStag` functions.
- An example: a 2+1 D model problem with part spaces and a column solve
  (hydrostatic adjustment or advection over a hill), in C++ and Python.

### K.3 Measurements

In `tools/studies/extruded-grids/FINDINGS.md`: the cost of the extruded
layout against `DMStag` on the same 3D grid (d, the diagonal star, a
WENO5 Lie derivative, compiled, one core and four), the scheduling choices
with the column innermost, the memory of base fields against full fields,
the column solve against a Krylov solve, and the orders on stretched and
terrain-following columns. A slowdown of the common operators by more
than 10% against `DMStag` is reported to Chris before the step merges.

## L. Order of work

One pull request per step unless a step says it splits, each on its own
new branch from `main`, on Chris's go. The plan starts after step 8 of the
stencil plan has merged (operators run their own statements). Steps 5, 6
and 7 are independent once step 4 is in; step 8 needs 5.

1. **The extruded `DMStag`.** The implementation in PETSc style
   (`petsc/stagextruded/` in DecLib++, compiled when PETSc lacks it), its
   C tests on 1, 2 and 4 ranks, manual pages, and the branch for the
   PETSc merge request. Two pull requests: (a) creation, values per
   tensor stratum, vectors, scatters, access, views, options; (b)
   matrices, coordinates, field decomposition, the tutorial, and the merge
   request opened (M.6). CI builds it against PETSc 3.22 and the latest
   release.
2. **One layout description, four axes.** D.1 and D.2 on `DMStag` grids
   only: no behaviour change, the whole suite as the test, kernel
   interface 9, the timing of the common operators unchanged. Likely two
   pull requests (the layout description; the fourth axis).
3. **Extruded topologies and whole spaces.** `ExtrudedTopology` for bases
   of dimension 1, 2 and 3, uniform product geometry, whole spaces, forms,
   de Rham maps, natural and essential conditions on bottom, top and
   lateral boundaries; the operators that run as they are (d, diagonal
   star, pairings, inner products, cup, pointwise, derived). The
   same-numbers tests in 1+1 and 2+1 D, the identities in 3+1 D, the
   layout measurements of K.3. Python. The user-guide page starts here.
4. **Parts.** `ExtrudedPart` in `FormType`, part spaces on mixed strata,
   restriction, injection and `join`, `d_h` and `d_v`, parts in the star,
   pairings, inner products, wedge and boundary operators, the type rules
   of E.1.
5. **Geometry and stars.** Column grids (thicknesses, stretched,
   symmetric), per-direction star options, base fields in the stencil
   language, product stars over mapped bases with their inverses,
   terrain-following maps with the mapped stars, materials, boundary
   stars. Convergence tests. Likely two pull requests (product
   geometries and stars; terrain).
6. **Transport.** Velocity parts, `i_U`, `i_W`, `L_U`, `L_W`, the column
   options of the reconstructions, limiters, bounds, reference states and
   inflow on extruded grids, stretched columns, the fourth swept axis with
   its product corrections. Likely two pull requests (whole and part
   transport with column options; stretched columns and 3+1 corrections).
7. **Output.** Checkpoints, XDMF and `declib.post` (J).
8. **Lifts and column solves.** `lift`, `column`, TRiSK in layers, the
   column solve in `LinearSolver`, the example.
9. **Audit and close.** Every operator on extruded grids is checked to be
   lowered and differentiable (the list of H.3 with what remains), the
   documentation is complete, `FINDINGS.md` has the measurements, the
   remaining items move to `TODO.md`, and this file is marked finished and
   kept.

Other plans this one touches: geometric multigrid (pull request #224)
gains semi-coarsening along the column and column smoothers once
extruded grids exist; tensor-valued transport (#223) and the remaining
steps of local bounds-preserving limiting run on extruded grids through
the same statements; GEMINA-DEC gets its own plan (M.19).

## M. Questions for Chris

Each has a suggested default; the plan above is written with the defaults.

1. **Reading of "the same approach as DMPlex extrusion".** A new `DM`
   type made from a base `DMStag` and a column, with DMPlex's kinds of
   point, numbering, ownership and options (C.1), instead of growing
   `DMStag` itself. *Default: the new type.*
2. **PETSc names.** `DMSTAGEXTRUDED`, `DMStagExtrude()`,
   `DMStagExtruded...()`. *Default: these, subject to PETSc review.*
3. **Values per tensor stratum `(p, q)`,** not per individual location
   (which would also allow, say, x edges without y edges). *Default:
   `(p, q)`; it is what forms need and matches `DMStag`'s per-dimension
   counts.*
4. **Layout:** layer innermost, all strata of an (element, layer)
   together, the same order locally and globally (C.3), against all values
   of one base point's column together. *Default: as prototyped.*
5. **Columns are never split between ranks.** Tall columns and a time
   axis are then not decomposed. *Default: never split, as in DMPlex and
   Firedrake.*
6. **The PETSc merge request.** Who opens it and when: it needs a GitLab
   account, which this session does not have. *Default: I prepare the
   branch in step 1; you open a draft merge request then, so that the
   PETSc developers can comment on name and scope early; I address the
   review.*
7. **Before a PETSc release has it:** the sources vendored in DecLib++ and
   compiled when PETSc lacks them (C.6), against building DecLib++'s PETSc
   cache from a fork. *Default: vendored.*
8. **What 3+1 is for.** Space plus time, or another coordinate? It decides
   whether a Lorentzian signature is needed and whether the fourth axis
   needs walls, periodicity or mapped geometry. *Default: Riemannian
   product geometries only; say if the fourth axis is time.*
9. **3+1 from the start,** as written (step 2 pads everything to four
   axes), or as a later step after 1+1 and 2+1 work. Starting with it
   avoids doing the layout work twice; delaying it gets 2+1 sooner.
   *Default: from the start.*
10. **Names in DecLib++:** extruded, column, level, layer;
    `ExtrudedPart::{Whole, Level, Layer}`; `Direction::{Base, Column}`.
    The alternative Horizontal and Vertical reads well for an atmosphere
    and badly for a time axis. The interior product keeps "extrusion".
    *Default: as written.*
11. **The part in `FormType`** (E.1), against a separate kind of space.
    *Default: in the type.*
12. **Whole spaces as one vector** with part restrictions (E.2), against
    always a `MultiFormSpace` of two parts. *Default: one vector.*
13. **Ordinary `DMStag` grids unchanged,** parts only on extruded grids,
    no change of default for existing users. *Default: yes.*
14. **Column grids:** uniform, given thicknesses or a function, dual
    levels at the middle of the layers, `AxisLayout` at walls of uniform
    columns (F.1). *Default: as written.*
15. **Terrain-following columns through the mapped geometries** of the
    `n`-dimensional grid, with a helper for `z = Z(x, zeta)`; shells over
    curved bases out of scope. *Default: yes.*
16. **Stars:** per-direction options, and product stars over mapped
    bases (G.2). *Default: both.*
17. **Transport:** per-direction reconstruction options and velocity
    parts; block stencils span the base only. *Default: yes.*
18. **Lifts and column solves in this plan** (step 8) or in a plan of
    their own. *Default: in this plan.*
19. **GEMINA-DEC:** a separate plan once step 6 is in, not part of this
    one. *Default: separate.*
20. **An unstructured base** (a DMPlex base with structured columns) is
    not in this plan, but the column index is kept apart so that it can
    come with the DMPlex backend. *Default: not now.*

## N. Not in this plan

- A DMPlex base under the columns, and with it icosahedral or
  cubed-sphere atmospheres. The design leaves room (H.2), the backend
  does not exist.
- Shells over curved surfaces and multi-block grids.
- Mapped geometries in four dimensions; a Lorentzian metric unless M.8
  asks for it.
- Columns with a varying number of layers (bathymetry by masked cells),
  and moving levels (Lagrangian or mass-based vertical coordinates, where
  the layer thickness is part of the state). The second is a geometry
  that is a differentiable input, a larger question than this plan.
- Refinement, coarsening and transfer operators of the extruded `DMStag`
  (they come with the multigrid plan).
- Time integrators. Horizontally explicit, vertically implicit stepping
  is made possible (G.8), not provided.
- GEMINA-DEC models on extruded grids (M.19).

## O. References

- PETSc: `DMExtrude()`, `DMPlexExtrude()` and the `DMPlexTransform` of
  type `extrude` (`src/dm/impls/plex/plexextrude.c`,
  `src/dm/impls/plex/transform/impls/extrude/plextrextrude.c`); `DMStag`
  (`src/dm/impls/stag/`, `include/petscdmstag.h`). Manual page:
  https://petsc.org/release/manualpages/DMPlex/DMPlexExtrude/
- G.-T. Bercea, A. T. T. McRae, D. A. Ham, L. Mitchell, F. Rathgeber,
  L. Nardi, F. Luporini, P. H. J. Kelly, A structure-exploiting numbering
  algorithm for finite elements on extruded meshes, and its performance
  evaluation in Firedrake, Geosci. Model Dev. 9 (2016) 3803,
  arXiv:1604.05937.
- A. T. T. McRae, G.-T. Bercea, L. Mitchell, D. A. Ham, C. J. Cotter,
  Automated generation and symbolic manipulation of tensor product finite
  elements, SIAM J. Sci. Comput. 38 (2016) S25, arXiv:1411.2940.
- C. J. Cotter, Compatible finite element methods for geophysical fluid
  dynamics, Acta Numerica 32 (2023), arXiv:2302.13337.
- P. Mullen, A. McKenzie, D. Pavlov, L. Durant, Y. Tong, E. Kanso,
  J. E. Marsden, M. Desbrun, Discrete Lie advection of differential forms,
  Found. Comput. Math. 11 (2011) (the extrusion interior product).
- T. Gal-Chen, R. C. J. Somerville, On the use of a coordinate
  transformation for the solution of the Navier-Stokes equations, J.
  Comput. Phys. 17 (1975) 209 (terrain-following coordinates).
