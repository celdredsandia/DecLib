The stencil representation
==========================

A :cpp:class:`declib::ComposedOperator` evaluates its graph one node at a
time: every node runs its own kernel and writes its own intermediate form.
The stencil representation is what the operators of a graph are *lowered*
to, so that a compiler can fuse, hoist and differentiate them as one
computation. It is internal to the library (``src/ir/``, namespace
``declib::ir``); this page describes it for developers who add lowerings.
Composed operators with compiled evaluation generate Kokkos kernels from it
(see `Generated kernels`_); the host evaluator checks the lowerings.

The two languages
-----------------

The form language is :cpp:class:`declib::Expr`: forms, d, ⋆, products and
pointwise operations, with types checked when a node is built. It stays the
interface. The stencil language sits under it and knows nothing of form
types: it speaks of values on the strata of a ``DMStag`` and of the offsets
at which a statement reads them.

Operators of the library are written in the stencil language, not as loops:
their ``apply()``, transposes, derivatives and matrices run the kernels
generated from their statements (`Operators run by their statements`_).
The ``no-host-loops`` test fails on a loop over the entries
of a field anywhere else in ``src/``; the few that remain are listed with
their reasons in ``cmake/host-loop-allowlist.txt``.

Programs
--------

``ir::lower(const ComposedOperator&)`` (``src/ir/lower.hpp``) turns the graph
of a composed operator, after the fusion of pointwise chains, into an
``ir::Program`` (``src/ir/program.hpp``) of:

Fields
   The values that are read and written: the arguments, the parameters, one
   field per node value, and *coefficient* fields that operators carry (the
   measure ratio of a diagonal Hodge star, the cell measures of a pointwise
   map on :math:`n`-forms). A field records the strata that carry values
   (axis masks), its fiber components, and its *exterior rule*: what a read
   beyond a non-periodic boundary returns. Arguments and parameters read
   their natural boundary data there (``data``), lowered node values read
   zero (``zero``) unless their step writes a data part (``data``, see
   `Regions at walls`_), and the values of opaque nodes read whatever their
   operator stored.
Accesses
   ``field[stratum, component](p + o)``: a value of a field at the element
   :math:`p = (i, j, k)` shifted by a constant offset :math:`o`. All strata
   of a ``DMStag`` share the element index, as the ``StencilTerm`` of
   ``src/stag/stencil.hpp`` does.
The scalar DAG
   Constants, run-time scalars (coefficients of linear combinations other
   than :math:`\pm 1`, so that changing one does not change the program),
   accesses, arithmetic, the functions of
   :cpp:enum:`declib::PointwiseFunction`, constant powers and the binary
   functions of :cpp:enum:`declib::PointwiseBinary`, and selects
   (``select(c >= 0, a, b)``: :math:`a` where :math:`c \ge 0`, else
   :math:`b`, for the branches of the reconstructions, see `Extrusions`_),
   and the loop node: ``dot(T[r], [v0, v1, ...])``, the sum of row
   :math:`r` of a matrix table times a pack of values (see `Tables`_).
   The DAG is
   hash-consed: building an expression that exists returns the existing
   node. The builder applies only simplifications that are exact in
   floating point (:math:`1 x = x`, :math:`(-1) x = -x`,
   :math:`a + (-b) = a - b`, :math:`-(-a) = a`, operands of sums and
   products in one order), so that a lowered program computes the same
   numbers as the node-by-node evaluation.
Statements and regions
   ``field[stratum, component](p) = expression`` for every :math:`p` of a
   region: the owned cells of the stratum (with the extra plane at the high
   wall of a non-periodic axis for the strata that do not extend along it),
   or the cells of the stratum in the rank's ghosted box that lie outside
   the domain, the node's data part (`Regions at walls`_). The statements of
   one node are simultaneous: each value is written once per region and the
   node never reads its own output.
Reductions
   A run-time scalar that a step computes before its statements: the sum,
   maximum or minimum over the ranks of the values of its terms (each term an
   expression over the owned cells of a stratum of a field), or an entry of
   the numbers of a :cpp:class:`declib::GlobalSpace` (`Scalings by
   reductions`_).
Steps
   One per node that is not an argument or a parameter, in the order of the
   graph. A *lowered* step holds the node's reductions and statements. An *opaque* step
   calls the node's operator as the node-by-node evaluation does (through
   ``detail::apply_node`` in ``src/operators/composed_impl.hpp``, which
   that evaluation uses too), so a graph with operators that have no
   lowering still lowers, around them.

Every program prints to a stable text form, ``Program::print()``. It names
fields ``a`` (arguments), ``q`` (parameters), ``c`` (coefficients) and ``t``
(node values, by node number), strata by their axes (``v`` for vertices),
and binds a subexpression used more than once in a step to a ``let``. The
operator :math:`\star d \star d u + u^3` on primal 0-forms of a periodic 2D
grid prints as:

.. code-block:: text

   program laplacian, dimension 2
   fields
     a0: argument 0, straight 0-form on the primal complex "u", strata v, outside the domain: data
     t1: value of node 1, straight 1-form on the primal complex, strata x y, outside the domain: zero
     t2: value of node 2, twisted 1-form on the dual complex, strata x y, outside the domain: zero
     c0: coefficient, measure ratio of star1, strata x y
     t3: value of node 3, twisted 2-form on the dual complex, strata v, outside the domain: zero
     t4: value of node 4, straight 0-form on the primal complex, strata v, outside the domain: zero
     c1: coefficient, measure ratio of star2, strata v
     t5: value of node 5, straight 0-form on the primal complex, strata v, outside the domain: zero
   steps
     node 1 (d0): t1 = statements of a0
       t1[x](p) = a0[v](p+x) - a0[v](p)   for p in owned
       t1[y](p) = a0[v](p+y) - a0[v](p)   for p in owned
     node 2 (star1): t2 = statements of t1
       t2[x](p) = t1[x](p) * c0[x](p)   for p in owned
       t2[y](p) = -t1[y](p) * c0[y](p)   for p in owned
     node 3 (d1): t3 = statements of t2
       t3[v](p) = t2[x](p) - t2[x](p-x) - t2[y](p) + t2[y](p-y)   for p in owned
     node 4 (star2): t4 = statements of t3
       t4[v](p) = t3[v](p) * c1[v](p)   for p in owned
     node 5 (fused +): t5 = statements of t4 a0
       t5[v](p) = t4[v](p) + pow(a0[v](p), 3)   for p in owned
   outputs t5

The signs come from the stencils that ``orientation.hpp`` defines, as in
the kernels; the representation adds none of its own.

What is lowered
---------------

- :cpp:class:`declib::ExteriorDerivative` and
  :cpp:class:`declib::CovariantExteriorDerivative` (identity transport):
  the rows of their ``StencilOp``, per fiber component.
- The diagonal :cpp:class:`declib::HodgeStar` (with a material's pair
  weights): the sign times the measure ratio, a coefficient field.
- The high-order :cpp:class:`declib::HodgeStar` applied forward (``Pam``,
  ``Full`` and ``Sbp`` variants, with the closures of bounded and shifted
  axes): the tensor-product rows, their per-axis factors as tables
  (`Tables`_), each term guarded where it reaches beyond a wall. The Sbp
  star of a mapped geometry (an assembled matrix) stays opaque.
- The sparse Galerkin (Whitney and MGD bases of orders 4 and 6), discrete
  geometric and metric-averaged :cpp:class:`declib::HodgeStar` applied
  forward, from either complex: the rows of the assembled matrix
  (`Matrix rows`_), the weights that vary from cell to cell (the metric)
  as coefficient fields, the columns of the MGD bases beyond a wall read
  as natural data (`Regions at walls`_). The cross pairing of the MGD
  bases (:cpp:class:`declib::CrossPairing`) lowers its rows the same way.
- The collocation :cpp:class:`declib::HodgeStar` (the Mass star and the
  cross-paired star, the metric on either side) and its cross pairing are
  not one step but `Chains of kernels`_.
- The inverse stars are solves, not kernels and not graph nodes: inside a
  graph they stay opaque (a Krylov, tensor-product or collocation solve
  with the matrix of the star). The same inverse as a
  :cpp:class:`declib::LinearSolver` solve of the composed star has its
  matrix filled by a generated kernel. The cross-paired MGD stars end in
  such a solve too.
- :cpp:class:`declib::MaterialHodgeStar` and ``material_mass()`` on
  rectilinear geometries: the rows of the diagonal star times the averaged
  weight of each pair, written from the coefficient's values (the
  quadrature weights and interpolation coordinates of the samples as
  tables, the half cells beyond a wall guarded), so that its derivatives
  in the coefficient come from the statements. On mapped geometries (whose
  samples carry the volume factor of the map) it stays opaque. The
  transpose of its derivative in the coefficient stays the node's own
  (``NaryOperator::lowers_adjoint()``): the gather form recomputes each
  pair's weight gradient for every sample that reads a value, and measured
  2.5 times slower than the node's scatter.
- :cpp:class:`declib::PointwiseMap` with a built-in function or a constant
  power, :cpp:class:`declib::PointwiseBinaryMap` nodes, value-wise maps,
  linear combinations and fused chains: :math:`m f(x / m)` with the cell
  measures :math:`m` on :math:`n`-forms, and :math:`f(x)` on 0-forms and
  on values, in the order of operations of the kernels.

- :cpp:class:`declib::Wedge` with the cup products
  (:cpp:class:`declib::CupProduct`, :cpp:class:`declib::AdjointCup`,
  :cpp:class:`declib::WhitneyCup`) and fiber products: each row of the
  cup kernel, coefficient times a value of each argument, in the order of
  the kernel. A term whose range ends at a wall is guarded along the axes
  where it ends (``inside_x(...)``: a guard on a subset of the axes); the
  rows on extended boundary cells, which write the natural data of the
  result, are statements outside the domain (`Regions at walls`_).
- The TRiSK operators :cpp:class:`declib::TriskR`,
  :cpp:class:`declib::TriskW`, :cpp:class:`declib::TriskPhi`,
  :cpp:class:`declib::KineticEnergy` and :cpp:class:`declib::MassFlux`, on
  rectilinear and mapped grids with either mapping, periodic or with walls:
  the rows of their host-assembled matrices (`Matrix rows`_), the
  kinetic energy as :math:`\tfrac12 \mathrm{Phi}(s\,u\,\star u)` with
  the star's rows inlined at each edge, the mass flux as
  :math:`h_e \star u` with the edge depth :math:`h_e` as the rows of
  :math:`\mathrm{Phi}^T (h / |c|)`. Both are graphs of the star and nodes
  for Phi's rows, inlined by ``ir::lower_subgraph``; the schemes that sum
  energies of mapped velocities (``Hollingsworth``, ``Custom``) are sums of
  such graphs. W's slot columns on open faces are rows that read the
  natural data of the flux.
- :cpp:class:`declib::TriskQ` (and ``TriskQ::node()``, with the velocity as
  an input) and :cpp:class:`declib::MassFluxRatio` (and
  ``MassFluxRatio::node()``, both parts), on the same grids. Q's
  coefficients are W's rows split by the kind of each entry (the row's
  edge value, the column's, their mean, or the boundary datum of a wall
  edge), so ``Q(q) F`` is a sum of matrix rows of ``F`` times shifted edge
  values. The edge values are computed in the kernel: centered, APVM
  (:math:`C q - (c/s)(v\,\partial_b q + w\,\partial_e q)`, a select on
  :math:`s > 0`) or WENO (the six pencil points as matrix rows; the upwind
  side, the WENO5-to-WENO3-to-centered fallback where the pencil runs out
  and the centered value where the velocity vanishes are selects on the
  sign of :math:`v` and on flags of the pencil rows). The ratio
  :math:`r = \hat h_e / h_e` reads the edge depth as the rows of
  :math:`\mathrm{Phi}^T (h/|c|)` and the line of cells as six rows on each
  side, the side chosen by the incidence and the sign of the flux. The
  pencil and line rows come from the operators' own index lists
  (``MatrixStencil::create_local``: columns already in the ghosted local
  layout; a column beyond a wall reads natural data). The ``LoopMean`` wall
  rule is one reduction per wall loop, the mean of the edge values along
  it, and Q's slot columns on open faces read the natural data of the flux.
  Q runs as two nodes, the edge values and the flux with those edge values
  (`Operators run by their statements`_). The closure nodes of
  :cpp:class:`declib::TriskWallClosure` and
  :cpp:class:`declib::TriskOpenBoundary` are statements on the outside cells
  (`Forms on the boundary`_).
- :cpp:class:`declib::DensityWeightedVelocity`: with the face density of
  order 2 :math:`F\,(i_E 1) / (i_E \rho)`, the statements of the centered
  interior product and :math:`i_E 1` as a coefficient; with order 4
  :math:`(F - C) / \bar\rho` with the windows of cells along the normal and
  the differences along the other axes as tables (at walls one table with
  and one without exterior values, picked by the exterior flags). The
  exterior values of the result are statements that read the cells beside
  a face (`Exterior values`_).
- The fiber terms of :cpp:class:`declib::LieDerivative` and their
  derivatives in the vector field: the components of the velocity gradient
  as matrix rows, contracted in each cell.
- The transposes of the operators above (their rows in gather form), with
  their data parts at walls, and the local derivative nodes of derivative
  graphs (the tangent or adjoint of the node's statements), see
  `Derivatives`_.
- The sums with data of derivative graphs and their derivatives (the data
  parts of terms summed on the cells outside the domain), and the
  essential-boundary projection (``boundary_projection()``, a diagonal mask
  that ``with_essential_values()`` and ``constrained_residual()`` build on),
  see `Regions at walls`_.

- :cpp:class:`declib::InteriorProduct` with an
  :cpp:class:`declib::ExtrusionScheme`, its Jacobians, second derivatives and
  frozen extrusion node: every reconstruction (centered, upwind, the WENO
  family, TENO, the adaptive-order schemes, the TVD limiters, MP5, PPM, the
  MP clip and THINC-BVD, blocks), upwind switch and epsilon, the face
  bounds (:cpp:enum:`declib::FaceBound`), mixing ratios
  (:cpp:struct:`declib::MixingRatio`) and reference states
  (:cpp:struct:`declib::ReferenceState`), at walls and on curvilinear grids;
  see `Extrusions`_.

- A form scaled by a scalar of forms (``ScalarExpr * Expr``): pairs, inner
  products (the mass lowered inline), integrals, sums, maxima and minima of
  the coefficients and the numbers of a :cpp:class:`declib::GlobalSpace`,
  with the scalar arithmetic on them, see `Scalings by reductions`_.

- The operators on boundary spaces: :cpp:class:`declib::Trace`, d, the
  diagonal star and :cpp:class:`declib::BoundaryMean`, sums and value-wise
  maps of forms on the boundary, and the nodes that move natural data
  between a form and its boundary space, see `Forms on the boundary`_.

Everything else is opaque, and so is every node whose value is on a global
space.

Tables
------

Coefficients that vary along one axis only (the per-axis factors of the
high-order stars, with their wall closures; the quadrature weights and
coordinates of nonuniform axes) are *tables* (``ir::Table``) rather than
coefficient fields: ``width`` values for each global element index along
the table's axis, wrapped on a periodic axis and zero beyond the ends
elsewhere. ``T0[2](p+x)`` reads entry 2 of table ``T0`` at the point's
index along its axis plus one. Tables are constants: their derivatives are
zero, and shifting an expression (``ir::shifted``, gather-form adjoints,
inlining) shifts their index too. Generated kernels (kernel interface
version 7) read them from ``DeclibArgs::tables``, copied once to the memory
of the default execution space when the program is compiled.

A *matrix table* (``Program::add_matrix()``) holds rows of coefficients
that do not depend on the point: the smoothness indicator matrices and the
limited slopes of the block reconstructions. The loop node reads it:
``Program::pack()`` makes one node of a list of values (a ``Pack``, not a
scalar itself), and ``Program::dot(T, r, pack)`` is
:math:`\sum_q T_{rq} v_q` (a ``Dot``). A generated kernel writes the pack
as a local array and the dot as a loop over the table's row
(``declib_dot``, emitted only in programs with matrix tables), so the 35
coefficients of a block in 3D and their indicator are a few dozen nodes and
loops rather than thousands of products. A dot folds where it can: over constants it is
a constant, over a single value that is not a constant ``w x + c``, so
that the unit-seed tangents of the gather-form adjoints and of assembly
fold to the table's coefficients. Its tangent is the dot of the tangents;
shifting shifts the packed values. Matrix tables travel like the others
(``DeclibArgs::tables``, ``count`` rows of ``width``): the kernel interface
is unchanged.

Matrix rows
-----------

Operators that are assembled on the host from weights computed cell by
cell (the TRiSK operators) lower through ``ir::MatrixStencil``: each row of
the matrix is matched to its stratum, component and element, each column to
the nearest copy in the ghosted local layout (so periodic columns are
unwrapped), and the entries become the terms
:math:`y[s, c](p) = \sum_t w_t(p)\, x[s_t, c_t](p + o_t)`, one row per
stratum and component with the union of the terms of every rank. A weight
that is the same on every row of its stratum (on every rank) is a
constant, so a uniform periodic grid gets the same code as a hand-written
stencil; the others are read from coefficient fields (ghosted local vectors
on a DMStag with one component per such term, at most eight per field),
whose ghost values the gather-form adjoints read. Terms with a nonzero
offset are guarded, as their column may lie beyond a wall. A matrix whose
column lies beyond the ghost layers of its row is not lowered.

Entries whose column is a cell outside the domain (the wall columns of the
sparse Galerkin stars of order 4 and 6 from dual forms, which read natural
boundary data) come with the matrix as a list of global row indices and
local columns, computed by any rank (``MatrixStencil::OutsideEntry``):
each is sent to the rank that owns its row, its column's offset taken
there (unwrapped along periodic axes). Their terms are marked as reading
data (``Term::data``) and are read unguarded, so beyond a wall they read
what the form stores there.

Operators that store their stencils as lists of local indices (the pencils
of :cpp:class:`declib::TriskQ`'s WENO edge values, the lines of
:cpp:class:`declib::MassFluxRatio`) build the same rows with
``MatrixStencil::create_local``: the columns are positions in the ghosted
local layout of the column's DMStag, cells outside the domain included,
so no global matrix is assembled.

Scalings by reductions
----------------------

A scalar of forms (:cpp:class:`declib::ScalarExpr`) times a form is a node
whose inputs are the forms the scalar reads and the scaled form. Its
lowering turns each leaf of the scalar into a reduction and the arithmetic
of the scalar into operations on run-time scalars: a pair
:math:`\langle a, b\rangle` is the sum over the owned values of
:math:`s\,a\,b` with the pairing's sign :math:`s` of each stratum a
constant, an inner product the same with :math:`b` replaced by the mass's
statements, an integral a pair with a constant form, ``sum_of``,
``max_of`` and ``min_of`` the sum, maximum and minimum of the owned values,
and the numbers of a global space one scalar per entry. The step computes
them before its statements, which read them like any other run-time
scalar::

   program normalized, dimension 1
   ...
   steps
     node 2 (((<a, b> / sqrt((1.000000 (a, a) + 1.000000)))) *): t2 = statements of a0 a1 a0
       s0 = sum over the ranks of
         a1[v](p) * a0[v](p)   for p in owned(a0[v])
       s1 = sum over the ranks of
         a0[v](p) * a0[v](p) * c0[v](p)   for p in owned(a0[v])
       t2[v](p) = a0[v](p) * s0 / sqrt(1 + s1)   for p in owned
     node 5 (((g[1] * max(a))) *): t5 = statements of a2 q0 a0 a0
       s2 = component 0 of a2
       ...
       s6 = max over the ranks of
         a0[v](p)   for p in owned(a0[v])
       t5[v](p) = a0[v](p) * (s2 * s4 + s3 * s5) * s6   for p in owned

A generated program gets a reduce kernel per such step
(``declib_reduce_<step>``, a Kokkos parallel reduction per term), run before
the step's kernel or its group's, and an ``MPI_Allreduce``. A step whose
reductions read stored values joins the group of the steps before it; one that reduces a
value of that group starts a new one, since the value has to exist first. A program has a generated matrix in an argument
only if no reduction depends on that argument (a value scaled by a
reduction of it is not a fixed stencil); the other reductions are numbers
to the matrix, reduced again at every fill (`Generated assembly`_).

The derivatives follow the reductions. The tangent of a sum is the sum of
the tangents of its terms, a new reduction that the tangent statements read
through the derivative of each scalar. The adjoint of a scalar :math:`r` is
:math:`\bar r = \sum_p w(p)\, \partial e/\partial r(p)` over the node's
statements :math:`e` and the covector :math:`w`, a reduction, and the
adjoint statements add :math:`\bar r` times the gather form of the terms'
derivatives. The derivative of a maximum or a minimum in the form it reads
is a point covector, not a stencil, and stays the node's own, as do the
derivatives of a node whose scaled form is also read by its scalar.

Extrusions
----------

The extrusion interior product reconstructs the form at each face from the
cells upwind of it, with weights that depend on the values. Its lowering
does not restate the schemes: the reconstructions of the kernel
(``src/stag/interior.cpp``) are templates in their number type, the same
code that the dual-number Jacobians instantiate, and the lowering
instantiates them once more with a number whose operations build the
scalar DAG (``LNum``), at a symbolic cell. Constants fold as they are
built, so the program performs the kernel's operations on the values and
none on the constants. Each face value is the kernel's
:math:`t \sum_r c_r a_r`, the coefficients :math:`c_r` from the
velocities interpolated to the face (``plan_layout``, the products of the
velocity and form stencils) and the reconstructions :math:`a_r` of the
form's densities :math:`v = A / |c|` on either side.

The comparisons of the schemes (the upwind side, TENO's cutoff, a zero
smoothness indicator) are selects. The limiters build their face values as
linear forms over the cells, chosen by comparisons (minmod, median, the MP
interval, the PPM extremum test, the BVD choice of the smaller total
variation); with the lowering's number type each choice selects every
weight of the form and its value (``lf_select``), and ``minmod`` of three
or four arguments is a chain of two-argument ones, which picks the same
argument. MP5 without a face bound needs its value only: it is written with
minima and maxima (``lower_mp_value``), whose operands are all computed, so
the loop has no branches in the limiter and vectorizes, and it reads
:math:`\operatorname{minmod}(x_i) = \max(0, \min x_i) + \min(0, \max x_i)`.
A step of MP5 on discontinuous data takes about half as long as one of
WENO5 this way, and a fifth of what it took with weights. A select's derivative is the select of
the derivatives of its branches, the derivative of the branch that is
taken: these derivatives are piecewise (``Linearization::Piecewise``), as
the kernel's own. The tanh and algebraic switches blend the two sides
smoothly and need no select.

The positivity bound blends each target's face value toward its upwind
cell (``positive_theta``, ``blend_upwind``) and clips the product
correction of velocity orders 4 and 6 into the bound: the clips are
selects, and a value within round-off of a bound is that bound, as in the
kernel. The bounds of 0-forms (``FaceBound::Monotone`` and ``SmoothExtrema``)
do the same with an interval of either sign (``face_interval``), whose
widening at smooth extrema (``face_widening``) is made of minima, maxima and
positive parts of the slopes of four edges. With a mixing ratio the carrier is a coefficient field of the
step (held data, not differentiated): its face value is bounded like the
form's would be, the ratio interval of the ``RatioBounds`` reads the
ratios of the cells that hold carrier, the face ratio is clipped into it,
and the product correction of the carrier and of the ratio is clipped as
the block kernel does. The cells without carrier, and a face
without carrier, are branches too. The carrier's domain-mean epsilon is a
second reduction. The neighbours off the pencil that
``RatioNeighbourhood::Star`` and ``Block`` add are further minima and
maxima of selects over the cells beside the face's two. With the volume
form as the carrier (``MixingRatio::volume()``) no carrier is read: its
densities and face value are the constant 1, which folds away. On a mapped
geometry the volume form and the geometric carrier
(``ExtrusionOptions::geometric_carrier``) of a flux velocity have the
statements of a rectilinear grid, with the physical cell measures as the
coefficient field. The other mapped extrusions take the velocity's
components through the inverse Jacobian at the face and, with
physical indicators, scale the floor of the epsilon with the physical
measures, all coefficient fields.

With a reference state the kernel reconstructs the deviation, the form less
the reference (or less the reference's ratio times the carrier), whose
statements read the reference and its carrier as coefficient fields (held
data). The reference's face values are computed in the statements too, the
centered reconstruction of the reference over that of its carrier or of
the unit density, or read from the supplied face values, so that they
follow every change of the reference (the node caches them per state). A
single-pass kernel adds them to the face values, or bounds the total with
them (the offset bound, ``bound_positive_ref``; the ratio reference's clip
from the balanced base); otherwise a second pass adds the reference's own
transport, or the face values times the transport of the carrier or of the
unit density (``InteriorKernel::lower_passes``), all in one statement per
face.

The domain-mean epsilon of the WENO weights, :math:`\varepsilon\, \overline{(v_q
- v_p)^2}` over neighbouring pairs of cells, is a reduction (see `Scalings by
reductions`_): a sum over the owned cells of each direction, divided by the
global number of pairs, that the step computes before its statements and
that its tangent and adjoint follow, so the chain rule through the epsilon
is part of the derivative statements. A fixed epsilon is a constant.

Generated kernels emit a select as a branch, ``if (c >= 0) { ... } else {
... }``, each value computed in the innermost branch that all its uses share,
so a value that both sides read is computed once before the branch and a
value of one side only when that side is taken.

The gather form of an extrusion's adjoint recomputes the forward expression
at every point that reads a value, and reads up to twice the forward reach:
with WENO-Z5 and sixth-order velocities five cells, one more than the ghost
layers hold. Two things keep it small. The velocity samples, the face values
and the limiters' values at the targets of a product correction are
temporaries of the step (``Step::locals``), so a target that several faces
share is one expression, buffered or not (see `Generated kernels`_), and the adjoint
gathers through them level by level (``LocalDerivative::lower()``): the
covector is gathered onto the faces' temporaries, those onto the targets',
those onto the cells. And where the reads still go beyond the ghost layers
(``ir::reads_fit()``), or an expression passes ``ir::max_derivative_nodes``
(150,000 operations), the step stores its partial derivatives first
(``Step::stored``), whose ghost exchange replaces the longer reach. Stored
partials have a wider limit (``ir::max_stored_nodes``), because the operators
whose own statements they are have no other kernel.

Block stencils (``ExtrusionStencil::Block``, ``Directional`` and
``Sector``) lower on periodic axes, where the shifts of their blocks are
constants (zero, and :math:`\pm L` for the one-sided candidates): the
coefficients :math:`c = M v` of each candidate are dots of the
least-squares map's rows over the pack of the block's densities, the
indicators :math:`c^T H c` dots of the indicator matrix over the pack of
the coefficients, the multi-resolution and directional weights (Jiang and
Shu, Z and TENO rules; the TENO cutoff, including the smoothest candidate
that is never cut, as selects) expressions of those, and the face value
and its derivatives along the product axes the functionals of the face
applied to the coefficients. Their tangents and generated Jacobian
assembly compile. The adjoints of nonlinear block weights store their
partials first (``BilinearOperator::stores_adjoint_partials()``, see
`Derivatives`_): the gather form recomputing them would recompute the
blocks of every face that reads a cell, megabytes of code (2D WENO-Z5
blocks: 7.5 MB, thirteen minutes to compile); stored, the adjoint compiles
in a few seconds.

The limiters on blocks lower too. Barth and Jespersen's limited linear
block (``Reconstruction::Limited`` on ``Block``) takes its least-squares
slopes from a matrix table over the pack of the differences
:math:`v_q - v_C` (every cell of the block takes part on periodic axes, so
the weights are constants) and its limiter :math:`\phi` as the minimum
over the vertices of selections; its gather-form adjoint is small and
compiles. The face bound blends the face value toward the sign-upwind
density and clips the product correction (``block_limit()``), with an
offset reference toward the upwind deviation carried to the face. A
mixing ratio reconstructs the carrier on the same blocks; the
cancellation guard of the face ratio (the face takes the upwind ratio when
:math:`\sum_m |\lambda_m v_m|` of the carrier's weights exceeds
:math:`10^6` times its face value) is a selection over the per-cell weights
of the carrier's reconstruction, which the lowering forms from the
functionals of the face applied to the least-squares maps. A ratio
reference clips from the balanced base, as on pencils.

The frozen extrusion node :math:`E(s, \omega; w, \beta; \rho)` of
:cpp:func:`declib::InteriorProduct::frozen_extrusion` (the Picard
linearizations of the interior product, which ``frozen_apply()`` of
``linearization()`` and ``approximate_jacobian_left()`` lowers to, and the
limited derivatives) lowers as the same statements with the four roles of
the inputs apart: the upwind side and the smooth switch read :math:`s`,
the velocity samples that multiply the flux :math:`w`, the reconstruction
weights (and the domain-mean epsilon, a reduction) :math:`\omega`, and the
weights are dotted with the cells of :math:`\beta`. The limiters'
coefficients come from :math:`s`, :math:`\omega` and the carrier
:math:`\rho` and multiply the values of :math:`w` and :math:`\beta`: the
face bound's blend and clip on pencils and blocks (the clip reads the
correction of the side velocities and the face values of :math:`\omega`),
a mixing ratio's weights, ratio interval and clips with the carrier as the
node's fifth input.

The interior product, its Jacobians, the frozen extrusion node, its two
transposes and all their first and second derivatives come from one
expression (``src/operators/extrusion_statements.hpp``),

.. math::

   \Psi(y, w, \beta; s, \omega, \rho) = \langle y, E(s, \omega; w, \beta; \rho) \rangle :

each is the gradient of :math:`\Psi`, or of a derivative of :math:`\Psi`
along given directions, in one of the slots, written by the general rules
of `Derivatives`_. ``InteriorProduct::statements()`` says whether the
product has this expression; its operators then run their own compiled
statements (see `Operators run by their statements`_).

Operators whose action is a graph of other nodes lower as that graph
inlined into one step (``ir::lower_subgraph()``): every node of the graph
writes a temporary field (``u0``, ``u1``, ... in printed programs, no step
writes them), the graph's parameters become coefficient fields of the
forms they hold, and the output's statements are written with the reads
of the temporaries replaced by the statements that compute them, moved to
the offsets they are read at (``ir::inline_values()``, which the generated
assembly uses too); the nodes' reductions come along with their terms
inlined. The step is refused when a node of the graph is opaque or writes
data, or when the inlined reads go beyond the ghost layers. A single step
is what the tangents and gather-form adjoints of ``LocalDerivative``
differentiate, so the derivatives of such a node compile like any other.
A derivative of a ``StencilOperator``, a block of the Jacobian of a
composed operator and ``as_linear()`` are nodes of this kind in another
graph, with the forms of the point as parameters. On a grid with walls a
parameter that the graph reads by reference keeps its natural data and
exterior values, which may come and go between evaluations.
``LieDerivative`` lowers so on periodic grids: its graph
:math:`d\, i_X \alpha + i_X\, d\alpha` with the fiber terms (the velocity
gradient's rows as constants or coefficients, ``ir::MatrixStencil``, or its
matrix where a row has more than 128 weights, on curved grids in 3D with
walls: a kernel of megabytes that takes hours to compile; the
adjoint fiber term as the transpose in the velocity of the frozen
extrusion), without a density or the reference of a :math:`k`-form,
:math:`k < n` (forms that ``apply()`` refreshes). Each face value of
:math:`d\, i_X \alpha` is computed for both cells it bounds (buffering,
step 6). Linear composites (products, sums, scalings, pairing adjoints
and the frozen interior products of ``lie_derivative()``) lower by the
same route: ``LinearOperator::lower()`` expands an operator that
``frozen_apply()`` knows how to expand (``detail::Lowerable``) in *leaf
mode*, where the operators it cannot expand stay nodes of themselves and
the forms it holds become parameters, so ``SkewLieDerivative``
:math:`\tfrac12 (A - M^{-1} A^\dagger M)` is one step too. The transposes
inside it and inside the adjoint fiber term read the gather adjoints of
the extrusion, twice as far as the extrusion: they need twice its ghost
layers.

At walls (uniform primal cells, forms hosted on the primal complex) the
pencil schemes lower too. What the kernel does at a face depends on where
the face lies along a wall axis only through a few facts: along the
pencil's axis which slots lie beyond the wall (they hold exterior values,
inflow data, and the reconstruction falls back to the candidates it can
use), along the other axes whether the product correction of fourth or
sixth order applies there. The faces along each wall axis fall into
classes of equal facts, class 0 that of the faces away from the walls, and
a table along the axis holds each face's class. The statement of a face is
a chain of selects on those tables, each branch the kernel's own code run
at a representative face of its classes (the reconstructions see the
slots' validity as constants), so a generated kernel tests the interior
class first and computes one branch. The velocity samples do not split
the classes: along each wall axis a table gives the weights of the stencil
that the kernel uses at each target index (the highest order whose points
are full cells), and with exterior values the configured order with each
point read inside and outside (tables of the full and of the cut cells of
the vector field). Which of the two the kernel samples depends on whether
the vector field has exterior values, which a program reads as an
*exterior flag* (``Program::exterior_flag()``): a run-time scalar that
launches set from their inputs, a constant where the field's kind decides
it. The domain-mean epsilon counts the pairs of full cells (a table of
them along the wall axis). The kernels differentiate a form's exterior
values only where it has them (the exterior layout), so the lowering
multiplies the exterior reads of the form by its flag: a direction's
exterior values enter the tangent only then, and the adjoint writes the
covector's exterior part only then. That part is in gather form at the
cells beyond the walls and in the boundary planes
(``Region::Kind::ExteriorBoundary``), each term guarded to the forward
points the rank owns (``guard_owned``), and the copies of each cell are
summed over the ranks afterwards (``fold_exterior``), as the kernel's
transposes do with their scattered terms.

Irregular grids and forms hosted on the dual complex, whose cells the walls
cut, have more such facts: a cut cell's weights, a cell of other width and
the measures that go with them. The classes then keep every distinct set of
them apart (faces of equal facts share one), and the kernel's code
runs at each representative face on a grid made of its facts
(``InteriorKernel::wall_axes()``). The product corrections multiply the
branches: along each axis the targets of a face have classes of their own, so
the values at the targets are temporaries whose statements branch on the
target's class only, which keeps a 3D wall face at tens of thousands of
operations instead of hundreds of thousands.

A branch away from the walls reads as far as the scheme, one at a wall only
what is there. ``reads_fit()`` sees the union, which can pass the ghost
layers where no branch does at a rank's edge; the statements are then marked
(``ir::clamped_at_walls()``, a guard ``guard_clamped`` without a condition):
the loads below it clamp their index to the local array, and the value of a
clamped load is never used.

Block, directional and sector stencils fit a polynomial of total degree
:math:`2L` to the :math:`(2L + 1)^n` cells of a block, and every shift of the
block at a wall has a fit of its own: as rows of weights over the block these
would be tables of hundreds of numbers per class, and the classes multiply
over the axes. The least-squares fit factors, though. In polynomials
orthonormal over the :math:`2L + 1` cells of each axis (``AxisFit``) the
coefficient of a product is the sum over the block of the densities times the
polynomials along the axes, so the sums go one axis after the other:

.. math::

   S_i(j) = \sum_{q} P^{s(j_x)}_i(q)\, v(j + (s - L + q) e_x), \qquad
   u_{ik} = \sum_{r} P^{s_y}_k(r)\, S_i(j_C + (s_y - L + r) e_y) ,

for a face normal to :math:`y`. The sums along the axes other than the
reconstruction's are temporaries on the cells of the form, whose statements
branch on the shift :math:`s` of one axis only; the last sum is in the face's
statement, where the shift is a constant of its class. The cell of the block
that the polynomial must match exactly adds
:math:`\varphi(C)\,(v_C - u(C)) / |\varphi(C)|^2`, with :math:`\varphi(C)` the
products at that cell, and tables along the axes take the coefficients to
monomials, on which the smoothness indicators are quadratic forms. The exterior
values upstream of a wall have sums too, kept on the cells inside the domain
that lie a ghost width further in.

Regions at walls
----------------

A form on a space with cells outside the domain (forms hosted on the dual
complex at walls) carries *natural boundary data* there, in its ghosted local
vector: d on such a form reads them. The transpose of such an operator has
a data part (:cpp:func:`declib::LinearOperator::has_data_transpose`): the
sums of the covector onto the cells outside the domain, which adjoint dot
tests and adjoint graphs pair with the data of the argument. Its lowering
writes them with a second set of statements, over the region *outside the
domain*: the same gather-form rows, every term guarded by the point of the
covector it reads, which must be in the domain::

   program transpose, dimension 1
   fields
     a0: argument 0, straight 1-form on the dual complex "w", strata v, outside the domain: data
     t1: value of node 1, straight 0-form on the dual complex, strata x, outside the domain: data
   steps
     node 1 (d0^T): t1 = statements of a0
       t1[x](p) = a0[v](p) - a0[v](p+x)   for p in owned
       t1[x](p) = inside(a0[v](p+x), -a0[v](p+x)) + inside(a0[v](p), a0[v](p))   for p outside the domain
   outputs t1

A field whose step writes such statements reads its data beyond the walls
(``outside the domain: data``). A step of the same group reads them from the
statements that write them (`Groups`_). A rank writes the outside cells
next to its own cells (``ir::outside_box``) with their full sums (the
gather form needs no fold across ranks, unlike the node-by-node scatter),
the copies on other ranks and periodic images then get these values
(``stag::detail::share_outside()``, which communicates the cells outside
the domain only), and the output form is marked as carrying data. That holds while each term reaches its forward
point along one axis: beyond a wall along that axis the point is in the
domain only if the cell's other coordinates are, so the reads stay in the
ghost layers. The wall columns of a tensor-product basis (the MGD stars)
reach along two axes, and from a cell outside the domain at the far side
of the ghosted box such a read leaves the ghost layers. Then the terms
are gathered over the forward points the rank owns (guards of ownership,
as for `Exterior values`_ at the boundary) and the copies of each outside
cell are summed over the ranks after the step (``ir::DataWrite::fold``,
``stag::detail::fold_outside()``), for the transposes of linear nodes and
the adjoints of the derivative nodes alike.

A step may also write natural data itself (the cup products do, on the cells
outside the domain next to a wall). Its adjoint reads the covector's data
part, and gathers it: a value of the input at :math:`p` collects the terms
of the outside statements at the points :math:`p - o` beyond a wall, each
under a guard that the point is outside the domain (``guard_outside``, the
opposite of the usual one), next to the terms of the owned statements
inside. A point beyond a wall has a copy on every rank whose ghosted box
holds it. A sum on the cells outside the domain that is folded over the ranks
counts each such point on one of them, the owner of the nearest cell of the
domain. The transposes of operators that write natural data (cup products, the
TRiSK products and their closures) are lowered through the adjoint node of the
operator in this way (``detail::lower_data_transpose()``). The corner cells that
``Form::set_boundary_values()`` derives from the faces are reads of the faces,
so in the transpose the faces also collect the covector's corner cells
(``detail::corner_covector()``): two cells away, which takes two ghost layers.

The sums with data of derivative graphs lower the
same way: their owned statements are the sums, their outside statements
the sums of the terms that carry data (values whose steps write data parts,
constant parameters with natural data, arguments and parameters the caller
can change, opaque values), kept only when one of those terms carries
natural data, and their exterior statements the sums of the exterior values
(`Exterior values`_). Matrices hold owned values only: the data parts and
exterior values of the argument and of the result are not part of a matrix.

Natural data that one node computes from the values of its inputs and
another one reads (``NaryOperator::injects_data()``: a closure at a wall,
then :math:`d`) are different, since the result depends on the argument's own
values through them. The generated assembly therefore reads them from the
statements that write them (``MemberData::join()``, as fused kernels do)
before it inlines the owned statements, and cuts reads that then go beyond the
ghost layers off at the ghosted box: they hold next to a wall, on the rank
there. A product of the two nodes' matrices
leaves them out, so a block with such a path (``data_paths()`` in
``src/operators/composed.cpp``) takes the generated assembly also with
node-by-node evaluation, and the probe of its action where that has no
statements; a product of two operators written with ``*`` is probed too
(``detail::InjectsData``).

One value joins the two: the exterior values of :math:`d\alpha` beside a
wall are differences with :math:`\alpha`'s own values on the cells in the
boundary (``WallDerivative`` in ``src/operators/derived.cpp``), and
:math:`i_X` reads them. Applied one after the other the maps carry that
dependence as data, but the product of their matrices leaves it out, so
such a product adds the missing matrix (``detail::exterior_product()``).
It is assembled from the statements of :math:`i_X` with those exterior
values inlined (``ir::GeneratedJacobian::build()`` with ``exterior``).

Cup products write the natural data of their result at walls, the rows of
the extended boundary cells, as the faces of a boundary form rather than
as gathered sums. Their outside statements carry two guards, one along
the axes where the cell lies in the domain and one along the normal axis,
one cell inward. The output field records how its data part ends
(``ir::DataWrite``): with faces, the ghost copies and corners are completed as
``Form::set_boundary_values()`` does; when the operator writes data only
if an argument carries some (the cup of a twisted form with natural data)
and none does, the data part is cleared, as in the kernel.

In generated kernels (kernel interface version 6 and later) the output of a step
with outside statements also carries the ghosted local vector of the form
(``DeclibOut::data`` with its ghosted box). The outside statements loop
over their box (the ghosted box where the copies are summed), skip the cells in the
domain (on host backends row by row, so that only the ends of a row
inside the domain along the other axes are visited), and evaluate with
every read clamped to the ghosted box and both walls checked in the
guards. A step whose data live on the first layer beyond the walls alone
says so (``DataWrite::layers``), and one that sums the copies of its cells
but whose reads fit only from the rank's own cells writes the copies next
to those cells only (``DataWrite::owned``; the others get the value of
their owner).

Chains of kernels
-----------------

A step computes its value from its inputs alone, at points within the
ghost layers. An operator that is a product of sparse factors, or a fixed
number of sweeps of an iteration, needs its intermediate values on the
neighbours, so it cannot be one step. Such an operator returns a composed
operator of its own (``LinearOperator::kernel_chain()``,
also for its transpose): a graph whose nodes are the factors, each with
its statements, with a ghost exchange between them. A compiled graph runs
the chain in place of the node when every step of it has a kernel;
``explain()`` prints ``a chain of N steps with kernels``. The node does
not fuse with its neighbours, node-by-node evaluation and assembly use the
operator's own matrices, and derivative graphs run the chain of the
transpose.

On host backends in 3D with walls the matrices are faster than the chain,
1.2 to 2.6 times for the collocation stars on 32\ :sup:`3` and 64\ :sup:`3`
cells, where much of the grid lies in the closure rows. There the compiled
graph applies the matrices, and ``explain()`` says so. The PETSc option ``-declib_chains
always`` (or ``never``) replaces this rule, ``auto``.

The collocation stars are chains (``src/operators/collocation_chain.cpp``):
with the metric on the primal side the Mass star is :math:`G` (edge
integrals to point values along each axis the cell spans), the metric
:math:`H T` at the points, and :math:`G^T`; the cross-paired star is
:math:`G`, :math:`T` and one node per sweep of the Chebyshev iteration
for :math:`\tilde S_b^{-1}`, as a three-term recurrence. The dual side
and the transposes are the matching chains, and the cross pairing is
:math:`H G` followed by the :math:`\tilde S_b^T`. The values at the
points of the construction are forms of the dual space: a point is the
cell of its stratum it sits at, and a point on a wall the cell one layer
beyond the wall, where the form keeps its natural data. The
one-dimensional factors are tables, and the metric is a form that the
program holds, or a constant where it is the same everywhere.

The closure rows at a wall are wider than the ghost layers. Along an axis
with walls each weight is therefore a masked product,
``select(-(w * w) >= 0, 0, w * v)``: no term is computed, and nothing
read, where the weight is zero. Its reads carry a guard of the rank's
ghosted box (``guard_ghosted``), which tells the lowering that they are cut
off there. The operator checks on every rank that the rows it computes do
fit (``fits()``); with too few cells next to a wall on some rank there is
no chain, and the matrices run.

Exterior values
---------------

A form may also carry *exterior values* (:cpp:func:`declib::Form::set_exterior_values`):
data for the cells beyond the walls and on the cells in a boundary plane,
kept beside the ghosted local vector, which the interior products read as
inflow data. They are a part of every field: a read of them prints as
``ext a0[x](p)`` (``ir::Access::exterior``, ``Program::read_exterior()``),
and statements on ``Region::Kind::Exterior`` write those of a step's value
on every cell of the ghosted box, in most operators pointwise (every read
at offset 0, so no fold or exchange is needed)::

   node 2 (with_exterior_values): t2 = statements of a0 a1
     t2[x](p) = a0[x](p)   for p in owned
     t2[x](p) = a0[x](p)   for p outside the domain
     t2[x](p) = ext a1[x](p)   exterior values, for p in the ghosted box

Reads of the exterior values of a value whose step writes none fold to
zero (``ir::may_have_exterior_values()``: arguments, parameters, opaque
values and values written on the exterior may have some). A value keeps
its exterior values when one of the forms it reads them from has some, or
when they are nonzero without (``ir::exterior_write()``, the transpose of
the inflow condition); otherwise they are cleared, as the node-by-node
kernels leave a form without them. Generated kernels (interface version 8)
get the exterior values of every field they read them from in
``DeclibIn::e`` (zeros for a form without them) and write those of their
outputs into ``DeclibOut::ext``; a group of kernels ends at a value whose
exterior values a later step reads. A lowering whose result has exterior
values exactly when one of its inputs has says so
(``NodeBuilder::keep_exterior_with()``).

Such a statement may also read beside its point under a ``guard_ghosted``
guard, which cuts the read off at the ghosted box of the rank
(``Field::exterior_beside``): the velocity :math:`F / \bar\rho` divides the
flux through a face beyond the wall by the densities of the cells beside
it. In the outermost ghost cells between two ranks the box cuts off cells
that the rank next to it has, so the value of the rank that owns a cell
then goes to its copies (``stag::detail::share_exterior()``). Such values
are not inlined into the steps that read them. Their gather adjoint reads
the covector beside the point under the same guards, whose copies are
equal on every rank.

Derivatives carry them: a tangent reads those of the direction, and the
gather adjoint turns a read of the exterior values of its input at offset
0 into an exterior statement of the covector (and a pointwise statement on
the natural data into its data part; ``ir::adjoint_fits()``). The boundary
data nodes lower this way: ``with_exterior_values``,
``with_natural_values`` and ``with_boundary_values`` with constant data
(their natural data spread once into a form the program holds,
``Program::add_held_form()``, and written on the faces with the corners
derived), ``impose_inflow`` (a select on the inflow cells between the
value and its exterior values) and its Jacobian, the linear pieces of their
derivatives and their transposes
(``LinearOperator::lower_transpose()``). Still node by node: the SAT forcing of
:cpp:class:`declib::SkewLieDerivative`.

Forms on the boundary
---------------------

A form of a boundary space stores the values on the boundary cells and
nothing else. In the representation its field lies on the primal cells of
the domain of the same dimension, with the value of a boundary cell at the
cell itself and zero away from the walls (``ir::on_boundary()``,
``ir::grid_of()``; ``src/forms/boundary_grid.hpp``). The kernels and the
host evaluator read a form through ``detail::spread_boundary()`` into
such a field, once per state of the form, and store one with
``detail::gather_boundary()``. So the operators on the boundary are
ordinary statements and fuse with those of the domain:

- the trace is a copy, d on the boundary the rows of d on the domain between
  cells in the walls, the diagonal star a coefficient, the mean one
  reduction per component of the boundary;
- every statement of such a value is under selects on tables that are one at
  the walls (``Program::at_walls()``, which ``NodeBuilder::assign()`` adds):
  a value-wise map such as a quotient would not be zero, or finite, away
  from the walls;
- it has no data part and no exterior values: the builder drops the
  statements that would write one.

Natural data meet these fields one cell apart. The dual cell that stores the
data of a piece of the boundary lies outside the domain across a wall
normal to axis :math:`a`; the boundary cell is next to it, at offset
:math:`+1` from the low wall and :math:`0` from the high one.
``with_boundary_values`` writes the outside cells from those reads, and
``boundary_values`` of a dual-hosted form sums the pieces of each boundary cell
(one per wall it lies in) under guards that the read is outside.

The closures of :cpp:class:`declib::TriskWallClosure` and
:cpp:class:`declib::TriskOpenBoundary` write the data of listed sites, each a
polynomial of values near it (``src/operators/data_sites.cpp``). Their
statements hold on every cell outside the domain: the union, over the sites of all
ranks, of the products of reads by their offsets from the site, with the coefficients of
each product as a form's data part (zero at the sites without it). A
closure with a choice of branch is a select on the sum that picks it.

Three things stay outside. The matrices of operators to or from a boundary
space are assembled from the operators' own rows, boundary stars with
several entries per row multiply by their matrix, and the derivative of a
closure on its own (not in a graph) walks its sites.

Writing a lowering
------------------

An operator lowers by overriding the internal virtual
``lower(ir::NodeBuilder& b) const`` of :cpp:class:`declib::LinearOperator`,
:cpp:class:`declib::NonlinearOperator` or :cpp:class:`declib::NaryOperator`
(``src/ir/builder.hpp``) and
returning true. The builder gives the fields of the node's inputs
(``b.input(s)``) and output (``b.output()``) and the program, whose methods
build expressions (``read``, ``constant``, ``scalar``, ``add``,
``multiply``, ``function``, ...) and register coefficient fields
(``add_coefficient``, one field per vector). ``b.assign(stratum,
component, value)`` writes one statement; write one for every stratum and
component of the output. An operator that cannot lower in a configuration
returns false before it writes anything and stays opaque.
``ir::lower_stencil``, ``ir::lower_unary`` and ``ir::lower_binary`` lower
the stencil engine and the pointwise maps; use them where they fit. A
kernel whose formulas are templates in their number type (as the
dual-number Jacobians need) lowers by instantiating them with a number type
that builds the DAG, as the extrusion does (see `Extrusions`_); comparisons
then go through select helpers rather than ``?:``.

Write the expression in the order of operations of the operator's kernel:
the tests compare to round-off, and an order that differs only by
round-off is accepted, but the same order gives the same numbers.

Operators run by their statements
---------------------------------

An operator that lowers needs no kernel of its own: its statements are its
definition. A linear operator calls, from its overrides, the protected
members of :cpp:class:`declib::LinearOperator`

* ``apply_statements(x, y)`` for ``apply()``,
* ``apply_statements_transpose(y, x)`` for ``apply_transpose()``, the gather
  form of the statements (or those of the operator's own
  ``lower_transpose()``), with the data part on the cells outside the domain
  for an operator that reads natural boundary data,
* ``assemble_statements(type)`` for ``assemble()``.

They keep the program of the one operator (``ir::lower_operator()``, a
single step, nothing of a graph) and its generated kernels in
``detail::OwnStatements`` (``src/operators/own_statements.hpp``), built at
the first use. The first use of a kernel on a machine compiles it (a
fraction of a second to a second or two, once per operator, dimension and kind of boundary, not per grid
size); later ones find it in the kernel cache. Where kernels cannot be
built, the host evaluator runs the statements: the same values, some tens of
times slower. The matrix is always computed by the host evaluator: the
coefficients are fixed, so it is assembled once, and a kernel would cost
more than it saves.

A product of two forms has the same on :cpp:class:`declib::BilinearOperator`:
``apply_statements(a, b, c)``, ``apply_statements_transpose(s, a, b, w, x)``
for the transpose in argument :math:`s` at the other one, and
``assemble_statements(s, a, b, type)``. The derivatives are those that
compiled graphs use: the statements' tangent and the gather form of their
adjoint. The matrices follow the fixed argument, so a generated kernel fills
them. ``detail::with_fixed_argument()`` makes the partial applications
(``fix_left()``, ``fix_right()``) from the three.

An operator with more inputs, or with an intermediate value, is a small graph
of ``detail::StatementNode`` (``src/operators/statement_node.hpp``): a node
given by its input spaces, its range and a function that writes its
statements. Its values, tangents, adjoints and matrices are those of
``detail::OwnStatements``, and ``detail::graph_argument()`` turns the
derivative of the graph in one input at given values of the others into the
linear operator that ``fix_left()``, ``fix_right()`` and ``linearization()``
return. ``TriskQ`` is the edge values followed by the flux with them, so that
the reconstruction runs once per edge and the kernels buffer it; the kinetic
energy and the mass flux are graphs of the Hodge star and Phi's rows. The
operator's own ``lower()`` is ``ir::lower_subgraph()`` of the same graph.

The exterior derivatives, the diagonal and high-order Hodge stars, the cup
products (``Wedge``, ``AdjointCup``, ``WhitneyCup``) and the TRiSK operators
work this way. What stays around the statements is what they cannot say: the
argument checks, ``is_diagonal()``, the flags for boundary data, the
inverses. The high-order stars are tensor products, and their statements
hold the sums over the first axes in temporaries (``Step::locals``), which the
host kernels buffer: in 3D :math:`3(2r+1)` terms per value instead of
:math:`(2r+1)^3` for the reach :math:`r`, 5 to 50 times faster than the plain
sum on 24\ :sup:`3` cells at orders 4 and 6. The evaluation of composed operators is a separate choice
(``-declib_kernels``): node by node, a graph calls the operators, which run
one kernel each; compiled, the statements of several operators fuse.
Since the operator and the compiled graphs share the statements, the tests
compare them with something else: the incidence matrices of the topology for
d, measures and factors written out for the stars, products of cochains with
known values for the cups.

The user language
-----------------

:cpp:class:`declib::StencilOperator` is the stencil language offered to
users (see :doc:`../user-guide/products`). Its definition is the body of
an internal ``lower()``: a :cpp:class:`declib::Stencil` wraps the
``NodeBuilder``, ``read()`` is ``Program::read`` wrapped in a guard of the
read's own stratum and offset (skipped only for a vertex at offset zero,
always in the domain) or left unguarded for ``Beyond::NaturalData``,
``exterior()`` is ``Program::read_exterior``, ``coefficient()`` reads a
held form (``Program::add_held_form``), ``table()`` and ``combine()`` are
``Table`` and ``Dot`` nodes, the ``grid_`` functions are entries of
``Step::reductions``, and the strata left unassigned get zero statements.
``write_data()`` collects the values for each wall; at the end they become
one statement per stratum on the elements outside the domain
(``Region::Outside`` with ``DataWrite::faces``), the sum over the walls of the
value under a guard of the element one step back along the wall's axis, which
lies in the domain beyond that wall only.
The definition runs again on every lowering.

The operator keeps one graph of its own, a single node whose operator
forwards to it (a reference from the graph to the operator itself would be
a cycle). ``apply()`` evaluates that graph: through its kernels when it is
compiled (``detail::runs_compiled()`` reports whether the kernels were
built), else through ``ir::evaluate`` of its lowered program, so an
evaluation never comes back through the node's own ``apply()``. The
derivatives are the ``tangent_operator()`` and ``adjoint_operator()`` of
that graph in one argument (``Linearization::Piecewise``, which is the exact
rule where the statements are smooth), the second derivatives their
tangents and adjoints, and the assembly ``ir::GeneratedJacobian`` of the
graph, whose entries the host evaluator computes where nothing is compiled
(`Generated assembly`_). A derivative whose statements did not lower would come back to the
operator; a guard on the graphs being evaluated turns that into an error.
A reduction may read the scalars of those before it: the
tangent takes their tangents along in order, and the adjoint gathers the
scalars' covectors from the last to the first, each from the statements and
the terms of the later reductions that read it.
The structure (``is_linear_in``, ``is_affine``, ``depends_on``, piecewise
inputs, inputs whose data are read, inputs that the data of the result depend on, inputs that enter through reductions)
comes from a degree analysis of the statements, made once at
``create()`` on a throwaway graph.

Calls of point functions
------------------------

``Stencil::call()`` puts code that is not statements into them
(:cpp:class:`declib::PointFunction`). In the program a call is one
``Op::Call`` node (its arguments an ``Op::Pack``, its ``CallSpec`` the
function and a ``CallMode``) and one ``Op::Entry`` per value of it that is
used. The modes are what the derivatives need: ``Value``, ``Derivative``
(:math:`f'(x) v`), ``Jacobian``, ``Second`` (:math:`f''(x)[v, w]`) and
``Hessian`` (:math:`f''(x)[v, e_i]` for every input). The tangent of a
``Value`` is a ``Derivative`` and its adjoint multiplies by a ``Jacobian``;
the tangent and adjoint of a ``Derivative`` add ``Second`` and ``Hessian``.
A derivative of a ``Second`` or a ``Hessian`` throws, since the functions
give no third derivatives.

A generated kernel gets the functions as an array of ``DeclibFunction``
(a plain function pointer with its context), in one more entry behind the
tables of ``DeclibArgs``. The arguments of the kernels of all other
programs, and with them their cached code, are therefore the same as
without functions. ``ir::HostCalls`` (``src/ir/host_calls.hpp``) owns the
array. Its entry points catch what a function throws, write NaN and keep
the first message; ``check()`` after the launch throws it on every rank,
with an ``MPI_Allreduce`` that only programs with functions make. In the cost model
(`Groups`_) a call counts as 200 operations, so its values are stored
rather than computed twice.

A function that hands over its code (``PointFunction::code()``, made by
:cpp:class:`declib::KernelFunction`) is part of the kernel instead. The source then holds the
headers of ``include/declib/kernel`` (the function attribute, dual numbers,
``declib::kernel::call<mode>()``), those the function names, each once, and its type as
``Code<f>``; the kernel copies the object from ``DeclibFunction::object`` before its loops.
The texts come from the build (``cmake/embed_kernel_headers.cmake``), so that a changed header
changes the source and with it the key of the cached kernel; the fingerprint of the cache's index
holds them too. The code returns the number of an error. A kernel for the host then calls the
function at that point, which throws as above. A kernel for a device writes NaN, and the first
point that fails leaves its arguments in ``DeclibFunction::at``, with which ``check()`` calls the
function on the host for the message. Kernels for the host call code that iterates
(``PointCode::iterates``) through the pointer. Steps that call a function without code have no
kernel on a device.

Values beyond a wall read as zero. The generated code computes most of them
anyway and discards the result, since that costs less than a branch. A call
is an exception: zeros may be outside the function's domain of definition,
so the call is made only where one of its uses is inside the domain. The
host evaluator makes no such calls either.

The statements of a kernel normally run in one loop each. Statements of one
stratum that use values of the same call run in one loop together, so that
the function is called once per point, whatever the number of outputs (the
entries of a Jacobian block, the pressure and the temperature of one state).
Each output is a step of its own, though, and what reads one at several
points (a face mean) ends its group. In the order of the graph the step of
the next output would follow in another group and make the call again.
``ir::gather_calls`` (``src/ir/group.hpp``) therefore moves every step that
uses a call directly behind the first step that uses it, if the values it
reads are there, before the steps are grouped. Evaluation with group kernels
then visits the nodes in that order (``CompiledProgram::node_order``). For
the same reason the cost model stores a value whose call another step uses
too rather than giving it a rolling buffer, which would make the call for
that value alone.

``stencil_math::where_defined()`` is a select whose other branch is the
constant NaN. The analysis of the derivatives does not count such a select
as a branch.

Testing a lowering
------------------

``ir::evaluate`` (``src/ir/evaluate.hpp``) runs a program on the host: the
statements from the ghosted local vectors (with their data outside the
domain), opaque steps through their operators. It computes a node of the
DAG at up to eight points of a row at once, only at those that need it, and
all statements of a step together, so that they share what they have in
common. It checks that every read stays within the ghost layers. ``tests/test_ir.cpp`` compares
it with ``ComposedOperator::apply()`` for each lowering (see
:doc:`testing`), asserts how many steps stayed opaque so that a lowering
cannot silently fall back, and keeps the printed programs of two graphs as
golden files in ``tests/golden/ir/`` (rewrite them with
``DECLIB_UPDATE_GOLDEN=1`` after an intended change, and review the
difference).

Generated kernels
-----------------

``ir::emit`` (``src/ir/emit.hpp``) writes the kernels of a program, one
``declib_group_<g>`` per group of steps (see `Groups`_) with the reduce
kernels and the fill (``EmitPart::Evaluation``), or one ``void
declib_step_<s>(const void* args)`` per lowered step
(``EmitPart::Steps``), each as a *body* that
includes nothing and goes into a namespace. The body is wrapped twice: for
compilation at run time in an unnamed namespace, with ``extern "C"`` entry
points ``<kernel>_entry`` and ``declib_kernel_abi()`` that the loader
looks up; for linking ahead of time (see `Kernels linked ahead of time`_)
in a namespace named ``declib_linked_<hash>``, the hash of the body, with a
static initializer that registers the kernels. The interface between the library and the generated code
is plain data (``src/ir/kernel_abi.hpp``, versioned by
``declib_kernel_abi()``): per program field a pointer to its ghosted local
values and the ghosted extents; per output the owned layout (the
``OwnedLayout`` of ``include/declib/stag/detail/layout.hpp``, written
directly into the global vector); one box of owned cells per statement;
the run-time scalars; the global number of elements per axis (for the
guards at walls) and the tile of rows. Strides, slots and the order of entries per element
are constants of the source, extents and boxes are arguments, so one kernel
serves every grid size and every rank. A step gets a kernel when it is
lowered, its output lives on the grid, and its statements write every
stratum and component of the output; ``Emitted::reasons`` says why
otherwise.

The loops follow the backend the library was built with. A kernel for the
host is plain C++ that includes no Kokkos header, which keeps its first
compile short: it hands each loop to the library through a function pointer in
``DeclibArgs`` (``loop``, and ``reduce`` for the reductions), and the library
runs the loop's range of indices with ``Kokkos::parallel_for``, one part per
thread. The loops run over tiles of rows of the owned part (``row_tile`` rows
along the second axis times planes along the third, one row by default)
with a sequential inner loop at constant stride (a compile-time constant
when every element of the grid holds the same number of values; the extra
element at the high wall of the first axis written after the row), as the
stencil engine does; on devices the generated code includes Kokkos and launches an
``MDRangePolicy`` over cells itself. Every value of a statement is a ``const``
local computed in the order of the scalar DAG, so the kernel performs the
operations of the lowered expression, in that order, less the ones it can do
without (`Folding`_).

``ir::compile`` (``src/ir/compile.hpp``) hashes the source with the
compiler, flags and libraries (``ir::kernel_build()``, recorded by CMake in
``generated/ir/build_config.hpp``; ``DECLIB_KERNEL_CXX``,
``DECLIB_KERNEL_FLAGS`` and ``DECLIB_KERNEL_LIBS`` override them),
looks the shared object up in the process and then in the cache directory,
and otherwise compiles it on rank 0 (written under a temporary name and
renamed, so concurrent processes never load a partial file). Ranks that do
not see the file compile their own. The default flags of host kernels are ``-O3``, the instruction
set of the host that compiles (``-march=native``), and what lets their loops
vectorize (`Vector loops`_). The tests compile without the instruction set,
so that the kernels CI saves on one runner serve the others; set
``DECLIB_KERNEL_FLAGS`` to do the same where many kinds of machine share one
cache. Flags that contain ``native`` make the code
depend on the host: the key of a kernel then also carries the host's instruction set
(``KernelBuild::target``, a digest of the macros the compiler predefines with
those flags, or of ``/proc/cpuinfo`` when it does not say), so a kernel built
on one CPU is never loaded on another; ranks on different CPUs then build
their own. An object for the host depends on nothing but the C++ run-time
library; one for a device links the Kokkos
core library explicitly, so it loads into processes that opened the library
with ``RTLD_LOCAL`` (Python), and needs Kokkos built as a shared library. Any failure on any rank turns every step of
the program back to node-by-node evaluation, with the first failing rank's
message in ``explain()``. A compiled program keeps ghosted copies of the
coefficients given as global vectors and refreshes them when a
coefficient's PETSc state changes.

Writing the source takes longer than everything else once the kernels are in
the cache: three quarters of the time of a test that builds thousands of
graphs. So the cache has an index. ``ir::fingerprint``
(``src/ir/fingerprint.cpp``) hashes what the emitter reads, 128 bits of it:
the program (nodes, statements, tables, guards, schedules, names), the entries
per element, slots, ghost layers and periodic axes of the fields' grids, the
build of the kernels, and a digest of the files in ``src/ir/`` that CMake takes when it
builds the library (``cmake/emitter_digest.cmake``). The file
``index_<fingerprint>.txt`` beside the kernels names the cache key, the key among linked
kernels and the kernels' names, or says that the source is longer than
``-declib_kernels_max_source``. Where the entry and its kernels are there on
every rank, ``ir::compile`` loads them and writes no source; the groups
come from ``ir::outline``. Otherwise the source is written as before,
found in the cache by its own hash or compiled, and the entry added. A change of
``src/ir/`` therefore writes every source once more, and still finds the kernels
whose text did not change. The values of run-time scalars do not count, and the
extents of the grid only where tables along an axis depend on them (walls).

What the emitter or ``plan_groups()`` read has to be in the fingerprint, or
a program could get the kernels of another. The PETSc option
``-declib_kernels_index verify`` writes the source all the same and throws where it differs
from the one the index names; the weekly test run sets it. ``off`` does
without the index, as does collecting sources for linking
(`Kernels linked ahead of time`_), which needs the text.

A kernel of one operator compiles in 0.2 to 0.7 s on the host (d, the
diagonal stars, the cup products, the TRiSK operators and the simple
extrusions in 2D; about 1 s per component of the form for a high-order star
in 3D). Including Kokkos took it 1.2 to 2.2 s. The default ``-O3`` takes about
twice as long to compile as ``-O2``, and its 2D kernels run 1.3 to 2 times
faster. For a device, compiling with GCC uses a precompiled
``Kokkos_Core.hpp``, built once per compiler and flags in the cache directory
(``pch-<hash>/``; ``DECLIB_KERNEL_PCH=0`` turns it off, and a compiler that
cannot build it is remembered and not asked again).

``ComposedOperator`` compiles on the first evaluation (or ``explain()``),
after the graph is fixed, and runs ``CompiledProgram::run_group`` at the
last node of each group in place of the operators of its nodes; everything
else about the evaluation (pool, opaque nodes, outputs) is unchanged. The
storage of the pool is laid out so that every value a group writes or
reads lives until its kernel runs, the values its reductions read included
(they run with the kernel). Workspaces that keep the values of
every node for a linearization (the forward sweep of a Jacobian) run the
per-step kernels instead, which write every node. Those are a translation
unit of their own (cached, linked and collected like the first), compiled
by ``CompiledProgram::ensure_step_kernels()`` the first time such a
workspace evaluates, so that an operator that is only applied compiles
the group kernels alone; ``explain()`` says whether the node kernels have
been compiled (``node kernels: ...``).
``tests/test_kernels.cpp`` compares the two evaluations on every degree,
both complexes, both grid mappings, periodic, bounded and shifted grids in
1 to 3 dimensions, and checks provenance and the fallback (see
:doc:`testing`).

Kernels linked ahead of time
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before it looks at the cache, ``ir::compile`` looks the program up among
the kernels linked into the process: collected sources register theirs
with ``declib::register_linked_kernels`` (``declib/core/linked_kernels.hpp``)
when the program starts, under the hash of the body and with the interface
version, which must match. The body depends only on the program (slots,
offsets, the scalar DAG), not on the grid size, the rank or the build, so a
kernel collected from one run serves every run whose operators lower to the
same program; an operator that changed gets a new hash and compiles at run
time as before. Every rank must find the program, or none uses it.

With ``$DECLIB_KERNEL_COLLECT`` (or ``-declib_kernels_collect``) set to a
directory, rank 0 writes the linked form of every compiled program there
as ``declib_linked_<hash>.cpp``, before it tries to compile, so collection
works where no compiler is available. ``declib_add_kernels(<target>
<directory>...)`` (``cmake/DecLibKernels.cmake``, installed with the CMake
package) adds the collected files to an executable or a shared library;
``-DDECLIB_KERNELS=<directory>`` does it for the Python extension.
``explain()`` reports ``linked (declib_linked_<hash>)`` as the origin, and
``collected: <file>`` when it collected.

Groups
^^^^^^

``ir::plan_groups`` (``src/ir/group.hpp``) puts consecutive steps with
kernels into one group, which runs as one kernel. Inside a group, a value
that only later members read is *inlined*: the reader recomputes it at
every offset it reads it at (``Body::value(ref, shift)`` in
``src/ir/emit.cpp`` memoizes per shifted value, so a value read twice at
the same offset is computed once), and nothing is written. A value that
an output or a step outside the group reads is written by the group's
kernel. The node-by-node evaluation reads an intermediate form beyond a
wall as zero (its exterior values), so an inlined value at a shifted point
is guarded: ``(i + off >= 0)`` and ``(i + off <= N - 1)`` (``N`` on a
stratum that extends along the axis), emitted only on non-periodic axes
and only where the shift can leave the domain. The guarded expression is
computed without branches and selected; its loads clamp their indices to
the ghosted box, so the computation never reads outside the arrays.

The halo analysis follows each field a group reads through its inlined
values: relative to the written point the offsets must stay within the
field's ghost layers (its DMStag's stencil width), across ranks and
periodic axes; at walls the guards cut inlined values off, so there only
the wall-relative reach counts. When a step's inlined reads need more
layers, the step starts a new group, and the values it reads
from the previous group are written and exchanged.

A member whose step writes data outside the domain is not zero there. Before
the kernels are written, ``ir::join_member_data()`` (``src/ir/member_data.hpp``)
rewrites the steps that read such data: with :math:`q` the point a step reads
:math:`x` at,

.. code-block:: text

   inside(q) x(q) + outside(q) d(q)

where ``d`` is the outside statement of the step that writes :math:`x`, and the same
with its exterior statement for exterior values. The rewritten step reads no data of
:math:`x` and joins the group. Corner cells that ``Form::set_boundary_values()``
derives from the faces are read as that sum over the faces
(``detail::corner_values()``). Away from the walls no point is outside, so the
interior box of the kernel (`Interior boxes at walls`_) leaves the second term
out. GEMINA-DEC's curl form runs one kernel between walls instead of seven.
Data and exterior values that no later step reads, of values that are no outputs, are
left out of the kernels (``MemberData::drop_unread()``); ``explain()`` prints the graph's
program, with them.
A step still starts a new group when the data it reads are summed over the
ranks, lie on the first layer alone or are those of
``Region::Kind::ExteriorBoundary``, when the step that writes them stores values
first, and when the step itself stores values. So does a step that writes
exterior values on the whole ghosted box (``Region::Kind::Exterior``) from a value
of the group that reads beside its point: on the outermost ghost layer these
reads would lie beyond the box, while the stored value comes from the rank that
owns the cell. An evaluation that keeps the value of
every node (at the state of a linearization, for example) runs the steps one by
one, as they were before the rewrite (``CompiledProgram::separate``).

``explain()`` lists
the groups, what each writes, inlines and reads (with the halo it needs),
and why a group was split, for instance::

   groups: 2
     group 0, kernel declib_group_0: nodes 1 2 3 4
       writes t4
       inlines t1 t2 t3
       reads a0 (halo 1) c0 (halo 1) c1
       node 5 (d0) starts a new group: reading a0 needs 2 ghost layers along axis 0, its stencil width is 1
     group 1, kernel declib_group_1: nodes 5 6 7 8 9
       writes t9
       inlines t5 t6 t7 t8
       reads a0 c0 (halo 1) t4 (halo 1) c1

for :math:`\Delta\Delta u + u^3` with :math:`\Delta = \star d \star d` on 0-forms
with one ghost layer and the inner :math:`\Delta` inlined on request (see
`The schedule`_; with two layers it is one group). Groups are consecutive
in the order of the graph (of the reordered steps in programs that call
functions, see `Calls of point functions`_). An opaque step between two lowered ones that
reads none of the group's values does not end it: it runs at its own node,
before the group's kernel runs at the group's last node (``Group::skipped``,
printed as ``after nodes ...``); an opaque step that reads one of them
ends the group. Coefficients are read from their ghosted copies, never recomputed,
so a constant ratio of measures stays a load (their structure, constants
on uniform grids and one-dimensional factors on rectilinear ones, is left
to the cost model: the measured gap to a kernel that hoists them is small).
The inverse of a diagonal operator lowers to a product with the reciprocal
of its diagonal (``ir::lower_diagonal``).

The schedule
^^^^^^^^^^^^

Inlining is not always cheaper than storing: a value read at k offsets is
computed k times. Before a step joins a group, ``plan_groups`` weighs, for
each member value it reads, the cost of the inlined evaluations (one per
distinct read in each of its statements, since each statement is its own
loop nest) against computing each of the member's values once and
materializing it (``ir::materialize_cost``, 30 operations per value: the
store, the ghost exchange and the load back). Costs are weighted
operation counts of the expressions with the members inlined
(``ir::expression_cost``): 1 for an addition, multiplication, load or table
entry, 4 for a division or square root, 8 for a select (a branch keeps the
row loop from vectorizing), 16 for a transcendental function, 2K for a dot
of K values. Of a select by the class of a point next to a wall only the branch away from
the walls counts, which most points take. When materializing is cheaper over the members the step
reads, the step starts a new group. ``Program::set_schedule`` (from
``ComposedOptions::schedule``, by graph node) overrides it per member:
``Schedule::Materialize`` starts a new group at any reader in the group,
``Schedule::Inline`` leaves the member out of the comparison (the ghost
layers still bound it), ``Schedule::Buffer`` buffers it (`Rolling
buffers`_). The nodes named in the schedule are kept out of
the fused pointwise chains of the node-by-node evaluation, so that they
exist as steps. ``explain()`` prints the split's reason with both costs
and, per inlined value, its cost and how many times the group computes it
per point::

   inlined t1: about 17 operations per point, computed 4 times per point
   node 4 (d1) starts a new group: recomputing t2 at 4 points (68 operations against 47 materialized) costs more than materializing

The weights were fitted on ``benchmarks/schedule_benchmark`` (one thread):
the model's choice is within 3 % of the faster schedule in 17 of its 18
rows, 2D and 3D, the exception being the centered flux in 3D (14 %), and
it is 1.4 to 4.4 times faster than inlining everything on the rows where
it materializes (``tools/studies/stencil-dsl/results-step6a.txt``).

Rolling buffers
^^^^^^^^^^^^^^^

The third choice of the schedule, on host backends: a value read at a few
offsets (a reconstructed face value, read by the two cells it separates)
is computed once per point into a buffer of the loop that reads it,
instead of once per read or into a form of its own. ``plan_groups``
weighs, for a member that recomputing costs more than one evaluation
per point, buffering it (``ir::buffer_overhead`` times the cost of
computing each value once, for the points of the box around a tile that
the readers need, plus ``ir::buffer_cost`` per value stored and one load
per read) against inlining and materializing, and buffers it
(``Group::buffered``) when that is cheapest; ``Schedule::Buffer`` asks for
it. On device backends nothing is buffered (``plan_groups(..., buffers =
false)``): a buffered value is inlined.

A kernel with buffers runs all its owned statements in one loop nest
(``write_buffered_nest`` in ``src/ir/emit.cpp``), so a value read by
several components is buffered once. The nest loops over tiles of the
union of the statements' boxes, at least 32 rows in 2D and 8 rows times
16 planes in 3D (``ComposedOptions::row_tile`` raises them). Each buffer
holds the value on a box around the tile, as wide as the offsets its
readers read it at along the first axes, and a ring of rows (2D) or
planes (3D) along the last axis, filled one row or plane ahead of the
rows that read it: before the tile's first row, the rows behind it; then,
before each row, the row its readers need next. A buffered value read by
another buffered value is filled first, on a box widened by the offsets
of those reads (``plan_buffers``). The fill computes the value with every
load clamped to the ghosted box and zero at points beyond a wall, as an
inlined value is; the readers load it without a guard. The buffers are
per thread (``declib_buffer``, emitted only in programs that use them, so
that the text and the cached kernels of the others stay as they were).

The values inside a node whose lowering evaluates a graph of its own (the
Lie derivative composites through ``ir::lower_subgraph``, the TRiSK PV
flux's edge values) are temporaries of their step (``Step::locals``):
statements that write them, and the step's statements written in terms
of them (``Step::local_values``), beside the same statements with the
temporaries inlined, which every other consumer (derivatives, assembly,
the interpreter, the halo analysis) reads. The emitter inlines a temporary
like a member value, and ``ir::buffered_locals`` buffers those whose
inlined evaluations cost more than buffering them; ``explain()`` lists the
buffered values of each group and the account of each::

   buffers u0 u2
   buffered u0: about 618 operations per point, read 4 times per point (2472 operations inlined, 1368 buffered)

Interior boxes at walls
^^^^^^^^^^^^^^^^^^^^^^^

On host backends a statement that reads wall tables (the classes of the
faces of the extrusion at walls, the weights of its velocity samples; see
`Regions at walls`_) or conditions of the walls (a value inlined at an
offset beyond a wall, a guard) gets a second body for its *interior box*:
the points where every such table holds its interior row and every point
the statement reads is inside the domain. There the rows are constants of
the code, the branches on the wall classes fold away (`Folding`_), and
the conditions and the clamping of loads are dropped; the rest of each row
runs the general body (``write_kernel`` in ``src/ir/emit.cpp``). The
interior row of a table is the row of its longest run of equal rows, used
only when its entries are small whole numbers (classes, unit weights), so
that the code does not depend on the resolution; tables of measures or of
nonuniform axes keep their reads. Two more kinds of row are used without
their values in the code: of a table with other entries the zeros of its
longest run of rows with the same zeros (the terms of a wide closure row
that only rows near a wall have are dropped), and a row that repeats over
more than half of a bounded axis (interpolation and difference weights),
which the launch reads once into constants of the loop. The box is found at launch
(``declib_run`` scans each table for its run; the distances from the walls
come from the offsets the body read, ``Body::wall_distance()``), so one
kernel still serves every grid and rank. Statements that read guards of
ownership (the adjoint's exterior parts) keep their conditions in the
interior body. In a loop nest with rolling buffers each buffer has its own
interior box, found the same way, and so has each statement that reads
them (``interior_box()``, ``write_interior_bounds()``); a buffer is also
filled on points beside those of the rank, so its box stops where its loads
would leave the ghost layers. A second body of more than 200 kB of code is
left out, because it would take minutes to compile. The loops that store
the partials of an adjoint (``declib_partials_<step>``) and the reductions
over the cells are split the same way. There the interior box leaves out the
partials that are zero in it (the storage starts as zeros), and the rest of
a row runs a loop for each wall class (`Wall classes`_). The WENO5-Z interior product with walls on both axes went
from 1.9 to 1.15 times its periodic time (``results-step6d.txt`` in
``tools/studies/stencil-dsl``).

Wall classes
^^^^^^^^^^^^

The formula of a face next to a wall depends on its class: a chain of
selects compares an entry of a table of small whole numbers, or the flag
that a form has exterior values. ``Known`` (``src/ir/known.hpp``) holds what
is known of such entries and decides the conditions on them. Two places use
it:

- ``ir::gradient()`` differentiates the branches of these selects apart, in
  each with the later conditions on the same entry decided, so that a point
  computes the partials of its own class and not of all. It keeps the sweep
  over all branches where the classes together take more than three times its
  operations.
- The kernels that store partials (``class_loops()`` in ``src/ir/emit.cpp``)
  find the class of the points along a row and run a loop for each stretch
  of one class, with a body that holds the formulas of this class only. Along
  a wall such a stretch is a whole row, which vectorizes. The class is
  that of the one entry that leaves out the most operations
  (``ir::classes_of()``); points near two walls keep the conditions of the
  second one. These bodies call shared formulas as the other loops next to
  walls do (`Shared formulas`_).

Folding
^^^^^^^

``Body`` (``src/ir/emit.cpp``) learns which of its values are numbers, the
interior rows of the tables included, and writes no code for what they
decide: operations on numbers become numbers, ``x * 1``, ``x / 1`` and
``x + 0`` become ``x``, and of a select whose condition is known only the
branch it takes is visited (so the loads and the conditions of the other
do not shrink the interior box). Two values with the same operation on the
same operands are computed once, whatever expressions and offsets they come
from. The results are those of the operations left out, bit for bit, with
one exception that holds in interior boxes only: a zero weight gives zero
also where the value it multiplies is not finite. The host evaluator
(``src/ir/evaluate.cpp``) does not fold.

A chain of selects that end in the same number (the cases of a wall row,
one after the other) becomes one select with a joint condition, and a
branch of at most four additions and products is computed whatever the
condition, which takes less code and time than a branch around it.

Shared divisions
^^^^^^^^^^^^^^^^

A division takes several times as long as a product and does not fuse with
an addition. Before the emitter runs, ``Program::compact(true)`` replaces
quotients with one denominator ``b`` by products with a single
``1 / b``, and a quotient by a number by a product with its reciprocal: the
nonlinear weights of a WENO reconstruction divide by their sum once, and so do
their derivatives. A denominator with one quotient keeps its division, and so
does a quotient that the condition of a ``Select`` or the argument of a ``Step``
or ``Sign`` depends on (in a limiter, and in the derivative of a minimum or a
maximum): ``x * (1 / x)`` is not always 1, and a value, its derivative, its
transpose and its matrix must take the same branch. The
generator does it and not the compiler (``-freciprocal-math``), so every
compiler gives the same arithmetic. The results differ from those of the
host evaluator, which divides, by round-off.

Shared formulas
^^^^^^^^^^^^^^^

A point next to a wall runs the same reconstruction once for each class of
the faces around it, each upwind side and each face that reads the point: a
source holds hundreds of copies of a few formulas, equal up to what they
read. On host backends the emitter writes such a formula once, as a function
(``DECLIB_FORMULA``, named ``g0``, ``g1``, ...), and a call for each copy.

The formulas are found in the values of the loop bodies, not in their
text (``ir::find_formulas()`` in ``src/ir/formulas.cpp``). The source is
written twice. The first time each body hands its values to ``Formulas`` as a
graph; then the search merges neighboring values into groups, always the
pair that occurs most profitably as often as its two halves do, the way
byte-pair encoding shortens a text, so that all copies of a formula grow
together until they reach what they do not have in common. The second time
the bodies write calls for the groups that pay. A group

- is computed in one block, with the whole branches of the selects it holds,
- never both feeds and needs another value, so that one call can compute it,
- has at most 48 arguments (the values it reads, and the conditions of its
  guards) and 800 lines; numbers are part of the formula.

A formula is worth a function when the calls and the function are shorter
than the copies. A call counts more in a short source than in a long one:
calls take time (what they pass goes through memory), and only the
compile of long sources needs them. Calls also keep a loop from
vectorizing, so interior boxes and the loops of periodic grids keep their
code inline unless they have more than 4,000 values; the points beside
the boxes, those outside the domain and the rows of a fill take the calls.
A call reads its arguments before it runs, also those that only one branch
of the formula uses: the emitter computes these ahead of the branch and
clamps their loads to the ghosted box. Programs that call C++ functions
(``Stencil::call``) share nothing, because their calls run only where the
value is used.

The search takes about 10 seconds for a million values. A source that will be
longer than ``-declib_kernels_max_source`` in any case is given up before it:
an operation adds at least 20 bytes (``Formulas::bytes``), counted once for
bodies that compute the same.

The kernels of a source of more than 500 kB are divided among up to four
files of about the same length (``cut_kernels()`` in ``src/ir/emit.cpp``):
one text, in which ``#if`` keeps in each file the kernels of its number
``DECLIB_PART``. They are compiled at the same time, as many as the machine
has cores, and linked into the kernel's library. A kernel that is longer than
500 kB itself is cut between its statements into kernels that run one
after the other.

The WENO5-Z interior product in 3D with walls, its derivatives and their
transposes have a third of the code they had without shared formulas, the
largest source a quarter (3.3 instead of 14 MB), and take 32 instead of 82
seconds to compile, at about the same speed (``results-formulas.txt`` in
``tools/studies/stencil-dsl``).

Vector loops
^^^^^^^^^^^^

A compiler that does not know that a kernel's outputs overlap none of its
inputs must check at run time, and GCC gives up on more than a few arrays.
The loops over the elements of a row are therefore marked independent
(``DECLIB_INDEPENDENT``, a pragma of GCC or Clang), and the reductions over
a row are ``omp simd`` loops, which sum in an order that depends on the
width of the vectors. For the pragma to help:

- A loop reads what it captured from its own copy of the function object
  (``declib_for`` copies it), not through references, which its writes
  could change. Kernels with more than 32 inputs capture by reference all
  the same: the copies would take most of the compile (``few_captures()``).
- The points beside an interior box run in two loops, below and above it,
  so rows next to walls vectorize as well. The rows of one statement go
  through one function (``row``) with a ``restrict`` output, called for the
  part below, the part above and the element on the extra layer.
- The flags are those the pragma needs in GCC: ``-fno-trapping-math`` and
  ``-fno-math-errno`` (both branches of a select may be computed),
  ``-fopenmp-simd``, ``-fno-tree-pre`` (that pass keeps the value read
  at ``i + 1`` for the next iteration, which makes the iterations depend on
  each other) and ``-fno-thread-jumps`` (that one ties the branches of
  consecutive selects together, past what GCC can turn into masks). CMake
  leaves out those the compiler does not know.

A loop body of more than 4,000 values (``ir::longest_optimized``) is
compiled with less optimization: the time of ``-O3`` grows much faster than
the code, for no measurable gain in code that is one branch after another.
Such a loop is a function at ``-O1`` (``DECLIB_LONG``; GCC only), and the
others of its kernel keep ``-O3`` (``long_loops()``), among them the interior
box where the long loop is the one beside it. The attribute holds for the functions
inside as well, so a loop over tiles is judged without the functions in it: the fills of
rolling buffers, the rows, and the interior boxes, which get functions once they are too long
together. (GEMINA-DEC's velocity-gradient advection between walls, one kernel of 14,000
values: 13 ms with the attribute on the tiles, 4.5 without.) Loops beside an interior box
that call shared formulas do not vectorize and are functions at ``-O2``
(``DECLIB_CALLS``).

Kernels with the same code
^^^^^^^^^^^^^^^^^^^^^^^^^^

Kernels of one program that differ only in the fields they read and in
constants (the sweeps of an iteration, a repeated expression) are compiled
once: a function of the field numbers and of the constants that differ,
which each kernel calls (``share_kernels()`` in ``src/ir/emit.cpp``). The
sweeps of the cross-paired collocation star of order 4 (about 25) are a
few such functions.

Uniform coefficients
^^^^^^^^^^^^^^^^^^^^

A coefficient field with one value on every point of a stratum and
component, up to round-off (the cell measures and measure ratios of a
uniform grid), is read as a run-time scalar instead
(``Program::set_uniform()``, found by ``ir::compile`` before emitting): the
kernel loads nothing per point for it and divides by it once, out of the
loop. ``explain()`` lists those scalars (``s2 = the value of c1[v] at every
point (uniform), 16384``). The test is per stratum over every rank, so a
layout whose measures vary near walls keeps its fields there. The
generated code names the scalar, not its value, and a launch that finds
the coefficient's PETSc state changed sets the scalar again, and refuses a
coefficient that is no longer uniform (build the operator again). The
fourth-order centered extrusion went from 0.44 to 0.09 ms, the WENO5-Z one
from 0.64 to 0.56 ms at 128 x 128.

Small whole powers (``pow(x, 3)``, up to the fourth, also negative) are
emitted as products: a call of ``pow`` costs as much as one of ``exp``.

What was measured and left out (step 6d): one loop nest for the owned
statements of a kernel without buffers (G.7) ran as fast as one nest per
statement, within a few percent on one and four threads, so kernels
without buffers keep one nest per statement; tiling across kernels (G.8)
is what the buffers do within the ghost layers, and a chain that
materializes because its reach passes them would need ghost layers as deep
as the chain, so it stays a sequence of kernels.

Derivatives
-----------

The derivative graphs of a composed operator (its tangent, adjoint and
second-order adjoint operators) are composed operators of their own, built
with the options of the operator, and lower like any other graph. Two kinds
of node appear in them that the forward graphs do not have, and both lower
by differentiating statements (``src/ir/derivative.hpp``):

Tangents
   ``ir::tangent(p, r, dot)`` is forward mode on the scalar DAG: the sum over
   the reads :math:`a` of :math:`r` of :math:`\partial r / \partial a` times
   ``dot(a)``, the tangent of the read (none for a read that does not
   depend on the direction). The rules are those of the node-by-node
   derivatives (``pointwise_derivative`` and ``local_term`` in
   ``src/operators/composed.cpp``): :math:`e^a` for the exponential,
   :math:`1 + e^2` for the tangent function, the branch a minimum or maximum
   takes (the first argument on a tie), zero for the sign and the step.
   ``ir::tangent_statements`` writes the tangent of every statement of a
   step. The local derivative node of a lowered nonlinear node (exact or
   active-branch rule) lowers to the tangent statements of the node's own
   statements, with the direction read where the node reads input
   :math:`s`.
Adjoints in gather form
   A step :math:`y_{\sigma,c}(q) = e_{\sigma,c}(x(q + o_1), x(q + o_2),
   \dots)` has the transpose

   .. math::

      \bar x_{\tau,d}(p) = \sum_{\sigma,c} \sum_{a = x_{\tau,d}(q + o)}
      [p - o \in \Omega_\sigma] \, \frac{\partial e_{\sigma,c}}{\partial a}(p - o)\,
      w_{\sigma,c}(p - o),

   written by ``ir::adjoint_statements``: each output value gathers the
   contributions of the points that read it, so no two threads write the
   same value and no atomics are needed. The partial derivative at
   :math:`p - o` is the tangent expression with every read moved by
   :math:`-o` (``ir::shifted``). :math:`[p - o \in \Omega_\sigma]` is a
   *guard*: the point :math:`p - o` must be one that the forward statement
   writes (``0`` to ``N - 1`` along the axes the stratum extends along, ``0``
   to ``N`` along the others, on non-periodic axes). The scalar DAG has an
   op for it, printed ``inside(w[sigma](p-o), expression)``; the generated
   kernels emit the condition only where the shift can leave the domain and
   select the value without a branch (its loads clamp to the ghosted box, as
   for inlined values), and the host evaluator does not evaluate a guarded
   expression where its guard fails. The transpose of a lowered linear
   operator (``Transposed`` in ``src/operators/linear_operator.cpp``) lowers
   to the adjoint statements of its rows; the adjoint node of a lowered
   nonlinear node to the adjoint statements of its statements with respect
   to input :math:`s`. The adjoint reads the partial derivatives at points
   up to twice the forward stencil away (``ir::reads_fit`` checks them
   against the ghost layers).

   Written this way, the adjoint evaluates the partials of a point once for
   every value that reads them: for a reconstructed face value, the WENO
   weights and their derivatives once per cell of the stencil. The adjoint
   node of a nonlinear node therefore also writes the partials as
   temporaries of its step (``ir::GatherLocals``): temporary :math:`j` at
   :math:`q` holds :math:`\partial e_{\sigma,c}/\partial a_j \, w_{\sigma,c}`
   at :math:`q` for the :math:`j`-th read :math:`a_j` of the statement, all
   of them from one reverse sweep over the statement's expression
   (``ir::gradient``, a few times its cost, where forward mode costs about
   one expression per read), and the covector sums the temporaries at the
   points that read them. The temporaries of one adjoint form one group
   (``Field::local_group``): on host backends ``ir::buffered_locals``
   decides for the group whether to buffer them (`Rolling buffers`_, all
   of a group's buffers filled by one loop) or inline them. Where the
   expanded statements read beyond the ghost layers, or exceed
   ``ir::max_derivative_nodes``, or the node asks for it
   (``BilinearOperator::stores_adjoint_partials()``: the nonlinear block
   weights), the step stores them instead (``Step::stored``): a kernel of
   their own (``declib_partials_<step>``) computes every temporary at its
   owned points into a form of its space, their ghost layers are
   exchanged, and the step's kernel gathers them from there, reading no
   further than the node does. One-sided stencils at walls are longer than
   those of the interior: a forward statement reads their far values past
   the ghost layers (never past those it has, since such a read is made next
   to a wall only, ``ir::reads_fit()``), and a gather would need the
   temporaries from as far away. ``ir::relay_wide_reads()`` then adds copies
   of these temporaries shifted towards the reader, stored in a second pass
   (``declib_partials_<step>_1``) after another exchange. A stored step runs
   alone in its group, and ``explain()`` lists the temporaries::

      stores u0 u1 u2 u3 u4 u5 first (kernel declib_partials_1, kept while the state stays the same)

   Stored partials leave the cotangent out (``ir::take_out_cotangent()``):
   :math:`u_j(q) = \partial e_{\sigma,c}/\partial a_j`, and the gather
   multiplies them by :math:`w_{\sigma,c}` where it reads them. They then
   depend on the state alone, and a launch computes them again only when
   something they are read from has changed (``CompiledProgram::revision()``:
   the identities and ``PetscObjectState`` of the vectors, and the values
   of the run-time scalars; a value that the graph itself computes counts as
   its arguments, and partials that call a C++ function are always computed
   again). A transpose applied many times at one state, as in a
   Krylov solve or a backward sweep, runs the gather alone; the ghost layers
   of the partials are not exchanged again either, only those of the
   cotangent. The storage is that of the forms the partials were written
   to anyway. A temporary that reads the cotangent beside the point, or the
   adjoint of another temporary, keeps it and is computed every time.
   Reductions are kept the same way. The adjoint of a sum over the grid that the
   values are scaled by (the size of the density in the WENO weights) is
   itself a sum of the cotangent times partials: these are stored with the
   others (``ir::store_reduced_term()``, ``Reduction::stored_terms``), one
   more value per point, and such reductions run after the temporaries are
   stored.

   Kernels store the partials of the derivatives that could do without, too
   (``NodeBuilder::set_keeps_partials()``): ``ir::stored_tangent()``
   writes the tangent of a statement as the sum of its partials (one reverse
   sweep) times the direction at the points it reads, plus those in the sums
   over the grid times their tangents, and an adjoint that would be buffered or
   inlined stores its partials instead. Partials of a few operations stay
   written out, and a node whose derivative computes little (``ir::worth_storing()``)
   keeps its direct form. So does the derivative of a derivative :math:`D n(x)[v]` in :math:`x`,
   whose partials depend on the direction :math:`v`, which seldom stays; those
   of :math:`D n(x)^T w` do stay in the products of a Hessian at one state. The exterior values of the direction, which it
   seldom has, are multiplied by partials computed on the spot. For WENO5-Z the
   first application at a state costs 0.8 to 1.7 times a direct one, up to twice
   with boundary data, and the next ones a twentieth to a quarter.
   A graph (``ensure_compiled()`` in ``composed.cpp``) and an operator's own
   statements (``OwnStatements::run()``) build this form alone, and the direct one
   where the source of the storing form is too long or the PETSc option
   ``-declib_keep_partials false`` (``ir::keeps_partials()``) asks for it.
   Generated assembly and the node-by-node evaluation use the direct form.

   The temporaries are stored in passes (``ir::stored_passes()``), a kernel
   each: those that others read before these, those that depend on the
   cotangent apart from the others, and those that only the covector's
   exterior values or data part need apart from the rest. A launch leaves the
   last ones out when the output keeps no such values. The exterior values of a
   covector are kept only at a state that has some, where the derivative in
   them is zero otherwise (``ir::exterior_write()`` finds the forms it
   depends on, through the stored temporaries too).

   The expanded statements stay in ``Step::statements`` for the other
   consumers (they check the reach: generated assembly refuses a step whose
   expanded statements read beyond the ghost layers). The covector's
   exterior values and data part keep their expanded expressions unless the
   partials are stored; then they are gathered from temporaries too.

   The reverse sweep routes the adjoint of a select into both branches
   (:math:`\operatorname{select}(c, \bar e, 0)` and
   :math:`\operatorname{select}(c, 0, \bar e)`), so the kernel computes both
   branches' values. The selects on wall classes and exterior flags are the
   exception (`Wall classes`_): their conditions hold along whole rows. For
   the others, differentiating the branches apart and selecting their
   partials computes only the branch taken, but measured 2.5 to 10 times
   slower (the positive bound, the mixing ratio, PPM): the loops branch and
   no longer vectorize. Products with such an adjoint keep its zero as a
   branch (:math:`\operatorname{select}(c, x, 0)\, f =
   \operatorname{select}(c, x f, 0)`, sums of two of them on one
   condition are one select, and a sum of them on several conditions
   multiplies only where it is not zero, a select on minus its square): a factor that is not finite where the branch
   is not taken, such as the :math:`1/\sqrt{0}` of the APVM edge values of
   TriskQ where walls make the velocity vanish, then multiplies nothing
   instead of turning :math:`0 \cdot \infty` into a NaN.

   A node whose lowering has temporaries of its own (``Step::locals``:
   TriskQ's edge values, the inner values of a Lie derivative) is
   differentiated through them. Its tangent writes the temporaries'
   tangents as temporaries too, computed once per point of the temporary,
   and the statements' tangents in terms of both; tangents that are zero
   (temporaries that do not depend on input :math:`s`) and temporaries no
   tangent reads are left out. Its adjoint takes two gathers: the adjoint
   :math:`\bar u` of temporary :math:`u` gathers the statements' values in
   terms of the temporaries from the cotangent, and the covector of input
   :math:`s` gathers the temporaries' statements from :math:`\bar u` (their
   partials times :math:`\bar u` as ``ir::GatherLocals`` on the space of
   :math:`u`, buffered or stored as above), plus the statements' direct
   reads of input :math:`s` from the cotangent, which may read the
   temporaries (then computed by the adjoint as well). Expanded, the
   partials of a statement recompute every temporary it reads: TriskQ's
   WENO5 edge values about ten times per point, where chained they are
   taken once per edge (PV flux adjoint 38 to 7 evaluations, tangent 12 to
   3 at 128 x 128). Temporaries that read other temporaries (an extrusion's
   face values read those at the targets) add a gather per level, from the
   last level to the first.
   Stored partials are computed from the inputs alone, with the temporaries'
   values expanded in them, or in passes: the node's temporaries first, and
   the partials from those after another exchange. The passes run where they
   save a quarter of the operations, or where the expanded partials read
   beyond the ghost layers. They pay where many partials share a temporary:
   the transpose of a mixing ratio's Jacobian with block bounds and
   velocities of order 4 in 3D drops from 32,000 operations to 16,000 on a
   periodic grid and from 859,000 to 474,000 between walls.
   Its second derivative has 1.1 million in passes. The covectors of the
   node's temporaries can be stored as well, one pass after the partials in
   the reads of each: otherwise the partials of a temporary's own reads take
   its covector in at every point, and that gathers the partials of all
   statements around the point again. This is used where it saves another
   quarter of the operations, counted away from the walls, and the reads
   fit. The transpose of the Jacobian of WENO5 on blocks between walls,
   whose sums over the cells along one axis are temporaries that ten faces
   read, drops from 94 to 26 ms at a new state on 64 x 64 cells.
   Where the covectors written out in the cotangent take more than two
   million operations, which no kernel holds, only this form is built, and
   the others only if its reads do not fit: for the exact Jacobian of WENO5
   on blocks in 3D between walls the generator then goes through 6 million
   operations instead of 39 million, and takes 1.5 GB instead of 3.7 GB.
   The coefficients and values of the candidates of a block rule are
   temporaries at the faces for the same reason, where a rule is written
   to be transposed (``NodeBuilder::for_adjoint()``): a face then stores its
   derivatives in those few numbers, not in each sum that they read, up to
   1,120 per face for the sectors of WENO5 with a limiter and a reference
   state. Expanded partials are
   counted before they are written out, and beyond 300,000 operations for
   an adjoint through temporaries, four million otherwise,
   they are not: the passes are used where they fit. The same holds for the
   gather's own terms, the partials written out at every point they are read
   from (``GatherLocals::max_expanded``): for block stencils between walls
   in 3D 9 to 13 million operations and gigabytes, where the statements in
   terms of the stored partials have about 50,000. The transpose of a
   linear operator (``Transposed::lower()``) stores its partials only then.
   Partials are also stored where the covector's data part, written out,
   takes more than ``ir::max_outside_nodes`` operations. It runs on the
   cells beyond the walls only, but recomputes there what the rows in the
   domain read from buffers: with WENO5 and velocities of order 4 in 2D
   90,000 operations a cell, more than the rest of the kernel on a grid of
   64 by 64 cells, which stored partials make three times faster.
   Such an adjoint has
   its values only through what it stores, so a graph runs a derivative of
   it by itself, and it gives no matrix.

For :math:`\Delta u + u^3 + e^u u` with :math:`\Delta = \star^{-1} d \star d`
on 0-forms of a periodic 2D grid, the adjoint operator lowers to::

   node 6 (inverse(star0)^T): t6 = statements of t5
     t6[v](p) = c0[v](p) * t5[v](p)   for p in owned
   node 7 (d1^T): t7 = statements of t6
     t7[x](p) = t6[v](p) - t6[v](p+x)   for p in owned
     t7[y](p) = t6[v](p+y) - t6[v](p)   for p in owned
   node 8 (star1^T): t8 = statements of t7
     t8[x](p) = t7[x](p) * c1[x](p)   for p in owned
     t8[y](p) = t7[y](p) * -c1[y](p)   for p in owned
   node 9 (d0^T): t9 = statements of t8
     t9[v](p) = inside(t8[x](p), -t8[x](p)) + inside(t8[x](p-x), t8[x](p-x)) + ...

and every step runs as a kernel (``explain()`` lists them; the guards of
``d0^T`` cost nothing on periodic axes, where the kernels leave them out).
At walls the transposes of operators that read natural boundary data (d on
dual forms) also write their data parts (`Regions at walls`_), and the
derivatives of nodes that read or write data carry those of their
directions and covectors (`Exterior values`_). Not lowered: the transposes
of operators that read exterior values at an offset, data written on the
faces with derived corners (their transposes), local derivatives with the approximate rule (a Picard
linearization is not the derivative of the statements), and every node
whose forward operator does not lower. ``ir::stop_gradient`` marks a value
whose derivative is zero (identity in value).

``tests/test_ir.cpp`` checks the tangent and adjoint statements of a
statement with every built-in function and binary operation against the
node-by-node tangent and adjoint operators, and the guards and
stop-gradients; ``tests/test_kernels.cpp`` checks the compiled derivative
operators and Jacobian products against the node-by-node ones (see
:doc:`testing`).

Generated assembly
------------------

Every matrix of a composed operator is a block of a Jacobian: the matrix of
a linear graph (``as_linear()``), a bilinear operator with one argument
frozen (``fix_left()``, ``fix_right()``), the Jacobian at a point, the
blocks of ``as_multi_linear()``, and the Jacobians of the derivative graphs.
Node by node, a block is a chain of sparse matrix products over the
assembled matrices of its nodes, by forward accumulation where several nodes
read a value: the matrix of the value's derivative is built once and dropped
after its last use. With compiled evaluation it is assembled
from the statements instead (``ir::GeneratedJacobian`` in
``src/ir/assemble.hpp``):

1. The statements of the output are inlined along the lowered graph: every
   read of an intermediate value becomes the statement that writes it,
   moved to the point read and guarded at walls, so the output is one
   expression of the arguments (and parameters) per stratum and component.
2. Each distinct read :math:`a = x_{\tau,d}(p + o)` of the argument is a
   column of the row :math:`(\sigma, c, p)`; its coefficient is the tangent
   of the expression with the direction one at that read and zero at the
   others (``ir::tangent``). Where a row has so many columns that writing
   their coefficients one by one would take over 100,000 operations (a limited
   reconstruction over blocks in 3D has about a thousand), all of them come from one reverse sweep
   (``ir::gradient``), which shares what they have in common: for WENO5 with
   bounds over the block of a cell, next to walls in 3D, 12 MB of source
   instead of more than 20 MB, and a fifth of the memory to write it. Small
   rows keep their tangents, whose fill is up to 30 % faster. Reads that land on the same column at a point
   (a periodic axis shorter than the stencil) are summed by the assembly.
   The program records the rows and their columns as its *matrix*
   (``Program::set_fill``), printed after the steps::

      matrix:
        row t[v](p), for p in owned
          column a0[v](p): coef
          column a0[v](p+x): coef
          ...

3. A generated kernel ``declib_fill`` evaluates the coefficients of every
   point of the owned part and writes them in place, the columns of a row
   next to each other, with the operations of the inlined expressions in
   the order of the scalar DAG. Once the kernel is there, the block frees the
   expressions, and so does an operator that runs its own statements
   (``CompiledProgram::release_expressions()``). Coefficients whose reads leave the ghost
   layers keep the block on the products. Between walls, a read that is
   far only in a branch for another distance to the wall does not count.
   Next to another rank the branch is taken, so the build follows the
   branches at the rows of every rank; where one of them reads a cell that
   its rank does not hold, the block keeps the products (or the coloring)
   on every rank. The generated path can therefore depend on the number of
   ranks; the matrix does not.
4. The global row and column indices of the entries are computed once on
   the host from the ownership ranges (periodic axes wrap; a column outside
   a non-periodic domain gets index -1, which PETSc drops), and the matrix
   is assembled with ``MatSetPreallocationCOO`` and ``MatSetValuesCOO`` in
   the requested type. ``assemble_transpose()`` swaps the row and column
   indices; ``assemble_into()`` of a matrix built this way only reruns the
   fill and ``MatSetValuesCOO`` (a matrix of another pattern takes the
   general refill, and so does one whose nonzero state changed since it was
   built: a sum adds the entries of its second term into the first term's
   matrix).

Reductions that do not depend on the argument (the weights of a frozen WENO
scheme scaled by the domain's mean, the mean of the potential vorticity
over a wall loop) move to a first step of the matrix program, which every
fill reduces before its kernel runs. A block whose statements reduce the
argument itself has no fill kernel.

Built without kernels (``GeneratedJacobian::build(..., kernels = false)``),
a block has the same rows and entries, and ``ir::evaluate`` computes them:
the entry number :math:`q` of every row is an output of a program of its own
steps. The derivatives of a ``StencilOperator`` assemble this way with
node-by-node evaluation, and where a kernel cannot be built (function calls
on device backends).

The blocks of the exact and active-branch linearizations take this path,
and the approximate one where every node's derivative is exact and none is
dense or has a user rule; the Picard linearizations of nonlinear nodes stay
on the products. A block falls back to the products when a node on its
paths does not lower. On 512x512
cells (periodic, one thread) the Jacobian of :math:`\Delta u + u^3 + e^u u`
assembles in 0.013 s against 0.16 s for the products.

``tests/test_kernels.cpp`` compares the generated matrices, their transposes
and their refills with the products for linear, frozen-argument bilinear and
nonlinear graphs, a sum whose second term widens the pattern, and the Jacobians of adjoint graphs, and checks through a
counter (``ir::generated_assemblies()``) that each took the generated path.
