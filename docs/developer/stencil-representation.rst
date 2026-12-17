The stencil representation
==========================

A :cpp:class:`declib::ComposedOperator` evaluates its graph one node at a
time: every node runs its own kernel and writes its own intermediate form.
The stencil representation is what the operators of a graph are *lowered*
to, so that a compiler can fuse, hoist and differentiate them as one
computation. It is internal to the library (``src/ir/``, namespace
``declib::ir``); this page describes it for developers who add lowerings.
Generated kernels are not built from it yet (``TODO.md``, "Kernel fusion and
code generation"); the representation, the lowerings below and a host
evaluator for the tests are in place.

The two languages
-----------------

The form language is :cpp:class:`declib::Expr`: forms, d, ⋆, products and
pointwise operations, with types checked when a node is built. It stays the
interface. The stencil language sits under it and knows nothing of form
types: it speaks of values on the strata of a ``DMStag`` and of the offsets
at which a statement reads them.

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
   zero (``zero``), and the values of opaque nodes read whatever their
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
   functions of :cpp:enum:`declib::PointwiseBinary`. The DAG is
   hash-consed: building an expression that exists returns the existing
   node. The builder applies only simplifications that are exact in
   floating point (:math:`1 x = x`, :math:`(-1) x = -x`,
   :math:`a + (-b) = a - b`, :math:`-(-a) = a`, operands of sums and
   products in one order), so that a lowered program computes the same
   numbers as the node-by-node evaluation.
Statements and regions
   ``field[stratum, component](p) = expression`` for every :math:`p` of a
   region. The only region so far is the owned cells of the stratum (with
   the extra plane at the high wall of a non-periodic axis for the strata
   that do not extend along it); regions at walls come with the operators
   that need them. The statements of one node are simultaneous: each value
   is written once and the node never reads its own output.
Steps
   One per node that is not an argument or a parameter, in the order of the
   graph. A *lowered* step holds the node's statements. An *opaque* step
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
  weights): the sign times the measure ratio, a coefficient field. The
  other schemes (high-order, Galerkin, collocation, cross-paired and
  Krylov inverses) stay opaque.
- :cpp:class:`declib::PointwiseMap` with a built-in function or a constant
  power, :cpp:class:`declib::PointwiseBinaryMap` nodes, value-wise maps,
  linear combinations and fused chains: :math:`m f(x / m)` with the cell
  measures :math:`m` on :math:`n`-forms, and :math:`f(x)` on 0-forms and
  on values, in the order of operations of the kernels.

Everything else is opaque, and so is every node on a boundary space or a
global space.

Writing a lowering
------------------

An operator lowers by overriding the internal virtual
``lower(ir::NodeBuilder& b) const`` of :cpp:class:`declib::LinearOperator`
or :cpp:class:`declib::NonlinearOperator` (``src/ir/builder.hpp``) and
returning true. The builder gives the fields of the node's inputs
(``b.input(s)``) and output (``b.output()``) and the program, whose methods
build expressions (``read``, ``constant``, ``scalar``, ``add``,
``multiply``, ``function``, ...) and register coefficient fields
(``add_coefficient``, one field per vector). ``b.assign(stratum,
component, value)`` writes one statement; write one for every stratum and
component of the output. An operator that cannot lower in a configuration
returns false before it writes anything and stays opaque.
``ir::lower_stencil``, ``ir::lower_unary`` and ``ir::lower_binary`` lower
the stencil engine and the pointwise maps; use them where they fit.

Write the expression in the order of operations of the operator's kernel:
the tests compare to round-off, and an order that differs only by
round-off is accepted, but the same order gives the same numbers.

Testing a lowering
------------------

``ir::evaluate`` (``src/ir/evaluate.hpp``) runs a program on the host: the
statements point by point from the ghosted local vectors (with their data
outside the domain), opaque steps through their operators. It checks that
every read stays within the ghost layers. ``tests/test_ir.cpp`` compares
it with ``ComposedOperator::apply()`` for each lowering (see
:doc:`testing`), asserts how many steps stayed opaque so that a lowering
cannot silently fall back, and keeps the printed programs of two graphs as
golden files in ``tests/golden/ir/`` (rewrite them with
``DECLIB_UPDATE_GOLDEN=1`` after an intended change, and review the
difference).
