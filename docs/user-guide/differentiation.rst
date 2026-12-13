.. _differentiation:

Differentiation
===============

Every operator of the library knows how well it can be differentiated, and
composed operators differentiate through their expression graphs: tangents
(forward mode), adjoints (reverse mode) and second-order adjoints
(vector-Hessian-vector products) are themselves composed operators. This page
describes how the quality of a derivative is declared and reported, the
``Piecewise`` linearization of piecewise-smooth schemes, the derivative
operators of :cpp:class:`declib::ComposedOperator`, and the checks that
verify them. The transformations of the graph behind them are described in
the section *Derivative graphs* of :doc:`products`.

The conventions are those of the solvers: a tangent maps coefficient
vectors to coefficient vectors, and an adjoint is the algebraic transpose,
:math:`\langle A v, w \rangle = \langle v, A^T w \rangle` with Euclidean dot
products of coefficient vectors (as
:cpp:func:`declib::LinearOperator::apply_transpose`). Gradients as dual
forms come from the topological pairing on top of that
(:cpp:func:`declib::ComposedFunctional::gradient`).

Quality of a derivative
-----------------------

:cpp:enum:`declib::DerivativeQuality` grades a derivative, from best to
worst:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Quality
     - Meaning
   * - ``Exact``
     - The true derivative.
   * - ``Piecewise``
     - The derivative of the active branch of a piecewise-smooth map: exact
       wherever a small step keeps the branch (away from the switches of
       limiters, the sharp TENO cutoff, the upwind side, the kinks of
       :math:`|x|`, :math:`\min` and :math:`\max`). A generalized Jacobian.
   * - ``Approximate``
     - An approximation: frozen reconstruction weights (Picard), an epsilon
       held fixed, or a term the approximation drops.
   * - ``None``
     - No derivative of that order.

Each operator declares the quality of its derivatives of every order:

- :cpp:func:`declib::NonlinearOperator::differentiability` (order 1 from
  ``has_exact_jacobian()``, ``has_piecewise_jacobian()`` and
  ``has_approximate_jacobian()``; higher orders exact for linear and affine
  operators);
- :cpp:func:`declib::BilinearOperator::differentiability` per argument;
- :cpp:func:`declib::NaryOperator::differentiability` per input;
- :cpp:func:`declib::PointwiseMap::differentiability`: the built-in
  functions are exact to any order, except :math:`|x|`, whose first
  derivative is that of the active branch.

A graph reports the weakest node on the paths from the leaves to the
outputs: :cpp:func:`declib::derivative_quality` for expressions with
respect to any leaves (arguments or parameters),
:cpp:func:`declib::ComposedOperator::derivative_quality` with respect to
the arguments (computed once per order), and
:cpp:func:`declib::ComposedFunctional::derivative_quality` for a
functional, whose maxima, minima and absolute values of scalars are
piecewise. The second order is read off the derivative graph: it is the
weaker of the first order and the first order of the adjoint graph, so it
reports exactly what a second-order adjoint built from the graph gives.
Linear and multilinear graphs and the smooth pointwise functions are exact
to any order; a node that only applies a Jacobian at the point (nonlinear
operators, WENO-type interior products, :math:`|x|`, :math:`\min`,
:math:`\max`) makes the second order approximate, since the Jacobian of
that node is not available.

.. code-block:: cpp

   auto G = ComposedOperator::create(pointwise::exp((*w)(f, g)) * f, {f, g});
   G->derivative_quality(1);   // DerivativeQuality::Exact
   G->derivative_quality(2);   // DerivativeQuality::Exact
   derivative_quality({pointwise::abs(f) + g}, {f});   // DerivativeQuality::Piecewise

.. code-block:: python

   G = dl.ComposedOperator(pw.exp(w(f, g)) * f, [f, g])
   assert G.derivative_quality(2) == dl.DerivativeQuality.EXACT
   assert dl.derivative_quality(pw.abs(f) + g, [f]) == dl.DerivativeQuality.PIECEWISE

``has_exact_jacobian()`` keeps its meaning, so the solvers' choice between
Newton's method and Jacobian-free Newton–Krylov does not change. The
built-in :math:`|x|`, :math:`\min` and :math:`\max` count as exact there and
in ``Linearization::Exact`` (they always have, with the derivative of the
branch they take at the kink); ``derivative_quality()`` reports them as
``Piecewise``.

Linearization kinds
-------------------

:cpp:enum:`declib::Linearization` selects which derivative a Jacobian,
tangent, adjoint or gradient uses:

- ``Exact``: the true derivative; ``TypeError`` names a node without one.
- ``Piecewise``: the true derivative where a node has one, else the
  derivative of its active branch; ``TypeError`` names a node with neither.
  The nodes' own rules (``Expr::linearized()``) are ignored, as with
  ``Exact``.
- ``Approximate``: each node's own rule (exact, piecewise, approximate or
  frozen), the cheaper operator for Picard iterations and preconditioners.
- ``Frozen`` is a rule for one node, not a kind: the node's derivative is
  dropped.

Operators give the active-branch derivative through
:cpp:func:`declib::NonlinearOperator::piecewise_jacobian` and
:cpp:func:`declib::BilinearOperator::piecewise_jacobian_left` /
:cpp:func:`declib::BilinearOperator::piecewise_jacobian_right` (each the
exact Jacobian where there is one). The library's piecewise-smooth
operators:

- **Interior products in the form**
  (:cpp:func:`declib::InteriorProduct::piecewise_jacobian_right`): the
  derivative of the reconstruction through
  :cpp:func:`declib::InteriorProduct::derivative_in_form`, exact for the
  differentiable rules, of the active branch for the sharp and adaptive TENO
  cutoffs, the slope limiters (also on blocks), MP5, PPM, the MP clip and
  THINC-BVD. Not with a face bound, a limiter that reads a reference state, a
  mixing ratio without a ratio reference, or an epsilon of
  ``EpsilonScale::DomainMean`` (the presets ``WENO3`` and ``WENO5``, and the
  WENO5 fallback of MP5 and PPM next to walls and irregular cells): the
  derivative holds that epsilon fixed, which is not the derivative of any
  branch. Set ``ReconstructionOptions::epsilon_scale`` to ``Fixed`` to get
  the active branch.
- **Interior products in the velocity**
  (:cpp:func:`declib::InteriorProduct::piecewise_jacobian_left`): with the
  ``UpwindSwitch::Sign`` switch on pencil stencils, without a face bound,
  reference state or mixing ratio, the upwind side is constant away from
  :math:`u = 0` and the face values do not depend on the velocity there, so
  the frozen derivative ``approximate_jacobian_left()`` is the derivative of
  the active branch. Smooth switches and block stencils keep it approximate.
- **Lie derivatives** (:cpp:func:`declib::LieDerivative::piecewise_jacobian`):
  the graph's Jacobian with ``Linearization::Piecewise``, also on forms with
  cut cells.

The active-branch derivative passes a Taylor test at points where a small
step keeps the branch: smooth data, velocities away from zero.

.. code-block:: cpp

   auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::teno(5));   // sharp cutoff
   ip->differentiability(1);                       // Piecewise in the form
   auto e = Expr::argument(V, "a");
   auto G = ComposedOperator::create((*ip)(Expr::parameter(X), e), {e});
   G->jacobian(a, Linearization::Exact);          // throws TypeError
   auto J = G->jacobian(a, Linearization::Piecewise);

Derivative operators
--------------------

A :cpp:class:`declib::ComposedOperator` :math:`G(x_0, x_1, \dots)` builds
and keeps three operators of its derivative graphs, with respect to any
leaves :math:`z_l` (by default its arguments):

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Operator
     - Arguments
     - Outputs
   * - :cpp:func:`~declib::ComposedOperator::tangent_operator`
     - :math:`x`, one direction :math:`\dot z_l` per leaf
     - :math:`\sum_l \partial G_i / \partial z_l\, \dot z_l` per output
   * - :cpp:func:`~declib::ComposedOperator::adjoint_operator`
     - :math:`x`, one weight :math:`w_i` per output
     - :math:`\sum_i (\partial G_i / \partial z_l)^T w_i` per leaf
   * - :cpp:func:`~declib::ComposedOperator::second_order_adjoint_operator`
     - :math:`x`, :math:`\dot z_l`, :math:`w_i`, :math:`\dot w_i`
     - :math:`DG^T \dot w + (D^2 G[\dot z])^T w` per leaf

The second-order adjoint is the tangent of the adjoint graph along the
directions of the leaves and of the weights. With :math:`\dot w = 0` it is
the vector-Hessian-vector product :math:`(D^2 G[\dot z])^T w`; with the
state and the parameters as leaves its blocks are the products
:math:`F_{UU}`, :math:`F_{UP}`, :math:`F_{PU}` and :math:`F_{PP}` that PETSc's
``TSSetRHSHessianProduct()`` asks for. Each is an ordinary composed
operator: it can be applied, linearized, assembled and differentiated again.

.. code-block:: cpp

   auto G = ComposedOperator::create({(*d)(pointwise::exp((*w)(f, g)) * c), pointwise::log(c * f) * g}, {f, g});
   auto T = G->tangent_operator();                  // (f, g, df, dg)
   auto A = G->adjoint_operator();                  // (f, g, w0, w1)
   auto S = G->second_order_adjoint_operator();     // (f, g, df, dg, w0, w1, dw0, dw1)
   auto Tc = G->tangent_operator({c});              // with respect to the parameter c

.. code-block:: python

   T = G.tangent_operator()
   S = G.second_order_adjoint_operator()
   Tc = G.tangent_operator([c])

Checks
------

Two checks verify derivatives numerically; the contract tests run them for
every operator.

- :cpp:func:`declib::check_adjoint`: the dot-product test
  :math:`|\langle A v, w \rangle - \langle v, A^T w \rangle| / (\|A v\|\, \|w\| + \|v\|\, \|A^T w\|)`
  of a linear operator, of the Jacobian of a nonlinear operator (with the
  Jacobian-vector products too), or of the tangent and adjoint operators of a
  composed operator. Round-off for a correct adjoint.
- :cpp:func:`declib::check_second_derivative`: the Taylor remainders
  :math:`|A(x + h v) - A(x) - h\, S(x; v)|_\infty` of the adjoint product
  :math:`A(x) = DG(x)^T w` with :math:`S(x; v) = (D^2 G(x)[v])^T w`, which
  fall by four per halving of :math:`h` when the second derivative is exact,
  and the symmetry :math:`\langle S(x; v), u \rangle = \langle S(x; u), v \rangle`
  to round-off.

.. code-block:: cpp

   Real e = check_adjoint(*G, x, v, w);                         // ~1e-16
   SecondDerivativeCheck r = check_second_derivative(*G, x, v, u, w);
   // r.remainders fall by 4 per halving, r.symmetry ~1e-16

.. code-block:: python

   assert dl.check_adjoint(G, x, v, w) < 1e-12
   remainders, symmetry = dl.check_second_derivative(G, x, v, u, w)

:cpp:func:`declib::NonlinearOperator::check_jacobian` and
:cpp:func:`declib::ComposedOperator::check_jacobian` give the Taylor
remainders of first derivatives.
