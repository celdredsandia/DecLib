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
  ``has_approximate_jacobian()``; order 2 from ``has_second_derivative()``,
  of the quality of order 1; higher orders exact for linear and affine
  operators);
- :cpp:func:`declib::BilinearOperator::differentiability` per argument
  (order 2 from ``has_second_derivative(s, t)`` for the argument with itself
  and with the other one);
- :cpp:func:`declib::NaryOperator::differentiability` per input (order 2
  from ``has_second_derivative(s, t)`` for every input the node reads);
- :cpp:func:`declib::PointwiseMap::differentiability`: the built-in
  functions are exact to any order, except :math:`|x|` and the two step
  functions ``sign`` and ``step``, whose derivatives of every order are those
  of the active branch.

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
Linear and multilinear graphs and the smooth pointwise functions
(:math:`\operatorname{atan2}` and powers of two forms included) are exact
to any order; :math:`|x|`, :math:`\min` and :math:`\max` are piecewise to
any order. A node that only applies a Jacobian at the point and has no
second derivative (a nonlinear operator that declares none, an interior
product of a form of degree below :math:`n` with an epsilon scaled by the
domain mean of the data, or with a smooth upwind switch on block stencils) makes the second order approximate, since the Jacobian of that
node is not available (see `Second derivatives`_).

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

- **Fluxes and cell sources with one budget** (:cpp:func:`declib::FluxLimiter::limit`) and the donor-cell
  flux of several substeps (:cpp:class:`declib::DonorCellFlux`): in the state, the bounds, the fluxes, the sources, the
  carrier and the time step.
- **The limited flux** (:cpp:class:`declib::LimitedFlux`): in the density, both
  fluxes, the time step (a number of a ``GlobalSpace``) and the carrier with its flux,
  through the bounds and the factors, and as ``LieOptions::flux_limiter`` in the density; ``Linearization::Approximate`` holds the factors fixed.
- **Bounds in cells cut by walls** (:cpp:class:`declib::WallFlux`,
  :cpp:class:`declib::RatioLimitedFlux`, and ``LimitedFlux`` with ``WallFluxes``): in every
  input, the exterior values of the velocity, the density and the carrier included; a
  ``LieDerivative`` with a mixing ratio or a flux limiter there in the density, its
  exterior values and the vector field.
- **Interior products in the form**
  (:cpp:func:`declib::InteriorProduct::piecewise_jacobian_right`): the
  derivative of the reconstruction through
  :cpp:func:`declib::InteriorProduct::derivative_in_form`, exact for the
  differentiable rules, of the active branch for the sharp and adaptive TENO
  cutoffs, the slope limiters (also on blocks), MP5, PPM, the MP clip and
  THINC-BVD, and the face bound ``FaceBound::Positive`` on pencils (also
  with an offset reference, whose limiter reads it): the derivative of the
  positivity limiter of every face value and of the clip of the product
  correction, through the bounded values of the targets; the bounds of
  0-forms ``FaceBound::Monotone`` and ``FaceBound::SmoothExtrema`` (its
  widening included), on pencils, blocks and mapped grids; a mixing ratio
  (the derivative through the frozen extrusion node with the carrier,
  below), and a face bound on block, directional and sector stencils
  (through the node, without a reference state). Not with a face bound
  with a reference on blocks, a bounded ratio reference, a stored carrier with
  velocity order 6 and no face bound on pencils, or an epsilon of
  ``EpsilonScale::DomainMean`` where its chain rule does not run (forms of
  degree below :math:`n`, block stencils, the MP clip and THINC-BVD, and the
  WENO5 fallback of MP5 and PPM next to walls and irregular cells): the
  derivative holds that epsilon fixed, which is not the derivative of any
  branch. Set ``ReconstructionOptions::epsilon_scale`` to ``Fixed`` to get
  the active branch. With the smooth rules on :math:`n`-forms (the presets
  ``WENO3`` and ``WENO5`` included) the derivative carries the chain rule
  through the epsilon and is exact (see `Epsilon scaled by the domain
  mean`_).
- **Interior products in the velocity**
  (:cpp:func:`declib::InteriorProduct::piecewise_jacobian_left`): with the
  ``UpwindSwitch::Sign`` switch on any stencil, without a face bound,
  reference state or mixing ratio, the upwind side is constant away from
  :math:`u = 0` and the face values do not depend on the velocity there, so
  the frozen derivative ``approximate_jacobian_left()`` is the derivative of
  the active branch. With a face bound on pencils (also with an offset
  reference its limiter reads) the clip of the product correction reads the
  velocities at the targets: ``approximate_jacobian_left()`` adds the
  derivative of its active branch,
  :math:`\sum_q \partial\theta/\partial u_q \, \delta u_q` times the
  unclipped correction. With a smooth switch
  (``UpwindSwitch::Tanh``, ``UpwindSwitch::Algebraic``) on pencils it is the
  exact derivative (:cpp:func:`declib::InteriorProduct::exact_jacobian_left`):
  it adds the derivative of the switch at every target of the product
  correction of velocity orders 4 and 6, and the weights do not depend on
  the velocity. Block stencils keep it approximate (the switch at the face
  only).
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

The derivative operators evaluate as :math:`G` does
(:cpp:struct:`declib::ComposedOptions`): with ``Evaluation::Compiled`` they
run generated kernels too. The transposes of d, the diagonal stars and
their inverses lower to their rows in gather form, and the local
derivatives of lowered nonlinear nodes to the derivatives of their
statements (see :doc:`../developer/stencil-representation`), so a graph
of those operators and pointwise maps has no node left to evaluate one at
a time, on periodic grids and at walls alike (there the transposes of d on
dual forms also write their data parts, and the sums with data of the
derivative graphs lower). Its
:cpp:func:`~declib::ComposedOperator::apply_jacobian` and
:cpp:func:`~declib::ComposedOperator::apply_jacobian_transpose` with
``Linearization::Exact`` or ``Linearization::Piecewise`` then apply the
compiled tangent and adjoint operators instead of the sweeps of the
linearization (the values agree to round-off); the approximate rule keeps
the sweeps. The assembled Jacobians and their transposes come from a
generated kernel as well, which writes the derivatives of the statements
into the matrix directly (see :ref:`composed-operators`).

Second derivatives
------------------

The derivative graphs hold, for every nonlinear node, a node that applies
its local Jacobian at the point. Differentiating such a graph again needs
the second derivatives of the node, which operators declare and provide:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Operator
     - Second derivatives
   * - :cpp:class:`declib::NonlinearOperator`
     - ``has_second_derivative()``,
       ``apply_second_derivative(x, v1, v2, y)`` (:math:`D^2 F(x)[v_1, v_2]`)
       and ``apply_second_derivative_transpose(x, v, w, z)``
       (:math:`(D^2 F(x)[v])^T w`), on forms and on multi-forms. Zero for
       linear, affine and constant structures; ``TypeError`` otherwise unless
       the operator overrides them.
   * - :cpp:class:`declib::BilinearOperator`
     - ``has_second_derivative(s, t)``,
       ``apply_second_derivative(s, t, a, b, v, u, y)`` and
       ``apply_second_derivative_transpose(s, t, a, b, v, w, z)`` per pair
       of arguments: the partial applications for an operator linear in
       both; :cpp:class:`declib::InteriorProduct` through its frozen
       extrusion node (see `Frozen transport`_).
   * - :cpp:class:`declib::NaryOperator`
     - The same per pair of inputs :math:`(s, t)`. By default zero for an
       input the node does not read, for a linear node and for an input it is
       linear in with :math:`s = t`, and the node itself with the two
       directions in place of inputs :math:`s` and :math:`t` when it is
       linear in both.
   * - Built-in pointwise and value-wise functions
     - Exact; :math:`|x|`, :math:`\min` and :math:`\max` of the active branch
       (zero away from the kink), :math:`\operatorname{atan2}` and
       :math:`x^y` of two forms through their derivatives as expressions.
   * - :cpp:class:`declib::LieDerivative`, operators from composed graphs,
       :cpp:class:`declib::PointwiseMap`
     - From their own graphs, to the quality of their nodes.
   * - :cpp:class:`declib::KineticEnergy`, :cpp:class:`declib::SkewLieDerivative`
     - Exact (quadratic and affine).

The partial derivatives of :math:`x^y` in the exponent,
:math:`x^y \log x`, are not defined at :math:`x = 0` (NaN), where the
kernel's first derivative takes 0; keep the base positive when
differentiating in the exponent.

A composite operator (a Lie derivative, an operator made from a composed
graph) gets its second derivatives from the derivative operators of its own
graph rather than by splicing that graph into the caller's: a Lie
derivative refreshes its velocity and reference state before each use,
which an inlined copy would skip.

:cpp:func:`declib::ComposedOperator::apply_second_derivative` and
:cpp:func:`declib::ComposedOperator::apply_second_derivative_transpose`
apply :math:`D^2 G(x)[v_1, v_2]` and :math:`(D^2 G(x)[v])^T w` through the
tangent of the tangent graph and the tangent of the adjoint graph, with
``Linearization::Exact`` or ``Piecewise``.

.. code-block:: cpp

   auto G = ComposedOperator::create(pointwise::atan2(f, g) + pointwise::abs(f) * g, {f, g});
   G->derivative_quality(2);                                      // Piecewise
   G->apply_second_derivative(x, v1, v2, y, Linearization::Piecewise);
   G->apply_second_derivative_transpose(x, v, w, z, Linearization::Piecewise);

Python operators are differentiable once through the methods they have, and
twice when the subclass implements the two second-derivative methods. A node
of several inputs is a subclass of :py:class:`declib.composed.NaryOperator`:

.. code-block:: python

   class SquareTimes(dl.NaryOperator):          # G(a, b) = a^2 b on 0-forms
       def __init__(self, V):
           self.inputs, self.range = (V, V), V
       def apply(self, x, y): ...
       def is_linear_in(self, s): return s == 1
       def derivative(self, s, x): ...           # a LinearOperator
       def apply_second_derivative(self, s, t, x, v, u, y): ...
       def apply_second_derivative_transpose(self, s, t, x, v, w, z): ...

   G = dl.ComposedOperator(pw.exp(SquareTimes(V)(f, g)), [f, g])
   assert G.derivative_quality(2) == dl.DerivativeQuality.EXACT

.. _differentiation-frozen-transport:

Frozen transport
----------------

The extrusion interior product reads two things from its inputs besides
the values it transports: the upwind side from the vector field and, for
the nonlinear reconstructions (WENO, TENO, limiters), the reconstruction
weights from the form. :cpp:func:`declib::InteriorProduct::frozen_extrusion`
makes both roles explicit inputs of one node,

.. math::

   E(s, \omega; w, \beta),

the extrusion of :math:`\beta` by the velocity :math:`w` with the upwind
side read from :math:`s` and the weights from :math:`\omega`. The
operators of the interior product are partial evaluations of it:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Operator
     - As a frozen extrusion
   * - ``i_X alpha`` (without data)
     - :math:`E(X, \alpha; X, \alpha)`
   * - ``linearization(X, alpha)`` applied to :math:`\beta`
     - :math:`E(X, \alpha; X, \beta)` (Picard)
   * - ``approximate_jacobian_left(X, alpha)`` applied to :math:`w`
     - :math:`E(X, \alpha; w, \alpha)` (sign switch);
       :math:`E(X, \alpha; w, \alpha) + \partial_s E(X, \alpha; X, \alpha)[w]` (smooth switch)
   * - ``derivative_in_form(X, alpha)`` applied to :math:`\beta`
     - :math:`E(X, \alpha; X, \beta) + \partial_\omega E(X, \alpha; X, \alpha)[\beta]`

:math:`E` is bilinear in :math:`(w, \beta)`. With
:math:`\Phi = \langle y, E(s, \omega; w, \beta) \rangle`,
:cpp:enum:`declib::FrozenExtrusionPart` selects the node: the value
(inputs :math:`s, \omega, w, \beta`, in the range), the transpose in the
velocity :math:`\partial_w \Phi` (inputs :math:`s, \omega, \beta, y`, in
the vector space) or the transpose in the form :math:`\partial_\beta \Phi`
(inputs :math:`s, \omega, w, y`, in the form space). The transposes are
coefficient covectors, as everywhere on this page. The exterior values of
:math:`s` and :math:`\omega` set the layout (the upwind side at the
boundary, the stencils and weights next to it, whole cut cells), and in
that layout the exterior values of :math:`w` and :math:`\beta` are data the
node reads where those of the point are (on pencil stencils): the velocity
of :math:`w` is sampled on the stencils of :math:`s`, so
:math:`E(X, \alpha; X, \alpha) = i_X \alpha` with exterior values too.
The transposes return the data parts of their covectors (the exterior
values, and the natural data of the velocity at walls).

Derivatives, in each node:

- in :math:`w`, :math:`\beta` and :math:`y`: exact, the node with the other
  inputs fixed, with matrix-free transposes and kernel assembly;
- in :math:`\omega`: the derivative of the weights by forward-mode
  differentiation of the reconstruction, contracted with the transported
  form (exact for the differentiable rules, of the active branch for the
  piecewise-smooth ones; with an epsilon scaled by the domain mean of
  the data, its chain rule on :math:`n`-forms (see `Epsilon scaled by the
  domain mean`_), else none); zero for the centered and upwind
  reconstructions. On block, directional and sector stencils the weights
  are functions of a few inputs (the indicators, quadratic forms of the
  candidates' coefficients; slopes and the density of the cell, linear), so
  forward mode runs over those inputs and the chain rule through their
  gradients and Hessians gives the same contractions; the Barth-Jespersen
  block limiter differentiates its factor :math:`\phi` at the vertex that
  sets it;
- in :math:`s`: zero, the derivative of the active branch with the sign
  switch on any stencil; with a smooth switch on pencils the exact derivative

  .. math::

     \partial_s E[\dot s] = \sum_r c_r(w)\, \theta'(u_r)\,
     (\lambda^L_r - \lambda^R_r) \cdot \beta_r\; \partial_s u_r[\dot s],

  over the targets :math:`r` of the product correction, with :math:`c_r`
  the velocity coefficient of target :math:`r`, :math:`u_r` the side
  velocity it reads from :math:`s` and :math:`\lambda^{L,R}_r` the weights
  of its two sides (matrix-free, with matrix-free transposes); none with a
  smooth switch on block stencils; zero for the centered reconstruction,
  which reads no side;
- second derivatives: every pair. In :math:`(\omega, \omega)` the second
  derivative of the weights, by forward-mode differentiation over
  forward-mode differentiation of the reconstruction (a ``Dual`` whose
  value and derivatives are ``Dual`` numbers along the first direction),
  contracted with the transported form or applied to a direction; with a
  smooth switch, :math:`\theta''(u_r)` in :math:`(s, s)` and the derivative
  of the weights of both sides in :math:`(s, \omega)`; zero in the pairs
  with :math:`s` under the sign switch. The quality is that of the first
  derivatives of the pair (piecewise for the sharp TENO cutoff and the
  limiters, exact for the smooth rules with a fixed epsilon or with the
  chain rule through a domain-mean one).

Epsilon scaled by the domain mean
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``EpsilonScale::DomainMean`` (the presets ``WENO3`` and ``WENO5``,
every rule of order 3, and the family when chosen) the epsilon of the
weights is a function of the form the weights read: per axis :math:`b` and
fiber component :math:`c`,

.. math::

   \epsilon_{bc}(\omega) = \epsilon\, s_{bc}(\omega) + \epsilon_0, \qquad
   s_{bc}(\omega) = \frac{1}{N_b} \sum_{\text{pairs}} \bigl(\delta_b \omega_c\bigr)^2,

the mean over the :math:`N_b` pairs of neighbouring cells along :math:`b`
of the squared differences of the densities, and :math:`\epsilon_0 =
10^{-100}`. Its derivative couples every cell of the domain to every
output, a term of rank one per :math:`(b, c)`. When every output reads
one epsilon (the interior products of :math:`n`-forms on pencil stencils:
each target has one direction), the frozen extrusion node carries it
without a derivative of the kernel in epsilon: the weights are invariant
under :math:`(\omega, \epsilon) \to (t\omega, t^2\epsilon)` (the smoothness
indicators are quadratic in :math:`\omega`), so by Euler's relation the part
:math:`E_k` of the node that reads :math:`\epsilon_k` has

.. math::

   \partial_{\epsilon_k} E_k = -\frac{\partial_\omega E_k[\omega]}{2\epsilon_k},

and its second derivatives in :math:`\epsilon_k` follow the same way from
those in :math:`\omega`. The derivative in :math:`\omega` is then

.. math::

   \frac{dE}{d\omega}[o] = \partial_\omega E[o]
   - \sum_k \frac{\epsilon_k'(\omega)[o]}{2\epsilon_k}\, \partial_\omega E_k[\omega],
   \qquad \epsilon_k'(\omega)[o] = \frac{2\epsilon}{N_b} \sum_{\text{pairs}}
   \delta_b \omega_c\, \delta_b o_c,

the kernel's derivative with the epsilon held fixed plus a matrix-free
term of rank :math:`K` (the number of epsilons; its transpose scatters
the gradient of :math:`\epsilon_k`), and the second derivatives in every
pair with :math:`\omega` add the terms of the chain rule in the same way.
:math:`E_k` is :math:`E` with a mask on its outputs (the value) or on its
linear input in the range (the transposes), so a weighted sum over
:math:`k` is one evaluation. The derivatives of the interior product in
the form (``derivative_in_form``, ``exact_jacobian_right``) add the same
rank-:math:`K` term; its Hessian in the form adds the chain terms to the
kernel's (Euler's relation for :math:`i_X \alpha`, of degree 1 in
:math:`\alpha`, so forms with exterior values keep it), and its second
derivatives in pairs with :math:`X` go through the node; so
the WENO3 and WENO5 presets are exact on :math:`n`-forms, first and
second order, also through Lie derivatives and ``frozen_apply``. Forms of
lower degree (several directions per target, each with its own epsilon),
block stencils, the MP clip, THINC-BVD, mixing ratios and reference states
keep the epsilon fixed (approximate in :math:`\omega`).

The rank-:math:`K` term couples every cell to every output, so the exact
Jacobian is a dense matrix once assembled. The interior product says so
(``has_dense_jacobian_right``, and ``has_dense_jacobian`` for Lie
derivatives, nodes and graphs), and graphs keep the frozen-epsilon Picard
derivative of such a node in ``Linearization::Approximate`` although it
has an exact one, so the approximate Jacobian stays sparse;
``Linearization::Exact`` and ``Piecewise`` give the exact derivative,
best applied matrix-free. ``JacobianMode::Auto`` of a nonlinear problem
resolves to ``ExactMatrixFree`` for such operators (see :doc:`solvers`).

``Linearization::Approximate`` drops the derivatives in :math:`s` and
:math:`\omega`, the Picard linearization of the interior product. A model
that freezes sides and weights at one state and transports another with
them (a bracket with a frozen transport, a Picard iteration) is then
differentiable in the frozen state, and an implicit scheme can use Newton's
method on it with ``Linearization::Piecewise``. ``frozen_apply`` of the
linearizations of an interior product lowers to these nodes (see
:doc:`products`); the lowered nodes keep the
approximate linearization of ``frozen_apply``, the operand only. Reference
states are refused (``TypeError``).

A face bound (``FaceBound::Positive``, ``Monotone`` or ``SmoothExtrema``;
the formulas are those of ``Positive`` on pencils) makes the weights of the
node the bounded ones: the positivity limiter of every target's face value
and the clip :math:`\theta` of the product correction,

.. math::

   E = \sum_{q,r} u_q(w) \big(C_0 + \theta(s, \omega) C_c\big)_{qr}
       \, \lambda_r(\omega) \cdot \beta_r ,
   \qquad
   \theta = \operatorname{clip}\Big(a_0, a_0 + \frac{\sum_{q,r} u_q(s) (C_c)_{qr} a_r}{u_0(s)},
             0, \kappa \max(a_{\mathrm{up}}, 0)\Big),

with :math:`a_r(\omega)` the bounded face values and :math:`a_{\mathrm{up}}`
the upwind density at the face. :math:`\theta` reads the side velocities, so
under the sign switch the derivative in :math:`s` is not zero: it is the
derivative of the active branch of the clip (``DerivativeQuality::Piecewise``),
with second derivatives in every pair (:math:`\theta`'s Hessian in
:math:`(s, s)`, its mixed derivative in :math:`(s, \omega)`). The weight
derivatives in :math:`\omega` differentiate the bounded values and
:math:`\theta` by a second-order dual number over :math:`a_r`,
:math:`a_{\mathrm{up}}` and :math:`u_q(s)`. A face value that the limiter
holds at a bound (0 or :math:`\kappa a_{\mathrm{up}}`, to round-off) is
taken as that bound, so that a correction between targets held at the
same bound is zero rather than round-off whose sign would switch
:math:`\theta` between 0 and 1. A smooth switch with a face bound has no
derivative in :math:`s`.

With a mixing ratio (``MixingRatio``, pencil, block, directional and sector
stencils) the node takes the carrier
:math:`\rho` as a fifth input, :math:`E(s, \omega; w, \beta; \rho)`, and
:math:`i_X \alpha = E(X, \alpha; X, \alpha; \rho)`. The face ratio of
each target (its weights :math:`\mu_r(\omega, \rho)`, from the carrier's
face value with its face bound and the clip of the ratio into its interval,
whose ends are minima and maxima of neighbouring cell ratios) and the
coefficients of the product correction (the clips of the carrier's
correction and of the ratio's, which read the side velocities) are functions
of the densities of :math:`\omega` and :math:`\rho` at the targets and of
the velocities of :math:`s`,

.. math::

   E = \sum_{q,r} u_q(w)\, C_{qr}(s, \omega, \rho)\,
       \mu_r(\omega, \rho) \cdot \beta_r ,

trilinear as :math:`\langle y, E \rangle` in the covector :math:`y`,
:math:`w` and :math:`\beta`. Every derivative of the node and of its two
transposes, first and second, is a gradient of a derivative of that scalar
along at most two directions in :math:`(s, \omega, \rho)`, which the
kernel computes face by face by forward mode over forward mode through the
reconstructions and clips of the face
(``InteriorKernel::apply_limited_derivative``): the derivatives of the active
branch (``DerivativeQuality::Piecewise``) in :math:`s` (the sign switch),
:math:`\omega` and :math:`\rho`, with second derivatives in every pair.
None with a smooth switch in :math:`s`, with an epsilon of
``EpsilonScale::DomainMean`` in :math:`\omega` and :math:`\rho` (no chain
rule through it here), or with
velocity order 6 without a face bound on pencils (the sixth-order product
correction reaches more targets than the face's dual numbers hold). With the
volume form as the carrier (``MixingRatio::volume()``) the node has no fifth
input: the carrier's densities and face value are the constant 1. The bounds of
``RatioNeighbourhood::Star`` and ``Block`` read cells beside the pencil: their
minimum and maximum is one cell each, whose density enters the interval and
gets the derivative of that branch. The interior
product itself holds its carrier: its Jacobians and second derivatives are
those of the node in :math:`X` and :math:`\alpha` with the carrier fixed,
and ``InteriorProduct::with_carrier(X, alpha, rho)`` puts the node in a
graph with the carrier as an input. As with a face bound, values the
limiters hold at a bound count as that bound: the carrier's face value at 0
or :math:`\kappa \rho_{\mathrm{up}}`, a clipped face ratio at the end of
its interval, the carrier's clipped flux. The derivatives divide by the
carrier's face values and flux, so they grow, and their round-off with them,
where the carrier is small.

On block, directional and sector stencils a face bound (without a
reference state) gets the same node, without the carrier. There the limiters
of a face read a few numbers of the unlimited reconstructions: the face value
:math:`a_0`, the product derivatives :math:`a_t`, the upwind density, and
with a mixing ratio the same of the carrier and the pencil cells of the
ratio interval. The limited flux is

.. math::

   E = u_0(w)\, C_0 \cdot B + \sum_t k_t \big(u_{t+}(w) - u_{t-}(w)\big)\, C_t \cdot B ,
   \qquad B = \big(\lambda(\omega), \partial_1\lambda(\omega), \partial_2\lambda(\omega),
   e_{\mathrm{up}}\big) \cdot \beta ,

with coefficients :math:`C` that are functions of those numbers and of the
side velocities. The kernel differentiates :math:`C` by forward mode over
forward mode in them, and chains to the densities through the weight
derivatives of the block reconstructions (the gradients, contractions and
Hessian actions of the block weight modes), one unlimited reconstruction
per mode. The value path evaluates the same coefficients, with the values
at a clip snapped to its bound.

.. code-block:: cpp

   // i_X alpha with the carrier rho an argument of the graph (differentiable in all three).
   const Expr X = Expr::argument(XS), a = Expr::argument(V), rho = Expr::argument(V);
   const auto G = ComposedOperator::create({ipm->with_carrier(X, a, rho)}, {X, a, rho});

.. code-block:: python

   G = dl.ComposedOperator(ipm.with_carrier(X, a, rho), [X, a, rho])

.. code-block:: cpp

   const auto E = ip->frozen_extrusion();             // E(s, omega; w, beta)
   const Expr X = Expr::argument(XS), a = Expr::argument(V), b = Expr::argument(V);
   // The transport of b with the side and the weights of (X, a): Picard in a, Newton in all three.
   const auto G = ComposedOperator::create({(*E)({X, a, X, b})}, {X, a, b});
   G->apply_jacobian(x, v, y, Linearization::Piecewise);

.. code-block:: python

   X, a, b = dl.Expr.argument(XS), dl.Expr.argument(V), dl.Expr.argument(V)
   G = dl.ComposedOperator(ip.frozen_extrusion(X, a, X, b), [X, a, b])
   Tf = ip.frozen_extrusion(X, a, X, dl.Expr.argument(ip.range), part="transpose_in_form")

The interior product itself, :math:`i_X \alpha = E(X, \alpha; X, \alpha)`,
has its second derivatives through the node
(:cpp:func:`declib::InteriorProduct::apply_second_derivative`): in
:math:`(X, X)` and :math:`(X, \alpha)` the sums of those of :math:`E` over
the inputs each argument fills, which read no exterior values of the forms
(``TypeError`` for a vector field or form with exterior values); in
:math:`(\alpha, \alpha)` the Hessian of the face densities in the form,
exterior values included (the second derivative of
``derivative_in_form()``). So interior-product nodes of graphs and Lie
derivatives with nonlinear reconstructions (their cut-cell nodes on
bounded grids included) are twice differentiable where the first
derivatives in the form and the side are: pencil, block, directional and
sector stencils (the sign switch on blocks), face bounds and mixing ratios
on every stencil, no epsilon of ``EpsilonScale::DomainMean`` or reference state. Block stencils resolve ``EpsilonScale::Auto`` to the domain mean, so
set ``epsilon_scale`` to ``Fixed`` there for derivatives in the form.

.. code-block:: cpp

   ip->apply_second_derivative(1, 1, X, alpha, v, u, y);   // D2_alpha i_X alpha [v, u]
   LieDerivative::create(X, V, weno_z)->differentiability(2); // DerivativeQuality::Exact

.. code-block:: python

   y = ip.apply_second_derivative(1, 1, X, alpha, v, u)
   z = ip.apply_second_derivative_transpose(1, 1, X, alpha, v, w)

.. _differentiation-lowered-transports:

Frozen Lie-derivative transports
--------------------------------

A Lie–Poisson bracket transports with operators frozen at the state: the
velocity Jacobian :math:`w \mapsto L_w m` of
``LieDerivative::vector_field_jacobian(m)``, the closed transport
:math:`d P K` with :math:`K` an ``approximate_jacobian_left()`` and
:math:`P` the boundary projection, sums of them, their transposes and their
pairing adjoints. :cpp:func:`declib::frozen_apply` lowers all of them to
nodes of the coefficient expressions, so the bracket is differentiable in
the frozen state:

- the linearizations of an interior product become its frozen extrusion
  node (`Frozen transport`_); a bilinear scheme's velocity Jacobian
  :math:`w \mapsto i_w \alpha` becomes the same node, which then reads
  neither the side nor the weights (exact derivatives);
- ``vector_field_jacobian()`` lowers its parts: :math:`d\, i_w \alpha` and
  :math:`i_w\, d\alpha` with :math:`d\alpha` a node of :math:`\alpha`'s
  expression (its exterior values derived as the operator derives them),
  and on tangent and cotangent bundles the fiber term, either the pairing
  adjoint of the transport (``LieFiber::Adjoint``) or the velocity-gradient
  contraction :math:`(\nabla w)^T m` (``LieFiber::Gradient``), a bilinear
  node of :math:`(m, \nabla w)` cell by cell;
- compositions, sums, scalings, transposes and pairing adjoints lower their
  operands, and operators that read no forms (:math:`d`, the covariant
  :math:`d`, boundary projections, identities, the velocity gradient) stay
  linear nodes of themselves. Sums carry the data their operands write, as
  the composite operators do.

An operand that cannot be lowered (a reference state, a coefficient whose
expression is not given) keeps the whole operator a frozen node, with
approximate derivatives. The lowered nodes keep the approximate
linearization of ``frozen_apply``, the operand only, so a Picard iteration
does not change. With the sign switch the derivatives are those of the
active branch (``DerivativeQuality::Piecewise``), with the centered scheme
exact; second derivatives in every pair follow from the nodes.

.. code-block:: cpp

   const OpPtr A = LieDerivative::create(u_frozen, M, weno)->vector_field_jacobian(m_frozen);
   const Expr adv = frozen_apply(A, {{&u_frozen, u}, {&m_frozen, m}}, w);   // differentiable in u, m and w

.. code-block:: python

   A = dl.LieDerivative(u_frozen, M, weno).vector_field_jacobian(m_frozen)
   adv = dl.frozen_apply(A, [(u_frozen, u), (m_frozen, m)], w)

.. _differentiation-density-velocity:

Density-weighted velocity
-------------------------

``DensityWeightedVelocity`` applied to expressions,
:cpp:func:`declib::DensityWeightedVelocity::operator()`, is the node
:math:`X = F / \bar\rho` of the flux and the density (the velocity of a
curl-form or flux-form model). It is linear in :math:`F`; the face density
:math:`\bar\rho` is linear in :math:`\rho`, and :math:`X` is
:math:`F / \bar\rho` (order 2) or :math:`(F_f - C_f) / \bar\rho_f` with the
product correction :math:`C_f = \sum_c \Delta_c \bar\rho\, \Delta_c (F /
\bar\rho) / \mathrm{div}_c` (order 4), a rational function of the face
densities of a few neighbouring faces. Its first and second derivatives in
both arguments are exact (``DerivativeQuality::Exact`` at every order),
computed face by face with a number that carries two directions and their
product, on rectilinear and structured mapped geometries. The stencils are
those of the point; natural data and exterior values of :math:`F` and
:math:`\rho` are data that the derivatives hold fixed.

.. code-block:: cpp

   const auto W = DensityWeightedVelocity::create(FS, RS, 4);
   const Expr X = (*W)(F, rho);

.. code-block:: python

   X = dl.DensityWeightedVelocity(FS, RS, order=4)(F, rho)   # F, rho expressions

TRiSK nodes
-----------

The TRiSK PV flux and the depth upwinding read inputs that their operators
hold frozen: :cpp:class:`declib::TriskQ` the velocity (APVM and WENO edge
values), :cpp:class:`declib::MassFluxRatio` the mass and the flux.
:cpp:func:`declib::TriskQ::node` and :cpp:func:`declib::MassFluxRatio::node`
make them inputs of graph nodes, with the derivatives the operators have:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Node
     - Derivatives
   * - :math:`Q(\tilde q; u)\, \tilde F`
     - exact in :math:`\tilde F` and in :math:`\tilde q` (for WENO
       ``exact_jacobian_left()``, the weights differentiated; ``Approximate``
       freezes them, ``linearization()``); in :math:`u` none for centered, ``velocity_derivative()``
       for APVM and for WENO with ``QWenoUpwind::Smooth`` (piecewise: exact
       away from edges with :math:`v_e = w_e = 0`), zero for WENO with
       ``QWenoUpwind::Sign``, which reads only the signs (piecewise)
   * - :math:`r(\tilde h, \tilde F) \odot G`
     - exact in :math:`G`; in :math:`\tilde h` ``exact_mass_derivative()``
       (for WENO the weights differentiated; ``mass_derivative()`` freezes
       them), none for centered (:math:`r = 1`); zero in :math:`\tilde F`,
       which enters through its signs only (piecewise)

``MassFluxRatioPart::Gradient`` scales a straight 1-form, the factor of the
gradient term :math:`r \odot dB` of the shallow water equations, so both
uses of the ratio share its inputs. ``Linearization::Approximate`` freezes
the velocity of :math:`Q` and the flux of :math:`r`. The nodes hold their
operators on forms of their own and copy the inputs into them when they
change.

.. code-block:: cpp

   const Expr q = Expr::argument(T0), F = Expr::argument(T1), u = Expr::argument(S1), h = Expr::argument(T2);
   const Expr pv_flux = (*TriskQ::node(T1, {.edge = QEdgeReconstruction::Apvm}))({q, F, u});
   const Expr mass_flux = (*MassFluxRatio::node(T1, {.reconstruction = DepthReconstruction::Upwind}))({h, F, F});

.. code-block:: python

   pv_flux = Q.node(q, F, u)                     # Q a TriskQ: its options, the velocity as an input
   mass_flux = dl.MassFluxRatio.node(h, F, F, reconstruction=dl.DepthReconstruction.UPWIND)

The boundary closures of the shallow water equations are nodes too
(:cpp:func:`declib::TriskWallClosure::wall_bernoulli_node`,
``radiation_bernoulli_node``, ``circulation_tendency_node``,
:cpp:func:`declib::TriskOpenBoundary::open_pv_node`,
``radiation_flux_node``, ``slot_flux_node``; see :doc:`products`). They write natural data
(wall Bernoulli values, the wall circulation tendency, open-edge PV values,
slot fluxes) and read the data of their inputs, so their derivatives and
transposes carry data parts. They are exact in every input except the flux
where it picks an upwind side (piecewise: the derivative of the active
branch), and the radiation flux node has exact second derivatives in
:math:`(\tilde q, \tilde F)`.

Boundary data and essential data
--------------------------------

Natural boundary data, exterior values and essential data are
differentiable inputs. A form carries its *data* beside its owned values:
natural boundary data on the extended dual boundary cells (including the
cells beyond two or three walls, which :cpp:func:`declib::Form::set_boundary_values`
derives from the faces) and exterior values on the cells outside the
domain. An operator that reads the data of its argument is affine,
:math:`A x + L_A g`; tangents and covectors carry a data part, so that its
derivatives hold the lift :math:`L_A` too:

- :cpp:func:`declib::with_boundary_values` and
  :cpp:func:`declib::with_exterior_values` are linear in the form and the
  data together. Their tangent takes the data of the direction of the data
  input; their adjoint returns the data part of the covector to the data
  input, for natural data as a form of the boundary space.
- :cpp:func:`declib::boundary_values` reads the data back as a form of the
  boundary space; its adjoint gives a covector with a data part only.
- A linear operator applied to a tangent with data computes
  :math:`A \dot x + L_A \dot g` with its ordinary ``apply``. Its
  ``apply_transpose`` returns :math:`A^T w` with the data part
  :math:`L_A^T w` where :cpp:func:`declib::LinearOperator::has_data_transpose`
  holds; :cpp:func:`declib::Form::data_dot` pairs data parts, counting each
  cell outside the domain once on any number of ranks (periodic images and
  copies on other ranks included), so the dot-product test reads
  :math:`\langle A x, w \rangle = \langle x, A^T w \rangle + \langle g, (A^T w)_{\mathrm{data}} \rangle`.
- Value semantics do not change: a pointwise combination such as
  ``a + b`` or ``2 * a`` drops data, as :cpp:func:`declib::Form::axpy` does.
  Only derivative sums (tangents summed over inputs, covectors accumulated
  over consumers) add data parts.
- :cpp:func:`declib::with_natural_values` is affine
  (:cpp:func:`declib::NaryOperator::is_affine`): the data the space declares
  are its constant part, and its derivative drops the natural data of the
  direction. A graph that puts data given as parameters on its argument is
  therefore ``Structure::Affine``, and ``LinearProblem`` moves the data to
  the right-hand side.

Every operator states which data it reads and writes
(:cpp:func:`declib::LinearOperator::reads_boundary_data`,
``reads_exterior_values``, ``writes_boundary_data``,
``writes_exterior_values``, and ``reads_data()`` / ``writes_data()`` /
``has_data_derivative()`` of nonlinear, bilinear and n-ary operators). These
have transposes with the data parts:

- the exterior derivative and the covariant exterior derivative;
- the Hodge stars: the sparse Galerkin and MGD stars from dual forms read
  natural data through their wall columns, and so do the cross-paired stars
  that apply them; the forward cross-paired collocation star writes the
  natural data of its result and its transpose reads those of the covector.
  The inverse direction of a sparse star reads the natural data of its
  *result* (the data the solve holds fixed), which is no dependence on its
  argument; high-order and diagonal stars read no data;
- the cup products (:cpp:class:`declib::CupProduct`,
  :cpp:class:`declib::AdjointCup`, :cpp:class:`declib::WhitneyCup`): each
  states the arguments whose natural data its stencil reaches, and with
  ``BoundaryValues::Trace`` on the dual complex writes those of its result.
  Those data include the cells beyond two walls derived from the faces and
  the owned values, so the transposes read the covector through the
  transpose of that derivation;
- the TRiSK operators: the slot columns of :cpp:class:`declib::TriskW` and
  :cpp:class:`declib::TriskQ` (open faces), and the edge values and wall
  rule of :cpp:class:`declib::TriskQ` that reach the boundary data of
  :math:`\tilde q` (``QWallRule::BoundaryData``); its velocity derivative
  reads data as its Hodge star does; the closure nodes of
  :cpp:class:`declib::TriskWallClosure` and
  :cpp:class:`declib::TriskOpenBoundary` read and write data site by site.

Traces and pointwise maps read no data. The transport operators take
their data as inputs too:

- the extrusion interior product reads the exterior values of the form in
  its reconstruction (densities and weights next to the walls, whole cut
  dual cells) and those of the vector field on the velocity stencils beside
  the walls, and the natural data of the vector field (the velocity at wall
  faces). On pencil stencils without a mixing ratio, a reference state or,
  for forms above degree 1, a face bound
  (:cpp:func:`declib::InteriorProduct::has_data_derivative`)
  its derivatives in both arguments carry them: inflow data and the
  velocity outside the domain are differentiable inputs, to second order in
  the form. The layout (which cells a sample reads) follows the point: a
  derivative at a form with exterior values reads those of the direction as
  data, one at a form without reads none;
- the Lie derivatives (:cpp:class:`declib::LieDerivative`: the cut-cell
  flux divergence of densities on the dual complex, whose inflow pieces of
  the boundary fluxes are linear in the inflow data, and :math:`i_X d` of
  the other forms, where :math:`d` on a cut cell reads the trace of the
  form extrapolated from the inflow data) and the skew-symmetric
  Lie derivative, whose SAT term and strong inflow condition
  (:cpp:func:`declib::impose_inflow`) are linear in the exterior values on
  the cells of the boundary planes.

Elsewhere (block stencils, mixing ratios, reference states, face bounds
above degree 1, the adjoint interior product, and the pairs with the vector field of the second
derivatives) data that depend on a leaf throw ``TypeError`` naming the
node in ``tangent``, ``adjoint`` and the exact and piecewise Jacobians, and
``Linearization::Approximate`` freezes them (no derivative through the
nodes that put the data on a form). Corners and values that an operator
derives from the owned values of its argument stay part of the linear
part. ``ComposedOperator::as_linear()`` applies by evaluating the graph,
whose interior products read exterior values in the layout the input sets,
so its transpose has data parts only for graphs that read no exterior
values; ``jacobian()`` at a point gives them.

Essential data are owned values.
:cpp:func:`declib::essential_data` returns the values the essential
conditions of a space prescribe as a form to use as a leaf (a parameter
the caller refills, or an argument), and
:cpp:func:`declib::constrained_residual` builds, as one graph, the residual
that ``LinearSolver`` and ``NonlinearSolver`` solve for a space with
essential conditions: :math:`R(x, g) = P\, G(P x + (I - P) g) + (I - P)(x - g)`,
:math:`G` at the constrained point on the free cells and :math:`x - g` on
the constrained ones. At the solver's iterates it equals the residual the
solver evaluates, and it is zero at the solution, so the adjoint of a model
differentiates the residual its solver solved, in :math:`x` and in
:math:`g`.

.. code-block:: cpp

   // A boundary control: the covector of g is a form of the boundary space.
   const Expr x = Expr::argument(V), g = Expr::argument(V->boundary_space()), w = Expr::argument(d->range());
   const auto A = ComposedOperator::create(adjoint((*d)(with_boundary_values(x, g)), w, {x, g}), {x, g, w});
   // Essential data as a leaf and the residual the solver solves.
   auto gd = essential_data(Vc);
   const Expr u = Expr::argument(Vc), ge = Expr::parameter(*gd, "g");
   const Expr R = constrained_residual(F->as_nonlinear(), u, ge);

.. code-block:: python

   A = dl.ComposedOperator(dl.adjoint(d(dl.with_boundary_values(x, g)), w, [x, g])[1], [x, g, w])
   gd = dl.essential_data(Vc)
   R = dl.constrained_residual(F, u, dl.Expr.parameter(gd, "g"))
   y.add_data(1.0, v); v.data_dot(z)       # data parts of tangents and covectors

Material coefficients
---------------------

A material coefficient is an input like any other through
:cpp:class:`declib::MaterialHodgeStar`, the diagonal star (or, with
:cpp:func:`declib::material_mass`, the mass) as a two-input node
:math:`(c, x) \mapsto \star_{w(c)} x` whose first input is the coefficient
as a 0-form (see *Material Hodge star* in :doc:`linear-operators`). Its
derivatives in :math:`c` and :math:`x`, their transposes and the second
derivatives of every pair are exact, so a graph that reads a permittivity,
a conductivity or a diffusivity through it gives tangents, adjoints and
Hessian-vector products in the coefficient field.

.. code-block:: cpp

   const auto S = MaterialHodgeStar::create(V, C);   // C: the 0-forms of the coefficient
   const Expr c = Expr::argument(C, "kappa"), x = Expr::argument(V, "x");
   const auto G = ComposedOperator::create({(*S)({c, x})}, {c, x}, "flux");
   // G->adjoint_operator(...) and G->second_order_adjoint_operator(...) include the coefficient.

.. code-block:: python

   S = dl.MaterialHodgeStar(V, C)
   G = dl.ComposedOperator(S(c, x), [c, x])

Scalar parameters
-----------------

Numbers are inputs through a :cpp:class:`declib::GlobalSpace` (see
*Multi-form spaces* in :doc:`concepts`): an argument or parameter of that
space is a leaf of the graph, and :cpp:func:`declib::component` gives its
number :math:`j` as a :cpp:class:`declib::ScalarExpr`, the pairing
:math:`\langle c, e_j \rangle` with the unit covector. A scalar expression
scales forms (``component(c, 0) * u``), combines with other scalars and
enters functionals, so the tangent, adjoint and second-order adjoint graphs
differentiate in the numbers as in fields; the covector of a number is a
form of the same global space. Scaling a form by a scalar expression has
exact second derivatives in every pair (the scalar's leaves together, a leaf
with the form) where the scalar has, so Hessian-vector products in the
numbers are exact too.

.. code-block:: cpp

   auto G = GlobalSpace::create(M, 2);
   const Expr c = Expr::argument(G, "c"), u = Expr::argument(V, "u");
   const ScalarExpr nu = component(c, 0), k = component(c, 1);
   const auto F = ComposedOperator::create({nu * u + scalar::exp(k) * pointwise::exp(u)}, {c, u}, "F");
   // A misfit with a Tikhonov term on the numbers.
   const auto J = ComposedFunctional::create(0.5 * inner(u, u) * nu + 0.5 * inner(c, c), {c, u});

.. code-block:: python

   G = dl.GlobalSpace(M, 2)
   c, u = dl.Expr.argument(G, "c"), dl.Expr.argument(V, "u")
   F = dl.ComposedOperator(dl.component(c, 0) * u + dl.component(c, 1).exp() * pw.exp(u), [c, u])

Write the values of a global form collectively (``GlobalSpace::form()``, or
``VecSetValues`` followed by the assembly on every rank): a write on rank 0
alone changes the vector's state on rank 0 only, and the next refresh of
its local vector would then run on rank 0 only.

Hessian actions and Riesz representatives
-----------------------------------------

:cpp:func:`declib::ComposedFunctional::hessian_action` applies the Hessian
of a functional, :math:`h_j = \sum_k \partial^2 \mathcal{F} / \partial x_j
\partial x_k\, v_k`: the tangent of its gradient graph, a dual form like the
gradient. :cpp:func:`declib::ComposedFunctional::hessian_covector` gives the
same as coefficient covectors. Both are composed operators built on the
first call, with the functional's options, so a functional created with
``Evaluation::Compiled`` applies them with generated kernels. A gradient or Hessian action is a dual form
(or a covector); optimization methods that work in the :math:`L^2` geometry
of the forms need its Riesz representative :math:`r`, with
:math:`(r, u) = c(u)` for every :math:`u`, which
:cpp:func:`declib::InnerProduct::riesz` gives: the inverse of the star,
diagonal for the diagonal star and a Krylov solve otherwise.

.. code-block:: cpp

   auto F = ComposedFunctional::create(0.5 * inner(u, u) + integral(pointwise::exp(u)), {u});
   Form h = V->dual_space()->zeros();
   F->hessian_action(x, v, h);
   InnerProduct ip(V, HodgeOptions{});
   Form r = ip.riesz(h);                     // the Hessian action as a form of V

.. code-block:: python

   F.hessian_action(x, v, h)
   r = dl.InnerProduct(V).riesz(h)

.. _solved-problems:

Adjoints of solved problems
---------------------------

Solvers are not differentiated, and a solve is never a node of a graph: the
graphs build the residuals and Jacobians that the solvers consume. The
derivative of a quantity that depends on a solution comes from the residual
at the converged solution. For :math:`R(u, p) = 0` solved for :math:`u`,
with :math:`R_u` the Jacobian of the residual graph there, and a functional
:math:`j(p) = J(u(p), p)`:

.. math::

   \text{tangent:}\quad R_u \dot u = -R_p \dot p, \qquad
   \text{adjoint:}\quad R_u^T \lambda = J_u, \quad
   j_p = J_p - R_p^T \lambda .

One :cpp:class:`declib::LinearProblem` on
``R->jacobian(point, 0)`` serves both: :cpp:func:`declib::LinearSolver::solve`
for the tangent and :cpp:func:`declib::LinearSolver::solve_transpose` for the
adjoint, with the same preconditioner. ``apply_jacobian_transpose`` of the
residual graph in all its inputs gives :math:`R_p^T \lambda` in one reverse
sweep. The adjoint is that of the converged residual, not of the Newton
iteration, so a gradient is as accurate as the solve.

A model that would nest a solve inside an expression (an elliptic inversion,
a diagnostic variable, an implicit closure) adds the unknown of that solve as
one more component of a :cpp:class:`declib::MultiForm` and its equation as
one more row of the residual. The derivatives of that coupled residual are
the blocks of the coupled Jacobian and of its transpose, and the solvers
above do the rest. :cpp:func:`declib::inverse` stays a linear operator in
its argument only; it is not differentiable in the coefficients of the
operator it inverts.

Controls in the essential (boundary) data enter through
:cpp:func:`declib::with_essential_values` with the data as a leaf. On a
space without essential conditions, the residual the solvers solve for
:math:`u = g` on the walls,
:math:`P\, G(P u + (I - P) g, c) + (I - P)(u - g)` with :math:`P` =
:cpp:func:`declib::boundary_projection`, is then written out with
:math:`c` and :math:`g` as leaves (:cpp:func:`declib::constrained_residual`
writes the same for an operator of :math:`u` alone), and the transposed
solve runs with ``essential_conditions = false``: the constrained rows are
part of the residual.

The test ``EndToEndGradients`` checks such gradients against central
differences of the whole solve, to :math:`3 \cdot 10^{-8}` relative: a
steady problem :math:`-\nabla \cdot (c \nabla u) + u^3 = f` with controls
in the coefficient and in the boundary data, and explicit and implicit
(backward Euler) time loops of the same equation with the adjoint sweeps

.. math::

   \text{explicit:}\quad \lambda_k = \lambda_{k+1} - \Delta t\, G_u(u_k)^T \lambda_{k+1},
   \qquad
   \text{implicit:}\quad (I + \Delta t\, G_u(u_{k+1}))^T \mu = \lambda_{k+1},\ \lambda_k = \mu,

with :math:`j_c \mathrel{-}= \Delta t\, G_c^T \lambda_{k+1}` (explicit) or
:math:`\Delta t\, G_c(u_{k+1})^T \mu` (implicit). The two schemes' gradients
differ by :math:`O(\Delta t)`, which the test checks by halving the step.

A worked inverse problem
~~~~~~~~~~~~~~~~~~~~~~~~

``examples/inverse_coefficient.cpp`` (and ``inverse_coefficient.py``)
recovers the coefficient :math:`c` of
:math:`-\nabla \cdot (c \nabla u) + u^3 = f` on the unit square
(:math:`32^2` cells, :math:`u = g` on the boundary) from noise-free
observations :math:`d` of :math:`u`, by minimizing

.. math::

   j(c) = \tfrac12 (u(c) - d, u(c) - d) + \tfrac{\beta}{2} (d(c - 1), d(c - 1)),
   \qquad \beta = 10^{-7}.

The coefficient enters through :cpp:class:`declib::MaterialHodgeStar`, so
:math:`R(u, c)` is one graph. The gradient costs one Newton solve and one
transposed solve, and agrees with a central difference of the whole solve to
:math:`1.5 \cdot 10^{-9}`. L-BFGS in the :math:`L^2` inner product
(:cpp:func:`declib::InnerProduct::riesz` turns the covector :math:`j_c` into
a form) lowers the misfit 500 times and the coefficient error from
:math:`8.9 \cdot 10^{-2}` to :math:`1.1 \cdot 10^{-2}` in 40 iterations
(4 s on one core). The residual and the gradient:

.. literalinclude:: ../../examples/inverse_coefficient.cpp
   :language: cpp
   :start-at: const OpPtr d0 = ExteriorDerivative::create(V);
   :end-before: } // namespace

.. literalinclude:: ../../examples/inverse_coefficient.py
   :language: python
   :start-at: d0 = dl.ExteriorDerivative(V)
   :end-before: def norm(a):

.. _cost-of-derivatives:

Cost of derivatives
-------------------

``benchmarks/derivative_benchmark`` (see :doc:`performance-portability`)
times each derivative of a composed operator as a multiple of one evaluation.
On one rank of the development container (2D, :math:`32^2` cells, one
thread):

.. list-table::
   :header-rows: 1
   :widths: 34 11 11 11 11 11 11

   * - Graph
     - tangent
     - adjoint
     - 2nd-order adjoint
     - JVP / VJP sweep
     - Jacobian assembly
     - adjoint-graph Jacobian assembly
   * - :math:`d`, diagonal star
     - 0.9–1.0
     - 0.2–0.3
     - 0.2–0.3
     - 1.3–2.2
     - 11–15
     - 14–21
   * - material star :math:`\star_{w(c)}x` (harmonic)
     - 2.6
     - 2.4
     - 7.9
     - 3.6
     - 13
     - 174
   * - :math:`e^p q`, cups (straight, adjoint, Whitney)
     - 1.7–2.3
     - 1.5–6.9
     - 3.6–14
     - 2.9–6.8
     - 14–28
     - 40–670
   * - :math:`i_X h`, centered (orders 2, 4) / upwind
     - 1.4–2.1
     - 1.7–2.2
     - 3.1–4.7
     - 2.2–3.4
     - 2.2–4.0
     - 9–152
   * - :math:`i_X h`, WENO5-Z / TENO5 / limited (MC)
     - 3.0–4.6
     - 3.1–4.6
     - 14–22
     - 4.1–5.7
     - 4.3–5.4
     - 167–359
   * - shallow-water tendency (centered, WENO5-Z, TENO5 mass flux)
     - 2.0–2.5
     - 2.0–2.5
     - 4.1–9.3
     - 2.7–3.8
     - 4.4–6.1
     - 48–215

Tangents and adjoints cost a few evaluations, and second-order adjoints
(Hessian actions) up to about twenty for the nonlinear reconstructions,
whose second derivatives carry their weights' second derivatives. Small
kernels (:math:`d`, stars, pointwise maps) cost less than the bookkeeping of
a sweep, so their ratios mostly measure that. Assembling a Jacobian costs a
few to a few tens of evaluations. The derivatives of the adjoint graph's
nodes (second derivatives and partial transposes in the point) assemble by
coloring in the pattern of the node's dependencies; their Jacobian is needed
only to solve an adjoint-coupled system with Newton's method, never in a
time loop.

The partial transposes of the bilinear operators (the adjoint of
:math:`b \mapsto B(a, b)` in :math:`a`) apply matrix-free at one to three
times the cost of the forward partial application, so no direct transpose
kernels are needed: the adjoint of a time step costs about what its tangent
does.

With compiled evaluation (``-evaluation compiled`` or ``both``; see
:ref:`composed-operators`) the derivative operators run generated kernels,
the Jacobian sweeps apply them, and the Jacobians assemble from a generated
fill (see :doc:`../developer/stencil-representation`). For graphs whose
nodes all lower, times in milliseconds on one thread (release build, warm
kernel cache):

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10 10

   * - Graph, cells, evaluation
     - evaluation
     - tangent
     - adjoint
     - JVP
     - VJP
     - Jacobian assembly
     - adjoint-graph Jacobian
   * - Laplacian :math:`\star^{-1} d \star d u`, :math:`128^2`, node by node
     - 0.29
     - 0.29
     - 0.23
     - 0.54
     - 0.55
     - 9.5
     - 11.7
   * - same, compiled
     - 0.029
     - 0.028
     - 0.032
     - 0.028
     - 0.032
     - 2.9
     - 2.8
   * - :math:`\star^{-1} d \star d u + u^3 + e^u u`, :math:`128^2`, node by node
     - 0.88
     - 1.20
     - 1.13
     - 2.90
     - 2.72
     - 12.1
     - 23.3
   * - same, compiled
     - 0.34
     - 0.18
     - 0.19
     - 0.18
     - 0.18
     - 2.7
     - 6.9
   * - same, :math:`32^3`, node by node
     - 2.34
     - 2.95
     - 2.60
     - 7.31
     - 6.84
     - 33.2
     - 62.1
   * - same, compiled
     - 0.99
     - 0.51
     - 0.50
     - 0.52
     - 0.53
     - 7.8
     - 18.0

The Jacobian-vector and vector-Jacobian products of a compiled operator cost
what its tangent and adjoint operators cost, about one evaluation or less, against
two to three evaluations for the sweeps; assembly is three to five times
faster than the products of the node matrices. Building the derivative
operators of a compiled graph compiles their kernels the first time (3.5 to
9 s for these graphs, once per kernel cache; a few milliseconds when they are
cached or linked). Graphs with nodes that do not lower yet (cups, interior
products, the material and non-diagonal stars) run those nodes node by node
and keep their node-by-node costs: the shallow-water tendency gains only in
its Jacobian sweeps (2.9 to 2.0 evaluations).

``-part newton`` compares Newton's method with the derivative of the active
branch (``JacobianMode::Piecewise``) to Picard (frozen weights) and
Jacobian-free Newton–Krylov, for one backward Euler step of
:math:`h_t + d\, i_X h = 0` at a CFL number of 2 (:math:`64^2` cells,
GMRES preconditioned by LU, PETSc's default line search, relative tolerance
:math:`10^{-10}`):

.. list-table::
   :header-rows: 1
   :widths: 22 26 26 26

   * - Reconstruction
     - Picard
     - Jacobian-free Newton–Krylov
     - Newton (piecewise)
   * - WENO5-Z
     - 24 steps, 5.0 s
     - 16 steps (178 Krylov), 4.8 s
     - 13 steps, 2.9 s
   * - limited (MC)
     - 22 steps, 1.5 s
     - 22 steps, 1.7 s
     - 22 steps, 1.7 s (the Picard operator)
   * - MP5 (approximate)
     - 3 steps, 0.7 s
     - 2 steps, 0.5 s
     - refused
   * - TENO5
     - stalls near :math:`5 \cdot 10^{-7}`
     - stalls
     - stalls

The sharp cutoff of TENO switches stencils discontinuously, so its residual
jumps and no method converges below the size of the jumps.

Caches
------

The derivative operators of a composed operator are built once per kind and
leaves and kept. A Jacobian node of a derivative graph keeps the local
Jacobian of its operator while the forms of the point keep their values, and
rebuilds it when they change. A composed operator keeps one linearizer per
kind for its Jacobian-vector and vector-Jacobian products, so repeated
products and functional gradients do not rebuild it, and a composed
functional keeps its Hessian operators per kind.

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
  to round-off; for a composed operator (through its derivative operators)
  or for a nonlinear operator with second derivatives (through
  ``apply_second_derivative_transpose()``, whose symmetry is checked against
  ``apply_second_derivative()`` too). The contract tests run it for every
  nonlinear operator that declares second derivatives, and check that the
  others refuse them.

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
