"""Operator expressions and composed operators.

Mirror of the C++ :cpp:class:`declib::Expr` and
:cpp:class:`declib::ComposedOperator`. An :class:`Expr` is a node of a
graph whose leaves are arguments (the unknowns) and parameters (forms
held by reference); calling an operator on an :class:`Expr` builds a node
instead of computing a form:

>>> import declib as dl
>>> from declib import pointwise as pw
>>> topo = dl.StagTopology(cells=(8, 8))
>>> M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
>>> V0 = M.space(0, dl.Orientation.STRAIGHT)
>>> d0 = dl.ExteriorDerivative(V0)
>>> f = dl.Expr.argument(V0, "f")
>>> G = dl.ComposedOperator(pw.exp(f) * f + 2.0 * f, [f])
>>> G.structure
<Structure.NONLINEAR: 'nonlinear'>

The composed operator evaluates the graph, and differentiates it with a
forward sweep (:meth:`ComposedOperator.apply_jacobian`), a reverse sweep
(:meth:`ComposedOperator.apply_jacobian_transpose`) or symbolically
(:meth:`ComposedOperator.jacobian`, which can be assembled).

An operator may have several outputs; it then maps a
:class:`~declib.forms.MultiForm` of its arguments to a
:class:`~declib.forms.MultiForm` of its outputs, and its Jacobian is a
:class:`~declib.operators.MultiOperator`.

Scalar expressions (:class:`ScalarExpr`) reduce expressions to numbers
(:func:`pair`, :func:`inner`, :func:`integral`, :func:`sum_of`,
:func:`max_of`, :func:`min_of`) and combine them; a
:class:`ComposedFunctional` evaluates one and gives its gradient by reverse
mode:

>>> u = dl.Expr.argument(V0, "u")
>>> F = dl.ComposedFunctional(0.5 * dl.inner(u, u) + dl.integral(u) ** 2, [u])
>>> x = V0.zeros()
>>> F.value(x)
0.0
"""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence

from declib import _core
from declib.forms import Form, FormSpace, MultiForm, MultiFormSpace
from declib.operators import (
    BilinearOperator,
    Functional,
    HodgeOptions,
    HodgeScheme,
    LinearOperator,
    MultiOperator,
    NonlinearOperator,
    _hodge,
    _Wrapped,
)

__all__ = [
    "Expr",
    "ComposedOperator",
    "ComposedFunctional",
    "DerivativeQuality",
    "Linearization",
    "NaryOperator",
    "ScalarExpr",
    "Structure",
    "adjoint",
    "boundary_inner",
    "check_adjoint",
    "check_second_derivative",
    "constrained_residual",
    "derivative_quality",
    "essential_data",
    "frozen_apply",
    "boundary_pair",
    "integral",
    "inner",
    "max_of",
    "min_of",
    "pair",
    "quadratic",
    "self_adjoint_defect",
    "sum_of",
    "component",
    "tangent",
    "impose_inflow",
    "boundary_values",
    "with_boundary_values",
    "with_essential_values",
    "with_exterior_values",
    "with_natural_values",
]


class Linearization(enum.Enum):
    """How a node is linearized; mirror of :cpp:enum:`declib::Linearization`."""

    EXACT = "exact"
    """The true derivative."""
    APPROXIMATE = "approximate"
    """The operator's cheaper linearization (for example the frozen WENO weights)."""
    FROZEN = "frozen"
    """The derivative of the node is dropped in approximate Jacobians."""
    PIECEWISE = "piecewise"
    """The true derivative where a node has one, else the derivative of the active branch of a
    piecewise-smooth node (abs, min, max, limiters, sharp TENO); ``TypeError`` where neither exists."""


class DerivativeQuality(enum.Enum):
    """How good a derivative is; mirror of :cpp:enum:`declib::DerivativeQuality`, ordered from best to worst."""

    EXACT = "exact"
    """The true derivative."""
    PIECEWISE = "piecewise"
    """The derivative of the active branch of a piecewise-smooth map (exact away from its switches)."""
    APPROXIMATE = "approximate"
    """An approximation (frozen weights, a dropped term)."""
    NONE = "none"
    """No derivative of this order."""


class Structure(enum.Enum):
    """The structure of a composed operator; mirror of :cpp:enum:`declib::Structure`."""

    CONSTANT = "constant"
    """Does not depend on any argument."""
    LINEAR = "linear"
    """Linear in its arguments, with no constant part."""
    AFFINE = "affine"
    """Linear plus a part that depends on no argument."""
    BILINEAR = "bilinear"
    """Two arguments, linear in each, every term depending on both."""
    NONLINEAR = "nonlinear"
    """Anything else."""


class Expr:
    """A node of an operator expression; mirror of :cpp:class:`declib::Expr`.

    Build leaves with :meth:`argument`, :meth:`parameter` and
    :meth:`constant`, and inner nodes by calling a
    :class:`~declib.operators.LinearOperator`,
    :class:`~declib.operators.BilinearOperator` or
    :class:`~declib.operators.NonlinearOperator` on expressions, with
    ``+``, ``-``, scalar ``*`` and ``/`` (linear combinations, any degree),
    with ``*``, ``/``, ``**`` between expressions or a float added to an
    expression (pointwise, 0-forms and :math:`n`-forms), and with the
    functions of :mod:`declib.pointwise`. Spaces are checked when a node is
    built (``TypeError``). Using the same expression twice shares its node.
    """

    space: FormSpace
    """Space of the node's value."""

    def __init__(self):
        raise TypeError("build expressions with Expr.argument, Expr.parameter, Expr.constant or operators")

    @classmethod
    def _make(cls, impl, space: FormSpace, refs: tuple = ()) -> Expr:
        out = cls.__new__(cls)
        out._impl, out.space, out._refs = impl, space, refs
        return out

    @staticmethod
    def argument(space: FormSpace, name: str = "") -> Expr:
        """A new argument (unknown) in ``space``; list it among the arguments of :class:`ComposedOperator`."""
        return Expr._make(_core.Expr.argument(space._impl, name), space)

    @staticmethod
    def parameter(form: Form, name: str = "") -> Expr:
        """A parameter: ``form`` held by reference, so later changes of it are seen."""
        return Expr._make(_core.Expr.parameter(form._impl, name), form.space, (form,))

    @staticmethod
    def constant(form: Form, name: str = "") -> Expr:
        """A constant: a copy of ``form``."""
        return Expr._make(_core.Expr.constant(form._impl, name), form.space)

    @property
    def name(self) -> str:
        """The node's name."""
        return self._impl.name()

    @property
    def is_argument(self) -> bool:
        """Whether the node is an argument."""
        return self._impl.is_argument()

    def linearized(self, rule: Linearization) -> Expr:
        """This node with linearization rule ``rule`` for approximate Jacobians (a new node)."""
        return Expr._make(self._impl.linearized(rule.value), self.space, self._refs)

    def frozen(self) -> Expr:
        """``linearized(Linearization.FROZEN)``: a constant for approximate Jacobians."""
        return self.linearized(Linearization.FROZEN)

    # Node builders used by the operators' __call__ and by declib.pointwise.
    def _apply_linear(self, op: LinearOperator) -> Expr:
        # A C++ handle when the operator has one; otherwise its Python
        # apply() and apply_transpose() are called back from C++.
        return Expr._make(_core.Expr.python_linear(op, self._impl), op.range, self._refs + (op,))

    def _apply_nonlinear(self, op: NonlinearOperator) -> Expr:
        impl = getattr(op, "_impl", None)
        if isinstance(impl, (_core.PointwiseMap, _core.LieDerivative, _core.NonlinearOperator)):
            node = _core.Expr.nonlinear(impl, self._impl)
        else:  # implemented in Python: called back from C++
            node = _core.Expr.python_nonlinear(op, op.domain._impl, op.range._impl, self._impl)
        return Expr._make(node, op.range, self._refs + (op,))

    @staticmethod
    def _apply_bilinear(op: BilinearOperator, a: Expr, b: Expr) -> Expr:
        return Expr._make(_core.Expr.bilinear(op._impl, a._impl, b._impl), op.range, a._refs + b._refs + (op,))

    def _unary(self, f: str) -> Expr:
        return Expr._make(_core.Expr.unary(f, self._impl), self.space, self._refs)

    def _power(self, p: float) -> Expr:
        return Expr._make(_core.Expr.power(self._impl, float(p)), self.space, self._refs)

    def _as_expr(self, other: Expr | Form | float) -> Expr:
        if isinstance(other, Expr):
            return other
        if isinstance(other, Form):
            return Expr.constant(other)
        from declib import pointwise

        return Expr.constant(pointwise.constant(self.space, float(other)), str(other))

    def _binary(self, op: str, other: Expr | Form | float) -> Expr:
        other = self._as_expr(other)
        return Expr._make(_core.Expr.binary(op, self._impl, other._impl), self.space, self._refs + other._refs)

    def _binary_reversed(self, op: str, other: Form | float) -> Expr:
        return self._as_expr(other)._binary(op, self)

    def _combine(self, coeffs: Sequence[float], exprs: Sequence[Expr]) -> Expr:
        refs = tuple(r for e in exprs for r in e._refs)
        return Expr._make(_core.Expr.combination([float(c) for c in coeffs], [e._impl for e in exprs]),
                          self.space, refs)

    def __add__(self, other) -> Expr:
        if isinstance(other, Expr):
            return self._combine((1, 1), (self, other))
        return Expr._make(_core.Expr.add_scalar(self._impl, float(other)), self.space, self._refs)

    def __radd__(self, other) -> Expr:
        return self.__add__(other)

    def __sub__(self, other) -> Expr:
        if isinstance(other, Expr):
            return self._combine((1, -1), (self, other))
        return self.__add__(-float(other))

    def __rsub__(self, other) -> Expr:
        return (-self).__add__(other)

    def __neg__(self) -> Expr:
        return self._combine((-1,), (self,))

    def __mul__(self, other) -> Expr:
        if isinstance(other, Expr):
            return self._binary("multiply", other)
        if isinstance(other, ScalarExpr):
            return other * self
        return self._combine((float(other),), (self,))

    def __rmul__(self, other) -> Expr:
        return self.__mul__(other)

    def __truediv__(self, other) -> Expr:
        if isinstance(other, Expr):
            return self._binary("divide", other)
        return self._combine((1.0 / float(other),), (self,))

    def __rtruediv__(self, other) -> Expr:
        return Expr._make(_core.Expr.divide_scalar(float(other), self._impl), self.space, self._refs)

    def __pow__(self, other) -> Expr:
        if isinstance(other, Expr):
            return self._binary("pow", other)
        return self._power(float(other))


def _forms(x: Form | Sequence[Form]) -> list[Form]:
    return [x] if isinstance(x, Form) else list(x)


class NaryOperator:
    """A node of any number of inputs, :math:`y = G(x_0, x_1, \\dots)`, implemented in Python.

    Mirror of :cpp:class:`declib::NaryOperator`. Subclass it, set :attr:`inputs` and :attr:`range`,
    and implement :meth:`apply` and :meth:`derivative`; calling an instance on one
    :class:`Expr` per input builds a node of a composed operator, called back from C++ with
    forms that borrow the graph's values (keep no reference to them).

    Its derivative graphs (:func:`tangent`, :func:`adjoint`, Jacobians of a
    :class:`ComposedOperator`) are exact where :meth:`derivative` is. They can be differentiated
    again when the node is linear in the inputs involved (the defaults below) or when the subclass
    implements :meth:`apply_second_derivative` and :meth:`apply_second_derivative_transpose` (and
    :meth:`has_second_derivative` when only some pairs of inputs have one).
    """

    inputs: Sequence[FormSpace]
    """Spaces of the inputs, in order."""
    range: FormSpace
    """Space of the output."""

    @property
    def name(self) -> str:
        """Name used in error messages (the class name by default)."""
        return type(self).__name__

    @property
    def num_inputs(self) -> int:
        """Number of inputs."""
        return len(self.inputs)

    def apply(self, x: Sequence[Form], y: Form) -> None:
        """Compute :math:`y = G(x_0, x_1, \\dots)`."""
        raise NotImplementedError

    def derivative(self, s: int, x: Sequence[Form]) -> LinearOperator:
        """:math:`\\partial G / \\partial x_s` at ``x``, from ``inputs[s]`` to :attr:`range`, holding ``x`` by reference."""
        raise NotImplementedError

    def approximate_derivative(self, s: int, x: Sequence[Form]) -> LinearOperator:
        """A cheaper derivative for preconditioning; defaults to :meth:`derivative`."""
        return self.derivative(s, x)

    def is_linear_in(self, s: int) -> bool:
        """Whether :math:`G` is linear in input ``s`` (default ``False``)."""
        return False

    @property
    def is_linear(self) -> bool:
        """Whether :math:`G` is linear in all its inputs together (default ``False``)."""
        return False

    def depends_on(self, s: int) -> bool:
        """Whether :math:`G` reads input ``s`` (default ``True``)."""
        return True

    def has_exact_derivative(self, s: int) -> bool:
        """Whether :meth:`derivative` is exact for input ``s`` (default ``True``)."""
        return True

    def has_approximate_derivative(self, s: int) -> bool:
        """Whether :meth:`approximate_derivative` is available for input ``s`` (default ``True``)."""
        return True

    def has_second_derivative(self, s: int, t: int) -> bool:
        """Whether the second derivatives in inputs ``s`` and ``t`` are available; symmetric in ``s`` and ``t``.

        Default: true when a subclass implements :meth:`apply_second_derivative`; otherwise as
        :cpp:func:`declib::NaryOperator::has_second_derivative`: an input the node does not read, a
        linear node, an input it is linear in with ``s == t`` (all zero), or two inputs it is linear
        in (the node with the two directions).
        """
        if self._custom_second():
            return True
        return self._default_second(s, t) is not None

    def apply_second_derivative(self, s: int, t: int, x: Sequence[Form], v: Form, u: Form, y: Form) -> None:
        """:math:`y = \\partial^2 G / \\partial x_s \\partial x_t\\, (x)[v, u]`: ``v`` in ``inputs[s]``, ``u`` in ``inputs[t]``."""
        kind = self._require_second(s, t)
        if kind == "zero":
            y.fill(0.0)
            return
        xs = list(x)
        xs[s], xs[t] = v, u
        self.apply(xs, y)

    def apply_second_derivative_transpose(self, s: int, t: int, x: Sequence[Form], v: Form, w: Form,
                                          z: Form) -> None:
        """:math:`z = (\\partial_t \\partial_s G(x)[v])^T w` in ``inputs[t]``: ``v`` in ``inputs[s]``, ``w`` in :attr:`range`."""
        kind = self._require_second(s, t)
        if kind == "zero":
            z.fill(0.0)
            return
        xs = list(x)
        xs[s] = v
        self.derivative(t, xs).apply_transpose(w, z)

    def __call__(self, *inputs: Expr) -> Expr:
        """The node :math:`G(x_0, x_1, \\dots)` of one :class:`Expr` per input."""
        if len(inputs) != self.num_inputs:
            raise TypeError(f"{self.name}: expected {self.num_inputs} inputs, got {len(inputs)}")
        refs = (self,)
        for e in inputs:
            refs = refs + e._refs
        node = _core.Expr.python_nary(self, [V._impl for V in self.inputs], self.range._impl,
                                      self._custom_second(), [e._impl for e in inputs])
        return Expr._make(node, self.range, refs)

    def _custom_second(self) -> bool:
        return type(self).apply_second_derivative is not NaryOperator.apply_second_derivative

    def _default_second(self, s: int, t: int) -> str | None:
        if not self.depends_on(s) or not self.depends_on(t) or self.is_linear:
            return "zero"
        if s == t:
            return "zero" if self.is_linear_in(s) else None
        return "bilinear" if self.is_linear_in(s) and self.is_linear_in(t) else None

    def _require_second(self, s: int, t: int) -> str:
        kind = self._default_second(s, t)
        if kind is None:
            raise TypeError(f"{self.name}: no second derivative in inputs {s} and {t}")
        return kind


class ComposedOperator:
    """An operator given by an expression of other operators.

    Mirror of :cpp:class:`declib::ComposedOperator`. Its arguments are
    listed in order; each must be an :meth:`Expr.argument`. Apply it with
    one form per argument (a single form for a one-argument operator).

    With a list of outputs it computes all of them in one evaluation of the
    graph, sharing common nodes. Such an operator maps a
    :class:`~declib.forms.MultiForm` in :attr:`domain_space` to one in
    :attr:`range_space`, and :meth:`jacobian` at a multi-form is a
    :class:`~declib.operators.MultiOperator` with block :math:`(i, j) =
    \\partial G_i / \\partial x_j`. The one-form interface
    (:meth:`as_linear`, :meth:`as_nonlinear`, ...) needs a single output.

    Parameters
    ----------
    output : Expr or list of Expr
        The expression for the result, or one per output.
    arguments : list of Expr
        The arguments, in order.
    name : str
        Name used in error messages.
    evaluation : {"pernode", "compiled"}, optional
        How to evaluate the graph (:cpp:struct:`declib::ComposedOptions`):
        node by node, or by kernels generated from the graph and compiled
        at run time on first use (``"compiled"``; steps without a kernel
        still run node by node; matrices of Jacobians, linear graphs and
        frozen bilinear arguments are filled by a generated kernel when
        their paths lower). The default comes from the PETSc option
        ``-declib_kernels``, else ``"compiled"``. Kernels linked into the
        extension ahead of time come first: run once with the environment
        variable ``DECLIB_KERNEL_COLLECT`` set to a directory, which
        collects the source of every compiled operator's kernels there, then
        configure DecLib++ with ``-DDECLIB_KERNELS=<directory>`` and rebuild
        the extension (see :doc:`/user-guide/products`).
    row_tile : tuple of int, optional
        Compiled evaluation on host backends: rows per tile along the
        second axis and planes along the third of the generated row loops
        (:cpp:member:`declib::ComposedOptions::row_tile`); ``(1, 1)``, one
        row per parallel iteration, by default.
    schedule : dict or list of tuple, optional
        Compiled evaluation: the schedule of chosen nodes of the graph
        (:cpp:member:`declib::ComposedOptions::schedule`, :cpp:enum:`declib::Schedule`),
        as a dict from expressions to schedules or a list of
        ``(expression, schedule)`` pairs, overriding the cost model: ``"inline"`` recomputes the node's value
        at every offset its readers read it at, ``"materialize"`` writes it
        and starts a new kernel at its first reader, ``"buffer"`` computes it
        once per point into a rolling buffer of the loops that read it (host
        backends), ``"auto"`` leaves it to the cost model. :meth:`explain`
        shows the groups and what each inlines and buffers.
    """

    def __init__(
        self,
        output: Expr | Sequence[Expr],
        arguments: Sequence[Expr],
        name: str = "composed",
        evaluation: str | None = None,
        row_tile: tuple[int, int] = (1, 1),
        schedule: Mapping[Expr, str] | Sequence[tuple[Expr, str]] | None = None,
    ):
        outputs = [output] if isinstance(output, Expr) else list(output)
        args = [a._impl for a in arguments]
        ev = evaluation or ""
        items = schedule.items() if isinstance(schedule, Mapping) else (schedule or [])
        sched = [(e._impl, str(s)) for e, s in items]
        if isinstance(output, Expr):
            self._impl = _core.ComposedOperator(output._impl, args, name, ev, list(row_tile), sched)
        else:
            self._impl = _core.composed_multi([o._impl for o in outputs], args, name, ev, list(row_tile), sched)
        self.domains = tuple(a.space for a in arguments)
        """Spaces of the arguments."""
        self.ranges = tuple(o.space for o in outputs)
        """Spaces of the outputs."""
        self.range = self.ranges[0]
        """Space of the (first) output."""
        self._outputs = outputs
        self._arguments = list(arguments)
        self._domain_space = None
        self._range_space = None
        self._derived = {}

    @classmethod
    def _derived_from(cls, G: ComposedOperator, impl, domains, ranges) -> ComposedOperator:
        out = cls.__new__(cls)
        out._impl, out.domains, out.ranges = impl, tuple(domains), tuple(ranges)
        out.range = out.ranges[0]
        out._outputs, out._arguments, out._parent = [], [], G
        out._domain_space = out._range_space = None
        out._derived = {}
        return out

    @property
    def evaluation(self) -> str:
        """The evaluation of the graph, ``"pernode"`` or ``"compiled"`` (see :cpp:func:`declib::ComposedOperator::evaluation`)."""
        return self._impl.evaluation()

    def explain(self) -> str:
        """The lowered program, and with compiled evaluation where its kernels come from.

        See :cpp:func:`declib::ComposedOperator::explain`. Collective: with
        compiled evaluation it compiles or loads the kernels if that has not
        happened yet.
        """
        return self._impl.explain()

    @property
    def output_expressions(self) -> list[Expr]:
        """The outputs as expressions; see :cpp:func:`declib::ComposedOperator::output_expressions`."""
        return list(self._outputs)

    @property
    def argument_expressions(self) -> list[Expr]:
        """The arguments as expressions; see :cpp:func:`declib::ComposedOperator::argument_expressions`."""
        return list(self._arguments)

    def derivative_quality(self, order: int = 1) -> DerivativeQuality:
        """The quality of the derivatives of order ``order`` with respect to the arguments.

        The weakest node on the paths from the arguments to the outputs; order 2 and above from the
        derivative graphs. See :cpp:func:`declib::ComposedOperator::derivative_quality`.
        """
        return DerivativeQuality(self._impl.derivative_quality(order))

    def _derived_operator(self, which: int, leaves, kind: Linearization) -> ComposedOperator:
        leaves = list(self._arguments if leaves is None else leaves)
        key = (which, kind, tuple(id(l) for l in leaves))
        if key not in self._derived:
            impl = self._impl.derived_operator(which, [l._impl for l in leaves], kind.value)
            spaces = [l.space for l in leaves]
            if which == 0:
                domains, ranges = list(self.domains) + spaces, self.ranges
            elif which == 1:
                domains, ranges = list(self.domains) + list(self.ranges), spaces
            else:
                domains = list(self.domains) + spaces + 2 * list(self.ranges)
                ranges = spaces
            self._derived[key] = (leaves, ComposedOperator._derived_from(self, impl, domains, ranges))
        return self._derived[key][1]

    def tangent_operator(self, leaves: Sequence[Expr] | None = None,
                         kind: Linearization = Linearization.EXACT) -> ComposedOperator:
        """The tangent operator :math:`(x, \\dot z) \\mapsto \\sum_l \\partial G_i / \\partial z_l\\, \\dot z_l`.

        Its arguments are those of this operator followed by one direction per leaf (default: the
        arguments); its outputs are the tangents of the outputs. Kept for later calls. See
        :cpp:func:`declib::ComposedOperator::tangent_operator`.
        """
        return self._derived_operator(0, leaves, kind)

    def adjoint_operator(self, leaves: Sequence[Expr] | None = None,
                         kind: Linearization = Linearization.EXACT) -> ComposedOperator:
        """The adjoint operator :math:`(x, w) \\mapsto \\sum_i (\\partial G_i / \\partial z_l)^T w_i`.

        Its arguments are those of this operator followed by one weight per output; its outputs are one
        coefficient covector per leaf (default: the arguments). See
        :cpp:func:`declib::ComposedOperator::adjoint_operator`.
        """
        return self._derived_operator(1, leaves, kind)

    def second_order_adjoint_operator(self, leaves: Sequence[Expr] | None = None,
                                      kind: Linearization = Linearization.EXACT) -> ComposedOperator:
        """The second-order adjoint :math:`(x, \\dot z, w, \\dot w) \\mapsto DG^T \\dot w + (D^2 G[\\dot z])^T w`.

        Its arguments are those of this operator, one direction per leaf, one weight per output and one
        direction of each weight; its outputs are one covector per leaf. With :math:`\\dot w = 0` it is the
        vector-Hessian-vector product. See :cpp:func:`declib::ComposedOperator::second_order_adjoint_operator`.
        """
        return self._derived_operator(2, leaves, kind)

    @property
    def num_outputs(self) -> int:
        """Number of outputs."""
        return len(self.ranges)

    @property
    def domain_space(self) -> MultiFormSpace:
        """The product of the argument spaces; see :cpp:func:`declib::ComposedOperator::domains`."""
        if self._domain_space is None:
            self._domain_space = MultiFormSpace._from_impl(self.domains, self._impl.domains())
        return self._domain_space

    @property
    def range_space(self) -> MultiFormSpace:
        """The product of the output spaces; see :cpp:func:`declib::ComposedOperator::ranges`."""
        if self._range_space is None:
            self._range_space = MultiFormSpace._from_impl(self.ranges, self._impl.ranges())
        return self._range_space

    @property
    def num_arguments(self) -> int:
        """Number of arguments."""
        return len(self.domains)

    @property
    def name(self) -> str:
        """Name used in error messages."""
        return self._impl.name()

    @property
    def structure(self) -> Structure:
        """The structure found by analysing the graph."""
        return Structure(self._impl.structure())

    @property
    def num_nodes(self) -> int:
        """The number of nodes evaluated per application.

        A chain of pointwise operations on 0- or :math:`n`-forms counts once,
        as it runs as one fused kernel. A value read twice, an output
        or a node with its own rule ends a chain. See
        :cpp:func:`declib::ComposedOperator::num_nodes`.
        """
        return self._impl.num_nodes()

    @property
    def has_exact_jacobian(self) -> bool:
        """Whether every node that depends on an argument has an exact derivative."""
        return self._impl.has_exact_jacobian()

    @property
    def has_dense_jacobian(self) -> bool:
        """Whether a node has an exact derivative that is dense once assembled.

        The approximate linearization keeps the approximate derivative of such nodes, so it stays sparse.
        See :cpp:func:`declib::ComposedOperator::has_dense_jacobian`.
        """
        return self._impl.has_dense_jacobian()

    def apply(self, x: Form | Sequence[Form] | MultiForm, y: Form | MultiForm) -> None:
        """Compute :math:`y = G(x_0, x_1, \\dots)`.

        With multi-forms (any number of outputs) ``x`` is in
        :attr:`domain_space` and ``y`` in :attr:`range_space`.
        """
        if isinstance(x, MultiForm):
            self._impl.apply_multi(x._impl, y._impl)
            return
        self._impl.apply([f._impl for f in _forms(x)], y._impl)

    def __call__(self, *x: Form | MultiForm) -> Form | MultiForm:
        """Apply to one form per argument, or to one multi-form.

        Returns a form for a single output called with forms, otherwise a
        multi-form of the outputs.
        """
        if len(x) == 1 and isinstance(x[0], MultiForm):
            y = self.range_space.zeros()
            self.apply(x[0], y)
            return y
        if self.num_outputs == 1:
            y = self.range.zeros()
            self.apply(list(x), y)
            return y
        xm = self.domain_space.zeros()
        for i, f in enumerate(x):
            xm[i] = f
        return self(xm)

    def jacobian(self, x: Form | Sequence[Form] | MultiForm, argument: int = 0,
                 kind: Linearization = Linearization.EXACT) -> LinearOperator | MultiOperator:
        """The partial derivative with respect to ``argument`` at ``x``; follows later changes of ``x``.

        See :cpp:func:`declib::ComposedOperator::jacobian`. With
        :attr:`Linearization.EXACT` it raises ``TypeError`` if a node has no
        exact derivative. At a multi-form ``x`` it is the whole Jacobian as
        a :class:`~declib.operators.MultiOperator` (``argument`` is not
        used), with ``None`` blocks where an output does not depend on an
        argument.
        """
        if isinstance(x, MultiForm):
            impl = self._impl.jacobian_multi(x._impl, kind.value)
            return MultiOperator._from_impl(x.space, self.range_space, impl)
        return _Wrapped(self.domains[argument], self.range,
                        self._impl.jacobian([f._impl for f in _forms(x)], argument, kind.value))

    def apply_jacobian(self, x: Form | MultiForm, v: Form | MultiForm, y: Form | MultiForm,
                       kind: Linearization = Linearization.EXACT) -> None:
        """:math:`y = DG(x)\\, v` by a forward sweep (forms for one-argument operators, or multi-forms).

        With ``evaluation="compiled"`` and an exact or piecewise ``kind`` it applies the compiled
        :meth:`tangent_operator` instead (see :cpp:func:`declib::ComposedOperator::apply_jacobian`).
        """
        if isinstance(x, MultiForm):
            self._impl.apply_jacobian_multi(x._impl, v._impl, y._impl, kind.value)
            return
        self._impl.apply_jacobian(x._impl, v._impl, y._impl, kind.value)

    def apply_jacobian_transpose(self, x: Form | Sequence[Form] | MultiForm, w: Form | MultiForm,
                                 z: Form | Sequence[Form | None] | MultiForm,
                                 kind: Linearization = Linearization.EXACT) -> None:
        """:math:`z_j = \\sum_i (\\partial G_i / \\partial x_j)^T w_i` for every argument by one reverse sweep.

        ``z`` holds one form per argument (``None`` skips one), or is a
        single form for a one-argument operator, or ``x``, ``w`` and ``z``
        are multi-forms.
        """
        if isinstance(x, MultiForm):
            self._impl.apply_jacobian_transpose_multi(x._impl, w._impl, z._impl, kind.value)
            return
        zs = _forms(z) if isinstance(z, Form) else list(z)
        self._impl.apply_jacobian_transpose([f._impl for f in _forms(x)], w._impl,
                                            [None if f is None else f._impl for f in zs], kind.value)

    def apply_second_derivative(self, x: Form | MultiForm, v1: Form | MultiForm, v2: Form | MultiForm,
                                y: Form | MultiForm, kind: Linearization = Linearization.EXACT) -> None:
        """The second derivative :math:`y = D^2 G(x)[v_1, v_2]`, by a forward sweep of the tangent graph's tangent.

        Forms for a one-argument, one-output operator, or multi-forms. ``kind`` is ``EXACT`` or
        ``PIECEWISE`` (the active branch at kinks). Raises ``TypeError`` when a node has no second
        derivative of that kind. See :cpp:func:`declib::ComposedOperator::apply_second_derivative`.
        """
        if isinstance(x, MultiForm):
            self._impl.apply_second_derivative(x._impl, v1._impl, v2._impl, y._impl, kind.value)
            return
        self._impl.apply_second_derivative_form(x._impl, v1._impl, v2._impl, y._impl, kind.value)

    def apply_second_derivative_transpose(self, x: Form | MultiForm, v: Form | MultiForm, w: Form | MultiForm,
                                          z: Form | MultiForm, kind: Linearization = Linearization.EXACT) -> None:
        """The second-order adjoint product :math:`z = (D^2 G(x)[v])^T w`, the tangent of the reverse sweep.

        ``w`` is in :attr:`range_space` and ``z`` in :attr:`domain_space` (forms for a one-argument,
        one-output operator), with :math:`\\langle z, u \\rangle = \\langle w, D^2 G(x)[v, u] \\rangle`.
        This is the Hessian-vector product of :math:`\\langle w, G \\rangle`. See
        :cpp:func:`declib::ComposedOperator::apply_second_derivative_transpose`.
        """
        if isinstance(x, MultiForm):
            self._impl.apply_second_derivative_transpose(x._impl, v._impl, w._impl, z._impl, kind.value)
            return
        self._impl.apply_second_derivative_transpose_form(x._impl, v._impl, w._impl, z._impl, kind.value)

    def as_linear(self) -> LinearOperator:
        """The operator as a :class:`~declib.operators.LinearOperator` (structure LINEAR, one argument)."""
        return _ComposedLinear(self)

    def as_bilinear(self) -> BilinearOperator:
        """The operator as a :class:`~declib.operators.BilinearOperator` (structure BILINEAR)."""
        return _ComposedBilinear(self)

    def as_multi_linear(self) -> MultiOperator:
        """A linear operator of any number of arguments and outputs as a :class:`~declib.operators.MultiOperator`.

        Raises ``TypeError`` unless :attr:`structure` is ``LINEAR``. See
        :cpp:func:`declib::ComposedOperator::as_multi_linear`.
        """
        return MultiOperator._from_impl(self.domain_space, self.range_space, self._impl.as_multi_linear())

    def as_nonlinear(self) -> NonlinearOperator:
        """The operator as a :class:`~declib.operators.NonlinearOperator` (one argument)."""
        return _ComposedNonlinear(self)

    def check_jacobian(self, x: Form, v: Form, h0: float = 1e-2, n: int = 6,
                       kind: Linearization = Linearization.EXACT) -> list[float]:
        """Taylor remainders :math:`|G(x + h v) - G(x) - h\\, DG(x) v|_\\infty` for :math:`h = h_0 2^{-i}`.

        They fall by about 4 per halving for an exact Jacobian.
        """
        return self._impl.check_jacobian(x._impl, v._impl, h0, n, kind.value)


class _ComposedLinear(LinearOperator):
    def __init__(self, G: ComposedOperator):
        self.domain, self.range, self._G = G.domains[0], G.range, G
        self._impl = G._impl.as_linear()


class _ComposedBilinear(BilinearOperator):
    def __init__(self, G: ComposedOperator):
        self.left, self.right, self.range, self._G = G.domains[0], G.domains[1], G.range, G
        self._impl = G._impl.as_bilinear()


class _ComposedNonlinear(NonlinearOperator):
    def __init__(self, G: ComposedOperator):
        self.domain, self.range, self._G = G.domains[0], G.range, G
        self._impl = G._impl.as_nonlinear()

    def apply(self, x: Form, y: Form) -> None:
        self._impl.apply(x._impl, y._impl)

    def jacobian(self, x: Form) -> LinearOperator:
        return _Wrapped(self.domain, self.range, self._impl.jacobian(x._impl))

    @property
    def has_exact_jacobian(self) -> bool:
        return self._impl.has_exact_jacobian()

    def approximate_jacobian(self, x: Form) -> LinearOperator:
        return _Wrapped(self.domain, self.range, self._impl.approximate_jacobian(x._impl))

    def apply_jacobian(self, x: Form, v: Form, y: Form) -> None:
        self._impl.apply_jacobian(x._impl, v._impl, y._impl)

    def apply_jacobian_transpose(self, x: Form, w: Form, z: Form) -> None:
        self._impl.apply_jacobian_transpose(x._impl, w._impl, z._impl)

    @property
    def name(self) -> str:
        return self._impl.name()


class ScalarExpr:
    """A scalar node of an expression graph; mirror of :cpp:class:`declib::ScalarExpr`.

    Build leaves with :func:`pair`, :func:`inner`, :func:`integral`,
    :func:`sum_of`, :func:`max_of` and :func:`min_of`, and combine them
    with ``+``, ``-``, ``*``, ``/``, ``**`` (a float exponent), ``abs()``,
    floats, and the methods :meth:`exp`, :meth:`log`, :meth:`sqrt`,
    :meth:`tanh`, :meth:`maximum` and :meth:`minimum`. Using the same
    expression twice shares its node.
    """

    def __init__(self, value: float = 0.0):
        self._impl = _core.ScalarExpr.constant(float(value))
        self._refs: tuple = ()

    @classmethod
    def _make(cls, impl, refs: tuple = ()) -> ScalarExpr:
        out = cls.__new__(cls)
        out._impl, out._refs = impl, refs
        return out

    @staticmethod
    def _of(x) -> ScalarExpr:
        return x if isinstance(x, ScalarExpr) else ScalarExpr(float(x))

    @property
    def name(self) -> str:
        """A description of the node."""
        return self._impl.name()

    @property
    def is_constant(self) -> bool:
        """Whether the expression reads no form."""
        return self._impl.is_constant()

    def _combine(self, coeffs, exprs, offset: float = 0.0) -> ScalarExpr:
        refs = tuple(r for e in exprs for r in e._refs)
        return ScalarExpr._make(_core.ScalarExpr.combination([float(c) for c in coeffs], [e._impl for e in exprs],
                                                             float(offset)), refs)

    def _binary(self, op: str, other) -> ScalarExpr:
        other = ScalarExpr._of(other)
        return ScalarExpr._make(_core.ScalarExpr.binary(op, self._impl, other._impl), self._refs + other._refs)

    def _unary(self, f: str, p: float = 0.0) -> ScalarExpr:
        return ScalarExpr._make(_core.ScalarExpr.unary(f, self._impl, float(p)), self._refs)

    def __add__(self, other) -> ScalarExpr:
        if isinstance(other, ScalarExpr):
            return self._combine((1, 1), (self, other))
        return self._combine((1,), (self,), float(other))

    def __radd__(self, other) -> ScalarExpr:
        return self.__add__(other)

    def __sub__(self, other) -> ScalarExpr:
        if isinstance(other, ScalarExpr):
            return self._combine((1, -1), (self, other))
        return self._combine((1,), (self,), -float(other))

    def __rsub__(self, other) -> ScalarExpr:
        return self._combine((-1,), (self,), float(other))

    def __neg__(self) -> ScalarExpr:
        return self._combine((-1,), (self,))

    def __mul__(self, other):
        if isinstance(other, ScalarExpr):
            return self._binary("multiply", other)
        if isinstance(other, Expr):
            # A form scaled by the scalar: a node of the form graph.
            return Expr._make(_core.ScalarExpr.scale(self._impl, other._impl), other.space, self._refs + other._refs)
        return self._combine((float(other),), (self,))

    def __rmul__(self, other) -> ScalarExpr:
        return self.__mul__(other)

    def __truediv__(self, other) -> ScalarExpr:
        if isinstance(other, ScalarExpr):
            return self._binary("divide", other)
        return self._combine((1.0 / float(other),), (self,))

    def __rtruediv__(self, other) -> ScalarExpr:
        return ScalarExpr._of(other)._binary("divide", self)

    def __pow__(self, p: float) -> ScalarExpr:
        return self._unary("pow", float(p))

    def __abs__(self) -> ScalarExpr:
        return self._unary("abs")

    def exp(self) -> ScalarExpr:
        """:math:`e^x`."""
        return self._unary("exp")

    def log(self) -> ScalarExpr:
        """:math:`\\log x`."""
        return self._unary("log")

    def sqrt(self) -> ScalarExpr:
        """:math:`\\sqrt x`."""
        return self._unary("sqrt")

    def tanh(self) -> ScalarExpr:
        """:math:`\\tanh x`."""
        return self._unary("tanh")

    def maximum(self, other) -> ScalarExpr:
        """:math:`\\max(x, y)`, with the gradient of the larger (of ``self`` on a tie)."""
        return self._binary("max", other)

    def minimum(self, other) -> ScalarExpr:
        """:math:`\\min(x, y)`, with the gradient of the smaller (of ``self`` on a tie)."""
        return self._binary("min", other)


def pair(a: Expr, b: Expr) -> ScalarExpr:
    """:math:`\\langle a, b \\rangle`, the topological pairing (``b`` in ``a.space.dual_space()``).

    Mirror of :cpp:func:`declib::pair`; raises ``TypeError`` for other spaces.
    """
    return ScalarExpr._make(_core.ScalarExpr.pair(a._impl, b._impl), a._refs + b._refs)


def quadratic(a: Expr, Aa: Expr) -> ScalarExpr:
    """:math:`\\langle a, A a \\rangle` for a linear, self-adjoint ``A``, given ``Aa``, its expression on ``a``.

    The value of ``pair(a, Aa)``, with the gradient :math:`2 A a`, for which ``A`` is applied once and not twice.
    That ``A`` is self-adjoint is the caller's promise (:func:`self_adjoint_defect` tests an operator). Mirror of
    :cpp:func:`declib::quadratic`.
    """
    return ScalarExpr._make(_core.ScalarExpr.quadratic(a._impl, Aa._impl), a._refs + Aa._refs)


def inner(a: Expr, b: Expr, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL) -> ScalarExpr:
    """:math:`(a, b) = \\langle a, M b \\rangle`, the inner product with the mass matrix of the Hodge star ``scheme``.

    Mirror of :cpp:func:`declib::inner`.
    """
    return ScalarExpr._make(_core.ScalarExpr.inner(a._impl, b._impl, _hodge(scheme)), a._refs + b._refs)


def integral(a: Expr, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL) -> ScalarExpr:
    """:math:`\\int_M a` of an :math:`n`-form, or :math:`\\int_M a \\star 1` of a 0-form (star ``scheme``).

    Mirror of :cpp:func:`declib::integral`; raises ``TypeError`` for other
    degrees and bundle-valued forms.
    """
    return ScalarExpr._make(_core.ScalarExpr.integral(a._impl, _hodge(scheme)), a._refs)


def boundary_pair(a: Expr, b: Expr) -> ScalarExpr:
    """:math:`\\langle a, b \\rangle_\\partial`, the boundary pairing.

    ``a`` and ``b`` are forms of a boundary space and of its dual, or
    primal-hosted forms of the domain, which enter through their trace.
    Mirror of :cpp:func:`declib::boundary_pair`; raises ``TypeError`` for
    dual-hosted domain forms (their boundary values are natural data, not
    values of the graph) and spaces that are not dual on the boundary.
    """
    return ScalarExpr._make(_core.ScalarExpr.boundary_pair(a._impl, b._impl), a._refs + b._refs)


def boundary_inner(a: Expr, b: Expr, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL) -> ScalarExpr:
    """:math:`(a, b)_\\partial`, the boundary inner product with the boundary star ``scheme``.

    The arguments as for :func:`boundary_pair`, both in the same boundary
    space. Mirror of :cpp:func:`declib::boundary_inner`.
    """
    return ScalarExpr._make(_core.ScalarExpr.boundary_inner(a._impl, b._impl, _hodge(scheme)), a._refs + b._refs)


def sum_of(a: Expr) -> ScalarExpr:
    """The sum of the coefficients of ``a`` on the domain's cells."""
    return ScalarExpr._make(_core.ScalarExpr.sum_of(a._impl), a._refs)


def component(c: Expr, j: int) -> ScalarExpr:
    """Number ``j`` of ``c``, an expression of a :class:`~declib.forms.GlobalSpace`, as a scalar expression.

    Mirror of :cpp:func:`declib::component`: the pairing of ``c`` with the unit covector ``e_j``, so graphs
    and functionals that read it are differentiable in the numbers. Raises ``TypeError`` unless ``c`` is in a
    global space and ``0 <= j < k``.
    """
    return ScalarExpr._make(_core.ScalarExpr.component(c._impl, j), c._refs)


def max_of(a: Expr) -> ScalarExpr:
    """The maximum coefficient of ``a`` on the domain's cells (its gradient is a unit covector there)."""
    return ScalarExpr._make(_core.ScalarExpr.max_of(a._impl), a._refs)


def min_of(a: Expr) -> ScalarExpr:
    """The minimum coefficient of ``a`` on the domain's cells (its gradient is a unit covector there)."""
    return ScalarExpr._make(_core.ScalarExpr.min_of(a._impl), a._refs)


class ComposedFunctional(Functional):
    """A functional :math:`\\mathcal{F}(x_0, x_1, \\dots)` given by a :class:`ScalarExpr`.

    Mirror of :cpp:class:`declib::ComposedFunctional`. The value costs one
    evaluation of the graph of forms, the gradient one evaluation and one
    reverse sweep. :meth:`gradient` gives dual forms :math:`g_j` in
    ``domains[j].dual_space()``, with
    :math:`d\\mathcal{F}[v] = \\sum_j \\langle v_j, g_j \\rangle`;
    :meth:`covector` gives the coefficient covectors :math:`c_j`, with
    :math:`d\\mathcal{F}[v] = \\sum_j c_j \\cdot v_j`.

    Parameters
    ----------
    expression : ScalarExpr
        The scalar expression.
    arguments : list of Expr
        The arguments, in order; each an :meth:`Expr.argument`.
    name : str
        Name used in error messages.
    evaluation : {"pernode", "compiled"}, optional
        How the graph of forms and the graphs of the Hessian actions
        evaluate, as for :class:`ComposedOperator`. With ``"compiled"`` and
        an exact or piecewise ``kind`` the gradient pulls back through the
        compiled adjoint operator.
    """

    def __init__(self, expression: ScalarExpr | float, arguments: Sequence[Expr], name: str = "functional",
                 evaluation: str | None = None):
        expression = ScalarExpr._of(expression)
        self._impl = _core.ComposedFunctional(expression._impl, [a._impl for a in arguments], name,
                                              evaluation or "")
        self._refs = expression._refs
        self.domains = tuple(a.space for a in arguments)
        """Spaces of the arguments."""
        self.domain = self.domains[0] if len(self.domains) == 1 else None
        """Space of the argument of a one-argument functional (``None`` otherwise)."""
        self._domain_space = None

    @property
    def num_arguments(self) -> int:
        """Number of arguments."""
        return len(self.domains)

    @property
    def domain_space(self) -> MultiFormSpace:
        """The product of the argument spaces."""
        if self._domain_space is None:
            self._domain_space = MultiFormSpace._from_impl(self.domains, self._impl.domains())
        return self._domain_space

    @property
    def name(self) -> str:
        """Name used in error messages."""
        return self._impl.name()

    @property
    def has_exact_gradient(self) -> bool:
        """Whether every node that depends on an argument has an exact derivative."""
        return self._impl.has_exact_gradient()

    def derivative_quality(self, order: int = 1) -> DerivativeQuality:
        """The quality of the gradient (order 1) or of the Hessian (order 2).

        See :cpp:func:`declib::ComposedFunctional::derivative_quality`.
        """
        return DerivativeQuality(self._impl.derivative_quality(order))

    def covector_expression(self, j: int = 0, kind: Linearization = Linearization.EXACT) -> Expr:
        """The coefficient covector :math:`c_j` as an expression of the arguments, in ``domains[j]``.

        Mirror of :cpp:func:`declib::ComposedFunctional::covector_expression`:
        the reverse sweep as a graph, which can go into another expression
        or be differentiated again (its Jacobian is the Hessian).
        """
        return Expr._make(self._impl.covector_expression(j, kind.value), self.domains[j], self._refs)

    def gradient_expression(self, j: int = 0, kind: Linearization = Linearization.EXACT) -> Expr:
        """The gradient :math:`g_j` as an expression, in ``domains[j].dual_space()``."""
        return Expr._make(self._impl.gradient_expression(j, kind.value), self.domains[j].dual_space(), self._refs)

    def hessian_action(self, x: Form | Sequence[Form] | MultiForm, v: Form | Sequence[Form] | MultiForm,
                       h: Form | Sequence[Form | None] | MultiForm, kind: Linearization = Linearization.EXACT) -> None:
        """The Hessian action :math:`h_j = \\sum_k \\partial^2 \\mathcal{F} / \\partial x_j \\partial x_k\\, v_k`, in ``domains[j].dual_space()``.

        The tangent of :meth:`gradient_expression` in the direction ``v``, as a dual form like the
        gradient (:func:`declib.operators.riesz` turns it into a form of the argument space). ``None``
        in ``h`` skips an argument. The derivative graph is built on the first call of each kind and
        kept. See :cpp:func:`declib::ComposedFunctional::hessian_action`.
        """
        if isinstance(x, MultiForm):
            self._impl.hessian_action_multi(x._impl, v._impl, h._impl, kind.value)
            return
        hs = [h] if isinstance(h, Form) else list(h)
        self._impl.hessian_action([f._impl for f in _forms(x)], [f._impl for f in _forms(v)],
                                  [None if f is None else f._impl for f in hs], kind.value)

    def hessian_covector(self, x: Form | Sequence[Form], v: Form | Sequence[Form], c: Form | Sequence[Form | None],
                         kind: Linearization = Linearization.EXACT) -> None:
        """The Hessian action as coefficient covectors (the tangent of :meth:`covector_expression`), in ``domains[j]``.

        See :cpp:func:`declib::ComposedFunctional::hessian_covector`.
        """
        cs = [c] if isinstance(c, Form) else list(c)
        self._impl.hessian_covector([f._impl for f in _forms(x)], [f._impl for f in _forms(v)],
                                    [None if f is None else f._impl for f in cs], kind.value)

    def value(self, x: Form | Sequence[Form] | MultiForm) -> float:
        """:math:`\\mathcal{F}(x_0, x_1, \\dots)`: one form per argument, or a multi-form."""
        if isinstance(x, MultiForm):
            return self._impl.value_multi(x._impl)
        return self._impl.value([f._impl for f in _forms(x)])

    def __call__(self, *x: Form | MultiForm) -> float:
        """:meth:`value` of one form per argument, or of a multi-form."""
        return self.value(x[0] if len(x) == 1 and isinstance(x[0], MultiForm) else list(x))

    def value_and_gradient(self, x: Form | Sequence[Form] | MultiForm, g: Form | Sequence[Form | None] | MultiForm,
                           kind: Linearization = Linearization.EXACT) -> float:
        """The value, and the gradients into ``g`` (``None`` skips one), with one evaluation of the graph."""
        if isinstance(x, MultiForm):
            return self._impl.value_and_gradient_multi(x._impl, g._impl, kind.value)
        gs = [g] if isinstance(g, Form) else list(g)
        return self._impl.value_and_gradient([f._impl for f in _forms(x)],
                                             [None if f is None else f._impl for f in gs], kind.value)

    def gradient(self, x: Form | Sequence[Form] | MultiForm, g: Form | Sequence[Form | None] | MultiForm,
                 kind: Linearization = Linearization.EXACT) -> None:
        """Write the gradients :math:`g_j`, in ``domains[j].dual_space()``, into ``g``."""
        self.value_and_gradient(x, g, kind)

    def covector(self, x: Form | Sequence[Form], c: Form | Sequence[Form | None],
                 kind: Linearization = Linearization.EXACT) -> float:
        """Write the coefficient covectors :math:`c_j = \\partial\\mathcal{F}/\\partial x_j` (in ``domains[j]``); returns the value."""
        cs = [c] if isinstance(c, Form) else list(c)
        return self._impl.covector([f._impl for f in _forms(x)], [None if f is None else f._impl for f in cs],
                                   kind.value)

    def check_gradient(self, x: Form | MultiForm, v: Form | MultiForm, h0: float = 1e-2, n: int = 6) -> list[float]:
        """Taylor remainders :math:`|\\mathcal{F}(x + h v) - \\mathcal{F}(x) - h \\langle v, g \\rangle|` for :math:`h = h_0 2^{-i}`.

        They fall by about 4 per halving for an exact gradient.
        """
        if isinstance(x, MultiForm):
            return self._impl.check_gradient_multi(x._impl, v._impl, h0, n)
        return self._impl.check_gradient(x._impl, v._impl, h0, n)


def with_exterior_values(x: Expr, data: Expr) -> Expr:
    """``x`` with the exterior values of ``data``, a form of the same type (usually a parameter).

    Mirror of :cpp:func:`declib::with_exterior_values`: linear in ``x`` and
    ``data`` together. Its tangent takes the exterior values of the
    direction of ``data``, its adjoint returns the exterior part of the
    covector to ``data``; an operator downstream that reads the values
    without a derivative in them makes the exact derivative a ``TypeError``
    (the approximate one freezes them).
    """
    return Expr._make(_core.expr_with_exterior_values(x._impl, data._impl), x.space, x._refs + data._refs)


def impose_inflow(L, alpha: Expr) -> Expr:
    """``alpha`` with its inflow cells set to its inflow data, for a ``SkewInflow.STRONG`` :class:`~declib.operators.SkewLieDerivative` ``L``.

    Mirror of :cpp:func:`declib::impose_inflow`: write
    ``impose_inflow(L, with_exterior_values(alpha, data))`` to make the data
    a differentiable input. Affine in ``alpha`` and its exterior values.
    """
    return Expr._make(_core.expr_impose_inflow(L._skew, alpha._impl), alpha.space, alpha._refs + (L,))


def frozen_apply(T: LinearOperator, coefficients: Sequence[tuple[Form, Expr]], w: Expr, name: str = "") -> Expr:
    """The node :math:`T[p_0, \\dots, p_{k-1}]\\, w` of a linear operator whose coefficients are forms it holds by reference.

    Mirror of :cpp:func:`declib::frozen_apply`. ``T`` reads the forms of
    ``coefficients`` (a frozen Jacobian such as
    :meth:`~declib.operators.LieDerivative.vector_field_jacobian` or
    :meth:`~declib.operators.InteriorProduct.linearization`, built on
    those forms); each pair is a held form and the expression whose value is
    copied into it before every use, so the graph computes :math:`T` at its
    own coefficients. Linear in ``w``. The coefficients are frozen (no exact
    derivative in them, a Picard one with ``Linearization.APPROXIMATE``),
    except for operators that are partial evaluations of differentiable
    nodes: the linearizations of an interior product (which lower to the
    frozen-extrusion node,
    :meth:`~declib.operators.InteriorProduct.frozen_extrusion`),
    :meth:`~declib.operators.LieDerivative.vector_field_jacobian`, and
    compositions, sums, scalings, transposes and pairing adjoints of them
    with operators that read no forms (such as ``d``), which become those
    nodes of the coefficient expressions, differentiable in them. Keep the
    held forms for the life of the graph.

    Raises
    ------
    TypeError
        If a coefficient expression is not in its form's space or ``w`` is
        not in the domain of ``T``.
    """
    pairs = [(f._impl, e._impl) for f, e in coefficients]
    impl = _core.expr_frozen_apply(T, pairs, w._impl, name)
    # The graph holds the forms by reference: keep them, T and the inputs alive with it.
    refs = w._refs + (T,) + tuple(f for f, _ in coefficients)
    for _, e in coefficients:
        refs += e._refs
    return Expr._make(impl, T.range, refs)


def with_boundary_values(x: Expr, g: Expr) -> Expr:
    """``x`` (hosted on the dual complex) with the natural boundary data ``g``, a form of its boundary space.

    Mirror of :cpp:func:`declib::with_boundary_values`: linear in ``x`` and
    ``g`` together, so ``g`` is a differentiable input (a boundary control):
    the adjoint returns a covector in the boundary space.
    """
    return Expr._make(_core.expr_with_boundary_values(x._impl, g._impl), x.space, x._refs + g._refs)


def boundary_values(x: Expr) -> Expr:
    """``x`` read on the boundary, a form of its boundary space, as by :meth:`declib.forms.Form.boundary_values`.

    Mirror of :cpp:func:`declib::boundary_values`: the trace of a form
    hosted on the primal complex, the natural boundary data of one hosted on
    the dual complex, where it is the inverse of
    :func:`with_boundary_values`. Linear in ``x`` and its data together.

    Raises
    ------
    TypeError
        For :math:`n`-forms and forms already on the boundary.
    """
    return Expr._make(_core.expr_boundary_values(x._impl), x.space.boundary_space(), x._refs)


def with_natural_values(x: Expr) -> Expr:
    """``x`` with the natural boundary data that its space declares.

    Mirror of :cpp:func:`declib::with_natural_values`; raises ``TypeError``
    if the space declares none.
    """
    return Expr._make(_core.expr_with_natural_values(x._impl), x.space, x._refs)


def with_essential_values(x: Expr, g: Expr | None = None, regions: Sequence | None = None) -> Expr:
    """``x`` with its values on the primal boundary cells of ``regions`` taken from ``g``: :math:`P x + (I - P) g`.

    Mirror of :cpp:func:`declib::with_essential_values`. Without
    ``regions`` the regions of the essential conditions of the space of
    ``x`` are used; without ``g`` too, the values those conditions
    prescribe. Linear in ``x`` and ``g``.
    """
    impl = _core.expr_with_essential_values(x._impl, None if g is None else g._impl,
                                            None if regions is None else [r._impl for r in regions])
    return Expr._make(impl, x.space, x._refs + (() if g is None else g._refs))


def essential_data(space: FormSpace) -> Form:
    """The values that the essential conditions of ``space`` prescribe, as a form to use as a leaf.

    Mirror of :cpp:func:`declib::essential_data`: zero off the constrained
    cells. Use it as ``Expr.parameter(g)`` (or an argument) in
    :func:`with_essential_values` or :func:`constrained_residual`, refill it
    when the data change, and differentiate against it.

    Raises
    ------
    TypeError
        If ``space`` has no essential conditions.
    """
    return Form._from_impl(space, _core.essential_data(space._impl))


def constrained_residual(G, x: Expr, g: Expr, regions: Sequence | None = None) -> Expr:
    """The residual that the solvers solve for a space with essential conditions, as one expression.

    ``P (G(with_essential_values(x, g)) - (x - g)) + (x - g)``, with ``P`` =
    :func:`~declib.operators.boundary_projection` on ``regions`` (default:
    those of the essential conditions of the space of ``x``): ``G`` at the
    constrained point on the free cells, ``x - g`` on the constrained ones.
    Its derivatives in ``g`` are the sensitivities to the essential data.
    Mirror of :cpp:func:`declib::constrained_residual`.

    Parameters
    ----------
    G : NonlinearOperator or ComposedOperator
        Maps the type of ``x`` to the same type.
    x, g : Expr
        The unknown and the essential data, of the same type.
    regions : sequence of declib.forms.BoundaryRegion, optional
        The constrained regions.
    """
    from declib.operators import boundary_projection

    if regions is None:
        regions = [c.region for c in x.space.essential_conditions]
        if not regions:
            raise TypeError("constrained_residual: the space of x has no essential conditions")
    if g.space.type != x.space.type:
        raise TypeError("constrained_residual: g is not of the type of x")
    if isinstance(G, ComposedOperator):
        G = G.as_nonlinear()
    P = boundary_projection(x.space, list(regions))
    r = G(with_essential_values(x, g, list(regions)))
    xg = x - g
    return P(r - xg) + xg


def tangent(outputs: Expr | Sequence[Expr], directions: Sequence[tuple[Expr, Expr]],
            kind: Linearization = Linearization.EXACT):
    """The tangents :math:`\\sum_l \\partial G_i / \\partial z_l\\, \\dot z_l` of ``outputs`` as expressions.

    Mirror of :cpp:func:`declib::tangent`: ``directions`` pairs leaves
    (arguments or parameters) with expressions in their spaces. Returns an
    :class:`Expr` for one output, a list otherwise.
    """
    outs = [outputs] if isinstance(outputs, Expr) else list(outputs)
    leaves = [l for l, _ in directions]
    dirs = [d for _, d in directions]
    refs = tuple(r for e in outs + dirs for r in e._refs)
    r = [Expr._make(e, o.space, refs)
         for e, o in zip(_core.expr_tangent([o._impl for o in outs], [l._impl for l in leaves],
                                            [d._impl for d in dirs], kind.value), outs)]
    return r[0] if isinstance(outputs, Expr) else r


def adjoint(outputs: Expr | Sequence[Expr], weights: Expr | Sequence[Expr | None], leaves: Sequence[Expr],
            kind: Linearization = Linearization.EXACT) -> list[Expr]:
    """The adjoints :math:`\\sum_i (\\partial G_i / \\partial z_l)^T w_i` with respect to ``leaves``, as expressions.

    Mirror of :cpp:func:`declib::adjoint`: one weight per output (``None``
    is zero); the covectors are coefficient vectors, as in
    :meth:`ComposedOperator.apply_jacobian_transpose`.
    """
    outs = [outputs] if isinstance(outputs, Expr) else list(outputs)
    ws = [weights] if isinstance(weights, Expr) or weights is None else list(weights)
    refs = tuple(r for e in outs + [w for w in ws if w is not None] for r in e._refs)
    impl = _core.expr_adjoint([o._impl for o in outs], [None if w is None else w._impl for w in ws],
                              [l._impl for l in leaves], kind.value)
    return [Expr._make(e, l.space, refs) for e, l in zip(impl, leaves)]


def derivative_quality(outputs: Expr | Sequence[Expr], leaves: Sequence[Expr], order: int = 1) -> DerivativeQuality:
    """The quality of the derivatives of order ``order`` of ``outputs`` with respect to ``leaves``.

    Mirror of :cpp:func:`declib::derivative_quality`: the weakest node on the paths from the leaves
    (arguments or parameters) to the outputs.
    """
    outs = [outputs] if isinstance(outputs, Expr) else list(outputs)
    return DerivativeQuality(_core.expr_derivative_quality([o._impl for o in outs], [l._impl for l in leaves], order))


def _as_multi(space, x):
    from declib.forms import MultiForm

    if isinstance(x, MultiForm):
        return x
    xs = [x] if isinstance(x, Form) else list(x)
    m = MultiForm(space)
    for i, f in enumerate(xs):
        m[i] = f
    return m


def check_adjoint(A, *args, kind: Linearization = Linearization.EXACT) -> float:
    """The dot-product test of a transpose or of the derivative graphs.

    ``check_adjoint(A, v, w)`` for a :class:`~declib.operators.LinearOperator` or
    :class:`~declib.operators.MultiOperator` gives
    :math:`|\\langle A v, w\\rangle - \\langle v, A^T w\\rangle| / (\\|A v\\|\\,\\|w\\| + \\|v\\|\\,\\|A^T w\\|)`;
    ``check_adjoint(G, x, v, w, kind=...)`` for a :class:`ComposedOperator` compares its
    :meth:`~ComposedOperator.tangent_operator` with its :meth:`~ComposedOperator.adjoint_operator` at
    ``x``. Forms, lists of forms or multi-forms. Round-off for correct adjoints. See
    :cpp:func:`declib::check_adjoint`.
    """
    from declib.operators import MultiOperator

    if isinstance(A, ComposedOperator):
        x, v, w = args
        return A._impl.check_adjoint(_as_multi(A.domain_space, x)._impl, _as_multi(A.domain_space, v)._impl,
                                     _as_multi(A.range_space, w)._impl, kind.value)
    v, w = args
    if isinstance(A, MultiOperator):
        return _core.check_adjoint_multi(A._impl, v._impl, w._impl)
    return _core.check_adjoint_linear(A._impl, v._impl, w._impl)


def self_adjoint_defect(A, v: Form, w: Form) -> float:
    """How far the :class:`~declib.operators.LinearOperator` ``A`` from a space to its dual is from self-adjoint.

    :math:`|\\langle v, A w\\rangle - \\langle w, A v\\rangle| / (\\|v\\|\\,\\|A w\\| + \\|w\\|\\,\\|A v\\|)`: round-off for
    the mass matrix of a Hodge star. Mirror of :cpp:func:`declib::self_adjoint_defect`.
    """
    return _core.self_adjoint_defect(A._impl, v._impl, w._impl)


def check_second_derivative(G: ComposedOperator, x, v, u, w, h0: float = 1e-2, n: int = 6,
                            kind: Linearization = Linearization.EXACT) -> tuple[list[float], float]:
    """Taylor test and symmetry test of the second-order adjoint product of ``G`` at ``x``.

    Returns ``(remainders, symmetry)``: the remainders
    :math:`|A(x + h v) - A(x) - h\\, S(x; v)|_\\infty` with :math:`A = DG^T w` and
    :math:`S = (D^2 G[v])^T w`, which fall by about 4 per halving of :math:`h = h_0 2^{-i}`, and the
    relative difference of :math:`\\langle S(x; v), u\\rangle` and :math:`\\langle S(x; u), v\\rangle`
    (round-off). See :cpp:func:`declib::check_second_derivative`.
    """
    D, R = G.domain_space, G.range_space
    r, sym = G._impl.check_second_derivative(_as_multi(D, x)._impl, _as_multi(D, v)._impl, _as_multi(D, u)._impl,
                                             _as_multi(R, w)._impl, h0, n, kind.value)
    return list(r), sym
