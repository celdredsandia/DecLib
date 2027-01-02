"""Operators written as statements on the grid (stencil operators).

:class:`~declib.stencil.StencilOperator` mirrors :cpp:class:`declib::StencilOperator`. A definition reads the values of the inputs at nearby
elements of the grid and assigns the value of each stratum of the result as a scalar expression of them;
the action, the derivatives in each input with their transposes, the second derivatives and the
assembled Jacobians are derived from those statements, through generated kernels or the host evaluator
of the statements.

Examples
--------
The 1D Laplacian of a 0-form, written as a stencil:

.. code-block:: python

    import declib as dl

    @dl.stencil_operator([V0], V0)
    def laplacian(s):
        s.assign(0, s.read(0, 0, (1,)) - 2 * s.read(0, 0) + s.read(0, 0, (-1,)))

    y = laplacian(u)          # a form
    L = laplacian.derivative(0, u).assemble()
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from declib import _core
from declib.forms import Form, FormSpace, Side

__all__ = [
    "Stencil",
    "StencilOperator",
    "StencilValue",
    "cos",
    "exp",
    "log",
    "maximum",
    "minimum",
    "select",
    "sin",
    "sqrt",
    "stencil_operator",
    "tanh",
    "where_defined",
]


def _impl(x):
    return x._impl if isinstance(x, StencilValue) else float(x)


class StencilValue:
    """A value of a stencil statement: a scalar expression of the values a :class:`~declib.stencil.Stencil` reads, at one point
    of the grid.

    Mirror of :cpp:class:`declib::StencilValue`. Made by :meth:`~declib.stencil.Stencil.read`, :meth:`~declib.stencil.Stencil.coefficient` and
    :meth:`~declib.stencil.Stencil.constant`, combined with ``+``, ``-``, ``*``, ``/``, ``**``, unary ``-``, ``abs()`` and the
    functions of this module (with numbers too); a value belongs to the stencil that made it.
    """

    __slots__ = ("_impl",)

    def __init__(self, impl):
        self._impl = impl

    def __add__(self, b):
        return StencilValue(self._impl + _impl(b))

    def __radd__(self, b):
        return StencilValue(float(b) + self._impl)

    def __sub__(self, b):
        return StencilValue(self._impl - _impl(b))

    def __rsub__(self, b):
        return StencilValue(float(b) - self._impl)

    def __mul__(self, b):
        return StencilValue(self._impl * _impl(b))

    def __rmul__(self, b):
        return StencilValue(float(b) * self._impl)

    def __truediv__(self, b):
        return StencilValue(self._impl / _impl(b))

    def __rtruediv__(self, b):
        return StencilValue(float(b) / self._impl)

    def __neg__(self):
        return StencilValue(-self._impl)

    def __pow__(self, b):
        return StencilValue(self._impl ** _impl(b))

    def __abs__(self):
        return StencilValue(abs(self._impl))


def _function(name: str, a: StencilValue) -> StencilValue:
    return StencilValue(_core.stencil_function(name, a._impl))


def exp(a: StencilValue) -> StencilValue:
    r""":math:`e^a`."""
    return _function("exp", a)


def log(a: StencilValue) -> StencilValue:
    """The natural logarithm of ``a``."""
    return _function("log", a)


def sqrt(a: StencilValue) -> StencilValue:
    r""":math:`\sqrt{a}`."""
    return _function("sqrt", a)


def sin(a: StencilValue) -> StencilValue:
    r""":math:`\sin a`."""
    return _function("sin", a)


def cos(a: StencilValue) -> StencilValue:
    r""":math:`\cos a`."""
    return _function("cos", a)


def tanh(a: StencilValue) -> StencilValue:
    r""":math:`\tanh a`."""
    return _function("tanh", a)


def minimum(a: StencilValue, b: StencilValue) -> StencilValue:
    r""":math:`\min(a, b)`; an input it depends on has a piecewise derivative."""
    return StencilValue(_core.stencil_min(a._impl, b._impl))


def maximum(a: StencilValue, b: StencilValue) -> StencilValue:
    r""":math:`\max(a, b)`; an input it depends on has a piecewise derivative."""
    return StencilValue(_core.stencil_max(a._impl, b._impl))


def select(condition: StencilValue, a: StencilValue, b: StencilValue) -> StencilValue:
    r"""``a`` where ``condition`` is :math:`\ge 0`, else ``b``.

    Mirror of :cpp:func:`declib::stencil_math::select`: only the branch taken is evaluated, and the derivative is that of the
    branch (the condition counts as piecewise constant), so an input the condition depends on has a piecewise
    derivative.
    """
    return StencilValue(_core.stencil_select(condition._impl, a._impl, b._impl))


def where_defined(condition: StencilValue, a: StencilValue) -> StencilValue:
    r"""``a`` where ``condition`` is :math:`\ge 0`, NaN elsewhere: the domain of definition of ``a``.

    Mirror of :cpp:func:`declib::stencil_math::where_defined`: ``a`` is computed only inside the domain (a positive
    temperature, a convex entropy). This is not a branch, so the derivatives stay exact.
    """
    return StencilValue(_core.stencil_where_defined(condition._impl, a._impl))


class Stencil:
    """What the definition of a :class:`~declib.stencil.StencilOperator` reads and assigns.

    Mirror of :cpp:class:`declib::Stencil`. Values live on the elements of the grid's ``DMStag``; a stratum
    is an axis mask (bit :math:`a` set when its cells extend along axis :math:`a`: in 2D 0 the vertices, 1 the
    edges along :math:`x`, 2 those along :math:`y`, 3 the faces). An offset moves by whole elements along the
    axes: the vertex at offset ``(0, 0)`` of an :math:`x`-edge is its low end, the one at ``(1, 0)`` its high
    end. Reads beyond a wall are zero, or the form's natural boundary data with ``beyond="natural"``;
    :meth:`~declib.stencil.Stencil.exterior` reads its exterior values; periodic axes wrap. A stratum (or component) of the range the
    definition does not assign is zero. With :meth:`~declib.stencil.Stencil.write_data` the result carries natural
    boundary data as well.
    """

    def __init__(self, impl):
        self._impl = impl

    @property
    def dimension(self) -> int:
        """The grid's dimension."""
        return self._impl.dimension()

    @property
    def num_inputs(self) -> int:
        """The number of inputs."""
        return self._impl.num_inputs()

    @property
    def num_coefficients(self) -> int:
        """The number of coefficients."""
        return self._impl.num_coefficients()

    def strata(self, s: int) -> list[int]:
        """The strata (axis masks) input ``s`` carries values on, ascending."""
        return self._impl.strata(s)

    @property
    def range_strata(self) -> list[int]:
        """The strata of the range."""
        return self._impl.range_strata()

    def coefficient_strata(self, k: int) -> list[int]:
        """The strata of coefficient ``k``."""
        return self._impl.coefficient_strata(k)

    def components(self, s: int) -> int:
        """The fiber components of input ``s`` (1 for a scalar form)."""
        return self._impl.components(s)

    @property
    def range_components(self) -> int:
        """The fiber components of the range."""
        return self._impl.range_components()

    @staticmethod
    def _offset(offset: Sequence[int]) -> list[int]:
        o = [int(v) for v in offset]
        if len(o) > 3:
            raise TypeError("Stencil: an offset has at most three entries")
        return o + [0] * (3 - len(o))

    @staticmethod
    def _natural(beyond: str) -> bool:
        if beyond not in ("zero", "natural"):
            raise ValueError(f"Stencil: beyond must be 'zero' or 'natural', not {beyond!r}")
        return beyond == "natural"

    def read(self, s: int, stratum: int, offset: Sequence[int] = (0, 0, 0), component: int = 0,
             beyond: str = "zero") -> StencilValue:
        """The value of input ``s`` on ``stratum`` at the element at ``offset`` from the point (one entry per
        axis, missing ones zero). Beyond a wall it is zero, or with ``beyond="natural"`` the natural boundary
        data of the form (the derivatives then carry them). Raises ``TypeError`` for an input, stratum or component
        the input does not have, or an offset beyond the ghost layers."""
        return StencilValue(self._impl.read(s, stratum, self._offset(offset), component, self._natural(beyond)))

    def coefficient(self, k: int, stratum: int, offset: Sequence[int] = (0, 0, 0),
                    component: int = 0, beyond: str = "zero") -> StencilValue:
        """The value of coefficient ``k``, as :meth:`read`."""
        return StencilValue(
            self._impl.coefficient(k, stratum, self._offset(offset), component, self._natural(beyond)))

    def exterior(self, s: int, stratum: int, offset: Sequence[int] = (0, 0, 0), component: int = 0) -> StencilValue:
        """The exterior value of input ``s`` there: meaningful beyond a wall and on the elements in a boundary
        plane, zero where the form has none."""
        return StencilValue(self._impl.exterior(s, stratum, self._offset(offset), component))

    def coefficient_exterior(self, k: int, stratum: int, offset: Sequence[int] = (0, 0, 0),
                             component: int = 0) -> StencilValue:
        """The exterior value of coefficient ``k`` there, as :meth:`exterior`."""
        return StencilValue(self._impl.coefficient_exterior(k, stratum, self._offset(offset), component))

    def has_exterior(self, s: int) -> StencilValue:
        """1 when input ``s`` carries exterior values, else 0 (for a :func:`~declib.stencil.select` condition,
        subtract a half)."""
        return StencilValue(self._impl.has_exterior(s))

    def constant(self, c: float) -> StencilValue:
        """A constant."""
        return StencilValue(self._impl.constant(float(c)))

    def table(self, axis: int, values: Sequence[float], shift: int = 0) -> StencilValue:
        """The entry of ``values`` at the point's global element index along ``axis`` plus ``shift``.

        One entry per element of the axis, or, at walls, one more for the last vertex plane; every rank gives
        all of them. Indices wrap on a periodic axis; beyond the entries the value is zero. Raises
        ``TypeError`` for a missing axis or another number of entries."""
        return StencilValue(self._impl.table(axis, [float(v) for v in values], shift))

    def combine(self, matrix: Sequence[Sequence[float]], values: Sequence[StencilValue]) -> list[StencilValue]:
        """The linear combinations of ``values`` with the rows of ``matrix`` as coefficients, one per row.

        The generated code holds them as a loop over a table, so a wide combination stays short to compile.
        Raises ``TypeError`` for a row that does not have one entry per value."""
        rows = [[float(c) for c in row] for row in matrix]
        return [StencilValue(v) for v in self._impl.combine(rows, [v._impl for v in values])]

    def _terms(self, terms: Sequence[tuple[int, StencilValue | float]]):
        return [(int(m), (v if isinstance(v, StencilValue) else self.constant(v))._impl) for m, v in terms]

    def grid_sum(self, *terms: tuple[int, StencilValue | float]) -> StencilValue:
        """The sum over the whole grid of the values of ``terms``, pairs ``(stratum, value)``, each at every
        element of its stratum: a number that the statements, and later sums, use like a constant.

        Derivatives are exact; a value that depends on an input through a sum has a dense Jacobian in it, applied
        matrix-free like the others. Raises ``TypeError`` for a stratum on which no input, coefficient or range
        has values, or a term that reads natural boundary data or exterior values."""
        return StencilValue(self._impl.grid_sum(self._terms(terms)))

    def grid_max(self, *terms: tuple[int, StencilValue | float]) -> StencilValue:
        """The maximum over the whole grid, as :meth:`grid_sum`. The operator has no derivative in an input that
        ``terms`` depend on."""
        return StencilValue(self._impl.grid_max(self._terms(terms)))

    def grid_min(self, *terms: tuple[int, StencilValue | float]) -> StencilValue:
        """The minimum over the whole grid, as :meth:`grid_max`."""
        return StencilValue(self._impl.grid_min(self._terms(terms)))

    def assign(self, stratum: int, value: StencilValue | float, component: int = 0) -> None:
        """The range's value on ``stratum`` (component ``component``) at every element. Raises ``TypeError``
        for a stratum or component the range does not have, or a second assignment of the same one."""
        if not isinstance(value, StencilValue):
            value = self.constant(value)
        self._impl.assign(stratum, value._impl, component)

    def write_data(self, axis: int, side: Side, stratum: int, value: StencilValue | float, component: int = 0) -> None:
        """The natural boundary data of the result at the wall on side ``side`` of axis ``axis``: ``value`` on the
        elements of ``stratum`` just beyond that wall.

        Mirror of :cpp:func:`declib::Stencil::write_data`. The point is the element beyond the wall, so the element
        next to it in the domain is at offset ``+1`` (low side) or ``-1`` (high side) along ``axis``, and
        ``beyond="natural"`` reads the data of an input at offset 0. The result carries data as soon as the
        definition writes some; walls it does not name get zero, and the elements beyond two walls are derived from
        the others, as :meth:`~declib.forms.Form.set_boundary_values` does. On a periodic axis the call does nothing.
        Raises ``TypeError`` for a range hosted on the primal complex, a stratum that the range does not have or that
        does not extend along ``axis``, a value that reads exterior values, or a second value for the same
        elements."""
        if not isinstance(value, StencilValue):
            value = self.constant(value)
        self._impl.write_data(axis, side == Side.HIGH, stratum, value._impl, component)


class StencilOperator:
    r"""An operator :math:`y = G(x_0, \dots, x_{k-1})` written as statements on the grid.

    Mirror of :cpp:class:`declib::StencilOperator`. ``definition`` is a callable of a :class:`~declib.stencil.Stencil` that reads
    the inputs (and coefficient forms) and assigns the range. The operator is a node of expression graphs
    (``G(x0, x1)`` for :class:`~declib.composed.Expr` inputs), where it lowers to the stencil representation and
    fuses with the nodes around it; everything else is derived from the statements: the action, the
    derivatives in each input (exact, or of the active branch in an input that a :func:`~declib.stencil.select` condition,
    ``abs``, :func:`~declib.stencil.minimum` or :func:`~declib.stencil.maximum` depends on) with matrix-free transposes and generated
    assembly, the second derivatives, and the linearity in each input.

    The definition runs when the operator is created and again each time a graph that holds it is lowered;
    it must write the same statements every time.

    Parameters
    ----------
    inputs : sequence of FormSpace
        The spaces of the inputs, on the mesh of ``range``.
    range : FormSpace
        The space of the result.
    definition : callable
        ``definition(s)`` writes the statements into the :class:`~declib.stencil.Stencil` ``s``.
    name : str, default "stencil"
        Shown in errors.
    coefficients : sequence of Form, optional
        Forms the statements read with :meth:`~declib.stencil.Stencil.coefficient`, held by the operator; their current
        values are read at each application.
    evaluation : {"pernode", "compiled"}, optional
        How its graphs evaluate: generated kernels, or the host evaluator of the statements (default: the
        ``-declib_kernels`` option, compiled without it).

    Raises
    ------
    TypeError
        For inputs on another mesh, or a definition that fails or assigns a stratum the range does not have.
    """

    def __init__(self, inputs: Sequence[FormSpace], range: FormSpace, definition: Callable[[Stencil], None],
                 name: str = "stencil", coefficients: Sequence[Form] = (), evaluation: str | None = None):
        self.inputs = tuple(inputs)
        self.range = range
        self.coefficients = tuple(coefficients)

        def run(impl):
            definition(Stencil(impl))

        self._impl = _core.stencil_operator([V._impl for V in self.inputs], range._impl, run, name,
                                            [c._impl for c in self.coefficients], evaluation or "")

    @property
    def num_inputs(self) -> int:
        """The number of inputs."""
        return len(self.inputs)

    @property
    def name(self) -> str:
        """The operator's name."""
        return self._impl.name()

    @property
    def evaluation(self) -> str:
        """``"compiled"`` or ``"pernode"`` (see :cpp:func:`declib::StencilOperator::evaluation`)."""
        return self._impl.evaluation()

    @property
    def is_linear(self) -> bool:
        """Whether the statements are linear in all inputs together."""
        return self._impl.is_linear()

    @property
    def is_affine(self) -> bool:
        """Whether the statements are affine in all inputs together."""
        return self._impl.is_affine()

    def is_linear_in(self, s: int) -> bool:
        """Whether the statements are linear in input ``s`` for fixed other inputs."""
        return self._impl.is_linear_in(s)

    def depends_on(self, s: int) -> bool:
        """Whether the statements read input ``s``."""
        return self._impl.depends_on(s)

    def has_exact_derivative(self, s: int) -> bool:
        """Whether the derivative in input ``s`` is exact (else it is the derivative of the active branch)."""
        return self._impl.has_exact_derivative(s)

    def has_dense_derivative(self, s: int) -> bool:
        """Whether input ``s`` enters through a sum over the grid, so that its Jacobian is dense."""
        return self._impl.has_dense_derivative(s)

    def reads_data(self, s: int) -> bool:
        """Whether the statements read the natural boundary data or the exterior values of input ``s``."""
        return self._impl.reads_data(s)

    @property
    def writes_data(self) -> bool:
        """Whether the statements write natural boundary data of the result (:meth:`~declib.stencil.Stencil.write_data`)."""
        return self._impl.writes_data()

    def apply(self, *x: Form) -> Form:
        r""":math:`G(x_0, \dots)`, a new form of ``range``."""
        y = self.range.zeros()
        self._impl.apply([f._impl for f in x], y._impl)
        return y

    def derivative(self, s: int, *x: Form):
        """The derivative in input ``s`` at ``x``, a linear operator with a matrix-free transpose and an
        assembled matrix; it follows the forms of ``x``."""
        from declib.operators import _Wrapped

        return _Wrapped(self.inputs[s], self.range, self._impl.derivative(s, [f._impl for f in x]))

    def apply_second_derivative(self, s: int, t: int, x: Sequence[Form], v: Form, u: Form) -> Form:
        r""":math:`\partial_s \partial_t G(x)[v, u]` with ``v`` in input ``s`` and ``u`` in input ``t``."""
        y = self.range.zeros()
        self._impl.apply_second_derivative(s, t, [f._impl for f in x], v._impl, u._impl, y._impl)
        return y

    def apply_second_derivative_transpose(self, s: int, t: int, x: Sequence[Form], v: Form, w: Form) -> Form:
        r""":math:`(\partial_t \partial_s G(x)[v])^T w` in input ``t``, ``v`` in input ``s`` and ``w`` in
        ``range``."""
        z = self.inputs[t].zeros()
        self._impl.apply_second_derivative_transpose(s, t, [f._impl for f in x], v._impl, w._impl, z._impl)
        return z

    def __call__(self, *x):
        r"""The node :math:`G(x_0, \dots)` of expression graphs for :class:`~declib.composed.Expr` inputs, or
        :meth:`apply` for forms."""
        from declib.composed import Expr

        if all(isinstance(e, Form) for e in x):
            return self.apply(*x)
        refs = (self,)
        for e in x:
            if not isinstance(e, Expr):
                raise TypeError(f"{self.name}: the inputs must all be forms or all expressions")
            refs += e._refs
        return Expr._make(self._impl.node([e._impl for e in x]), self.range, refs)


def stencil_operator(inputs: Sequence[FormSpace], range: FormSpace, name: str | None = None,
                     coefficients: Sequence[Form] = (),
                     evaluation: str | None = None) -> Callable:
    """A decorator that makes a :class:`~declib.stencil.StencilOperator` of the decorated definition (named after it unless
    ``name`` is given); the other arguments are those of :class:`~declib.stencil.StencilOperator`.

    Returns
    -------
    callable
        Takes the definition and returns the :class:`~declib.stencil.StencilOperator`.
    """

    def make(definition: Callable[[Stencil], None]) -> StencilOperator:
        return StencilOperator(inputs, range, definition, name or definition.__name__, coefficients, evaluation)

    return make
