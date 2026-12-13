"""Pointwise algebra and special functions on 0-forms and n-forms.

Mirror of the C++ :cpp:class:`declib::PointwiseMap`,
:cpp:class:`declib::PointwiseBinaryMap` and the ``declib::pointwise``
functions. A pointwise value is meaningful only where a cochain value is a
point value or a density: functions act on the values of 0-forms (primal or
dual) and on the densities :math:`x_i / |\\sigma_i|` of :math:`n`-forms,
the result being multiplied back by :math:`|\\sigma_i|`. Vector-valued forms
act componentwise; other degrees raise ``TypeError``. A float argument
stands for the de Rham map of that constant (:func:`constant`).

Every function also accepts :class:`~declib.composed.Expr` arguments, and
then builds a node of a composed operator instead of computing a form.

The operators ``+``, ``-``, ``*``, ``/`` and ``**`` on :class:`~declib.forms.Form`
use the same rules: sums, differences and scalar multiples are cochain
operations (any degree), the others are pointwise.

Examples
--------
>>> import declib as dl
>>> from declib import pointwise as pw
>>> topo = dl.StagTopology(cells=(8, 8))
>>> M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
>>> V = M.space(0, dl.Orientation.STRAIGHT)
>>> x = pw.constant(V, 0.5)
>>> y = pw.exp(-x * x) + 1.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from declib import _core
from declib.forms import Form, FormSpace
from declib.operators import LinearOperator, NonlinearOperator, _Wrapped

__all__ = [
    "PointwiseMap",
    "PointwiseBinaryMap",
    "cell_measures",
    "constant",
    "exp",
    "log",
    "sqrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "abs",
    "sign",
    "step",
    "pow",
    "atan2",
    "min",
    "max",
]

_FUNCTIONS = ("exp", "log", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "abs", "sign", "step")

_OPERATIONS = ("add", "subtract", "multiply", "divide", "pow", "atan2", "min", "max")


def cell_measures(space: FormSpace) -> Form:
    """The measure :math:`|\\sigma_i|` of the cell of every value of an :math:`n`-form (1 for a 0-form).

    See :cpp:func:`declib::pointwise::cell_measures`.
    """
    return Form._from_impl(space, _core.cell_measures(space._impl))


def constant(space: FormSpace, c: float) -> Form:
    """The de Rham map of the constant ``c``: ``c`` on a 0-form, :math:`c\\,|\\sigma_i|` on an :math:`n`-form.

    See :cpp:func:`declib::pointwise::constant`.
    """
    return Form._from_impl(space, _core.pointwise_constant(space._impl, float(c)))


class _CallableJacobian(LinearOperator):
    """diag(f'(x)) for a Python callable, recomputed from x at every use."""

    def __init__(self, F: PointwiseMap, x: Form):
        self.domain = self.range = F.domain
        self._F, self._x = F, x

    @property
    def _impl(self):
        d = self.domain.zeros()
        self._F.derivative(self._x, d)
        return _core.diagonal(d._impl)


class PointwiseMap(NonlinearOperator):
    """A function applied to every value of a 0-form or every density of an :math:`n`-form.

    Mirror of :cpp:class:`declib::PointwiseMap`:
    :math:`F(x)_i = |\\sigma_i|\\, f(x_i / |\\sigma_i|)` (:math:`|\\sigma_i| = 1`
    for 0-forms). The Jacobian is the exact diagonal operator
    :math:`\\operatorname{diag}(f'(x_i / |\\sigma_i|))`, held with ``x`` by
    reference so that it follows later changes of ``x``.

    Parameters
    ----------
    space : FormSpace
        Space of 0-forms or :math:`n`-forms; the domain and the range.
    f : str or callable
        A built-in function (``"exp"``, ``"log"``, ``"sqrt"``, ``"sin"``,
        ``"cos"``, ``"tan"``, ``"asin"``, ``"acos"``, ``"atan"``, ``"sinh"``,
        ``"cosh"``, ``"tanh"``, ``"abs"``, ``"sign"`` or ``"step"``), evaluated in C++, or
        a Python callable acting on NumPy arrays, evaluated on the host
        (slow; for prototyping).
    df : callable, optional
        The derivative of a Python callable ``f`` (required with one).
    """

    def __init__(self, space: FormSpace, f: str | Callable, df: Callable | None = None):
        self.domain = self.range = space
        if isinstance(f, str):
            self._impl = _core.PointwiseMap(space._impl, f)
            self._f = self._df = None
        else:
            if df is None:
                raise TypeError("PointwiseMap: a Python function needs its derivative df")
            self._impl = None
            self._f, self._df = f, df
            self._m = cell_measures(space).to_numpy()

    @classmethod
    def power(cls, space: FormSpace, p: float) -> PointwiseMap:
        """:math:`x \\mapsto x^p`; see :cpp:func:`declib::PointwiseMap::power`."""
        out = cls.__new__(cls)
        out.domain = out.range = space
        out._impl = _core.PointwiseMap.power(space._impl, float(p))
        out._f = out._df = None
        return out

    @classmethod
    def on_values(cls, space: FormSpace, f: str) -> PointwiseMap:
        """The built-in function ``f`` of the values of a form of any degree: :math:`F(x)_i = f(x_i)`.

        No cell measures and no degree check; see :cpp:func:`declib::PointwiseMap::on_values` and
        :mod:`declib.valuewise`.
        """
        out = cls.__new__(cls)
        out.domain = out.range = space
        out._impl = _core.PointwiseMap.on_values(space._impl, f)
        out._f = out._df = None
        return out

    @classmethod
    def power_on_values(cls, space: FormSpace, p: float) -> PointwiseMap:
        """:math:`x_i \\mapsto x_i^p` on the values of a form of any degree."""
        out = cls.__new__(cls)
        out.domain = out.range = space
        out._impl = _core.PointwiseMap.power_on_values(space._impl, float(p))
        out._f = out._df = None
        return out

    @property
    def is_on_values(self) -> bool:
        """True for a value-wise map (:meth:`on_values`, :meth:`power_on_values`)."""
        return self._impl is not None and self._impl.is_on_values()

    @property
    def name(self) -> str:
        """Name used in error messages."""
        return self._impl.name() if self._impl is not None else getattr(self._f, "__name__", "pointwise")

    def _check(self, *forms: Form) -> None:
        for f in forms:
            if not f.space.same_type_as(self.domain):
                raise TypeError(f"PointwiseMap: a {f.type} is not in the space of the map ({self.domain.type})")

    def apply(self, x: Form, y: Form) -> None:
        """Compute :math:`y = F(x)`."""
        if self._impl is not None:
            self._impl.apply(x._impl, y._impl)
            return
        self._check(x, y)
        m = self._m
        y.vec.setArray(m * np.asarray(self._f(x.to_numpy() / m), dtype=float))

    def derivative(self, x: Form, d: Form) -> None:
        """Write the diagonal of the Jacobian at ``x`` into ``d``."""
        if self._impl is not None:
            self._impl.derivative(x._impl, d._impl)
            return
        self._check(x, d)
        d.vec.setArray(np.asarray(self._df(x.to_numpy() / self._m), dtype=float))

    def jacobian(self, x: Form) -> LinearOperator:
        """The diagonal Jacobian at ``x``; follows later changes of ``x``."""
        if self._impl is not None:
            return _Wrapped(self.domain, self.range, self._impl.jacobian(x._impl))
        return _CallableJacobian(self, x)

    def apply_jacobian(self, x: Form, v: Form, y: Form) -> None:
        """:math:`y = \\operatorname{diag}(f')\\, v`."""
        if self._impl is not None:
            self._impl.apply_jacobian(x._impl, v._impl, y._impl)
            return
        d = self.domain.zeros()
        self.derivative(x, d)
        y.vec.pointwiseMult(d.vec, v.vec)

    def apply_jacobian_transpose(self, x: Form, w: Form, z: Form) -> None:
        """:math:`z = \\operatorname{diag}(f')\\, w` (the Jacobian is symmetric)."""
        self.apply_jacobian(x, w, z)


class PointwiseBinaryMap:
    """An operation of two forms of the same space, applied pointwise.

    Mirror of :cpp:class:`declib::PointwiseBinaryMap`:
    :math:`z_i = |\\sigma_i|\\, g(x_i / |\\sigma_i|, y_i / |\\sigma_i|)`.

    Parameters
    ----------
    space : FormSpace
        Space of 0-forms or :math:`n`-forms, of both arguments and the result.
    op : str
        ``"add"``, ``"subtract"``, ``"multiply"``, ``"divide"``, ``"pow"``,
        ``"atan2"``, ``"min"`` or ``"max"``.
    """

    def __init__(self, space: FormSpace, op: str):
        self.space = space
        self._impl = _core.PointwiseBinaryMap(space._impl, op)

    @classmethod
    def on_values(cls, space: FormSpace, op: str) -> PointwiseBinaryMap:
        """The built-in operation ``op`` of the values of forms of any degree: :math:`z_i = g(x_i, y_i)`.

        See :cpp:func:`declib::PointwiseBinaryMap::on_values` and :mod:`declib.valuewise`.
        """
        out = cls.__new__(cls)
        out.space = space
        out._impl = _core.PointwiseBinaryMap.on_values(space._impl, op)
        return out

    @property
    def is_on_values(self) -> bool:
        """True for a value-wise operation (:meth:`on_values`)."""
        return self._impl.is_on_values()

    @property
    def name(self) -> str:
        """Name used in error messages."""
        return self._impl.name()

    def apply(self, x: Form, y: Form, z: Form) -> None:
        """Compute :math:`z = g(x, y)`; ``z`` may be ``x`` or ``y``."""
        self._impl.apply(x._impl, y._impl, z._impl)

    def __call__(self, x: Form, y: Form) -> Form:
        z = self.space.zeros()
        self.apply(x, y, z)
        return z

    def jacobian(self, argument: int, x: Form, y: Form) -> LinearOperator:
        """The diagonal partial derivative with respect to argument 0 (``x``) or 1 (``y``) at ``(x, y)``."""
        return _Wrapped(self.space, self.space, self._impl.jacobian(argument, x._impl, y._impl))

    def derivative(self, argument: int, x: Form, y: Form, d: Form) -> None:
        """Write the diagonal of :meth:`jacobian` into ``d``."""
        self._impl.derivative(argument, x._impl, y._impl, d._impl)


def _is_expr(x) -> bool:
    from declib.composed import Expr

    return isinstance(x, Expr)


def _unary(name: str, x: Form) -> Form:
    if _is_expr(x):
        return x._unary(name)
    return PointwiseMap(x.space, name)(x)


def _binary(name: str, x: Form, y: Form) -> Form:
    if _is_expr(x):
        return x._binary(name, y)
    if _is_expr(y):
        return y._binary_reversed(name, x)
    return PointwiseBinaryMap(x.space, name)(x, y)


def exp(x: Form) -> Form:
    """:math:`e^x`."""
    return _unary("exp", x)


def log(x: Form) -> Form:
    """Natural logarithm."""
    return _unary("log", x)


def sqrt(x: Form) -> Form:
    """Square root."""
    return _unary("sqrt", x)


def sin(x: Form) -> Form:
    """Sine."""
    return _unary("sin", x)


def cos(x: Form) -> Form:
    """Cosine."""
    return _unary("cos", x)


def tan(x: Form) -> Form:
    """Tangent."""
    return _unary("tan", x)


def asin(x: Form) -> Form:
    """Arcsine."""
    return _unary("asin", x)


def acos(x: Form) -> Form:
    """Arccosine."""
    return _unary("acos", x)


def atan(x: Form) -> Form:
    """Arctangent."""
    return _unary("atan", x)


def sinh(x: Form) -> Form:
    """Hyperbolic sine."""
    return _unary("sinh", x)


def cosh(x: Form) -> Form:
    """Hyperbolic cosine."""
    return _unary("cosh", x)


def tanh(x: Form) -> Form:
    """Hyperbolic tangent."""
    return _unary("tanh", x)


def abs(x: Form) -> Form:  # noqa: A001 - mirrors declib::pointwise::abs
    """Absolute value (derivative 1 at 0)."""
    return _unary("abs", x)


def sign(x: Form) -> Form:
    """1 where :math:`x \\ge 0`, -1 elsewhere: the derivative of :func:`abs` (its own derivative is 0)."""
    return _unary("sign", x)


def step(x: Form) -> Form:
    """1 where :math:`x \\ge 0`, 0 elsewhere: the derivative of :math:`\\max(x, 0)` (its own derivative is 0)."""
    return _unary("step", x)


def pow(x: Form | float, y: Form | float) -> Form:  # noqa: A001 - mirrors declib::pointwise::pow
    """:math:`x^y` for a form and a float exponent, two forms, or a float base and a form.

    Accepts :class:`~declib.composed.Expr` in place of forms, building a node.
    """
    if _is_expr(x) and not _is_expr(y) and not isinstance(y, Form):
        return x._power(float(y))
    if _is_expr(x) or _is_expr(y):
        return _binary("pow", x, y)
    if isinstance(x, Form) and not isinstance(y, Form):
        return PointwiseMap.power(x.space, float(y))(x)
    if isinstance(x, Form):
        return _binary("pow", x, y)
    return _binary("pow", constant(y.space, float(x)), y)


def atan2(y: Form, x: Form) -> Form:
    """:math:`\\operatorname{atan2}(y, x)`, the angle of the point :math:`(x, y)`."""
    return _binary("atan2", y, x)


def min(x: Form, y: Form | float) -> Form:  # noqa: A001 - mirrors declib::pointwise::min
    """Pointwise minimum with a form or a constant (derivative to ``x`` at ties)."""
    return _binary("min", x, y if isinstance(y, Form) or _is_expr(y) else constant(x.space, float(y)))


def max(x: Form, y: Form | float) -> Form:  # noqa: A001 - mirrors declib::pointwise::max
    """Pointwise maximum with a form or a constant (derivative to ``x`` at ties)."""
    return _binary("max", x, y if isinstance(y, Form) or _is_expr(y) else constant(x.space, float(y)))
