"""Value-wise functions of forms of any degree.

Mirror of the C++ ``declib::valuewise`` functions and
:cpp:func:`declib::PointwiseMap::on_values`. Each function acts on the
coefficients one at a time, :math:`y_i = f(x_i)` or :math:`z_i = g(x_i, y_i)`,
on a form of any degree, on the domain or on a boundary: no cell measures,
no degree check. A coefficient of a :math:`k`-form for :math:`0 < k < n` is an
integral over a :math:`k`-cell, not a point value, so these are not functions
of the represented field: they are the algebra of schemes that weight their
cochains one value at a time (a temperature averaged to edges, a
conductivity per face), written so that such a scheme can be a graph. On
0-forms they agree with :mod:`declib.pointwise`; on :math:`n`-forms they do
not (those act on densities).

Every function also accepts :class:`~declib.composed.Expr` arguments, and
then builds a node of a composed operator instead of computing a form.

Examples
--------
>>> import declib as dl
>>> from declib import valuewise as vw
>>> topo = dl.StagTopology(cells=(8, 8))
>>> M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
>>> V1 = M.space(1, dl.Orientation.STRAIGHT)
>>> t = vw.constant(V1, 2.0)
>>> k = vw.divide(1.0, vw.pow(t, 3.0))
"""

from __future__ import annotations

from declib import _core
from declib.forms import Form, FormSpace
from declib.pointwise import PointwiseBinaryMap, PointwiseMap

__all__ = [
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
    "multiply",
    "divide",
    "atan2",
    "min",
    "max",
    "plus",
]


def constant(space: FormSpace, c: float) -> Form:
    """The form with the value ``c`` in every coefficient. See :cpp:func:`declib::valuewise::constant`."""
    return Form._from_impl(space, _core.valuewise_constant(space._impl, float(c)))


def _is_expr(x) -> bool:
    from declib.composed import Expr

    return isinstance(x, Expr)


def _space(x) -> FormSpace:
    return x.space


def _operand(x, like) -> object:
    """``x`` as a form or an expression next to ``like``: floats become constants."""
    if isinstance(x, Form) or _is_expr(x):
        return x
    c = constant(_space(like), float(x))
    if _is_expr(like):
        from declib.composed import Expr

        return Expr.constant(c, str(x))
    return c


def _unary(name: str, x):
    if _is_expr(x):
        from declib.composed import Expr

        return Expr._make(_core.Expr.valuewise_unary(name, x._impl), x.space, x._refs)
    return PointwiseMap.on_values(x.space, name)(x)


def _binary(name: str, x, y):
    if _is_expr(x) or _is_expr(y):
        from declib.composed import Expr

        if not _is_expr(x):
            x = Expr.constant(x) if isinstance(x, Form) else _operand(x, y)
        if not _is_expr(y):
            y = Expr.constant(y) if isinstance(y, Form) else _operand(y, x)
        return Expr._make(_core.Expr.valuewise_binary(name, x._impl, y._impl), x.space, x._refs + y._refs)
    if not isinstance(x, Form):
        x = _operand(x, y)
    if not isinstance(y, Form):
        y = _operand(y, x)
    return PointwiseBinaryMap.on_values(x.space, name)(x, y)


def exp(x):
    """:math:`e^{x_i}`."""
    return _unary("exp", x)


def log(x):
    """:math:`\\log x_i`."""
    return _unary("log", x)


def sqrt(x):
    """:math:`\\sqrt{x_i}`."""
    return _unary("sqrt", x)


def sin(x):
    """:math:`\\sin x_i`."""
    return _unary("sin", x)


def cos(x):
    """:math:`\\cos x_i`."""
    return _unary("cos", x)


def tan(x):
    """:math:`\\tan x_i`."""
    return _unary("tan", x)


def asin(x):
    """:math:`\\arcsin x_i`."""
    return _unary("asin", x)


def acos(x):
    """:math:`\\arccos x_i`."""
    return _unary("acos", x)


def atan(x):
    """:math:`\\arctan x_i`."""
    return _unary("atan", x)


def sinh(x):
    """:math:`\\sinh x_i`."""
    return _unary("sinh", x)


def cosh(x):
    """:math:`\\cosh x_i`."""
    return _unary("cosh", x)


def tanh(x):
    """:math:`\\tanh x_i`."""
    return _unary("tanh", x)


def abs(x):  # noqa: A001 - mirrors declib::valuewise::abs
    """:math:`|x_i|` (derivative 1 at 0)."""
    return _unary("abs", x)


def sign(x):
    """1 where :math:`x_i \\ge 0`, -1 elsewhere: the derivative of :func:`abs` (its own derivative is 0)."""
    return _unary("sign", x)


def step(x):
    """1 where :math:`x_i \\ge 0`, 0 elsewhere: the derivative of :math:`\\max(x_i, 0)` (its own derivative is 0)."""
    return _unary("step", x)


def pow(x, y):  # noqa: A001 - mirrors declib::valuewise::pow
    """:math:`x_i^p` for a float exponent, or :math:`x_i^{y_i}` for two forms."""
    if not isinstance(y, Form) and not _is_expr(y):
        if _is_expr(x):
            from declib.composed import Expr

            return Expr._make(_core.Expr.valuewise_power(x._impl, float(y)), x.space, x._refs)
        return PointwiseMap.power_on_values(x.space, float(y))(x)
    return _binary("pow", x, y)


def multiply(x, y):
    """:math:`x_i y_i`."""
    return _binary("multiply", x, y)


def divide(x, y):
    """:math:`x_i / y_i`; either may be a float."""
    return _binary("divide", x, y)


def atan2(y, x):
    """:math:`\\operatorname{atan2}(y_i, x_i)`."""
    return _binary("atan2", y, x)


def min(x, y):  # noqa: A001 - mirrors declib::valuewise::min
    """:math:`\\min(x_i, y_i)` with a form or a float (derivative to ``x`` at ties)."""
    return _binary("min", x, y)


def max(x, y):  # noqa: A001 - mirrors declib::valuewise::max
    """:math:`\\max(x_i, y_i)` with a form or a float (derivative to ``x`` at ties)."""
    return _binary("max", x, y)


def plus(x, c: float):
    """:math:`x_i + c`."""
    return _binary("add", x, float(c))
