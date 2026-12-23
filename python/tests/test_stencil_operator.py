"""StencilOperator: operators written as statements on the grid, from Python."""

import numpy as np
import pytest

import declib as dl
from declib import stencil as st

from test_contract import check_linear, manifold, random_form


def max_diff(a, b):
    d = a.copy()
    d -= b
    return d.norm("max")


def d0(s):
    for a in range(s.dimension):
        e = [0, 0, 0]
        e[a] = 1
        s.assign(1 << a, s.read(0, 0, e) - s.read(0, 0))


@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
@pytest.mark.parametrize("n", [1, 2])
def test_exterior_derivative_as_a_stencil(n, boundary):
    M = manifold(n, 5, boundary)
    V0, V1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    d = dl.ExteriorDerivative(V0)
    evaluations = ["pernode", "compiled"] if n == 1 else ["pernode"]
    for ev in evaluations:
        S = dl.StencilOperator([V0], V1, d0, "d", evaluation=ev)
        assert S.evaluation == ev
        assert S.is_linear and S.is_linear_in(0) and S.depends_on(0)
        x = random_form(V0, 1)
        assert max_diff(S(x), d(x)) < 1e-13 * (1 + x.norm("max"))
        check_linear(S.derivative(0, x))


def test_decorator_derivatives_and_graphs():
    M = manifold(2, 5, dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.STRAIGHT)
    c = random_form(V, 7)
    c.vec.shift(2.0)

    @dl.stencil_operator([V, V], V, coefficients=[c], evaluation="pernode")
    def reaction(s):
        u, q = s.read(0, 0), s.read(1, 0)
        s.assign(0, s.coefficient(0, 0) * u * st.exp(s.read(1, 0, (1, 0))) + s.read(0, 0, (0, -1)) ** 3
                 - st.sin(q) / (1 + u * u))

    assert reaction.name == "reaction"
    assert not reaction.is_linear_in(0) and not reaction.is_linear_in(1)
    assert reaction.has_exact_derivative(0) and reaction.has_exact_derivative(1)
    u, q = random_form(V, 1), random_form(V, 2)
    check_linear(reaction.derivative(0, u, q))
    check_linear(reaction.derivative(1, u, q))
    # As a node of a graph: adjoint and second derivatives.
    eu, eq = dl.Expr.argument(V, "u"), dl.Expr.argument(V, "q")
    G = dl.ComposedOperator(reaction(eu, eq) + eu, [eu, eq], evaluation="pernode")
    X = dl.MultiForm(G.domain_space)
    X[0], X[1] = u, q
    v, w2, w = dl.MultiForm(G.domain_space), dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
    for i in range(2):
        v[i] = random_form(V, 3 + i)
        w2[i] = random_form(V, 5 + i)
    w[0] = random_form(V, 9)
    assert dl.check_adjoint(G, X, v, w) < 1e-12
    r, sym = dl.check_second_derivative(G, X, v, w2, w)
    assert sym < 1e-12
    assert all(r[i - 1] / r[i] > 3.5 for i in range(1, len(r)) if r[i] > 1e-12)
    # The node's own second derivatives pair with their transposes.
    for s in range(2):
        for t in range(2):
            d2 = reaction.apply_second_derivative(s, t, [u, q], v[s], w2[t])
            z = reaction.apply_second_derivative_transpose(s, t, [u, q], v[s], w[0])
            lhs, rhs = d2.vec.dot(w[0].vec), z.vec.dot(w2[t].vec)
            assert abs(lhs - rhs) < 1e-12 * (1 + abs(lhs))


def test_selects_and_refusals():
    M = manifold(1, 6)
    V = M.space(0, dl.Orientation.STRAIGHT)

    def upwind(s):
        v = s.read(1, 0)
        s.assign(0, st.select(v, v * s.read(0, 0, (-1,)), v * s.read(0, 0)))

    U = dl.StencilOperator([V, V], V, upwind, evaluation="pernode")
    assert U.is_linear_in(0) and U.has_exact_derivative(0)
    assert not U.has_exact_derivative(1)
    P = dl.StencilOperator([V], V, lambda s: s.assign(0, abs(s.read(0, 0)) + st.maximum(s.read(0, 0), s.constant(0))),
                           evaluation="pernode")
    assert not P.has_exact_derivative(0)
    R = dl.StencilOperator([V], V, lambda s: s.assign(0, st.where_defined(s.read(0, 0), st.sqrt(s.read(0, 0)))),
                           evaluation="pernode")
    assert R.has_exact_derivative(0)
    x = random_form(V, 3)
    x.vec.abs()
    y = R(x)
    y.vec.pointwiseMult(y.vec, y.vec)
    assert max_diff(y, x) < 1e-13
    x.vec.shift(-10.0)
    assert np.isnan(R(x).vec.getArray(readonly=True)).all()
    W = M.space(1, dl.Orientation.STRAIGHT)
    with pytest.raises(TypeError):
        dl.StencilOperator([V], W, lambda s: s.assign(0, s.read(0, 0)), evaluation="pernode")
    with pytest.raises(TypeError):
        dl.StencilOperator([V], V, lambda s: s.assign(0, s.read(0, 1)), evaluation="pernode")

    def fails(s):
        raise ValueError("from the definition")

    with pytest.raises(ValueError, match="from the definition"):
        dl.StencilOperator([V], V, fails, evaluation="pernode")
