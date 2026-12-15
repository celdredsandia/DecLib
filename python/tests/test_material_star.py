"""The material Hodge star with its coefficient as an input (serial)."""

import numpy as np
import pytest

import declib as dl

from test_composed import positive_form
from test_contract import check_linear, manifold, random_form

AVERAGES = list(dl.CoefficientAverage)


def coefficient_space(M, complex_, bundle=None):
    for o in (dl.Orientation.STRAIGHT, dl.Orientation.TWISTED):
        V = M.space(0, o, bundle)
        if V.complex is complex_:
            return V
    raise AssertionError


def max_diff(a, b):
    d = a.copy()
    d -= b
    return d.norm("max")


@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
@pytest.mark.parametrize("host", [dl.Complex.DUAL, dl.Complex.PRIMAL])
def test_agrees_with_the_material_star(boundary, host):
    M = manifold(2, 5, boundary)
    C = coefficient_space(M, host)
    c = positive_form(C, 1)
    for avg in AVERAGES:
        for reciprocal in (False, True):
            for k in range(3):
                V = M.space(k, dl.Orientation.STRAIGHT)
                S = dl.MaterialHodgeStar(V, C, average=avg, reciprocal=reciprocal)
                w = dl.Material.from_form(M.geometry, c, average=avg)
                ref = dl.HodgeStar(V, material=w.reciprocal() if reciprocal else w)
                x = random_form(V, 2)
                y = S.apply(c, x)
                assert max_diff(y, ref(x)) < 1e-13 * (1 + y.norm("max"))
                assert S.is_linear_in(1)
                assert S.is_linear_in(0) == (not reciprocal and avg in (dl.CoefficientAverage.POINT,
                                                                         dl.CoefficientAverage.ARITHMETIC))
    # material_mass is the weighted mass.
    V = M.space(1, dl.Orientation.TWISTED)
    Mc = dl.material_mass(V, C)
    w = dl.Material.from_form(M.geometry, c)
    x = random_form(V, 3)
    assert max_diff(Mc.apply(c, x), dl.mass(V, materials={0: w, 1: w, 2: w})(x)) < 1e-13 * (1 + x.norm("max"))


def test_derivatives_and_graphs():
    M = manifold(2, 5, dl.Boundary.GHOSTED)
    C = coefficient_space(M, dl.Complex.DUAL)
    V = M.space(1, dl.Orientation.STRAIGHT)
    S = dl.MaterialHodgeStar(V, C, average=dl.CoefficientAverage.HARMONIC)
    c, x = positive_form(C, 1), random_form(V, 2)
    check_linear(S.derivative(0, c, x))
    check_linear(S.derivative(1, c, x))
    ec, ex = dl.Expr.argument(C, "c"), dl.Expr.argument(V, "x")
    G = dl.ComposedOperator(S(ec, ex), [ec, ex])
    assert G.derivative_quality() == dl.DerivativeQuality.EXACT
    assert G.derivative_quality(2) == dl.DerivativeQuality.EXACT
    X = dl.MultiForm(G.domain_space)
    X[0], X[1] = c, x
    v, u, w = dl.MultiForm(G.domain_space), dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
    for i in range(2):
        v[i] = random_form(G.domains[i], 3 + i)
        u[i] = random_form(G.domains[i], 5 + i)
    v[0].vec.scale(0.25)
    u[0].vec.scale(0.25)
    w[0] = random_form(S.range, 9)
    assert dl.check_adjoint(G, X, v, w) < 1e-12
    r, sym = dl.check_second_derivative(G, X, v, u, w)
    assert sym < 1e-12
    assert all(r[i - 1] / r[i] > 3.5 for i in range(1, len(r)) if r[i] > 1e-12)
    # The node's own second derivatives pair with their transposes.
    for s in range(2):
        for t in range(2):
            d2 = S.apply_second_derivative(s, t, c, x, v[s], u[t])
            z = S.apply_second_derivative_transpose(s, t, c, x, v[s], w[0])
            lhs, rhs = d2.vec.dot(w[0].vec), z.vec.dot(u[t].vec)
            assert abs(lhs - rhs) < 1e-12 * (1 + abs(lhs))
    # weights() of a constant coefficient.
    one = C.zeros()
    one.vec.set(2.0)
    wt = S.weights(one)
    assert np.allclose(wt.vec.getArray(), 2.0)


def test_tensor_coefficient_and_errors():
    M = manifold(2, 5)
    C2 = coefficient_space(M, dl.Complex.DUAL, dl.Bundle.trivial(2))
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    S = dl.MaterialHodgeStar(V1, C2, average=dl.CoefficientAverage.ARITHMETIC)
    c, x = positive_form(C2, 1), random_form(V1, 2)
    ref = dl.HodgeStar(V1, material=dl.Material.from_form(M.geometry, c, average=dl.CoefficientAverage.ARITHMETIC))
    assert max_diff(S.apply(c, x), ref(x)) < 1e-13
    with pytest.raises(TypeError):
        dl.MaterialHodgeStar(M.space(0, dl.Orientation.STRAIGHT), C2)
    with pytest.raises(TypeError):
        dl.MaterialHodgeStar(V1, M.space(1, dl.Orientation.TWISTED))
    with pytest.raises(TypeError):
        dl.MaterialHodgeStar(V1, coefficient_space(M, dl.Complex.DUAL), scheme=dl.HodgeOptions.high_order(4))
