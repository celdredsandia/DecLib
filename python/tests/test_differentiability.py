"""Differentiability from Python: derivative qualities, the piecewise kind, derivative operators and the checks (serial)."""

import numpy as np
import pytest

import declib as dl
from declib import pointwise as pw

from test_composed import positive_form
from test_contract import check_linear, manifold, random_form

Q = dl.DerivativeQuality


def fixed(order=5, **kw):
    return dl.ReconstructionOptions(order, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.FIXED,
                                    fixed_epsilon=1e-6, **kw)


def smooth_form(space, seed):
    f = space.zeros()
    n = space.local_size
    t = np.linspace(0, 1, n, endpoint=False)
    noise = np.random.default_rng(seed).uniform(-1, 1, n)
    f.vec.setArray(1 + 0.6 * np.sin(2 * np.pi * t) + 0.05 * noise)
    return f


def test_qualities_of_graphs():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    f, g = dl.Expr.argument(V0, "f"), dl.Expr.argument(V0, "g")
    smooth = dl.ComposedOperator(pw.exp(f * g) + pw.log(f), [f, g])
    assert smooth.derivative_quality() == Q.EXACT
    assert smooth.derivative_quality(2) == Q.EXACT
    kinks = dl.ComposedOperator(pw.abs(f) + pw.max(f, g), [f, g])
    assert kinks.has_exact_jacobian
    assert kinks.derivative_quality() == Q.PIECEWISE
    assert dl.derivative_quality(pw.abs(f) + g, [g]) == Q.EXACT
    assert dl.derivative_quality([pw.abs(f) + g], [f]) == Q.PIECEWISE
    assert dl.PointwiseMap(V0, "abs").differentiability(1) == Q.PIECEWISE
    assert dl.PointwiseMap(V0, "exp").differentiability(2) == Q.EXACT
    F = dl.ComposedFunctional(dl.max_of(f) + dl.inner(f, f), [f])
    assert F.derivative_quality() == Q.PIECEWISE


def test_interior_products_and_lie_derivatives():
    M = manifold(2, 8, stencil_width=3)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    X = random_form(XS, 1)
    a, v = smooth_form(V, 2), random_form(V, 3)
    up = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))
    assert up.differentiability(0) == Q.PIECEWISE
    assert up.differentiability(1) == Q.EXACT
    assert up.has_piecewise_jacobian_left
    check_linear(up.piecewise_jacobian_left(X, a))
    # The domain-mean epsilon of the presets is held fixed: approximate.
    assert dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5)).differentiability(1) == Q.APPROXIMATE
    teno = dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=fixed(5))
    ip = dl.InteriorProduct(XS, V, teno)
    assert ip.differentiability(1) == Q.PIECEWISE
    J = ip.piecewise_jacobian_right(X, a)
    check_linear(J)
    # Taylor test away from the switches.
    f0, jv = ip(X, a), J(v)
    r = []
    for h in (1e-7, 5e-8, 2.5e-8):
        p = a.copy()
        p.axpy(h, v)
        d = ip(X, p)
        d.axpy(-1, f0)
        d.axpy(-h, jv)
        r.append(d.norm("max"))
    assert max(r) < 1e-9
    # As a node: Exact refuses it, Piecewise takes the active branch.
    e = dl.Expr.argument(V, "a")
    G = dl.ComposedOperator(ip(dl.Expr.parameter(X), e), [e])
    assert G.derivative_quality() == Q.PIECEWISE
    with pytest.raises(TypeError):
        G.jacobian(a)
    y = G.range.zeros()
    G.apply_jacobian(a, v, y, kind=dl.Linearization.PIECEWISE)
    d = y.copy()
    d -= jv
    assert d.norm("max") < 1e-12 * (1 + jv.norm("max"))
    assert dl.check_adjoint(G, a, v, random_form(G.range, 4), kind=dl.Linearization.PIECEWISE) < 1e-12
    # The Lie derivative.
    L = dl.LieDerivative(X, V, teno)
    assert not L.has_exact_jacobian
    assert L.has_piecewise_jacobian
    assert L.differentiability() == Q.PIECEWISE
    check_linear(L.piecewise_jacobian(a))


def test_derivative_operators_and_checks():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    w00 = dl.Wedge(V0, V0, dl.CupProduct())
    c = positive_form(V0, 5)
    f, g = dl.Expr.argument(V0, "f"), dl.Expr.argument(V0, "g")
    G = dl.ComposedOperator([pw.exp(w00(f, g)) * dl.Expr.parameter(c), pw.log(f) * g], [f, g])
    x = dl.MultiForm(G.domain_space)
    x[0], x[1] = positive_form(V0, 6), positive_form(V0, 7)
    v, u = dl.MultiForm(G.domain_space), dl.MultiForm(G.domain_space)
    w = dl.MultiForm(G.range_space)
    for i in range(2):
        v[i], u[i], w[i] = random_form(V0, 8 + i), random_form(V0, 10 + i), random_form(V0, 12 + i)
    T = G.tangent_operator()
    assert T is G.tangent_operator()
    assert T.num_arguments == 4
    y, yt = dl.MultiForm(G.range_space), dl.MultiForm(T.range_space)
    G.apply_jacobian(x, v, y)
    xt = dl.MultiForm(T.domain_space)
    for i in range(2):
        xt[i], xt[2 + i] = x[i], v[i]
    T.apply(xt, yt)
    d = yt.copy()
    d -= y
    assert d.norm("max") < 1e-12 * (1 + y.norm("max"))
    assert G.adjoint_operator().num_arguments == 4
    assert G.second_order_adjoint_operator().num_arguments == 8
    assert dl.check_adjoint(G, x, v, w) < 1e-12
    assert G.derivative_quality(2) == Q.EXACT
    r, sym = dl.check_second_derivative(G, x, v, u, w)
    assert sym < 1e-12
    assert sum(r[i - 1] / r[i] > 3.5 for i in range(1, len(r))) >= len(r) - 2
    # A linear operator.
    d1 = dl.ExteriorDerivative(V0)
    assert dl.check_adjoint(d1, random_form(V0, 20), random_form(d1.range, 21)) < 1e-14
