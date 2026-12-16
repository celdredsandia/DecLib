"""Scalar parameters as forms (GlobalSpace) and graph leaves."""

import numpy as np
import pytest

import declib as dl
from declib import pointwise as pw

from test_composed import positive_form
from test_contract import manifold, random_form
from parallel import RANK, gather


def test_layout_and_values():
    M = manifold(2, 4, dl.Boundary.GHOSTED)
    G = dl.GlobalSpace(M, 3)
    assert G.is_global and not G.is_boundary
    assert G.global_size == 3 and G.local_size == (3 if RANK == 0 else 0)  # rank 0 owns the values
    c = G.form([1.5, -2.0, 4.0])
    assert G.values(c) == [1.5, -2.0, 4.0]
    assert np.allclose(gather(c), [1.5, -2.0, 4.0])
    assert G.dual_space() is G
    assert G.same_type_as(dl.GlobalSpace(M, 3))
    assert not G.same_type_as(M.space(0, dl.Orientation.STRAIGHT, dl.Bundle.trivial(3)))
    W = dl.MultiFormSpace([M.space(1, dl.Orientation.STRAIGHT), G])
    assert W.global_size == M.space(1, dl.Orientation.STRAIGHT).global_size + 3
    with pytest.raises(TypeError):
        G.boundary_space()
    with pytest.raises(TypeError):
        _ = G.complex
    with pytest.raises(TypeError):
        G.form([1.0])
    with pytest.raises(TypeError):
        dl.HodgeStar(G)
    with pytest.raises(TypeError):
        dl.component(dl.Expr.argument(G, "c"), 3)


def test_graphs_in_the_numbers():
    M = manifold(2, 5, dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.STRAIGHT)
    G = dl.GlobalSpace(M, 2)
    c, u = dl.Expr.argument(G, "c"), dl.Expr.argument(V, "u")
    a, b = dl.component(c, 0), dl.component(c, 1)
    y = a * u + b.exp() * pw.exp(u)
    Gop = dl.ComposedOperator(y, [c, u])
    assert Gop.derivative_quality() == dl.DerivativeQuality.EXACT
    assert Gop.derivative_quality(2) == dl.DerivativeQuality.EXACT
    X = dl.MultiForm(Gop.domain_space)
    X[0], X[1] = G.form([0.7, -0.3]), positive_form(V, 1)
    v, w, z = dl.MultiForm(Gop.domain_space), dl.MultiForm(Gop.domain_space), dl.MultiForm(Gop.range_space)
    for i in range(2):
        v[i] = random_form(Gop.domains[i], 2 + i)
        w[i] = random_form(Gop.domains[i], 4 + i)
    z[0] = random_form(Gop.range, 7)
    assert dl.check_adjoint(Gop, X, v, z) < 1e-12
    r, sym = dl.check_second_derivative(Gop, X, v, w, z)
    assert sym < 1e-12
    assert all(r[i - 1] / r[i] > 3.5 for i in range(1, len(r)) if r[i] > 1e-12)
    # A functional with a Tikhonov term on the numbers: its gradient in c.
    J = dl.ComposedFunctional(0.5 * a * dl.inner(u, u) + 0.5 * dl.inner(c, c), [c, u])
    g = dl.MultiForm(J.domain_space.dual_space())
    J.gradient(X, g)
    uu = dl.InnerProduct(V)(X[1], X[1])
    assert np.isclose(G.values(g[0])[0], 0.5 * uu + 0.7)
    assert np.isclose(G.values(g[0])[1], -0.3)
