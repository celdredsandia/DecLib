"""frozen_apply of Lie-derivative linearizations, and the density-weighted velocity as a graph node."""

import numpy as np
import pytest

import declib as dl

from test_composed import positive_form
from test_contract import manifold, random_form


def max_diff(a, b):
    d = a.copy()
    d -= b
    return d.norm("max")


def quadratic(r):
    return all(r[i - 1] / r[i] > 3.5 for i in range(1, len(r)) if r[i] > 1e-11)


@pytest.mark.parametrize("fiber", ["gradient", "adjoint"])
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_vector_field_jacobian_lowers(fiber, boundary):
    """frozen_apply of vector_field_jacobian is a differentiable node of the velocity and the momentum."""
    M = manifold(2, 8, boundary, dl.GridMapping.twisted_on_primal(), stencil_width=4)
    V = M.space(2, dl.Orientation.TWISTED, dl.Bundle.cotangent(2, dl.Orientation.STRAIGHT))
    U = V.dual_space()
    Xc, mc = U.zeros(), V.zeros()
    L = dl.LieDerivative(Xc, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND), fiber=fiber)
    T = L.vector_field_jacobian(mc)
    X, m, w = dl.Expr.argument(U, "X"), dl.Expr.argument(V, "m"), dl.Expr.argument(U, "w")
    G = dl.ComposedOperator(dl.frozen_apply(T, [(Xc, X), (mc, m)], w), [X, m, w])
    assert G.derivative_quality() == dl.DerivativeQuality.PIECEWISE
    x = dl.MultiForm(G.domain_space)
    x[0], x[1], x[2] = positive_form(U, 1), random_form(V, 2), random_form(U, 3)
    y = G(x)[0]
    Xc.vec.array[:] = x[0].vec.array
    mc.vec.array[:] = x[1].vec.array
    assert max_diff(y, T(x[2])) < 1e-12 * (1 + y.norm("max"))
    v, u, wt = dl.MultiForm(G.domain_space), dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
    for i in range(3):
        v[i] = random_form(G.domains[i], 4 + i)
        u[i] = random_form(G.domains[i], 8 + i)
    wt[0] = random_form(G.ranges[0], 12)
    piecewise = dl.Linearization.PIECEWISE
    assert dl.check_adjoint(G, x, v, wt, kind=piecewise) < 1e-12
    r, sym = dl.check_second_derivative(G, x, v, u, wt, 1e-4, 6, kind=piecewise)
    assert sym < 1e-11
    assert quadratic(r)


def test_operators_that_cannot_be_lowered_stay_frozen():
    M = manifold(2, 8, stencil_width=4)
    V = M.space(2, dl.Orientation.TWISTED)
    U = M.space(1, dl.Orientation.TWISTED)
    Xc, ac = positive_form(U, 1), random_form(V, 2)
    T = dl.LieDerivative(Xc, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND)).vector_field_jacobian(ac)
    X, w = dl.Expr.argument(U, "X"), dl.Expr.argument(U, "w")
    # Without the form's expression: a frozen node.
    G = dl.ComposedOperator(dl.frozen_apply(T, [(Xc, X)], w), [X, w])
    assert G.derivative_quality() == dl.DerivativeQuality.APPROXIMATE


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_density_weighted_velocity_node(order, boundary):
    """F / rho_bar as a node of (F, rho): its values, exact first and second derivatives."""
    M = manifold(2, 8, boundary, dl.GridMapping.twisted_on_primal(), stencil_width=3)
    FS, RS = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    W = dl.DensityWeightedVelocity(FS, RS, order=order)
    F, rho = dl.Expr.argument(FS, "F"), dl.Expr.argument(RS, "rho")
    G = dl.ComposedOperator(W(F, rho), [F, rho])
    assert G.derivative_quality() == dl.DerivativeQuality.EXACT
    assert G.derivative_quality(2) == dl.DerivativeQuality.EXACT
    x = dl.MultiForm(G.domain_space)
    x[0], x[1] = random_form(FS, 1), positive_form(RS, 2)
    want = W(x[0], x[1])
    assert max_diff(G(x)[0], want) < 1e-13 * (1 + want.norm("max"))
    v, u, wt = dl.MultiForm(G.domain_space), dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
    for i in range(2):
        v[i] = random_form(G.domains[i], 3 + i)
        u[i] = random_form(G.domains[i], 5 + i)
    v[1].vec.scale(0.1)
    u[1].vec.scale(0.1)
    wt[0] = random_form(FS, 9)
    assert dl.check_adjoint(G, x, v, wt) < 1e-12
    r, sym = dl.check_second_derivative(G, x, v, u, wt, 1e-3)
    assert sym < 1e-11
    assert quadratic(r)
    with pytest.raises(TypeError):
        W(rho, rho)
    assert np.isfinite(G(x)[0].norm("max"))
