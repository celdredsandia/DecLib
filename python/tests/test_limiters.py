"""Face values, neighbour extrema and the flux limiter from Python."""

import numpy as np
import pytest

import declib as dl


def manifold(periodic=False, mapping=None, stencil_width=3):
    boundary = dl.Boundary.PERIODIC if periodic else dl.Boundary.GHOSTED
    T = dl.StagTopology((12, 12), (boundary, boundary), stencil_width=stencil_width)
    return dl.DiscreteManifold(T, dl.RectilinearGeometry(T), mapping or dl.GridMapping.twisted_on_primal())


def random(space, seed, low=0.0, high=1.0):
    f = space.zeros()
    lo, hi = f.vec.getOwnershipRange()
    values = np.random.default_rng(seed).uniform(low, high, f.vec.getSize())
    f.vec.setArray(values[lo:hi])
    return f


def product(a, b):
    c = a.copy()
    c.vec.pointwiseMult(a.vec, b.vec)
    return c


def minus(a, b):
    c = a.copy()
    c.vec.axpy(-1.0, b.vec)
    return c


@pytest.mark.parametrize("mapping", [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()])
@pytest.mark.parametrize("periodic", [True, False])
def test_a_limited_step_stays_within_its_neighbours(mapping, periodic):
    V = manifold(periodic=periodic, mapping=mapping).space(2, dl.Orientation.TWISTED)
    limiter = dl.FluxLimiter(V)
    d = dl.ExteriorDerivative(limiter.fluxes)
    h0, c0 = random(V, 1, 0.5, 1.5), random(V, 2)
    a0 = product(c0, h0)
    F = random(limiter.fluxes, 3, -0.12, 0.12)
    assert minus(h0, limiter.outflow(F)).vec.min()[1] > 0
    h1 = minus(h0, d(F))
    up = dl.FaceValue(V)(c0, F)
    A = product(minus(random(limiter.fluxes, 4, -2, 3), up), F)
    low = minus(a0, d(product(up, F)))
    lower = product(dl.NeighbourExtremum(V, dl.Extremum.MINIMUM)(c0), h1)
    upper = product(dl.NeighbourExtremum(V, dl.Extremum.MAXIMUM)(c0), h1)
    assert minus(minus(low, d(A)), lower).vec.min()[1] < -1e-3
    theta = limiter.factors(low, A, lower=lower, upper=upper)
    assert 0 <= theta.vec.min()[1] and theta.vec.max()[1] <= 1
    a1 = minus(low, d(product(theta, A)))
    assert minus(a1, lower).vec.min()[1] > -1e-14
    assert minus(upper, a1).vec.min()[1] > -1e-14
    half = theta.copy()
    half.fill(0.5)
    assert limiter.factors(low, A, lower=lower, largest=half).vec.max()[1] <= 0.5


def test_face_values_are_nodes_and_functions():
    V = manifold().space(2, dl.Orientation.TWISTED)
    c, F = random(V, 5), random(V.manifold.space(1, dl.Orientation.TWISTED), 6, -1, 1)
    for r in dl.FaceReconstruction:
        op = dl.FaceValue(V, r)
        y = op(c, F)
        ec = dl.Expr.argument(V, "c")
        node = dl.ComposedOperator(op(ec, dl.Expr.parameter(F, "F")), [ec], evaluation="pernode")
        assert minus(node(c), y).norm("max") < 1e-14
    c.fill(2.0)
    assert abs(dl.FaceValue(V, dl.FaceReconstruction.WENO, weno_order=3)(c, F).vec.min()[1] - 2) < 1e-13


def test_refusals():
    M = manifold(stencil_width=1)
    V = M.space(2, dl.Orientation.TWISTED)
    with pytest.raises(TypeError, match="stencil width"):
        dl.FaceValue(V, dl.FaceReconstruction.WENO)
    with pytest.raises(TypeError, match="densities"):
        dl.FluxLimiter(M.space(1, dl.Orientation.TWISTED))
    with pytest.raises(TypeError, match="densities"):
        dl.NeighbourExtremum(M.space(0, dl.Orientation.STRAIGHT), dl.Extremum.MINIMUM)
    limiter = dl.FluxLimiter(V)
    with pytest.raises(TypeError, match="the flux"):
        limiter.factors(V.zeros(), V.zeros())
