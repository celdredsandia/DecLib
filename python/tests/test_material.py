"""Material coefficients and the material Hodge star (serial)."""

import math

import numpy as np
import pytest

import declib as dl

MAPPINGS = [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()]


def manifold(n, N, boundary=dl.Boundary.PERIODIC, mapping=None):
    topo = dl.StagTopology((N,) * n, boundary=boundary)
    geom = dl.RectilinearGeometry(topo)
    return dl.DiscreteManifold(topo, geom, mapping)


def random_form(space, seed=0):
    f = space.zeros()
    rng = np.random.default_rng(seed)
    f.vec.setArray(rng.uniform(-1, 1, space.local_size))
    return f


def smooth(*x):
    return 2.0 + 0.5 * sum(math.sin(2 * math.pi * xi) for xi in x)


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_reciprocal_is_exact_inverse(n, mapping):
    M = manifold(n, 4, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    w = dl.Material.from_function(M.geometry, smooth)
    assert w.components == 1 and not w.is_piecewise_constant
    assert w.average is dl.CoefficientAverage.LAYERED
    for k in range(n + 1):
        s1 = dl.HodgeStar(M.space(k, dl.Orientation.STRAIGHT), material=w)
        s2 = dl.HodgeStar(s1.range, material=w.reciprocal())
        x = random_form(s1.domain)
        sign = -1.0 if (k * (n - k)) % 2 else 1.0
        y = s2(s1(x))
        assert np.max(np.abs(y.vec.getArray() - sign * x.vec.getArray())) < 1e-13


def test_constant_scales_and_unit_matches():
    M = manifold(2, 4)
    V = M.space(1, dl.Orientation.STRAIGHT)
    x = random_form(V)
    plain = dl.HodgeStar(V)(x).vec.getArray()
    scaled = dl.HodgeStar(V, material=dl.Material.constant(M.geometry, 3.0))(x).vec.getArray()
    assert np.allclose(scaled, 3.0 * plain, atol=1e-13)


def test_weighted_laplacian_constant_weights():
    M = manifold(2, 4)
    V = M.space(1, dl.Orientation.STRAIGHT)
    c = {0: dl.Material.constant(M.geometry, 2.0), 1: dl.Material.constant(M.geometry, 3.0),
         2: dl.Material.constant(M.geometry, 5.0)}
    x = random_form(V)
    d = dl.ExteriorDerivative(V)
    dd = (dl.codifferential(d.range) @ d)(x).vec.getArray()
    delta = dl.codifferential(V)
    dd2 = (dl.ExteriorDerivative(delta.range) @ delta)(x).vec.getArray()
    got = dl.hodge_laplacian(V, materials=c)(x).vec.getArray()
    assert np.allclose(got, 5.0 / 3.0 * dd + 3.0 / 2.0 * dd2, atol=1e-10)
    Mk = dl.mass(V, materials=c)(x).vec.getArray()
    assert np.allclose(Mk, 3.0 * dl.mass(V)(x).vec.getArray(), atol=1e-13)


def test_tensor_and_errors():
    M = manifold(3, 4, boundary=dl.Boundary.GHOSTED)
    K = dl.Material.from_function(M.geometry, lambda x, y, z: [2.0, 3.0, 5.0], components=3)
    dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), material=K)
    with pytest.raises(TypeError):
        dl.HodgeStar(M.space(0, dl.Orientation.STRAIGHT), material=K)
    assert K(0.1, 0.2, 0.3) == [2.0, 3.0, 5.0]


def test_cell_values_and_checkpoint(tmp_path):
    coarse = manifold(2, 4)
    fine = manifold(2, 8)
    w = dl.Material.from_cells(coarse.geometry, lambda x, y: 1.0 if x < 0.5 else 10.0)
    cv = w.cell_values(coarse)
    path = tmp_path / "kappa.h5"
    with dl.CheckpointFile(path, "w") as f:
        f.save(coarse, "mesh")
        f.save(cv, "kappa")
    with dl.CheckpointFile(path, "r") as f:
        w2 = dl.Material.from_checkpoint(fine.geometry, f, "kappa")
    assert w2.is_piecewise_constant
    w3 = dl.Material.from_cells(fine.geometry, lambda x, y: 1.0 if x < 0.5 else 10.0)
    V = fine.space(1, dl.Orientation.STRAIGHT)
    x = random_form(V)
    a = dl.HodgeStar(V, material=w2)(x).vec.getArray()
    b = dl.HodgeStar(V, material=w3)(x).vec.getArray()
    assert np.array_equal(a, b)
    w4 = dl.Material.from_form(fine.geometry, cv)
    assert np.array_equal(dl.HodgeStar(V, material=w4)(x).vec.getArray(), b)


@pytest.mark.serial
def test_layered_series_side():
    # 1D, interface at the primal vertex x = 0.5: the dual edge of that vertex
    # straddles it. In series along the straight vertex (no axes): the mean;
    # along the twisted (dual) edge: the harmonic mean.
    M = manifold(1, 4, boundary=dl.Boundary.GHOSTED)
    f = lambda x: 1.0 if x < 0.5 else 9.0  # noqa: E731
    V = M.space(0, dl.Orientation.STRAIGHT)
    ones = V.zeros()
    ones.vec.set(1.0)
    plain = dl.HodgeStar(V)(ones).vec.getArray()
    for series, want in [(dl.MaterialSeries.STRAIGHT, 5.0), (dl.MaterialSeries.TWISTED, 1.8)]:
        w = dl.Material.from_cells(M.geometry, f, series=series)
        got = dl.HodgeStar(V, material=w)(ones).vec.getArray() / plain
        assert np.isclose(got, want, atol=1e-13).sum() == 1
    with pytest.raises((TypeError, AttributeError)):
        dl.Material.from_cells(M.geometry, f, series="twisted")  # an enum, not a string
