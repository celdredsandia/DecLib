"""Pointwise algebra and special functions from Python (serial)."""

import math

import numpy as np
import pytest

import declib as dl
from declib import pointwise as pw

MAPPINGS = [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()]
ORIENTATIONS = [dl.Orientation.STRAIGHT, dl.Orientation.TWISTED]


def manifold(n, N=4, boundary=dl.Boundary.GHOSTED, mapping=None, L=1.0):
    topo = dl.StagTopology((N,) * n, boundary=boundary)
    return dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(L,) * n), mapping)


def spaces():
    for n in (1, 2, 3):
        for mapping in MAPPINGS:
            M = manifold(n, mapping=mapping)
            for k in (0, n):
                for o in ORIENTATIONS:
                    yield M.space(k, o)


def density_form(space, lo, hi, seed):
    """Values (0-forms) or densities (n-forms) uniform in [lo, hi]."""
    m = pw.cell_measures(space).to_numpy()
    f = space.zeros()
    f.vec.setArray(m * np.random.default_rng(seed).uniform(lo, hi, space.local_size))
    return f


def expected(space, g, *forms):
    m = pw.cell_measures(space).to_numpy()
    return m * g(*[f.to_numpy() / m for f in forms])


UNARY = {
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh,
    "tanh": np.tanh, "abs": np.abs,
}


def test_cell_measures_sum_to_the_volume():
    for n in (1, 2, 3):
        for mapping in MAPPINGS:
            M = manifold(n, mapping=mapping, L=1.5)
            for o in ORIENTATIONS:
                assert pw.cell_measures(M.space(n, o)).vec.sum() == pytest.approx(1.5 ** n, rel=1e-12)
                assert np.all(pw.cell_measures(M.space(0, o)).to_numpy() == 1)


def test_functions_and_operators_match_numpy():
    for V in spaces():
        x = density_form(V, 0.1, 0.9, 1)
        y = density_form(V, -0.9, 0.9, 2)
        for name, f in UNARY.items():
            np.testing.assert_allclose(getattr(pw, name)(x).to_numpy(), expected(V, f, x), rtol=1e-13, atol=1e-15)
        cases = [
            (x + y, lambda a, b: a + b), (x - y, lambda a, b: a - b), (x * y, lambda a, b: a * b),
            (y / x, lambda a, b: b / a), (pw.pow(x, y), np.power), (pw.atan2(y, x), lambda a, b: np.arctan2(b, a)),
            (pw.min(x, y), np.minimum), (pw.max(x, y), np.maximum),
        ]
        for got, g in cases:
            np.testing.assert_allclose(got.to_numpy(), expected(V, g, x, y), rtol=1e-13, atol=1e-15)
        scalar_cases = [
            (x + 2.0, lambda a: a + 2), (2.0 + x, lambda a: a + 2), (x - 2.0, lambda a: a - 2),
            (2.0 - x, lambda a: 2 - a), (3.0 * x, lambda a: 3 * a), (x / 4.0, lambda a: a / 4),
            (2.0 / x, lambda a: 2 / a), (x ** 2.5, lambda a: a ** 2.5), (2.0 ** x, lambda a: 2.0 ** a),
            (-x, lambda a: -a), (pw.min(x, 0.5), lambda a: np.minimum(a, 0.5)),
            (pw.max(x, 0.5), lambda a: np.maximum(a, 0.5)),
        ]
        for got, g in scalar_cases:
            np.testing.assert_allclose(got.to_numpy(), expected(V, g, x), rtol=1e-13, atol=1e-15)


def test_identities():
    for V in spaces():
        x = density_form(V, 0.1, 0.9, 3)
        one = pw.constant(V, 1.0)
        np.testing.assert_allclose(pw.exp(pw.log(x)).to_numpy(), x.to_numpy(), rtol=1e-14)
        np.testing.assert_allclose((pw.sin(x) * pw.sin(x) + pw.cos(x) * pw.cos(x)).to_numpy(), one.to_numpy(),
                                   rtol=1e-14)
        np.testing.assert_allclose((x * (1.0 / x)).to_numpy(), one.to_numpy(), rtol=1e-14)


def taylor(F, x, v):
    """Remainders |F(x + h v) - F(x) - h J v| for halving h."""
    f0, jv = F(x), F.jacobian(x)(v)
    out = []
    for h in (1e-2, 5e-3, 2.5e-3, 1.25e-3):
        xp = x.copy()
        xp.axpy(h, v)
        r = F(xp) - f0
        r.axpy(-h, jv)
        out.append(r.norm("max"))
    return out


def test_jacobians():
    M = manifold(2, N=4, L=4.0)  # unit cells
    for V in (M.space(0, dl.Orientation.STRAIGHT), M.space(2, dl.Orientation.TWISTED)):
        x = density_form(V, 0.2, 0.8, 4)
        v = density_form(V, -1.0, 1.0, 5)
        for name in UNARY:
            F = dl.PointwiseMap(V, name)
            r = taylor(F, x, v)
            # Quadratic remainders, or round-off where f is linear (abs on positive values).
            assert all(b < 1e-13 or a / b > 3.5 for a, b in zip(r, r[1:])), name
            J = F.jacobian(x)
            assert J.is_diagonal
            d = J.assemble().getDiagonal().getArray()
            y = V.zeros()
            F.apply_jacobian(x, v, y)
            np.testing.assert_allclose(y.to_numpy(), d * v.to_numpy(), rtol=1e-14, atol=1e-15)
            z = V.zeros()
            F.apply_jacobian_transpose(x, v, z)
            np.testing.assert_allclose(z.to_numpy(), y.to_numpy(), rtol=1e-14, atol=1e-15)
        # The Jacobian follows later changes of x.
        xx = x.copy()
        J = dl.PointwiseMap(V, "exp").jacobian(xx)
        xx *= 0.5
        np.testing.assert_allclose(J(v).to_numpy(), np.exp(0.5 * x.to_numpy() / pw.cell_measures(V).to_numpy())
                                   * v.to_numpy(), rtol=1e-14)
        # Partial derivatives of binary operations, by central differences.
        y = density_form(V, 0.2, 0.8, 6)
        for op in pw._OPERATIONS:
            G = dl.PointwiseBinaryMap(V, op)
            for arg in (0, 1):
                h = 1e-6
                xp, xm, yp, ym = x.copy(), x.copy(), y.copy(), y.copy()
                (xp if arg == 0 else yp).axpy(h, v)
                (xm if arg == 0 else ym).axpy(-h, v)
                fd = (G(xp, yp) - G(xm, ym)) * (0.5 / h)
                np.testing.assert_allclose(G.jacobian(arg, x, y)(v).to_numpy(), fd.to_numpy(), rtol=1e-6,
                                           atol=1e-6)


def test_python_callable():
    M = manifold(2, N=4, L=4.0)
    V = M.space(2, dl.Orientation.TWISTED)
    x = density_form(V, 0.2, 0.8, 7)
    v = density_form(V, -1.0, 1.0, 8)
    F = dl.PointwiseMap(V, lambda u: u ** 3, lambda u: 3 * u ** 2)
    np.testing.assert_allclose(F(x).to_numpy(), pw.pow(x, 3.0).to_numpy(), rtol=1e-14)
    G = dl.PointwiseMap.power(V, 3.0)
    np.testing.assert_allclose(F.jacobian(x)(v).to_numpy(), G.jacobian(x)(v).to_numpy(), rtol=1e-13)
    np.testing.assert_allclose(F.jacobian(x).assemble().getDiagonal().getArray(),
                               G.jacobian(x).assemble().getDiagonal().getArray(), rtol=1e-13)
    with pytest.raises(TypeError):
        dl.PointwiseMap(V, lambda u: u)


def test_diagonal_operator():
    M = manifold(2)
    V = M.space(0, dl.Orientation.STRAIGHT)
    d = density_form(V, -1.0, 1.0, 9)
    D = dl.diagonal(d)
    x = density_form(V, -1.0, 1.0, 10)
    np.testing.assert_allclose(D(x).to_numpy(), d.to_numpy() * x.to_numpy(), rtol=1e-15)
    z = V.zeros()
    D.apply_transpose(x, z)
    np.testing.assert_allclose(z.to_numpy(), D(x).to_numpy(), rtol=1e-15)
    assert D.is_diagonal
    np.testing.assert_allclose(dl.inverse(D)(D(x)).to_numpy(), x.to_numpy(), rtol=1e-12)


def test_type_errors():
    M = manifold(2)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    a = V1.zeros()
    with pytest.raises(TypeError):
        dl.PointwiseMap(V1, "exp")
    with pytest.raises(TypeError):
        pw.exp(a)
    with pytest.raises(TypeError):
        a * a
    with pytest.raises(TypeError):
        a + 1.0
    b = a + a  # cochain sums work for any degree
    assert b.type.degree == 1
    x, y = M.space(0, dl.Orientation.STRAIGHT).zeros(), M.space(0, dl.Orientation.TWISTED).zeros()
    with pytest.raises(TypeError):
        x * y
    with pytest.raises(TypeError):
        x + y
    with pytest.raises(ValueError):
        dl.PointwiseMap(M.space(0, dl.Orientation.STRAIGHT), "erf")
    assert math.isfinite(pw.exp(x).norm())
