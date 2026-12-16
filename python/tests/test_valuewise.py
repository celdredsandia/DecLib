"""Value-wise maps, the layout identity and bilinear transposes from Python (serial)."""

import numpy as np
import pytest

import declib as dl
from declib import pointwise as pw
from declib import valuewise as vw

from test_composed import check_nonlinear, max_diff, positive_form
from test_contract import check_linear, manifold, random_form


@pytest.mark.serial
def test_functions_on_every_degree():
    M = manifold(3, 4, stencil_width=3)
    for k in range(4):
        V = M.space(k, dl.Orientation.STRAIGHT)
        x, y = positive_form(V, 1), positive_form(V, 2)
        xv, yv = x.to_numpy(), y.to_numpy()
        for name, f in [("exp", np.exp), ("log", np.log), ("sqrt", np.sqrt), ("sin", np.sin), ("tanh", np.tanh),
                        ("abs", np.abs)]:
            assert np.allclose(getattr(vw, name)(x).to_numpy(), f(xv), rtol=1e-14, atol=0), name
        assert np.allclose(vw.pow(x, -1.5).to_numpy(), xv ** -1.5, rtol=1e-14)
        assert np.allclose(vw.pow(x, y).to_numpy(), xv ** yv, rtol=1e-14)
        assert np.allclose(vw.multiply(x, y).to_numpy(), xv * yv, rtol=1e-14)
        assert np.allclose(vw.divide(x, y).to_numpy(), xv / yv, rtol=1e-14)
        assert np.allclose(vw.divide(2.0, x).to_numpy(), 2.0 / xv, rtol=1e-14)
        assert np.allclose(vw.min(x, 1.0).to_numpy(), np.minimum(xv, 1.0))
        assert np.allclose(vw.max(x, y).to_numpy(), np.maximum(xv, yv))
        assert np.allclose(vw.atan2(x, y).to_numpy(), np.arctan2(xv, yv), rtol=1e-14)
        assert np.allclose(vw.plus(x, -1.0).to_numpy(), xv - 1.0, rtol=1e-14)
        assert np.all(vw.constant(V, 2.5).to_numpy() == 2.5)
    # Pointwise maps still refuse 1-forms; value-wise maps say what they are.
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    with pytest.raises(TypeError):
        pw.exp(positive_form(V1, 3))
    assert dl.PointwiseMap.on_values(V1, "sin").is_on_values
    assert dl.PointwiseBinaryMap.on_values(V1, "divide").is_on_values
    assert not dl.PointwiseMap(M.space(0, dl.Orientation.STRAIGHT), "sin").is_on_values
    check_nonlinear(dl.PointwiseMap.on_values(V1, "sin"), positive_form(V1, 4))
    check_nonlinear(dl.PointwiseMap.power_on_values(V1, 3.0), positive_form(V1, 5))


@pytest.mark.serial
def test_graphs_of_value_wise_nodes():
    M = manifold(3, 4, stencil_width=3)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    d1 = dl.ExteriorDerivative(V1)
    u = dl.Expr.argument(V1, "u")
    e = vw.multiply(vw.exp(u), vw.divide(u, vw.plus(vw.multiply(u, u), 1.0))) - 2.0 * vw.pow(u, 3.0)
    G = dl.ComposedOperator(e, [u])
    x = positive_form(V1, 6)
    want = vw.multiply(vw.exp(x), vw.divide(x, vw.plus(vw.multiply(x, x), 1.0)))
    want.axpy(-2.0, vw.pow(x, 3.0))
    assert max_diff(G(x), want) < 1e-13 * want.norm("max")
    assert G.has_exact_jacobian
    check_nonlinear(G.as_nonlinear(), x)
    H = dl.ComposedOperator(vw.multiply(d1(u), d1(vw.tanh(u))), [u])
    check_nonlinear(H.as_nonlinear(), x)
    v = dl.Expr.argument(V1, "v")
    assert dl.ComposedOperator(vw.multiply(u, v), [u, v]).structure is dl.Structure.BILINEAR
    # Floats and forms mix with expressions.
    p = positive_form(V1, 7)
    K = dl.ComposedOperator(vw.divide(1.0, u) + vw.multiply(p, u), [u])
    assert max_diff(K(x), vw.divide(1.0, x) + vw.multiply(p, x)) < 1e-13 * 10


@pytest.mark.serial
def test_layout_identity():
    M = manifold(3, 4, stencil_width=3)
    S1 = M.space(1, dl.Orientation.STRAIGHT)
    T2 = S1.dual_space()
    I = dl.layout_identity(S1, T2)
    x = random_form(S1, 8)
    assert np.array_equal(I(x).to_numpy(), x.to_numpy())
    assert I.range is T2
    check_linear(I, 1e-14)
    with pytest.raises(TypeError):
        dl.layout_identity(S1, M.space(0, dl.Orientation.STRAIGHT))


def test_fiber_map():
    M = manifold(2, 6, stencil_width=3)
    H = M.space(2, dl.Orientation.TWISTED)
    V = M.space(2, dl.Orientation.TWISTED, dl.Bundle.cotangent(2, dl.Orientation.STRAIGHT))
    total = dl.fiber_map(V, H, [[1, 1]])
    copy = dl.fiber_map(H, V, [[1], [1]])
    rot = dl.fiber_map(V, V, [[0, 1], [-1, 0]])
    x, h = random_form(V, 3), random_form(H, 4)
    xs = x.to_numpy().reshape(-1, 2)
    assert np.allclose(total(x).to_numpy(), xs.sum(axis=1), rtol=0, atol=1e-14)
    assert np.array_equal(copy(h).to_numpy().reshape(-1, 2), np.repeat(h.to_numpy()[:, None], 2, axis=1))
    assert np.array_equal(rot(x).to_numpy().reshape(-1, 2), np.stack([xs[:, 1], -xs[:, 0]], axis=1))
    check_linear(total, 1e-14)
    with pytest.raises(TypeError):
        dl.fiber_map(V, H, [[1]])


def test_bilinear_transposes():
    M = manifold(2, 6, stencil_width=3)
    S0, S1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    W = dl.Wedge(S0, S1, dl.CupProduct())
    TL, TR = dl.transpose_left(W), dl.transpose_right(W)
    assert TL.range is S0 and TR.range is S1
    a, b, w = random_form(S0, 9), random_form(S1, 10), random_form(W.range, 11)
    mid = np.dot(w.to_numpy(), W(a, b).to_numpy())
    assert np.dot(TL(b, w).to_numpy(), a.to_numpy()) == pytest.approx(mid, rel=1e-12)
    assert np.dot(TR(a, w).to_numpy(), b.to_numpy()) == pytest.approx(mid, rel=1e-12)
    check_linear(TL.fix_right(w), 1e-12)
    check_linear(TR.fix_left(a), 1e-12)
    s, x = dl.Expr.argument(S0, "s"), dl.Expr.argument(S1, "x")
    G = dl.ComposedOperator(TL(x, vw.multiply(vw.abs(x), W(s, x))), [s, x])
    y = S0.zeros()
    G.apply([a, b], y)
    want = TL(b, vw.multiply(vw.abs(b), W(a, b)))
    assert max_diff(y, want) < 1e-13 * (1 + want.norm("max"))
