"""Reference states of the extrusion reconstructions from Python (serial)."""

import numpy as np
import pytest

import declib as dl

from test_composed import check_nonlinear
from test_contract import check_linear, manifold, random_form


def setup(n=2, N=8, boundary=dl.Boundary.PERIODIC):
    M = manifold(n, N, boundary=boundary, stencil_width=4)
    V = M.space(n, dl.Orientation.STRAIGHT)
    X = random_form(M.space(n - 1, dl.Orientation.TWISTED), seed=1)
    return M, V, X


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.UPWIND, dl.Reconstruction.WENO3,
                                            dl.Reconstruction.WENO5])
def test_offset_family_is_exact(reconstruction):
    # At alpha_ref + c (constant density) every rule gives the centered interior product.
    M, V, X = setup()
    ref = random_form(V, seed=2)
    ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(reconstruction), reference=ref)
    centered = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
    assert ip.reference is ref
    for c in (0.0, 0.7, -2.5):
        a = ref.copy()
        a.vec.shift(c)
        t, tc = ip(X, a), centered(X, a)
        t.axpy(-1.0, tc)
        assert t.norm("max") < 1e-12 * max(1.0, tc.norm("max"))


def test_linearization_lift_and_contract():
    M, V, X = setup(boundary=dl.Boundary.GHOSTED)
    ref, a = random_form(V, seed=3), random_form(V, seed=4)
    ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5), reference=ref)
    t = ip(X, a)
    r = ip.linearization_lift(X, a)
    J = ip.linearization(X, a)
    r.axpy(1.0, J(a))
    r.axpy(-1.0, t)
    assert r.norm("max") < 1e-12 * max(1.0, t.norm("max"))
    check_linear(J)
    with pytest.raises(TypeError):
        ip.fix_left(X)


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.UPWIND, dl.Reconstruction.WENO5])
def test_lie_derivative(reconstruction):
    M, V, X = setup(n=2)
    W = M.space(1, dl.Orientation.STRAIGHT)
    ref, a = random_form(W, seed=5), random_form(W, seed=6)
    scheme = dl.ExtrusionScheme(reconstruction)
    L = dl.LieDerivative(X, W, scheme, reference=ref)
    Lc = dl.LieDerivative(X, W, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
    y, yc = W.zeros(), W.zeros()
    L.apply(ref, y)
    Lc.apply(ref, yc)
    y.axpy(-1.0, yc)
    assert y.norm("max") < 1e-12 * max(1.0, yc.norm("max"))
    assert L.has_exact_jacobian == (reconstruction == dl.Reconstruction.UPWIND)
    if reconstruction == dl.Reconstruction.UPWIND:
        # Affine: L(a) - L(ref) is the Jacobian applied to a - ref.
        da = a.copy()
        da.axpy(-1.0, ref)
        dl_ = L(a)
        dl_.axpy(-1.0, L(ref))
        dl_.axpy(-1.0, L.jacobian(a)(da))
        assert dl_.norm("max") < 1e-12
        check_linear(L.jacobian(a))
    else:
        check_nonlinear(L, a)
    # Validation: a reference outside the space, and a mixing ratio with a reference.
    with pytest.raises(TypeError):
        dl.LieDerivative(X, W, scheme, reference=random_form(V))
    with pytest.raises(TypeError):
        dl.InteriorProduct(X.space, V, scheme, carrier=random_form(V), reference=random_form(V))
