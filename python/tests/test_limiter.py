"""Bound-preserving limiters of the extrusion interior product from Python."""

import numpy as np
import pytest

import declib as dl

from test_composed import check_nonlinear
from test_contract import check_linear, manifold, random_form
from parallel import gather, owned_range


def setup(N=48):
    M = manifold(1, N, mapping=dl.GridMapping.twisted_on_primal(), stencil_width=3)
    V = M.space(1, dl.Orientation.TWISTED)
    X = M.space(0, dl.Orientation.TWISTED).zeros()
    X.vec.set(1.0)
    return M, V, X


def step_form(V, values):
    """The form of the cell averages ``values`` (one per cell of the whole 1D grid)."""
    f = V.zeros()
    f.vec.setArray(np.asarray(values, dtype=float)[owned_range(f)] / V.global_size)
    return f


def test_scheme_names_and_options():
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE,
                           ratio_bounds=dl.RatioBounds.RELAXED)
    assert s.name == "extrusion-weno5-positive-ratio-relaxed"
    with pytest.raises(TypeError):
        dl.ExtrusionScheme(dl.Reconstruction.CENTERED, bound=dl.FaceBound.POSITIVE)
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound_kappa=0.5)


@pytest.mark.parametrize("ratio", list(dl.RatioBounds))
def test_bounds_and_contract(ratio):
    M, V, X = setup()
    n = V.global_size
    x = (np.arange(n) + 0.5) / n
    inside = (x > 0.3) & (x < 0.6)
    rho = step_form(V, np.where(inside, 1.0, 1e-10))
    sigma = np.where(x < 0.45, 1.0, np.where(x < 0.5, 5.0, 0.2))
    s = step_form(V, np.where(inside, 1.0, 1e-10) * sigma)
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE, ratio_bounds=ratio)
    cr = rho.copy()
    Lr = dl.LieDerivative(X, V, scheme)
    Ls = dl.LieDerivative(X, V, scheme, carrier=cr, lower=0.2, upper=5.0)
    # Forward Euler at a quarter of the upwind CFL keeps rho >= 0 and 0.2 <= s / rho <= 5.
    dt = 0.25 / n
    kr, ks = V.zeros(), V.zeros()
    for _ in range(60):
        rho.vec.copy(cr.vec)
        Lr.apply(rho, kr)
        Ls.apply(s, ks)
        rho.axpy(-dt, kr)
        s.axpy(-dt, ks)
        r, q = gather(rho), gather(s)
        assert r.min() >= -1e-14
        assert (q - 0.2 * r).min() >= -1e-13
        assert (5.0 * r - q).min() >= -1e-13
    # A uniform ratio is transported exactly.
    s2 = cr.copy()
    s2.vec.scale(3.0)
    Lr.apply(cr, kr)
    Ls.apply(s2, ks)
    ks.axpy(-3.0, kr)
    assert ks.norm("max") < 1e-12 * kr.norm("max")
    # The frozen linearizations keep the operator contract.
    ip = dl.InteriorProduct(X.space, V, scheme, carrier=cr, lower=0.2, upper=5.0)
    check_linear(ip.linearization(X, s2))
    check_nonlinear(Ls, s2)
    assert not Ls.has_exact_jacobian
