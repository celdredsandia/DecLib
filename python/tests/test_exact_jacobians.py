"""Exact Jacobians of the differentiable extrusion reconstructions from Python."""

import pytest

import declib as dl

from test_composed import check_nonlinear
from test_contract import check_linear, manifold, random_form


def fixed(order=5, weights=dl.WenoWeights.JIANG_SHU, eps=1e-6, **kw):
    return dl.ReconstructionOptions(order, weights, epsilon_scale=dl.EpsilonScale.FIXED, fixed_epsilon=eps, **kw)


def test_differentiable_schemes():
    S = dl.ExtrusionScheme
    assert S(dl.Reconstruction.CENTERED).is_differentiable_in_form
    assert S(dl.Reconstruction.UPWIND).is_differentiable_in_form
    # The presets use the domain-mean epsilon, whose derivative is a dense rank-one term.
    assert not S(dl.Reconstruction.WENO5).is_differentiable_in_form
    assert not S(dl.Reconstruction.WENO,
                 recon=dl.ReconstructionOptions(5, dl.WenoWeights.JIANG_SHU)).is_differentiable_in_form
    # The family default (Z weights) takes the fixed epsilon.
    assert S(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(5)).is_differentiable_in_form
    for w in (dl.WenoWeights.JIANG_SHU, dl.WenoWeights.Z, dl.WenoWeights.Z_PLUS):
        assert S(dl.Reconstruction.WENO, recon=fixed(5, w)).is_differentiable_in_form
    assert S(dl.Reconstruction.TENO, recon=fixed(6, teno_cutoff_kind=dl.TenoCutoff.SMOOTH)).is_differentiable_in_form
    assert not S(dl.Reconstruction.TENO, recon=fixed(6)).is_differentiable_in_form
    # The MP clip and face bounds select branches.
    mp = fixed(5)
    mp.monotonicity_preserving = True
    assert not S(dl.Reconstruction.WENO, recon=mp).is_differentiable_in_form
    assert not S(dl.Reconstruction.WENO, recon=fixed(5), bound=dl.FaceBound.POSITIVE).is_differentiable_in_form
    assert not S(dl.Reconstruction.MP5).is_differentiable_in_form
    # Block stencils: the same rules; the block limiters select branches.
    for st in (dl.ExtrusionStencil.BLOCK, dl.ExtrusionStencil.DIRECTIONAL, dl.ExtrusionStencil.SECTOR):
        assert S(dl.Reconstruction.WENO, recon=fixed(5, dl.WenoWeights.Z), stencil=st).is_differentiable_in_form
        assert not S(dl.Reconstruction.WENO5, stencil=st).is_differentiable_in_form
    assert not S(dl.Reconstruction.LIMITED, stencil=dl.ExtrusionStencil.BLOCK).is_differentiable_in_form


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
@pytest.mark.parametrize("stencil", ["PENCIL", "BLOCK", "DIRECTIONAL", "SECTOR"])
def test_derivative_matches_differences(n, boundary, stencil):
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed(5, dl.WenoWeights.Z),
                                stencil=getattr(dl.ExtrusionStencil, stencil))
    # At least one stencil width of cells per rank on four ranks.
    M = manifold(n, max(12, 4 * scheme.stencil_width), boundary=boundary, stencil_width=scheme.stencil_width)
    X = random_form(M.space(n - 1, dl.Orientation.TWISTED), seed=1)
    V = M.space(n, dl.Orientation.STRAIGHT)
    ip = dl.InteriorProduct(X.space, V, scheme)
    assert ip.has_exact_jacobian_right
    a, v = random_form(V, seed=2), random_form(V, seed=3)
    J = ip.derivative_in_form(X, a)
    check_linear(J)
    jv = J(v)
    # Richardson-extrapolated central differences.
    def central(h):
        p, m = a.copy(), a.copy()
        p.axpy(h, v)
        m.axpy(-h, v)
        d = ip(X, p)
        d -= ip(X, m)
        d *= 0.5 / h
        return d
    c1, c2 = central(1e-5), central(5e-6)
    c2 *= 4.0 / 3.0
    c2.axpy(-1.0 / 3.0, c1)
    c2 -= jv
    assert c2.norm("max") < 1e-7 * max(1.0, jv.norm("max"))
    # Picard keeps the weights frozen and differs.
    jp = ip.linearization(X, a)(v)
    jp -= jv
    assert jp.norm("max") > 1e-6


def test_errors():
    M = manifold(2, 8, stencil_width=3)
    X = random_form(M.space(1, dl.Orientation.TWISTED), seed=1)
    V = M.space(2, dl.Orientation.STRAIGHT)
    a = random_form(V, seed=2)
    # The domain-mean epsilon of the WENO5 preset: exact on n-forms (its chain rule), held fixed on 1-forms.
    assert dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5)).has_exact_jacobian_right
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    assert not dl.InteriorProduct(X.space, V1, dl.ExtrusionScheme(dl.Reconstruction.WENO5)).has_exact_jacobian_right
    # Its chain term couples every cell (dense once assembled): a graph's approximate linearization keeps the
    # frozen weights there, and the exact one is still available.
    ipw = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5))
    assert ipw.has_dense_jacobian_right
    assert not dl.InteriorProduct(X.space, V1, dl.ExtrusionScheme(dl.Reconstruction.WENO5)).has_dense_jacobian_right
    e = dl.Expr.argument(V, "a")
    G = dl.ComposedOperator(ipw(dl.Expr.parameter(X), e), [e])
    assert G.has_exact_jacobian and G.has_dense_jacobian
    v = random_form(V, seed=3)
    frozen = ipw.linearization(X, a)(v)
    exact = ipw.derivative_in_form(X, a)(v)
    def diff(x, y):
        d = x.copy()
        d -= y
        return d.norm("max")

    assert diff(G.jacobian(a, kind=dl.Linearization.APPROXIMATE)(v), frozen) < 1e-12 * (1 + frozen.norm("max"))
    assert diff(G.jacobian(a, kind=dl.Linearization.EXACT)(v), exact) < 1e-12 * (1 + exact.norm("max"))
    assert diff(frozen, exact) > 1e-8
    # Face bounds give the derivative of the active branch on pencils and throw on blocks; the block limiters
    # give the derivative of the active branch.
    bnd = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed(5),
                                                            bound=dl.FaceBound.POSITIVE))
    assert not bnd.has_exact_jacobian_right
    assert bnd.has_piecewise_jacobian_right
    check_linear(bnd.derivative_in_form(X, a))
    blk = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed(5),
                                                            bound=dl.FaceBound.POSITIVE,
                                                            stencil=dl.ExtrusionStencil.BLOCK))
    assert blk.has_piecewise_jacobian_right
    check_linear(blk.derivative_in_form(X, a))
    lim = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.LIMITED,
                                                            stencil=dl.ExtrusionStencil.BLOCK))
    assert not lim.has_exact_jacobian_right
    lhs = lim.derivative_in_form(X, a)(a)
    lhs -= lim(X, a)
    assert lhs.norm("max") < 1e-10 * lim(X, a).norm("max")


@pytest.mark.parametrize("k", [0, 1, 2])
def test_lie_derivative_is_exact(k):
    # Moderate epsilon keeps the Taylor test of the contract in its asymptotic range.
    M = manifold(2, 10, stencil_width=3)
    X = random_form(M.space(1, dl.Orientation.TWISTED), seed=1)
    W = M.space(k, dl.Orientation.STRAIGHT)
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed(5, dl.WenoWeights.JIANG_SHU, 1e-2))
    L = dl.LieDerivative(X, W, scheme)
    assert L.has_exact_jacobian
    a = random_form(W, seed=4)
    check_nonlinear(L, a)
    # approximate_jacobian stays the Picard linearization.
    v = random_form(W, seed=5)
    d = L.jacobian(a)(v)
    d -= L.approximate_jacobian(a)(v)
    assert d.norm("max") > 1e-8
