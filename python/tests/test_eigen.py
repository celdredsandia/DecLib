"""Eigenvalue problems and EigenSolver from Python."""

import math

import pytest

import declib as dl

from test_contract import manifold

pytestmark = pytest.mark.skipif(not dl.EigenSolver.available(), reason="DecLib++ was built without SLEPc")


def periodic_spectrum(N, count):
    """The lowest ``count`` eigenvalues of the 0-form Laplacian on the periodic unit square with N cells per axis."""
    mu = [4 * N * N * math.sin(m * math.pi / N) ** 2 for m in range(N)]
    return sorted(a + b for a in mu for b in mu)[:count]


def test_hermitian_pencil_and_standard_problem_agree():
    N = 8
    M = manifold(2, N)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V0)
    s0 = dl.HodgeStar(V0)
    want = periodic_spectrum(N, 5)  # the zero mode and four copies of the first nonzero eigenvalue
    # (s0 L, s0): symmetric stiffness and diagonal mass.
    pencil = dl.EigenSolver(count=2, target=-1)
    pencil.problem = dl.EigenProblem(s0 @ L, s0)
    result = pencil.solve()
    assert len(result.eigenvalues) == 5 and not result.mixed
    assert result.size == N * N
    for got, ref in zip(pencil.eigenvalues, want):
        assert got == pytest.approx(ref, abs=1e-9 * max(1, ref))
    # L itself, as a standard non-Hermitian problem.
    standard = dl.EigenSolver(count=5, target=-1)
    standard.problem = dl.EigenProblem(L, type=dl.EigenProblemType.NON_HERMITIAN)
    standard.solve()
    for got, ref in zip(standard.eigenvalues, want):
        assert got == pytest.approx(ref, abs=1e-9 * max(1, ref))
    # The eigenvectors satisfy L x = lambda x.
    for i, lam in enumerate(standard.eigenvalues):
        x = standard.eigenvector(i)
        r = L(x)
        r.axpy(-lam, x)
        assert r.norm("max") < 1e-8 * max(1, lam) * x.norm("max")


def test_complex_eigenvalues():
    M = manifold(1, 16, boundary=dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.STRAIGHT)
    G = dl.diagonal(V.from_function(lambda x: 1 + x))
    A = dl.MultiOperator([[None, G], [-G, None]])
    solver = dl.EigenSolver(count=2, target=0.5)
    solver.problem = dl.EigenProblem(A, type="non_hermitian")
    solver.solve()
    values = solver.eigenvalues
    assert sorted(v.imag for v in values) == pytest.approx([-1, 1], abs=1e-10)
    assert all(abs(v.real) < 1e-10 for v in values)
    re, im = solver.eigenvector(0, imaginary=True)
    assert isinstance(re, dl.MultiForm) and isinstance(im, dl.MultiForm)


def test_mixed_pencils_and_checks():
    M = manifold(2, 8)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    V2 = M.space(2, dl.Orientation.STRAIGHT)
    I1, I2 = dl.identity(V1), dl.identity(V2)
    X = dl.MultiFormSpace([V1, V2], ["sigma", "u"])
    B = dl.MultiOperator([[None, None], [None, I2]], X, X)
    P = dl.EigenProblem(dl.MultiOperator([[I1, None], [None, I2]], X), B)
    assert P.is_mixed and P.constraint_components == [0] and not P.is_single
    with pytest.raises(TypeError):
        dl.EigenProblem(dl.ExteriorDerivative(V1))  # not square
    with pytest.raises(RuntimeError):
        dl.EigenSolver().solve()


def test_largest_real_part():
    N = 8
    M = manifold(2, N)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    problem = dl.EigenProblem(dl.hodge_laplacian(V0), type=dl.EigenProblemType.NON_HERMITIAN)
    want = periodic_spectrum(N, N * N)[-1]
    solver = dl.EigenSolver(count=1, which="largest-real")
    solver.problem = problem
    solver.solve()
    assert solver.eigenvalues[0] == pytest.approx(want, rel=1e-9)
    with pytest.raises(ValueError, match="largest-real"):
        dl.EigenSolver(which="rightmost")
