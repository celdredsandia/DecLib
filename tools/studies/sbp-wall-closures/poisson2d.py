"""2D Dirichlet Poisson with the generated wall closures (tensor product).

-Laplace u = f on [0, 1]^2, u = sin(pi x + 0.5) sin(pi y + 0.3), Dirichlet
data, both axes on the same layout. Two problems:

- primal-hosted: u on primal vertices, L = -star0^-1 dd1 star1 d0;
- dual-hosted: u on dual vertices (cell centres), Dirichlet data at the
  boundary dual vertices on the walls, L = -star2 d1 star1' dd0.

Each star is either sparse (the tensor product of 1D factors, closure
tables on the shifted layouts) or the exact inverse of the sparse star in
the other direction (a sparse LU solve), the choice the library exposes as
HodgeOptions::sparse_from. "both" combinations are run: sparse from primal
and sparse from dual for every star in the problem.

Modes: `diag` (diagonal star), `trunc` (symmetric truncation on the
primal-uniform layout, the library's current behaviour), and `closure`
on `shifted_dual` / `shifted_both` with a selection rule.

Usage: python3 poisson2d.py [--orders 4 6] [--Ns 16 32 64 128]
Requires NumPy and SciPy; imports tools/generate_hodge_closures.py.
"""
import argparse
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import generate_hodge_closures as G  # noqa: E402


def factor(layout, mode, order, family, op, N, rule):
    """1D factor on [0, 1] with N cells, as a sparse matrix."""
    h = 1.0 / N
    if mode == "closure":
        S, cl, _ = G.closure(layout, order, family, op, rule, N=N)
    else:
        x, c = G.positions("uniform_primal", N)
        cl = G.cells(x, c, family)
        if mode == "trunc":
            S = G.uniform_rows(cl, op, order, truncate=True)
        else:
            Lc = G.lengths(cl)
            S = np.diag(1 / Lc if op == "dec" else Lc)
    S = S / h if op == "dec" else S * h
    return sp.csr_matrix(S)


def geometry(layout, mode, N):
    lay = layout if mode == "closure" else "uniform_primal"
    x, c = G.positions(lay, N)
    return x / N, c / N


class Stars:
    def __init__(self, layout, mode, order, N, rule):
        self.f = {}
        for fam in ("primal", "vertex"):
            for op in ("dec", "con"):
                self.f[(fam, op)] = factor(layout, mode, order, fam, op, N, rule)

    def star(self, ax, ay, direction):
        """Primal -> dual star on cells whose x/y extents are `ax`, `ay`
        ("interval" or "point" on the primal side), as an operator.
        direction "primal": sparse product; "dual": inverse of the sparse
        dual -> primal product."""
        fam = {"interval": "primal", "point": "vertex"}
        if direction == "primal":
            ops = {"interval": "dec", "point": "con"}
            A = sp.kron(self.f[(fam[ax], ops[ax])], self.f[(fam[ay], ops[ay])]).tocsc()
            return lambda v: A @ v
        ops = {"interval": "con", "point": "dec"}
        B = sp.kron(self.f[(fam[ax], ops[ax])], self.f[(fam[ay], ops[ay])]).tocsc()
        lu = spla.splu(B)
        return lambda v: lu.solve(v)

    def inverse(self, ax, ay, direction):
        """Dual -> primal star (inverse of `star`)."""
        fam = {"interval": "primal", "point": "vertex"}
        if direction == "dual":
            ops = {"interval": "con", "point": "dec"}
            B = sp.kron(self.f[(fam[ax], ops[ax])], self.f[(fam[ay], ops[ay])]).tocsc()
            return lambda v: B @ v
        ops = {"interval": "dec", "point": "con"}
        A = sp.kron(self.f[(fam[ax], ops[ax])], self.f[(fam[ay], ops[ay])]).tocsc()
        lu = spla.splu(A)
        return lambda v: lu.solve(v)


def d1d(N):
    D = sp.diags([-np.ones(N), np.ones(N)], [0, 1], shape=(N, N + 1))
    return D.tocsr()


def dd1d(N):
    """Dual d of dual 0-forms (N) onto dual intervals (N + 1), interior rows;
    the boundary rows get the boundary data separately."""
    Dd = sp.lil_matrix((N + 1, N))
    for i in range(1, N):
        Dd[i, i - 1], Dd[i, i] = -1, 1
    Dd[0, 0] = 1
    Dd[N, N - 1] = -1
    return Dd.tocsr()


u = lambda x, y: np.sin(np.pi * x + 0.5) * np.sin(np.pi * y + 0.3)


def primal_problem(layout, mode, order, N, rule, s1, s0):
    x, c = geometry(layout, mode, N)
    st = Stars(layout, mode, order, N, rule)
    I = sp.identity(N + 1, format="csr")
    D = d1d(N)
    Dd = dd1d(N)
    Dd0 = Dd.tolil()
    Dd0[0, 0] = 0
    Dd0[N, N - 1] = 0  # natural data never reaches the solved rows
    Dd0 = Dd0.tocsr()
    Gx, Gy = sp.kron(D, I), sp.kron(I, D)
    DDx, DDy = sp.kron(Dd0, I), sp.kron(I, Dd0)
    S1x = st.star("interval", "point", s1)
    S1y = st.star("point", "interval", s1)
    S0i = st.inverse("point", "point", s0)
    X, Y = np.meshgrid(x, x, indexing="ij")
    U = u(X, Y).ravel()
    n = (N + 1) ** 2

    def L(v):
        return -S0i(DDx @ S1x(Gx @ v) + DDy @ S1y(Gy @ v))

    bnd = np.zeros((N + 1, N + 1), bool)
    bnd[0, :] = bnd[-1, :] = bnd[:, 0] = bnd[:, -1] = True
    bnd = bnd.ravel()
    inner = np.where(~bnd)[0]
    ub = np.where(bnd, U, 0)
    f = 2 * np.pi**2 * U
    rhs = (f - L(ub))[inner]

    def Ai(v):
        w = np.zeros(n)
        w[inner] = v
        return L(w)[inner]

    A = spla.LinearOperator((len(inner), len(inner)), matvec=Ai)
    sol, info = spla.gmres(A, rhs, rtol=1e-12, atol=0, restart=200, maxiter=4000)
    return np.abs(sol - U[inner]).max() / np.abs(U).max(), info


def dual_problem(layout, mode, order, N, rule, s1, s2):
    x, c = geometry(layout, mode, N)
    st = Stars(layout, mode, order, N, rule)
    In = sp.identity(N, format="csr")
    D = d1d(N)
    Dd = dd1d(N)
    # dual 1-forms: along x (dual interval in x, dual point in y) cross
    # primal y-edges (vertex x, interval y): star1' = dual -> primal on
    # cells (point, interval); similarly the other.
    S1a = st.inverse("point", "interval", s1)  # dual x-intervals -> primal y-edges
    S1b = st.inverse("interval", "point", s1)  # dual y-intervals -> primal x-edges
    S2 = st.star("interval", "interval", s2)
    Ddx, Ddy = sp.kron(Dd, In), sp.kron(In, Dd)
    Dx, Dy = sp.kron(D, In), sp.kron(In, D)
    X, Y = np.meshgrid(c, c, indexing="ij")
    U = u(X, Y).ravel()
    # boundary data: dual 1-form rows 0 and N along x get -g(0, y) and +g(1, y)
    gx = np.zeros((N + 1, N))
    gx[0, :] = -u(0.0, c)
    gx[N, :] = u(1.0, c)
    gy = np.zeros((N, N + 1))
    gy[:, 0] = -u(c, 0.0)
    gy[:, N] = u(c, 1.0)

    def L(v, data=True):
        a = Ddx @ v + (gx.ravel() if data else 0)
        b = Ddy @ v + (gy.ravel() if data else 0)
        return -S2(Dx @ S1a(a) + Dy @ S1b(b))

    f = 2 * np.pi**2 * U
    rhs = f - L(np.zeros(N * N), True)
    A = spla.LinearOperator((N * N, N * N), matvec=lambda v: L(v, False))
    sol, info = spla.gmres(A, rhs, rtol=1e-12, atol=0, restart=200, maxiter=4000)
    return np.abs(sol - U).max() / np.abs(U).max(), info


def rates(fn, Ns):
    e = []
    for N in Ns:
        err, info = fn(N)
        e.append(err if info == 0 else np.nan)
    e = np.array(e)
    return e, np.round(np.log2(e[:-1] / e[1:]), 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", type=int, nargs="*", default=[4, 6])
    ap.add_argument("--Ns", type=int, nargs="*", default=[16, 32, 64, 128])
    ap.add_argument("--problems", nargs="*", default=["primal", "dual"])
    args = ap.parse_args()
    cases = [("diag", "uniform_primal", None), ("trunc", "uniform_primal", None)]
    for lay in ("shifted_dual", "shifted_both"):
        for rule in G.RULES:
            cases.append(("closure", lay, rule))
    for order in args.orders:
        for prob in args.problems:
            for sa in ("primal", "dual"):
                for sb in ("primal", "dual"):
                    print(f"\n=== order {order}, {prob}-hosted, star1 sparse from {sa}, "
                          f"{'star0' if prob == 'primal' else 'star2'} sparse from {sb}", flush=True)
                    for mode, lay, rule in cases:
                        if mode == "closure" and order == 4 and rule != G.RULES[0]:
                            continue  # no free entries at order 4
                        if mode == "diag" and (order != args.orders[0] or (sa, sb) != ("primal", "primal")):
                            continue
                        fn = (lambda N: primal_problem(lay, mode, order, N, rule, sa, sb)) if prob == "primal" \
                            else (lambda N: dual_problem(lay, mode, order, N, rule, sa, sb))
                        e, r = rates(fn, args.Ns)
                        name = mode if mode != "closure" else f"{lay}/{rule}"
                        print(f"{name:20s} err {e[-1]:.2e} rates {r}", flush=True)
