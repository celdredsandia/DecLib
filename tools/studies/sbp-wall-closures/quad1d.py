"""Symmetric wall blocks with quadrature (weak) accuracy, and 1D Poisson.

Irregular wall cells stay decoupled (diagonal), so essential conditions stay
consistent. The blocks of regular cells next to each wall are symmetric and
chosen so that the bilinear form mu_a^T S mu_b integrates x^(a+b) exactly up
to total degree Q, closest (Frobenius) to the truncated block.
"""
import sys

import numpy as np

import sbp1d as s


def quad_closure(cells, h, op, order, Q, b):
    M = len(cells)
    S = s.uniform_matrix(cells, h, op, order, "trunc")
    reg = [c[3] for c in cells]
    first = 0 if reg[0] else 1
    blocks = [list(range(first, first + b)), [M - 1 - i for i in range(first, first + b)]]
    pairs = []
    for blk in blocks:
        pairs += [(blk[u], blk[v]) for u in range(b) for v in range(u, b)]
    z0 = np.array([S[u, v] for u, v in pairs])
    A, rhs = [], []
    L = cells[-1][1] - cells[0][0]
    x0 = cells[0][0]
    for a in range(Q + 1):
        for c in range(a, Q + 1 - a):
            mua, ta = s.moments(cells, op, a)
            muc, tc = s.moments(cells, op, c)
            # target: integral of x^(a+c) over the domain
            exact = (cells[-1][1] ** (a + c + 1) - x0 ** (a + c + 1)) / (a + c + 1)
            S0 = S.copy()
            for u, v in pairs:
                S0[u, v] = S0[v, u] = 0
            fixed = mua @ S0 @ muc
            row = np.zeros(len(pairs))
            for k, (u, v) in enumerate(pairs):
                row[k] += mua[u] * muc[v]
                if u != v:
                    row[k] += mua[v] * muc[u]
            A.append(row)
            rhs.append(exact - fixed)
    A, rhs = np.array(A), np.array(rhs)
    Wt = np.array([1.0 if u == v else 2.0 for u, v in pairs])
    Wi = 1 / Wt
    K = A @ (Wi[:, None] * A.T)
    lam = np.linalg.lstsq(K, rhs - A @ z0, rcond=None)[0]
    z = z0 + Wi * (A.T @ lam)
    resid = np.abs(A @ z - rhs).max() / max(1, np.abs(rhs).max())
    for k, (u, v) in enumerate(pairs):
        S[u, v] = S[v, u] = z[k]
    return S, resid


def poisson(layout, N, order, mode, Q=None, b=None):
    """Primal-hosted 1D Poisson -u'' = f, Dirichlet data, error in max norm."""
    u = lambda x: np.sin(np.pi * x + 0.5)
    up = lambda x: np.pi * np.cos(np.pi * x + 0.5)
    cp, h = s.family(layout, "primal", N)
    cv, _ = s.family(layout, "vertex", N)
    if mode == "diag":
        Sp = s.uniform_matrix(cp, h, "dec", 4, "trunc")
        Sv = s.uniform_matrix(cv, h, "dec", 4, "trunc")
        # diagonal: drop off-diagonal and set exact-for-constants
        Sp = np.diag([1 / (c[1] - c[0]) for c in cp])
        Sv = np.diag([1 / (c[1] - c[0]) for c in cv])
    elif mode == "trunc":
        Sp = s.uniform_matrix(cp, h, "dec", order, "trunc")
        Sv = s.uniform_matrix(cv, h, "dec", order, "trunc")
    else:
        Sp, r1 = quad_closure(cp, h, "dec", order, Q, b)
        Sv, r2 = quad_closure(cv, h, "dec", order, Q, b)
        if max(r1, r2) > 1e-9:
            return np.nan, np.nan
    x = np.array([c[2] for c in cv])  # vertices
    # D: vertices -> primal edges; D_dual: dual points c_i -> interior dual intervals 1..N-1
    D = np.zeros((N, N + 1))
    for i in range(N):
        D[i, i], D[i, i + 1] = -1, 1
    Dd = np.zeros((N + 1, N))
    for i in range(1, N):
        Dd[i, i - 1], Dd[i, i] = -1, 1
    # -lap u = Sv * (-(Dd Sp D u)) on interior vertices
    Lfull = -Sv @ Dd @ Sp @ D
    # f integrated exactly? the right-hand side is a point value at the vertex: -u'' = pi^2 u
    f = np.pi**2 * u(x)
    I = np.arange(1, N)
    A = Lfull[np.ix_(I, I)]
    rhs = f[I] - Lfull[np.ix_(I, [0, N])] @ u(x[[0, N]])
    sol = np.linalg.solve(A, rhs)
    err = np.abs(sol - u(x[I])).max() / np.abs(u(x)).max()
    ev = np.linalg.eigvalsh((Sp + Sp.T) / 2).min(), np.linalg.eigvalsh((Sv + Sv.T) / 2).min()
    return err, min(ev)


def star_rates(layout, kind, op, order, Q, b):
    f = lambda x: np.sin(3 * x + 0.4)
    F = lambda x: -np.cos(3 * x + 0.4) / 3
    errs = []
    for N in (16, 32, 64, 128):
        cells, h = s.family(layout, kind, N)
        S, r = quad_closure(cells, h, op, order, Q, b)
        if r > 1e-9:
            return None
        errs.append(s.star_error(S, cells, op, f, F))
    e = np.array(errs)
    return np.round(np.log2(e[:-1, 0] / e[1:, 0]), 2), np.round(np.log2(e[:-1, 1] / e[1:, 1]), 2)


if __name__ == "__main__":
    for layout in ("primal", "dual"):
        for order in (4, 6):
            print(f"\n=== {layout}-uniform, order {order}")
            for mode, Q, b in [("diag", None, None), ("trunc", None, None)] + [
                ("quad", Q, b) for Q in range(1, 2 * order) for b in range(1, 8)]:
                errs, mins = [], []
                for N in (16, 32, 64, 128):
                    e, m = poisson(layout, N, order, mode, Q, b)
                    errs.append(e)
                    mins.append(m)
                if np.isnan(errs).any():
                    continue
                e = np.array(errs)
                rates = np.round(np.log2(e[:-1] / e[1:]), 2)
                print(f"{mode:5s} Q={Q} b={b}: poisson err {e[-1]:.2e} rates {rates} min eig {min(mins):+.3f}")
                if mode == "quad":
                    break_flag = True
