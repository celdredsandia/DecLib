"""Offline study: symmetric (SBP-style) wall closures for the 1D factors of
the high-order Hodge stars.

A 1D family is a list of cells j, each with an interval [a_j, b_j] and its
partner point p_j. The deconvolution S maps interval integrals to point values,
the convolution maps point values to interval integrals. Interior rows use the
uniform stencils; near each wall a symmetric block of b rows/columns is solved
from moment conditions (exactness for polynomials up to degree q-1), with the
remaining freedom chosen closest (Frobenius) to the truncated block.
"""
import itertools
import sys

import numpy as np

DEC = {4: np.array([-1, 26, -1]) / 24, 6: np.array([9, -116, 2134, -116, 9]) / 1920}
CON = {4: np.array([1, 22, 1]) / 24, 6: np.array([-17, 308, 5178, 308, -17]) / 5760}


def family(layout, kind, N, L=1.0):
    """Cells (a, b, p, regular) of one family on [0, L]."""
    if layout == "primal":
        h = L / N
        x = np.arange(N + 1) * h
        c = (np.arange(N) + 0.5) * h
    else:
        h = L / (N + 1)
        x = np.concatenate([[0.0], (np.arange(1, N) + 0.5) * h, [L]])
        c = (np.arange(N) + 1.0) * h
    cells = []
    if kind == "primal":  # primal intervals, dual points
        for i in range(N):
            reg = layout == "primal" or (1 <= i <= N - 2)
            cells.append((x[i], x[i + 1], c[i], reg))
    else:  # dual intervals around vertices, primal points
        for i in range(N + 1):
            a = 0.0 if i == 0 else c[i - 1]
            b = L if i == N else c[i]
            cells.append((a, b, x[i], 1 <= i <= N - 1))
    return cells, h


def moments(cells, op, m):
    """Source data mu_j and target data t_j of x^m."""
    a = np.array([c[0] for c in cells])
    b = np.array([c[1] for c in cells])
    p = np.array([c[2] for c in cells])
    integ = (b ** (m + 1) - a ** (m + 1)) / (m + 1)
    point = p**m
    return (integ, point) if op == "dec" else (point, integ)


def uniform_matrix(cells, h, op, order, mode):
    """Interior uniform rows; mode 'trunc' = current symmetric truncation."""
    M = len(cells)
    w = (DEC if op == "dec" else CON)[order]
    r = len(w) // 2
    scale = 1 / h if op == "dec" else h
    S = np.zeros((M, M))
    reg = [c[3] for c in cells]
    for i in range(M):
        off = 0.0
        for o in range(-r, r + 1):
            j = i + o
            if o == 0:
                continue
            if 0 <= j < M and reg[i] and reg[j]:
                S[i, j] = w[o + r] * scale
                off += w[o + r]
        S[i, i] = (w[r] if off == 1 - w[r] else 1 - off) * scale
    # Irregular cells: diagonal star (exact for constants).
    for i in range(M):
        if not reg[i]:
            mu, t = moments(cells, op, 0)
            S[i, :] = 0
            S[:, i] = 0
            S[i, i] = t[i] / mu[i]
    return S


def closure(cells, h, op, order, q, b, include_irregular):
    """Matrix with SBP-style blocks at both walls."""
    M = len(cells)
    w = (DEC if op == "dec" else CON)[order]
    r = len(w) // 2
    scale = 1 / h if op == "dec" else h
    S = uniform_matrix(cells, h, op, order, "trunc")
    reg = [c[3] for c in cells]
    # Interior rows: full uniform stencil (they must not reach decoupled cells).
    first = 0 if include_irregular or reg[0] else 1
    blocks = [list(range(first, first + b)), [M - 1 - i for i in range(first, first + b)]]
    inside = set(range(M)) - set(blocks[0]) - set(blocks[1])
    if not include_irregular:
        inside -= {i for i in range(M) if not reg[i]}
    for i in inside:
        S[i, :] = 0
        for o in range(-r, r + 1):
            j = i + o
            if 0 <= j < M:
                S[i, j] = w[o + r] * scale
    for blk in blocks:
        for i in blk:
            for j in range(M):
                if j not in blk:
                    S[i, j] = S[j, i]  # symmetry with the fixed rows
        # unknowns: symmetric block entries
        pairs = [(blk[u], blk[v]) for u in range(b) for v in range(u, b)]
        S0 = S.copy()
        A, rhs = [], []
        for m in range(q):
            mu, t = moments(cells, op, m)
            for i in blk:
                row = np.zeros(len(pairs))
                fixed = sum(S0[i, j] * mu[j] for j in range(M) if j not in blk)
                for k, (u, v) in enumerate(pairs):
                    if u == i:
                        row[k] += mu[v]
                    if v == i and u != v:
                        row[k] += mu[u]
                A.append(row)
                rhs.append(t[i] - fixed)
        A, rhs = np.array(A), np.array(rhs)
        z0 = np.array([S0[u, v] for u, v in pairs])
        # closest to the truncated block subject to A z = rhs (weights: off-diagonal counted twice)
        Wt = np.array([1.0 if u == v else 2.0 for u, v in pairs])
        Wi = 1 / Wt
        # z = z0 + Wi A^T lam, A (z0 + Wi A^T lam) = rhs
        K = A @ (Wi[:, None] * A.T)
        lam = np.linalg.lstsq(K, rhs - A @ z0, rcond=None)[0]
        z = z0 + Wi * (A.T @ lam)
        resid = np.abs(A @ z - rhs).max()
        for k, (u, v) in enumerate(pairs):
            S[u, v] = S[v, u] = z[k]
        if resid > 1e-8 * max(1, np.abs(rhs).max()):
            return S, resid
    return S, 0.0


def star_error(S, cells, op, f, F):
    """max relative error of S applied to exact data of f (F antiderivative)."""
    a = np.array([c[0] for c in cells])
    b = np.array([c[1] for c in cells])
    p = np.array([c[2] for c in cells])
    integ = F(b) - F(a)
    point = f(p)
    x, want = (integ, point) if op == "dec" else (point, integ)
    y = S @ x
    return np.abs(y - want).max() / np.abs(want).max(), np.sqrt(np.mean((y - want) ** 2)) / np.sqrt(np.mean(want**2))


def report(order, include_irregular, b_extra=0):
    f = lambda x: np.sin(3 * x + 0.4)
    F = lambda x: -np.cos(3 * x + 0.4) / 3
    q = order // 2
    r = order // 2 - 1
    print(f"\n=== order {order}, boundary target {q}, include irregular cells: {include_irregular}")
    for layout, kind, op in itertools.product(["primal", "dual"], ["primal", "vertex"], ["dec", "con"]):
        for b in range(max(1, r + 1), r + 6):
            errs = []
            ok = True
            mineig = np.inf
            sym = 0
            for N in (16, 32, 64, 128):
                cells, h = family(layout, kind, N)
                S, resid = closure(cells, h, op, order, q, b, include_irregular)
                if resid:
                    ok = False
                    break
                D = np.diag(1 / np.sqrt(np.abs(np.diag(S))))
                ev = np.linalg.eigvalsh(D @ ((S + S.T) / 2) @ D)
                mineig = min(mineig, ev.min())
                sym = max(sym, np.abs(S - S.T).max() / np.abs(S).max())
                errs.append(star_error(S, cells, op, f, F))
            if not ok:
                continue
            e = np.array(errs)
            rates_inf = np.log2(e[:-1, 0] / e[1:, 0])
            rates_rms = np.log2(e[:-1, 1] / e[1:, 1])
            print(f"{layout:6s} {kind:6s} {op} b={b}: min eig {mineig:+.3f} sym {sym:.0e} "
                  f"max rates {np.round(rates_inf, 2)} rms rates {np.round(rates_rms, 2)}")
            if mineig > 0:
                break


def truncated_report(order):
    f = lambda x: np.sin(3 * x + 0.4)
    F = lambda x: -np.cos(3 * x + 0.4) / 3
    print(f"\n=== order {order}, current truncation")
    for layout, kind, op in itertools.product(["primal", "dual"], ["primal", "vertex"], ["dec", "con"]):
        errs = []
        for N in (16, 32, 64, 128):
            cells, h = family(layout, kind, N)
            errs.append(star_error(uniform_matrix(cells, h, op, order, "trunc"), cells, op, f, F))
        e = np.array(errs)
        print(f"{layout:6s} {kind:6s} {op}: max rates {np.round(np.log2(e[:-1, 0] / e[1:, 0]), 2)} "
              f"rms rates {np.round(np.log2(e[:-1, 1] / e[1:, 1]), 2)}")


if __name__ == "__main__":
    for order in (4, 6):
        truncated_report(order)
        for inc in (True, False):
            report(order, inc)
