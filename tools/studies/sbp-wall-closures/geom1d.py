"""Symmetric wall closures with moved near-wall vertices (1D).

A symmetric 1D star factor S (interval integrals of one grid -> point values
on the other grid) whose rows are exact for constants satisfies, summed with
the source interval lengths |I_i| as weights,

    sum_i |I_i| (S U)_i = sum_j U_j = integral of u.

So if every row next to a wall is exact for polynomials of degree < q, the
quadrature with nodes p_i (target points) and weights |I_i| (source interval
lengths) must be exact to degree q - 1 near the wall, with no boundary
(Euler-Maclaurin) term. With the measures of the uniform layouts this fails
already for degree 1 (trapezoid / midpoint end corrections), which is why
fixed-measure symmetric closures cannot reach half the interior order. Here
the first few dual vertices (or primal vertices) next to each wall move, so
that both families (primal intervals -> dual points, dual intervals ->
primal vertices) satisfy their quadrature conditions; then the symmetric
blocks are solved for row-wise exactness to degree p/2 - 1.

The wall vertex cell (primal vertex on the wall, half dual cell) stays
decoupled, as essential conditions need.

For wall rows exact to degree 2 (order 6 at half order) the symmetry identity
mu^k . S mu^m = mu^m . S mu^k adds mixed conditions (k, m) = (1, 2) per family;
see diag_order6.py and FINDINGS.md for what the search reached.

Run `python3 geom1d.py` for the summary table, `--search` for the scan.
"""
import argparse
import itertools

import numpy as np
from scipy.optimize import least_squares

import sbp1d as s


def grid(N, dual_off, primal_off, L=1.0, base="primal"):
    """Primal vertices x (N+1) and dual points y (N), mirrored at both walls.

    Offsets are in units of h, applied to y_0, y_1, ... and to x_1, x_2, ...
    """
    if base == "primal":
        h = L / N
        x = np.arange(N + 1) * h
        y = (np.arange(N) + 0.5) * h
    else:
        h = L / (N + 1)
        x = np.concatenate([[0.0], (np.arange(1, N) + 0.5) * h, [L]])
        y = (np.arange(N) + 1.0) * h
    for k, d in enumerate(dual_off):
        y[k] += d * h
        y[N - 1 - k] -= d * h
    for k, d in enumerate(primal_off):
        x[k + 1] += d * h
        x[N - 1 - k] -= d * h
    return x, y, h


COUPLE_WALL = False  # study switch: True lets the wall vertex cell join the block


def families(x, y, L=1.0):
    N = len(y)
    prim = [(x[i], x[i + 1], y[i], True) for i in range(N)]
    vert = []
    for j in range(N + 1):
        a = 0.0 if j == 0 else y[j - 1]
        b = L if j == N else y[j]
        vert.append((a, b, x[j], COUPLE_WALL or 1 <= j <= N - 1))
    return prim, vert


def closure(cells, h, order, q, b):
    """Symmetric blocks of b rows at each wall (after decoupled cells).

    Interior rows use the uniform stencil; block rows are exact for degree < q,
    closest to the truncated block. Returns (S, residual vector).
    """
    M = len(cells)
    w = s.DEC[order]
    r = len(w) // 2
    S = s.uniform_matrix(cells, h, "dec", order, "trunc")
    reg = [c[3] for c in cells]
    first = 0 if reg[0] else 1
    blocks = [list(range(first, first + b)), [M - 1 - i for i in range(first, first + b)]]
    inside = set(range(M)) - set(blocks[0]) - set(blocks[1]) - {i for i in range(M) if not reg[i]}
    for i in inside:
        S[i, :] = 0
        for o in range(-r, r + 1):
            if 0 <= i + o < M:
                S[i, i + o] = w[o + r] / h
    res = []
    for blk in blocks:
        for i in blk:
            for j in range(M):
                if j not in blk:
                    S[i, j] = S[j, i]
        pairs = [(blk[u], blk[v]) for u in range(b) for v in range(u, b)]
        A, rhs = [], []
        for m in range(q):
            mu, t = s.moments(cells, "dec", m)
            for i in blk:
                row = np.zeros(len(pairs))
                fixed = sum(S[i, j] * mu[j] for j in range(M) if j not in blk)
                for k, (u, v) in enumerate(pairs):
                    if u == i:
                        row[k] += mu[v]
                    if v == i and u != v:
                        row[k] += mu[u]
                A.append(row)
                rhs.append(t[i] - fixed)
        A, rhs = np.array(A), np.array(rhs)
        z0 = np.array([S[u, v] for u, v in pairs])
        Wi = np.array([1.0 if u == v else 0.5 for u, v in pairs])
        K = A @ (Wi[:, None] * A.T)
        lam = np.linalg.lstsq(K, rhs - A @ z0, rcond=None)[0]
        z = z0 + Wi * (A.T @ lam)
        res.append((A @ z - rhs) * h)  # scale-free (rows ~ 1/h)
        for k, (u, v) in enumerate(pairs):
            S[u, v] = S[v, u] = z[k]
    return S, np.concatenate(res)


def build(N, order, q, b, doff, poff, base, L=1.0):
    x, y, h = grid(N, doff, poff, L=L, base=base)
    prim, vert = families(x, y, L=L)
    Sp, rp = closure(prim, h, order, q, b)
    Sv, rv = closure(vert, h, order, q, b)
    return x, y, h, prim, vert, Sp, Sv, np.concatenate([rp, rv])


def wall_residual(order, q, b, doff, poff, base, N=40):
    """Residual of the left-wall block rows in wall units (h = 1, wall at 0)."""
    *_, r = build(N, order, q, b, doff, poff, base, L=float(N))
    n = len(r) // 4
    return np.concatenate([r[:n], r[2 * n:3 * n]])


def ordered(x, y):
    """Interlacing x_0 < y_0 < x_1 < ... with a margin."""
    z = np.empty(len(x) + len(y))
    z[0::2], z[1::2] = x, y
    return np.diff(z).min()


def solve_geometry(order, q, b, nd, npr, base, N=40, starts=40, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        g0 = rng.uniform(-0.3, 0.3, nd + npr)

        def F(g):
            x, y, h = grid(N, g[:nd], g[nd:], base=base)
            if ordered(x, y) <= 0.02 * h:
                return np.full(2 * q * b, 1.0)
            return wall_residual(order, q, b, g[:nd], g[nd:], base, N)

        sol = least_squares(F, g0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
        if np.abs(sol.fun).max() < 1e-10:
            x, y, h, prim, vert, Sp, Sv, _ = build(N, order, q, b, sol.x[:nd], sol.x[nd:], base)
            ev = min(min_eig(Sp, h), min_eig(Sv, h))
            if best is None or ev > best[1]:
                best = (sol.x, ev)
    return best


def min_eig(S, h):
    return np.linalg.eigvalsh((S + S.T) / 2 * h).min()


def star_rates(order, q, b, g, nd, base):
    f = lambda x: np.sin(3 * x + 0.4)
    F = lambda x: -np.cos(3 * x + 0.4) / 3
    out = {}
    for name in ("prim", "vert"):
        errs = []
        for N in (32, 64, 128, 256):
            x, y, h, prim, vert, Sp, Sv, r = build(N, order, q, b, g[:nd], g[nd:], base)
            S, cells = (Sp, prim) if name == "prim" else (Sv, vert)
            errs.append(s.star_error(S, cells, "dec", f, F))
        e = np.array(errs)
        out[name] = (np.round(np.log2(e[:-1, 0] / e[1:, 0]), 2), np.round(np.log2(e[:-1, 1] / e[1:, 1]), 2))
    return out


def poisson(Sp, Sv, x, bc="dirichlet"):
    """-u'' = f on [0, 1] with primal-hosted u, L = -Sv Dd Sp D."""
    N = len(x) - 1
    u = lambda t: np.sin(np.pi * t + 0.5)
    up = lambda t: np.pi * np.cos(np.pi * t + 0.5)
    D = np.zeros((N, N + 1))
    for i in range(N):
        D[i, i], D[i, i + 1] = -1, 1
    Dd = np.zeros((N + 1, N))
    for i in range(1, N):
        Dd[i, i - 1], Dd[i, i] = -1, 1
    Dd[0, 0], Dd[N, N - 1] = 1, -1
    L = -Sv @ Dd @ Sp @ D
    f = np.pi**2 * u(x)
    if bc == "dirichlet":
        I = np.arange(1, N)
        A = L[np.ix_(I, I)]
        rhs = f[I] - L[np.ix_(I, [0, N])] @ u(x[[0, N]])
        sol = np.linalg.solve(A, rhs)
        return np.abs(sol - u(x[I])).max() / np.abs(u(x)).max()
    # Neumann: boundary flux data enters the half dual cells (u' at the wall
    # is the dual 0-form boundary value); pin the mean with a Lagrange row.
    g = np.zeros(N + 1)
    g[0], g[N] = -up(0.0), up(1.0)  # Dd boundary terms: -(0 - u'(0)) ... sign below
    rhs = f + Sv @ g
    A = np.block([[L, np.ones((N + 1, 1))], [np.ones((1, N + 1)), np.zeros((1, 1))]])
    sol = np.linalg.solve(A, np.concatenate([rhs, [u(x).sum()]]))[:-1]
    return np.abs(sol - u(x)).max() / np.abs(u(x)).max()


def poisson_rates(order, q, b, g, nd, base, mode="closure", bc="dirichlet"):
    errs = []
    for N in (32, 64, 128, 256):
        if mode == "closure":
            x, y, h, prim, vert, Sp, Sv, r = build(N, order, q, b, g[:nd], g[nd:], base)
        else:
            x, y, h = grid(N, [], [], base=base)
            prim, vert = families(x, y)
            Sp = s.uniform_matrix(prim, h, "dec", order, "trunc")
            Sv = s.uniform_matrix(vert, h, "dec", order, "trunc")
        errs.append(poisson(Sp, Sv, x, bc))
    e = np.array(errs)
    return e[-1], np.round(np.log2(e[:-1] / e[1:]), 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true",
                    help="search move/block combinations instead of the summary table")
    ap.add_argument("--order", type=int, nargs="*", default=[4, 6])
    ap.add_argument("--base", default="primal")
    args = ap.parse_args()
    if not args.search:
        # Summary: (order, wall degree + 1, block, dual moves, primal moves)
        for order, q, b, nd, npr in [(4, 2, 3, 2, 0), (4, 2, 3, 1, 1), (6, 2, 4, 2, 0), (6, 2, 4, 1, 1)]:
            g, ev = solve_geometry(order, q, b, nd, npr, "primal", starts=5)
            sr = star_rates(order, q, b, g, nd, "primal")
            print(f"order {order}/{q} b={b} dual moves {nd} primal moves {npr}: offsets {np.round(g, 6)} "
                  f"min eig {ev:+.3f}")
            print(f"   star max rates prim {sr['prim'][0]} vert {sr['vert'][0]} (vert: decoupled wall row)")
            for bc in ("dirichlet", "neumann"):
                e0, r0 = poisson_rates(order, q, 0, None, 0, "primal", mode="trunc", bc=bc)
                e, rt = poisson_rates(order, q, b, g, nd, "primal", bc=bc)
                print(f"   poisson {bc}: truncated {e0:.2e} {r0}, closure {e:.2e} {rt}")
        raise SystemExit
    for order in args.order:
        q = order // 2
        r = order // 2
        print(f"\n=== order {order}, wall rows exact to degree {q - 1}, base {args.base}-uniform")
        for (nd, npr), b in itertools.product(
                [(1, 0), (2, 0), (3, 0), (4, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 2)], range(r, r + 5)):
            best = solve_geometry(order, q, b, nd, npr, args.base)
            if best is None:
                continue
            g, ev = best
            sr = star_rates(order, q, b, g, nd, args.base)
            e, rt = poisson_rates(order, q, b, g, nd, args.base)
            print(f"dual moves {nd} primal moves {npr} b={b}: offsets {np.round(g, 4)} min eig {ev:+.3f}\n"
                  f"   star prim max {sr['prim'][0]} vert max {sr['vert'][0]}  poisson err {e:.2e} rates {rt}")
