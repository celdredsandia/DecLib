#!/usr/bin/env python3
"""Wall closures of the high-order Hodge star on the shifted wall layouts.

Generates the one-dimensional tables that `src/stag/hodge_high_order.cpp`
uses next to the walls of a `ShiftedDual` or `ShiftedBoth` axis (see
`docs/user-guide/linear-operators.rst` and `tools/studies/sbp-wall-closures/`).

Geometry (wall at 0, spacing h = 1, mirrored at the other wall):

- ShiftedDual: primal vertices x_i = i; dual vertices c_i = i + 1/2 except
  c_0 = sqrt(3)/6 and c_1 = 47/24 - sqrt(3)/6.
- ShiftedBoth: c_0 = sqrt(3)/6 and x_1 = 25 (9 + sqrt(3)) / 312, all other
  positions as on the primal-uniform layout.

These are the closed-form solutions of the degree-1 quadrature conditions:
a symmetric factor whose rows are exact for constants and linears next to
the wall needs the source cell lengths to integrate linears exactly on the
target points there, with no end correction.

Families and factors (the same four as the kernel):

- primal family: index i = primal interval [x_i, x_{i+1}] and dual point c_i;
- vertex family: index i = primal vertex x_i and dual interval [c_{i-1}, c_i]
  (cut at the wall);
- `dec` maps interval integrals to point values, `con` point values to
  interval integrals.

Each table row holds the weights w at offsets -r..r in the kernel's form:
y_i = num_i * sum_j w_ij * x_j / den_j, where den_j is the source interval
length for `dec` (1 for `con`) and num_i the target interval length for
`con` (1 for `dec`). Rows of the interior use the uniform stencil; the
table lists the rows from the wall up to the last one that differs. The
vertex family's wall cell stays decoupled (w = 1), as essential conditions
need. The other wall uses the mirror image.

Block rows (3 at order 4, 4 at order 6) keep the interior bandwidth r and
are exact for polynomials of degree <= 1. At order 4 that fixes them; at
order 6 two entries per block are free and the selection rule picks them:

- `trunc`: closest to the symmetric truncation (Frobenius);
- `error`: smallest residual for degrees 2..p-1 in the block rows;
A third candidate, the largest smallest eigenvalue, is not a rule: the
smallest eigenvalue of the factor saturates at that of the interior stencil
(or of the decoupled wall cell) while the exactness conditions allow block
entries of any size, so the search runs away.

The library uses `error` (the default): in the 2D Poisson comparison
(tools/studies/sbp-wall-closures/poisson2d.py) the two rules differ by
under 10%, and `error` converges closer to third order.

Usage:
    python3 tools/generate_hodge_closures.py            # report
    python3 tools/generate_hodge_closures.py --cpp > src/stag/hodge_closure_tables.hpp
    python3 tools/generate_hodge_closures.py --rule trunc

Requires NumPy only.
"""
import argparse
import math

import numpy as np

DEC = {4: [-1 / 24, 26 / 24, -1 / 24], 6: [9 / 1920, -116 / 1920, 2134 / 1920, -116 / 1920, 9 / 1920]}
CON = {4: [1 / 24, 22 / 24, 1 / 24], 6: [-17 / 5760, 308 / 5760, 5178 / 5760, 308 / 5760, -17 / 5760]}
LAYOUTS = ("shifted_dual", "shifted_both", "uniform_primal")
BLOCK_ROWS = {4: 3, 6: 4}
RULES = ("trunc", "error")
S3 = math.sqrt(3.0)
C0 = S3 / 6
C1_SHIFTED_DUAL = 47 / 24 - S3 / 6
X1_SHIFTED_BOTH = 25 * (9 + S3) / 312


def positions(layout, N, h=1.0):
    """Primal vertices x (N + 1) and dual points c (N) on [0, N h], mirrored."""
    x = np.arange(N + 1) * h
    c = (np.arange(N) + 0.5) * h
    L = N * h
    if layout == "shifted_dual":
        c[0], c[1] = C0 * h, C1_SHIFTED_DUAL * h
        c[N - 1], c[N - 2] = L - C0 * h, L - C1_SHIFTED_DUAL * h
    elif layout == "shifted_both":
        c[0], c[N - 1] = C0 * h, L - C0 * h
        x[1], x[N - 1] = X1_SHIFTED_BOTH * h, L - X1_SHIFTED_BOTH * h
    elif layout != "uniform_primal":
        raise ValueError(layout)
    return x, c


def cells(x, c, family):
    """(a, b, point, coupled) per index of one family."""
    N = len(c)
    L = x[-1]
    if family == "primal":
        return [(x[i], x[i + 1], c[i], True) for i in range(N)]
    out = []
    for i in range(N + 1):
        a = 0.0 if i == 0 else c[i - 1]
        b = L if i == N else c[i]
        out.append((a, b, x[i], 0 < i < N))
    return out


def moments(cl, op, m, centre=None):
    """Source data mu and target data t of (s - centre)^m."""
    a = np.array([q[0] for q in cl])
    b = np.array([q[1] for q in cl])
    p = np.array([q[2] for q in cl])
    z = 0.0 if centre is None else centre
    integ = ((b - z) ** (m + 1) - (a - z) ** (m + 1)) / (m + 1)
    point = (p - z) ** m
    return (integ, point) if op == "dec" else (point, integ)


def lengths(cl):
    return np.array([q[1] - q[0] for q in cl])


def uniform_rows(cl, op, order, truncate):
    """Factor S (matrix form) with uniform interior rows; `truncate` drops
    edges at uncoupled cells and at both ends, moving weight to the diagonal
    in the kernel's w form (the current symmetric truncation)."""
    M = len(cl)
    w = (DEC if op == "dec" else CON)[order]
    r = len(w) // 2
    W = np.zeros((M, M))
    coupled = [q[3] for q in cl]
    for i in range(M):
        off = 0.0
        for o in range(-r, r + 1):
            j = i + o
            if o == 0 or not (0 <= j < M):
                continue
            if coupled[i] and coupled[j] or not truncate:
                W[i, j] = w[o + r]
                off += w[o + r]
        W[i, i] = 1 - off if truncate else w[r]
        if not coupled[i]:
            W[i, :] = 0
            W[:, i] = 0
            W[i, i] = 1
    return to_matrix(W, cl, op)


def to_matrix(W, cl, op):
    """Kernel weights w -> factor matrix S."""
    Lc = lengths(cl)
    return W / Lc[None, :] if op == "dec" else Lc[:, None] * W


def to_weights(S, cl, op):
    Lc = lengths(cl)
    return S * Lc[None, :] if op == "dec" else S / Lc[:, None]


def closure(layout, order, family, op, rule="trunc", N=40, b=None):
    """Factor with closure blocks at both walls (h = 1). Returns (S, cells, info)."""
    x, c = positions(layout, N)
    cl = cells(x, c, family)
    M = len(cl)
    r = order // 2 - 1
    b = BLOCK_ROWS[order] if b is None else b
    q = 2
    S0 = uniform_rows(cl, op, order, truncate=True)
    S = uniform_rows(cl, op, order, truncate=False)
    for i in range(M):
        if not cl[i][3]:
            S[i, :] = 0
            S[:, i] = 0
            S[i, i] = S0[i, i]
    first = 0 if cl[0][3] else 1
    blocks = [list(range(first, first + b)), [M - 1 - i for i in range(first, first + b)]]
    info = {}
    for side, blk in enumerate(blocks):
        bs = set(blk)
        pairs = [(u, v) for u in blk for v in blk if u <= v and abs(u - v) <= r]
        for u, v in pairs:
            S[u, v] = S[v, u] = 0
        rows, rhs = [], []
        for m in range(q):
            mu, t = moments(cl, op, m)
            for i in blk:
                row = np.zeros(len(pairs))
                fixed = sum(S[i, j] * mu[j] for j in range(M) if j not in bs)
                for k, (u, v) in enumerate(pairs):
                    if u == i:
                        row[k] += mu[v]
                    if v == i and u != v:
                        row[k] += mu[u]
                rows.append(row)
                rhs.append(t[i] - fixed)
        A, rhs = np.array(rows), np.array(rhs)
        z0 = np.linalg.lstsq(A, rhs, rcond=None)[0]
        resid = np.abs(A @ z0 - rhs).max()
        U, sv, Vt = np.linalg.svd(A)
        rank = int((sv > 1e-10 * sv[0]).sum())
        Z = Vt[rank:].T  # null space basis
        zt = np.array([S0[u, v] for u, v in pairs])
        wts = np.array([1.0 if u == v else 2.0 for u, v in pairs])

        def fill(z):
            for k, (u, v) in enumerate(pairs):
                S[u, v] = S[v, u] = z[k]

        if Z.shape[1] == 0:
            z = z0
        elif rule == "trunc":
            # min sum wts (z - zt)^2 over z0 + Z y
            Wm = np.diag(wts)
            y = np.linalg.solve(Z.T @ Wm @ Z, Z.T @ Wm @ (zt - z0))
            z = z0 + Z @ y
        elif rule == "error":
            # least squares over higher-degree residuals of the block rows
            E, e = [], []
            for m in range(q, order):
                for i in blk:
                    mu, t = moments(cl, op, m, centre=cl[i][2])
                    row = np.zeros(len(pairs))
                    fixed = sum(S[i, j] * mu[j] for j in range(M) if j not in bs)
                    for k, (u, v) in enumerate(pairs):
                        if u == i:
                            row[k] += mu[v]
                        if v == i and u != v:
                            row[k] += mu[u]
                    E.append(row)
                    e.append(t[i] - fixed)
            E, e = np.array(E), np.array(e)
            y = np.linalg.lstsq(E @ Z, e - E @ z0, rcond=None)[0]
            z = z0 + Z @ y
        else:
            raise ValueError(rule)
        fill(z)
        info[side] = {"resid": resid, "free": Z.shape[1]}
    info["first"] = first
    info["rows"] = first + b
    return S, cl, info


def check(S, cl, op, order, rows):
    """Max row residual per degree: wall rows (< rows, both walls) and interior."""
    M = len(cl)
    wall = [i for i in range(M) if (i < rows or i >= M - rows) and cl[i][3]]
    inner = [i for i in range(M) if rows + order <= i < M - rows - order]
    out = []
    for m in range(order):
        res = []
        for i in range(M):
            mu, t = moments(cl, op, m, centre=cl[i][2])
            res.append(S[i] @ mu - t[i])
        res = np.abs(np.array(res))
        out.append((res[wall].max(), res[inner].max()))
    return out


def tables(layout, order, rule):
    """Kernel weights of the low-wall rows: {(family, op): (rows x (2r+1))}."""
    r = order // 2 - 1
    out = {}
    for family in ("primal", "vertex"):
        for op in ("dec", "con"):
            S, cl, info = closure(layout, order, family, op, rule)
            W = to_weights(S, cl, op)
            n = info["rows"] + r  # rows that can differ from the uniform stencil
            T = np.zeros((n, 2 * r + 1))
            for i in range(n):
                for o in range(-r, r + 1):
                    if 0 <= i + o < len(cl):
                        T[i, o + r] = W[i, i + o]
            out[(family, op)] = T
    return out


def report(rule):
    for layout in ("shifted_dual", "shifted_both"):
        for order in (4, 6):
            for family in ("primal", "vertex"):
                for op in ("dec", "con"):
                    S, cl, info = closure(layout, order, family, op, rule)
                    asym = np.abs(S - S.T).max()
                    lam = np.linalg.eigvalsh((S + S.T) / 2).min()
                    res = check(S, cl, op, order, info["rows"])
                    wall = " ".join(f"{a:.0e}" for a, _ in res[:3])
                    inner = max(bb for _, bb in res)
                    print(f"{layout:12s} order {order} {family:6s} {op}: free {info[0]['free']} "
                          f"solve resid {info[0]['resid']:.0e} asym {asym:.0e} min eig {lam:+.3f} "
                          f"wall residual deg0-2 [{wall}] interior max {inner:.0e}")


def cpp(rule):
    """The C++ header src/stag/hodge_closure_tables.hpp."""
    print(f"// Generated by tools/generate_hodge_closures.py --cpp --rule {rule}; do not edit by hand.")
    print("// Internal: the wall closures of the high-order Hodge star on the shifted")
    print("// wall layouts. Low-wall rows of each one-dimensional factor, weights at")
    print("// offsets -r..r in the kernel's form (y_i = num_i sum_j w_ij x_j / den_j);")
    print("// the high wall mirrors them. Rows past the table use the uniform stencil.")
    print("#pragma once")
    print()
    print('#include "declib/core/types.hpp"')
    print('#include "declib/stag/axis_grid.hpp"')
    print()
    print("namespace declib::detail {")
    print()
    print("// One table: `rows` rows of `width` = 2 r + 1 weights, row-major.")
    print("struct ClosureTable {")
    print("    const Scalar* w = nullptr;")
    print("    int rows = 0;")
    print("    int width = 0;")
    print("};")
    print()
    print("namespace closure_tables {")
    names = {}
    for layout in ("shifted_dual", "shifted_both"):
        for order in (4, 6):
            for (family, op), T in tables(layout, order, rule).items():
                name = f"{layout}_{order}_{family}_{op}"
                names[(layout, order, family, op)] = (name, T.shape)
                print(f"inline constexpr Scalar {name}[{T.shape[0]}][{T.shape[1]}] = {{")
                for row in T:
                    print("    {" + ", ".join(f"{v:.17g}" for v in row) + "},")
                print("};")
    print("} // namespace closure_tables")
    print()
    print("// The table of a shifted layout, order 4 or 6, the primal family (index = primal")
    print("// element) or the vertex family (index = primal vertex), and the cell-average-to-point")
    print("// factor (`dec`) or the point-to-cell-average one.")
    print("inline ClosureTable closure_table(stag::AxisLayout layout, int order, bool primal_family, bool dec)")
    print("{")
    print("    using namespace closure_tables;")
    for layout, enum in (("shifted_dual", "ShiftedDual"), ("shifted_both", "ShiftedBoth")):
        print(f"    if (layout == stag::AxisLayout::{enum}) {{")
        for order in (4, 6):
            print(f"        if (order == {order}) {{")
            for family in ("primal", "vertex"):
                for op in ("dec", "con"):
                    name, (rr, ww) = names[(layout, order, family, op)]
                    pf = "true" if family == "primal" else "false"
                    dc = "" if op == "dec" else "!"
                    print(f"            if (primal_family == {pf} && {dc}dec) return {{&{name}[0][0], {rr}, {ww}}};")
            print("        }")
        print("    }")
    print("    return {};")
    print("}")
    print()
    print("} // namespace declib::detail")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpp", action="store_true", help="print the C++ tables")
    ap.add_argument("--rule", default="error", choices=RULES, help="selection rule for free entries")
    args = ap.parse_args()
    if args.cpp:
        cpp(args.rule)
    else:
        report(args.rule)
