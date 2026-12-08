#!/usr/bin/env python3
"""Wall tables of the summation-by-parts (SBP) variant of the high-order Hodge star.

Generates the one-dimensional factors of `HighOrderVariant::Sbp` on the
`UniformPrimal` and `UniformDual` layouts, interior orders 4 and 6 (wall
orders 2 and 3). The construction and the measurements are in
`tools/studies/sbp-norm-star/` (`FINDINGS.md`); the tensor-product checks in
2D and 3D are `tools/studies/sbp-norm-star/tensor_checks.py`, which imports
this script.

Grid of one axis in wall units (spacing h = 1), N primal cells, N + 1 primal
vertices x_j and N + 2 points c_k (the dual vertices and the two wall points):

- UniformPrimal: x_j = j; c_0 = 0, c_k = k - 1/2, c_{N+1} = N.
- UniformDual: x_0 = 0, x_j = j + 1/2, x_N = N + 1; c_k = k (the primal wall
  cells are 3/2 wide, the axis is N + 1 long).

A staggered SBP pair is `Dc` (vertex values to derivatives at the points) and
`Dn` (point values to derivatives at the vertices) with diagonal norms `Hc`
(points) and `Hn` (vertices) and

    Hc Dc + (Hn Dn)^T = B,    B = diag(-1, 0, ..., 0, 1) on the points x vertices,

the exact boundary operator. With `Q = Hc Dc`, the accuracy conditions of both
operators (degree <= p next to the walls, 2p in the interior, p = order / 2)
are linear in the wall block of `Q` and the wall weights of `Hc` and `Hn`.

`Dc` annihilates constants, so `Dc = S d` with `d` the exact differences along
the primal edges and `S` a map from edge integrals to point values. The two
factors of the star are

- vertex factor `N = diag(Hn)` (an axis the primal cell does not span);
- edge factor `A = S^T Hc S` (an axis the primal cell spans), banded and
  symmetric positive definite; in the interior it is the `Pam`
  cell-average-to-point stencil applied twice.

Selection rule for the free parameters (order 6, four per layout): minimise

    |residual of the degree-(p + 1) conditions|^2 + ALPHA |Q wall block|^2

subject to every wall norm weight (of `Hc` and of `Hn`) being at least
`MARGIN` times the largest smallest weight that the conditions allow. Both
programs are solved exactly by enumerating active sets (a quadratic and a
linear program in four variables), so NumPy is enough; the chosen free values
are then made exact binary fractions and the rest of the block is solved in
rational arithmetic, so every condition holds to round-off. The residual
alone gives `UniformDual` wall rows with entries up to 91 and a 0-form
Laplacian 66 times stiffer than the interior stencil; the block-size term
brings that down to about 5 times (the unique order-4 block on that layout
has 5.4) at no cost in the 0-form errors there, and to 1.3 times on
`UniformPrimal` for a factor 2 in error. ALPHA = 30 and MARGIN = 0.5 were
chosen from `tools/studies/sbp-norm-star/tensor_checks.py --margins` (see
`FINDINGS.md` there). At order 4 the block is unique and the rule does
nothing.

Tables (wall units; the kernel scales the vertex factor by h and the edge
factor by 1/h): the wall rows of `A` at offsets -R..R, from the wall up to
the last row that differs from the interior stencil, and the wall entries of
`Hn` up to the last one that differs from 1; the other wall mirrors them.
The interior stencil of `A` has radius 2 (order 4) and 4 (order 6), but the
first wall row at order 6 reaches 5 cells, so R is 2 and 5 and the interior
row is padded with zeros. `min_cells` is the smallest N for which the tables
reproduce the operator built from the blocks, with both wall blocks and at
least one interior row.

Usage:
    python3 tools/generate_sbp_star.py            # report and checks
    python3 tools/generate_sbp_star.py --cpp > src/stag/hodge_sbp_tables.hpp

Requires NumPy only.
"""
import argparse
import itertools
from fractions import Fraction

import numpy as np

ORDERS = (4, 6)
LAYOUTS = ("uniform_primal", "uniform_dual")
ENUM = {"uniform_primal": "UniformPrimal", "uniform_dual": "UniformDual"}
# Pam derivative stencils (vertex values to the derivative at the midpoint), wall units.
STENCIL = {4: np.array([1, -27, 27, -1]) / 24, 6: np.array([-9, 125, -2250, 2250, -125, 9]) / 1920}
MARGIN = 0.5  # floor of the wall norm weights, as a fraction of the largest smallest weight
ALPHA = 30.0  # weight of the size of the Q wall block against the degree-(p + 1) residual
REG = 1e-6  # small Tikhonov term: makes the minimisation strictly convex


def positions(N, layout):
    """Vertices x (N + 1) and points c (N + 2) in wall units; the axis is [0, x[-1]]."""
    if layout == "uniform_primal":
        return np.arange(N + 1.0), np.concatenate([[0.0], np.arange(N) + 0.5, [float(N)]])
    x = np.arange(N + 1.0) + 0.5
    x[0], x[N] = 0.0, N + 1.0
    return x, np.arange(N + 2.0)


def interior_Q(N, order):
    st = STENCIL[order]
    r = len(st) // 2
    Q = np.zeros((N + 2, N + 1))
    for k in range(1, N + 1):  # point c_k sits between vertices k - 1 and k
        for a, w in enumerate(st):
            j = k - r + a
            if 0 <= j <= N:
                Q[k, j] = w
    return Q


def conditions(order, m, n, layout, degrees, N=40):
    """Linear conditions on z = (Q block row-major, Hc[:m], Hn[:n]) for the given degrees."""
    Q0 = interior_Q(N, order)
    x, c = positions(N, layout)
    nq = m * n
    nu = nq + m + n
    rows, rhs = [], []
    for d in degrees:
        for k in range(m):  # (Q x^d)_k = d Hc_k c_k^(d-1)
            a = np.zeros(nu)
            a[k * n:(k + 1) * n] = x[:n] ** d
            if d > 0:
                a[nq + k] = -d * c[k] ** (d - 1)
            rows.append(a)
            rhs.append(0.0)
        for j in range(n):  # ((B - Q)^T c^d)_j = d Hn_j x_j^(d-1)
            a = np.zeros(nu)
            a[[k * n + j for k in range(m)]] = -(c[:m] ** d)
            b = float(Q0[m:, j] @ c[m:] ** d)
            if j == 0 and d == 0:
                b += 1.0  # B[0, 0] = -1 times c_0^0
            if d > 0:
                a[nq + m + j] = -d * x[j] ** (d - 1)
            rows.append(a)
            rhs.append(b)
    return np.array(rows), np.array(rhs)


def to_fraction(v, den=10 ** 7):
    f = Fraction(float(v)).limit_denominator(den)
    if abs(float(f) - v) > 1e-12 * max(1.0, abs(v)):
        raise ValueError(f"{v} is not a small rational")
    return f


def exact_affine(A, b):
    """Solutions of a rational system A z = b in fractions: a particular solution
    (free unknowns zero) and a basis of the null space, or None if it is inconsistent."""
    M = [[to_fraction(v) for v in row] + [to_fraction(r)] for row, r in zip(A, b)]
    nu = len(M[0]) - 1
    piv, r = [], 0
    for col in range(nu):
        k = next((i for i in range(r, len(M)) if M[i][col] != 0), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        p = M[r][col]
        M[r] = [v / p for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][col] != 0:
                f = M[i][col]
                M[i] = [a - f * c for a, c in zip(M[i], M[r])]
        piv.append(col)
        r += 1
    if any(row[-1] != 0 for row in M[r:]):
        return None
    free = [c for c in range(nu) if c not in piv]
    zp = np.array([Fraction(0)] * nu, dtype=object)
    for i, c in enumerate(piv):
        zp[c] = M[i][-1]
    Nb = np.array([[Fraction(0)] * len(free) for _ in range(nu)], dtype=object).reshape(nu, len(free))
    for j, c in enumerate(free):
        Nb[c, j] = Fraction(1)
        for i, pc in enumerate(piv):
            Nb[pc, j] = -M[i][c]
    return zp, Nb


def _null_space(A, tol=1e-11):
    _, sv, Vt = np.linalg.svd(A)
    return Vt[(sv > tol).sum():].T


def max_min_weight(w0, W, cap=2.0):
    """max over z of min_i (w0 + W z)_i, as a linear program solved by vertex enumeration.

    The weights may depend on fewer directions than z has (the other free
    parameters only move entries of Q), so the program runs on the range of W."""
    U, sv, Vt = np.linalg.svd(W, full_matrices=False)
    keep = sv > 1e-10 * sv.max()
    W, back = U[:, keep] * sv[keep], Vt[keep].T
    k = W.shape[1]
    best, arg = -np.inf, None
    for S in itertools.combinations(range(len(w0)), k + 1):
        # unknowns (z, t): W_S z - t = -w0_S
        M = np.hstack([W[list(S)], -np.ones((k + 1, 1))])
        if np.linalg.cond(M) > 1e10:
            continue
        zt = np.linalg.solve(M, -w0[list(S)])
        z, t = zt[:k], min(zt[k], cap)
        if (w0 + W @ z).min() >= t - 1e-10 and t > best:
            best, arg = t, back @ z
    return best, arg


def min_residual(M, g, w0, W, floor):
    """min |M z - g|^2 + REG |z|^2 subject to w0 + W z >= floor, by active-set enumeration."""
    k = W.shape[1]
    H = M.T @ M + REG * np.eye(k)
    f = M.T @ g
    best, arg = np.inf, None
    for size in range(k + 1):
        for S in itertools.combinations(range(len(w0)), size):
            S = list(S)
            C = W[S]
            K = np.block([[H, C.T], [C, np.zeros((size, size))]])
            if np.linalg.cond(K) > 1e12:
                continue
            z = np.linalg.solve(K, np.concatenate([f, floor - w0[S]]))[:k]
            if (w0 + W @ z).min() < floor - 1e-10:
                continue
            obj = np.sum((M @ z - g) ** 2) + REG * z @ z
            if obj < best:
                best, arg = obj, z
    if arg is None:
        raise RuntimeError("selection rule: no feasible choice of the free parameters")
    return arg


def solve_block(order, m, n, layout, margin=MARGIN, alpha=ALPHA):
    """The wall block (Q, Hc, Hn) of size m points x n vertices, or None if the conditions have no solution."""
    p = order // 2
    A, b = conditions(order, m, n, layout, range(p + 1))
    sol = exact_affine(A, b)
    if sol is None:
        return None
    zp, Nb = sol
    nq = m * n
    info = {"m": m, "n": n, "free": Nb.shape[1], "max_min": None, "floor": None}
    z = zp
    if Nb.shape[1]:
        z0 = zp.astype(float)
        Nf = Nb.astype(float)
        Z, _ = np.linalg.qr(Nf)  # orthonormal null basis for the programs
        w0, W = z0[nq:], Z[nq:]
        best, _ = max_min_weight(w0, W)
        info["max_min"] = best
        if best <= 0:
            return None
        floor = margin * best
        info["floor"] = floor
        A2, b2 = conditions(order, m, n, layout, [p + 1])
        # objective rows: the degree-(p + 1) conditions, then sqrt(alpha) times the Q block entries
        E = np.zeros((nq, A2.shape[1]))
        E[:, :nq] = np.sqrt(alpha) * np.eye(nq)
        A2, b2 = np.vstack([A2, E]), np.concatenate([b2, np.zeros(nq)])
        t = np.linalg.lstsq(Nf, Z @ min_residual(A2 @ Z, b2 - A2 @ z0, w0, W, floor), rcond=None)[0]
        # the chosen free values, as exact binary fractions; the rest follows exactly
        z = zp + Nb @ np.array([Fraction(float(v)) for v in t], dtype=object)
    info["exact"] = (z[:nq].reshape(m, n), z[nq:nq + m], z[nq + m:])
    zf = z.astype(float)
    Qb, hc, hn = zf[:nq].reshape(m, n), zf[nq:nq + m], zf[nq + m:]
    if min(hc.min(), hn.min()) <= 1e-12:
        return None
    return Qb, hc, hn, info


def find_block(order, layout, margin=MARGIN, alpha=ALPHA):
    """The smallest block (fewest points, then fewest vertices) with positive weights."""
    r = order // 2
    for m in range(r, r + 6):
        for n in range(m, m + r + 4):
            blk = solve_block(order, m, n, layout, margin, alpha)
            if blk is not None:
                return blk
    raise RuntimeError(f"no SBP block for {layout} order {order}")


def operators(N, order, blk, exact=False):
    """Q, Hc, Hn on N cells in wall units (Dc = Hc^-1 Q, mirrored at the high wall).

    With exact=True the unique (order-4) block is used in fractions."""
    Qb, hc, hn = blk[3]["exact"] if exact else blk[:3]
    m, n = Qb.shape
    Q = interior_Q(N, order)
    one = 1.0
    if exact:
        st = [Fraction(int(round(v * (24 if order == 4 else 1920))), 24 if order == 4 else 1920)
              for v in STENCIL[order]]
        Q = np.full(Q.shape, Fraction(0), dtype=object)
        r = len(st) // 2
        for k in range(1, N + 1):
            for a, w in enumerate(st):
                if 0 <= k - r + a <= N:
                    Q[k, k - r + a] = w
        one = Fraction(1)
    Q[:m, :] = 0 * one
    Q[:m, :n] = Qb
    Q[N + 2 - m:, :] = 0 * one
    Q[N + 2 - m:, N + 1 - n:] = -Qb[::-1, ::-1]
    Hc = np.array([one] * (N + 2), dtype=object if exact else float)
    Hc[:m] = hc
    Hc[N + 2 - m:] = hc[::-1]
    Hn = np.array([one] * (N + 1), dtype=object if exact else float)
    Hn[:n] = hn
    Hn[N + 1 - n:] = hn[::-1]
    return Q, Hc, Hn


def factors(N, order, blk, exact=False):
    """Vertex factor Hn (N + 1), edge factor A (N x N), and S (N + 2 x N), wall units.

    Dc annihilates constants, so Dc = S d with S[:, i] = sum_{j > i} Dc[:, j]
    = -sum_{j <= i} Dc[:, j]. Rows in the low half use the first sum and rows
    in the high half the second, which keeps exact zeros outside the bands."""
    Q, Hc, Hn = operators(N, order, blk, exact)
    Dc = Q / Hc[:, None]
    tail = np.cumsum(Dc[:, ::-1], axis=1)[:, ::-1][:, 1:]  # sum over j > i
    head = -np.cumsum(Dc, axis=1)[:, :N]                   # minus the sum over j <= i
    S = np.where((np.arange(N + 2) < (N + 2) / 2)[:, None], tail, head)
    A = S.T @ (Hc[:, None] * S)
    if not exact:
        A = (A + A.T) / 2
    return Hn, A, S


def tables(order, layout, margin=MARGIN, alpha=ALPHA):
    """Wall tables {edge: rows x (2R + 1), vertex: entries, interior: 2R + 1, min_cells, radius, block}."""
    blk = find_block(order, layout, margin, alpha)
    exact = True
    N = 40
    Hn, A, _ = factors(N, order, blk, exact)
    tol = 0 if exact else 1e-13
    nonzero = lambda row: np.nonzero(np.abs(row) > tol)[0]
    mid = N // 2
    nz = nonzero(A[mid])
    Ri = max(mid - nz.min(), nz.max() - mid)  # interior radius: 2 (order 4), 4 (order 6)
    rows, R = 0, Ri
    for i in range(N // 2):
        ref = np.zeros(N, dtype=A.dtype)
        lo, hi = max(i - Ri, 0), min(i + Ri + 1, N)
        ref[lo:hi] = A[mid, mid - (i - lo):mid + (hi - i)]
        if np.abs(A[i] - ref).max() > tol:
            rows = i + 1
            nzr = nonzero(A[i])
            R = max(R, i - nzr.min(), nzr.max() - i)  # wall rows may reach further
    zero = A[0, 0] * 0
    interior = np.array([zero] * (2 * R + 1), dtype=A.dtype)
    interior[R - Ri:R + Ri + 1] = A[mid, mid - Ri:mid + Ri + 1]
    edge = np.array([[zero] * (2 * R + 1) for _ in range(rows)], dtype=A.dtype)
    for i in range(rows):
        for o in range(-R, R + 1):
            if 0 <= i + o < N:
                edge[i, o + R] = A[i, i + o]
    vrows = int(np.nonzero(np.abs(Hn[:N // 2] - 1) > tol)[0].max()) + 1
    out = {"edge": edge.astype(float), "vertex": Hn[:vrows].astype(float), "interior": interior.astype(float),
           "radius": R, "interior_radius": Ri, "block": blk, "exact": None}
    if exact:
        out["exact"] = {"edge": edge, "vertex": Hn[:vrows].copy(), "interior": interior}
    out["min_cells"] = min_cells(order, blk, out)
    return out


def from_tables(N, t):
    """Hn and A assembled the way the kernel does it: wall tables, mirror, interior stencil."""
    R = t["radius"]
    E, V = t["edge"], t["vertex"]
    A = np.zeros((N, N))
    for i in range(N):
        if i < len(E):
            row = E[i]
        elif N - 1 - i < len(E):
            row = E[N - 1 - i][::-1]  # mirror image of the low-wall row
        else:
            row = t["interior"]
        for o in range(-R, R + 1):
            if 0 <= i + o < N:
                A[i, i + o] = row[o + R]
    Hn = np.ones(N + 1)
    for i in range(len(V)):
        Hn[i] = V[i]
        Hn[N - i] = V[i]
    return Hn, A


def min_cells(order, blk, t):
    """Smallest N with both wall blocks, one interior row, and tables that reproduce the operator."""
    m, n = blk[0].shape
    for N in range(2 * len(t["edge"]) + 1, 200):
        if N + 2 < 2 * m + 1 or N + 1 < 2 * n + 1:
            continue
        Hn, A, _ = factors(N, order, blk)
        Hn_t, A_t = from_tables(N, t)
        if np.abs(A - A_t).max() < 1e-12 and np.abs(Hn - Hn_t).max() < 1e-13:
            return N
    raise RuntimeError("no minimum axis length found")


def accuracy(N, order, layout, blk):
    """Largest residual of Dc and Dn on monomials, (wall rows for degree <= p, all rows for degree <= 2p)."""
    Q, Hc, Hn = operators(N, order, blk)
    x, c = positions(N, layout)
    x, c = x / x[-1], c / x[-1]  # unit interval keeps the monomials O(1)
    L = positions(N, layout)[0][-1]
    Hc, Hn = Hc / L, Hn / L
    B = np.zeros((N + 2, N + 1))
    B[0, 0], B[-1, -1] = -1, 1
    Dc = Q / Hc[:, None]
    Dn = (B - Q).T / Hn[:, None]
    p = order // 2
    m, n = blk[0].shape
    wall = interior = 0.0
    for d in range(order + 1):
        rc = np.abs(Dc @ x ** d - d * c ** max(d - 1, 0) * (d > 0))
        rn = np.abs(Dn @ c ** d - d * x ** max(d - 1, 0) * (d > 0))
        if d <= p:
            wall = max(wall, rc.max(), rn.max())
        if d <= order:
            interior = max(interior, rc[m + p:N + 2 - m - p].max(), rn[n + p:N + 1 - n - p].max())
    return wall, interior


def stiffness(N, order, blk):
    """Spectral radius of the 0-form Laplacian Hn^-1 d^T A d in wall units (N = None: periodic interior)."""
    if N is None:  # symbol of the staggered second difference at the highest wave number
        st = STENCIL[order]
        return float(np.sum(np.abs(st))) ** 2
    Hn, A, _ = factors(N, order, blk)
    d = np.diff(np.eye(N + 1), axis=0)
    K = d.T @ A @ d
    s = 1 / np.sqrt(Hn)
    return float(np.linalg.eigvalsh(s[:, None] * K * s[None, :]).max())


def poisson_1d(N, order, layout, blk, bc):
    """Relative max error of -u'' = f on [0, 1], u = sin(pi x + 0.5)."""
    Q, Hc, Hn = operators(N, order, blk)
    x = positions(N, layout)[0]
    L = x[-1]
    x, Hc, Hn = x / L, Hc / L, Hn / L
    u = np.sin(np.pi * x + 0.5)
    K = Q.T @ (Q / Hc[:, None])
    f = np.pi ** 2 * u
    if bc == "dirichlet":
        Ii = np.arange(1, N)
        sol = np.linalg.solve(K[np.ix_(Ii, Ii)], Hn[Ii] * f[Ii] - K[np.ix_(Ii, [0, N])] @ u[[0, N]])
        return np.abs(sol - u[Ii]).max() / np.abs(u).max()
    g = np.zeros(N + 1)
    g[0], g[N] = -np.pi * np.cos(0.5), np.pi * np.cos(np.pi + 0.5)
    M = np.block([[K, np.ones((N + 1, 1))], [np.ones((1, N + 1)), np.zeros((1, 1))]])
    sol = np.linalg.solve(M, np.concatenate([Hn * f + g, [u.sum()]]))[:-1]
    return np.abs(sol - u).max() / np.abs(u).max()


def report(margin, alpha):
    np.set_printoptions(precision=6, suppress=True, linewidth=150)
    for layout in LAYOUTS:
        for order in ORDERS:
            t = tables(order, layout, margin, alpha)
            Qb, hc, hn, info = t["block"]
            print(f"{layout}, order {order}/{order // 2}: block {info['m']} points x {info['n']} vertices, "
                  f"{info['free']} free parameters" + (f", largest smallest weight {info['max_min']:.4f}, "
                                                       f"floor {info['floor']:.4f}" if info["free"] else ""))
            print("  Hc (wall point first): ", hc)
            print("  Hn (wall vertex first):", hn)
            if info["free"] == 0:
                _, hce, hne = info["exact"]
                print("  exact: Hc", " ".join(map(str, hce)), "| Hn", " ".join(map(str, hne)))
            print(f"  edge factor: radius {t['interior_radius']} (interior), {t['radius']} (wall rows), "
                  f"{len(t['edge'])} wall rows; vertex factor: "
                  f"{len(t['vertex'])} wall entries; min_cells {t['min_cells']}")
            N = t["min_cells"]
            Hn, A, _ = factors(N, order, t["block"])
            ev = np.linalg.eigvalsh(A)
            print(f"  at min_cells: A asymmetry {np.abs(A - A.T).max():.0e}, eigenvalues of A in "
                  f"[{ev.min():.3f}, {ev.max():.3f}], smallest weight {min(hc.min(), hn.min()):.4f}")
            print(f"  stiffness: spectral radius of Hn^-1 d^T A d times h^2 = {stiffness(64, order, t['block']):.2f} "
                  f"(periodic interior stencil: {stiffness(None, order, None):.2f})")
            w, i = accuracy(64, order, layout, t["block"])
            print(f"  accuracy residuals (N = 64): wall rows, degree <= {order // 2}: {w:.0e}; "
                  f"interior rows, degree <= {order}: {i:.0e}")
            for bc in ("dirichlet", "neumann"):
                E = np.array([poisson_1d(N, order, layout, t["block"], bc) for N in (32, 64, 128, 256)])
                print(f"  1D Poisson {bc:9s}: N=256 {E[-1]:.1e}, rates {np.round(np.log2(E[:-1] / E[1:]), 2)}")
            print()


def cpp_number(v):
    if isinstance(v, Fraction) and v.denominator < 10 ** 9:
        return f"{v.numerator}.0 / {v.denominator}.0" if v.denominator > 1 else f"{v.numerator}.0"
    return f"{float(v):.17g}"


def cpp(margin, alpha):
    """The C++ header with the tables (wall units)."""
    print(f"// Generated by tools/generate_sbp_star.py --cpp --margin {margin:g} --alpha {alpha:g}; do not edit by hand.")
    print("// Internal: the one-dimensional factors of the SBP variant of the high-order")
    print("// Hodge star, in wall units (h = 1). Edge factor A = S^T Hc S: low-wall rows at")
    print("// offsets -R..R and the interior row; vertex factor Hn: low-wall entries, 1 in")
    print("// the interior. The high wall mirrors them. Scale A by 1/h and Hn by h.")
    print("#pragma once")
    print()
    print('#include "declib/core/types.hpp"')
    print('#include "declib/stag/axis_grid.hpp"')
    print()
    print("namespace declib::detail {")
    print()
    print("struct SbpTable {")
    print("    const Scalar* edge = nullptr;     ///< edge_rows x (2 radius + 1), row-major")
    print("    const Scalar* interior = nullptr; ///< 2 radius + 1")
    print("    const Scalar* vertex = nullptr;   ///< vertex_rows")
    print("    int edge_rows = 0;")
    print("    int vertex_rows = 0;")
    print("    int radius = 0;")
    print("    int min_cells = 0; ///< smallest number of cells of a bounded axis")
    print("};")
    print()
    print("namespace sbp_tables {")
    meta = {}
    for layout in LAYOUTS:
        for order in ORDERS:
            t = tables(order, layout, margin, alpha)
            name = f"{layout}_{order}"
            src = t["exact"]  # fractions; exact rationals where the block is unique
            E = src["edge"]
            print(f"inline constexpr Scalar {name}_edge[{E.shape[0]}][{E.shape[1]}] = {{")
            for row in E:
                print("    {" + ", ".join(cpp_number(v) for v in row) + "},")
            print("};")
            print(f"inline constexpr Scalar {name}_interior[{len(src['interior'])}] = {{"
                  + ", ".join(cpp_number(v) for v in src["interior"]) + "};")
            print(f"inline constexpr Scalar {name}_vertex[{len(src['vertex'])}] = {{"
                  + ", ".join(cpp_number(v) for v in src["vertex"]) + "};")
            meta[(layout, order)] = (name, E.shape[0], len(t["vertex"]), t["radius"], t["min_cells"])
    print("} // namespace sbp_tables")
    print()
    print("// The tables of a bounded UniformPrimal or UniformDual axis at order 4 or 6;")
    print("// empty for any other layout or order.")
    print("inline SbpTable sbp_table(stag::AxisLayout layout, int order)")
    print("{")
    print("    using namespace sbp_tables;")
    for layout in LAYOUTS:
        for order in ORDERS:
            name, er, vr, R, nmin = meta[(layout, order)]
            print(f"    if (layout == stag::AxisLayout::{ENUM[layout]} && order == {order})")
            print(f"        return {{&{name}_edge[0][0], {name}_interior, {name}_vertex, {er}, {vr}, {R}, {nmin}}};")
    print("    return {};")
    print("}")
    print()
    print("} // namespace declib::detail")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpp", action="store_true", help="print the C++ tables")
    ap.add_argument("--margin", type=float, default=MARGIN,
                    help="order-6 rule: floor of the norm weights, as a fraction of the largest smallest weight")
    ap.add_argument("--alpha", type=float, default=ALPHA,
                    help="order-6 rule: weight of the Q wall block size against the degree-(p+1) residual")
    args = ap.parse_args()
    if args.cpp:
        cpp(args.margin, args.alpha)
    else:
        report(args.margin, args.alpha)
