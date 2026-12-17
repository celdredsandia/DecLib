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

Block sizes and free parameters are chosen to make the operator as little
stiff as the conditions allow: the stiffness is the spectral radius of the
0-form Laplacian `Hn^-1 d^T A d` times h^2 (RHO_N cells), which bounds
explicit time steps. The smallest blocks with free parameters already reach
the stiffness of the interior stencil (5.44 at order 4, 6.17 at order 6);
the minimal blocks do not (the unique order-4 blocks give 9.2 and 29.5, the
5 x 7 order-6 block on `UniformDual` 19). So BLOCKS lists 4 x 5 at order 4,
5 x 7 (`UniformPrimal`) and 6 x 9 (`UniformDual`) at order 6, and the rule
for their free parameters is:

1. minimise the stiffness, subject to every wall norm weight >= MIN_WEIGHT
   and the smallest eigenvalue of `A` >= MIN_EIG_A (which bounds the
   condition number of the inverse star's Krylov solve);
2. among blocks with the same floors and a stiffness within RHO_SLACK of
   that minimum, minimise the residual of the degree-(p + 1) conditions.

Both stages use a seeded Nelder-Mead search (NumPy only, deterministic), so
the tables are reproducible. The chosen free values are then made exact
binary fractions and the rest of the block is solved in rational
arithmetic, so every SBP condition holds to round-off. The measurements
behind the choice are in `tools/studies/sbp-norm-star/FINDINGS.md`
(`python3 tools/generate_sbp_star.py --search` prints the stage-1 minimum of
each candidate block).

Tables (wall units; the kernel scales the vertex factor by h and the edge
factor by 1/h): the wall rows of `A` at offsets -R..R, from the wall up to
the last row that differs from the interior stencil, and the wall entries of
`Hn` up to the last one that differs from 1; the other wall mirrors them.
The interior stencil of `A` has radius 2 (order 4) and 4 (order 6), but
its wall rows reach further: R is 3 at order 4, 5 (`UniformPrimal`) and 7
(`UniformDual`) at order 6, and the interior row is padded with zeros. `min_cells` is the smallest N for which the tables
reproduce the operator built from the blocks, with both wall blocks and at
least one interior row.

The collocation star (`plans/TODO-cross-paired-collocation-star.md`, study in
`tools/studies/cross-paired-collocation/`) uses the same blocks and two more
tables per layout and order, which this script also builds:

- the dual factor `S~`, with `Dn = S~ d~` (`d~` the differences along the
  dual edges, the intervals between consecutive points): dual edge
  integrals to vertex values, square and banded. Its cross pairing solves
  with `S~` along the axes a dual cell spans;
- an interpolation pair `Ixc` (vertex values to the points) and `Icx`
  (point values to the vertices) with `Hc Ixc = (Hn Icx)^T`, of interior
  order `order` and wall degree p - 1 (error of order p), for the
  off-diagonal metric terms. The wall block is the least-norm solution of
  the accuracy conditions, on the smallest block for which the
  interpolation has norm 1 from the vertex norm to the point norm
  (interpolation_block());
- the interval and number of terms of a fixed Chebyshev iteration for
  `S~ z = b` (dual_chebyshev()), which converges independently of N;
- the same for `S_int z = b` (interior_chebyshev()), the rows of `S` at the
  interior points, which the collocation star with the metric on the dual
  side solves with (`plans/TODO-dual-collocation-star.md`); the report
  prints it.

`--collocation` prints these with the periodic stencils; it checks that
the wall rows rebuild the operators on every axis length from the minimum
(`UniformDual` order 6 needs 19 cells: at 18 the interpolation wall rows of
the two walls overlap).

Usage:
    python3 tools/generate_sbp_star.py            # report and checks
    python3 tools/generate_sbp_star.py --cpp > src/stag/hodge_sbp_tables.hpp
    python3 tools/generate_sbp_star.py --search     # stiffness of the candidate block sizes
    python3 tools/generate_sbp_star.py --collocation > src/stag/collocation_tables.hpp

Requires NumPy only.
"""
import argparse
from fractions import Fraction

import numpy as np

ORDERS = (4, 6)
LAYOUTS = ("uniform_primal", "uniform_dual")
ENUM = {"uniform_primal": "UniformPrimal", "uniform_dual": "UniformDual"}
# Pam derivative stencils (vertex values to the derivative at the midpoint), wall units.
STENCIL = {4: np.array([1, -27, 27, -1]) / 24, 6: np.array([-9, 125, -2250, 2250, -125, 9]) / 1920}
# Midpoint interpolation stencils (vertex values to the value at the midpoint).
INTERP = {4: np.array([-1, 9, 9, -1]) / 16, 6: np.array([3, -25, 150, 150, -25, 3]) / 256}
# Wall block sizes (points x vertices): the smallest blocks whose stiffness reaches the interior value
# (`--search` prints the candidates).
BLOCKS = {("uniform_primal", 4): (4, 5), ("uniform_dual", 4): (4, 5),
          ("uniform_primal", 6): (5, 7), ("uniform_dual", 6): (6, 9)}
MIN_WEIGHT = 0.05  # floor of every wall norm weight (wall units)
MIN_EIG_A = 0.1  # floor of the smallest eigenvalue of the edge factor (interior stencil: 1)
RHO_SLACK = 0.01  # stage 2 keeps the stiffness within 1% of the stage-1 minimum
RHO_N = 48  # cells of the axis on which the stiffness is measured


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


def minimise(f, x0, step, restarts=12):
    """Nelder-Mead restarted from its own result with a shrinking simplex until it stops improving."""
    x, fx = nelder_mead(f, x0, step)
    for i in range(restarts):
        x2, f2 = nelder_mead(f, x, step / (i + 2))
        if f2 > fx - 1e-9 * max(1.0, abs(fx)):
            break
        x, fx = x2, f2
    return x, fx


def nelder_mead(f, x0, step, iters=6000, tol=1e-11):
    """Minimise f from x0 with the Nelder-Mead simplex (deterministic)."""
    k = len(x0)
    X = [x0] + [x0 + step * np.eye(k)[i] for i in range(k)]
    F = [f(x) for x in X]
    for it in range(iters):
        o = np.argsort(F)
        X, F = [X[i] for i in o], [F[i] for i in o]
        if it > 50 and abs(F[-1] - F[0]) < tol * max(1.0, abs(F[0])):
            break
        c = np.mean(X[:-1], axis=0)
        xr = c + (c - X[-1])
        fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - X[-1])
            fe = f(xe)
            X[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            X[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (X[-1] - c)
            fc = f(xc)
            if fc < F[-1]:
                X[-1], F[-1] = xc, fc
            else:
                X = [X[0]] + [X[0] + 0.5 * (x - X[0]) for x in X[1:]]
                F = [F[0]] + [f(x) for x in X[1:]]
    i = int(np.argmin(F))
    return X[i], F[i]


def _unpack(z, m, n):
    nq = m * n
    return z[:nq].reshape(m, n), z[nq:nq + m], z[nq + m:], {"m": m, "n": n}


def _spectrum(z, m, n, order):
    """(stiffness, smallest eigenvalue of A) of a float block, on RHO_N cells."""
    Hn, A, _ = factors(RHO_N, order, _unpack(z, m, n))
    d = np.diff(np.eye(RHO_N + 1), axis=0)
    s = 1 / np.sqrt(Hn)
    K = s[:, None] * (d.T @ A @ d) * s[None, :]
    return np.linalg.eigvalsh(K).max(), np.linalg.eigvalsh(A).min()


def select(order, m, n, layout, zp, Nb, seed=0, starts=8):
    """The free parameters of the rule (module docstring): stage 1 minimises the stiffness, stage 2 the
    degree-(p + 1) residual among blocks within RHO_SLACK of that minimum. Returns (t, stiffness)."""
    p = order // 2
    nq = m * n
    k = Nb.shape[1]
    A2, b2 = conditions(order, m, n, layout, [p + 1])

    def constrained(t):
        """(z, penalty, stiffness) with the penalty of the weight and eigenvalue floors."""
        z = zp + Nb @ t
        w = z[nq:].min()
        if w < MIN_WEIGHT:
            return z, 1e6 * (1 + MIN_WEIGHT - w), np.inf
        rho, lam = _spectrum(z, m, n, order)
        if lam < MIN_EIG_A:
            return z, 1e3 * (1 + MIN_EIG_A - lam), rho
        return z, 0.0, rho

    def stage1(t):
        _, pen, rho = constrained(t)
        return pen if pen else rho

    rng = np.random.default_rng(seed)
    t0 = np.linalg.lstsq(Nb, -zp, rcond=None)[0]  # smallest block entries
    best = None
    for s in range(starts):
        x0 = t0 + (rng.normal(size=k) * 0.5 if s else 0.0)
        x, fx = minimise(stage1, x0, 0.2)
        if best is None or fx < best[1]:
            best = (x, fx)
    t1, rho1 = best
    if rho1 >= 1e3:
        raise RuntimeError(f"{layout} order {order}, block {m}x{n}: no block meets the weight and eigenvalue floors")
    cap = (1 + RHO_SLACK) * rho1

    def stage2(t):
        z, pen, rho = constrained(t)
        if pen:
            return pen
        return float(np.sum((A2 @ z - b2) ** 2)) + (1e3 * (rho / cap - 1) if rho > cap else 0.0)

    best = None
    for s in range(starts):
        x0 = t1 + (rng.normal(size=k) * 0.05 if s else 0.0)
        x, fx = minimise(stage2, x0, 0.05)
        if best is None or fx < best[1]:
            best = (x, fx)
    return best[0], constrained(best[0])[2]


def solve_block(order, m, n, layout):
    """The wall block (Q, Hc, Hn, info) of size m points x n vertices, or None if the conditions have no solution."""
    p = order // 2
    A, b = conditions(order, m, n, layout, range(p + 1))
    sol = exact_affine(A, b)
    if sol is None:
        return None
    zp, Nb = sol
    nq = m * n
    info = {"m": m, "n": n, "free": Nb.shape[1]}
    z = zp
    if Nb.shape[1]:
        t, _ = select(order, m, n, layout, zp.astype(float), Nb.astype(float))
        # the chosen free values, as exact binary fractions; the rest follows exactly
        z = zp + Nb @ np.array([Fraction(float(v)) for v in t], dtype=object)
    info["exact"] = (z[:nq].reshape(m, n), z[nq:nq + m], z[nq + m:])
    zf = z.astype(float)
    Qb, hc, hn = zf[:nq].reshape(m, n), zf[nq:nq + m], zf[nq + m:]
    if min(hc.min(), hn.min()) <= 0:
        return None
    return Qb, hc, hn, info


_BLOCKS = {}


def find_block(order, layout):
    """The block of BLOCKS for this layout and order (computed once per run)."""
    key = (layout, order)
    if key not in _BLOCKS:
        blk = solve_block(order, *BLOCKS[key], layout)
        if blk is None:
            raise RuntimeError(f"no SBP block for {layout} order {order}")
        _BLOCKS[key] = blk
    return _BLOCKS[key]


def search(order, layout):
    """Stage 1 of the rule on the candidate blocks: the smallest stiffness each one allows."""
    r = order // 2
    for m in range(r + 1, r + 5):
        for n in range(m, m + r + 2):
            A, b = conditions(order, m, n, layout, range(order // 2 + 1))
            sol = exact_affine(A, b)
            if sol is None:
                continue
            zp, Nb = sol
            if Nb.shape[1] == 0:
                rho, lam = _spectrum(zp.astype(float), m, n, order)
                print(f"  {m}x{n}: unique, stiffness {rho:.3f}, smallest eigenvalue of A {lam:.3f}")
                continue
            try:
                _, rho = select(order, m, n, layout, zp.astype(float), Nb.astype(float), starts=2)
                print(f"  {m}x{n}: {Nb.shape[1]} free, smallest stiffness {rho:.3f}", flush=True)
            except RuntimeError:
                print(f"  {m}x{n}: {Nb.shape[1]} free, floors not met", flush=True)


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


def boundary_operator(N):
    """B = diag(-1, 0, ..., 0, 1) on the points x vertices."""
    B = np.zeros((N + 2, N + 1))
    B[0, 0], B[-1, -1] = -1, 1
    return B


def dual_factor(N, order, blk):
    """S~ (N + 1 x N + 1, wall units): dual edge integrals to vertex values.

    The dual edges are the N + 1 intervals between consecutive points. `Dn`
    annihilates constants, so `Dn = S~ d~` with `d~` the exact differences
    along the dual edges, as `Dc = S d` in factors(). `S~` is square: the
    cross pairing of the collocation star (`HodgeScheme::Collocation`)
    solves with it along the axes a dual cell spans."""
    Q, Hc, Hn = operators(N, order, blk)
    Dn = (boundary_operator(N) - Q).T / Hn[:, None]
    tail = np.cumsum(Dn[:, ::-1], axis=1)[:, ::-1][:, 1:]  # sum over k > i
    head = -np.cumsum(Dn, axis=1)[:, :N + 1]               # minus the sum over k <= i
    return np.where((np.arange(N + 1) < (N + 1) / 2)[:, None], tail, head)


def interior_E(N, order):
    """The midpoint interpolation on the points x vertices, interior rows only."""
    st = INTERP[order]
    r = len(st) // 2
    E = np.zeros((N + 2, N + 1))
    for k in range(1, N + 1):  # point c_k sits between vertices k - 1 and k
        for a, w in enumerate(st):
            j = k - r + a
            if 0 <= j <= N:
                E[k, j] = w
    return E


def interpolation_conditions(order, layout, blk, m, n, degrees, N=40):
    """Linear conditions on the m x n wall block of E = Hc Ixc (row-major) for the given degrees.

    `Ixc` takes vertex values to the points and `Icx = Hn^-1 E^T` point
    values to the vertices, so Hc Ixc = (Hn Icx)^T: the pair is adjoint in
    the two norms (an SBP-preserving interpolation, as in O'Reilly and
    Petersson, arXiv:1907.01105), which keeps the metric stencil of the
    collocation star symmetric. Both must reproduce the monomials of the
    given degrees in the wall rows."""
    _, Hc, Hn = operators(N, order, blk)
    E0 = interior_E(N, order)
    x, c = positions(N, layout)
    top = N // 2  # interior rows beyond this do not reach the block's columns
    rows, rhs = [], []
    for d in degrees:
        for k in range(m):  # (E x^d)_k = Hc_k c_k^d
            a = np.zeros(m * n)
            a[k * n:(k + 1) * n] = x[:n] ** d
            rows.append(a)
            rhs.append(Hc[k] * c[k] ** d)
        for j in range(n):  # (E^T c^d)_j = Hn_j x_j^d
            a = np.zeros(m * n)
            a[[k * n + j for k in range(m)]] = c[:m] ** d
            rows.append(a)
            rhs.append(Hn[j] * x[j] ** d - float(E0[m:top, j] @ c[m:top] ** d))
    return np.array(rows), np.array(rhs)


def interpolation_norm(N, order, blk, Eb):
    """The norm of Ixc from the vertex norm to the point norm, |Hc^1/2 Ixc Hn^-1/2|_2 (1 for the interior stencil)."""
    _, Hc, Hn = operators(N, order, blk)
    E = embed_E(N, order, Eb)
    return float(np.linalg.norm(E / np.sqrt(Hc)[:, None] / np.sqrt(Hn)[None, :], 2))


def embed_E(N, order, Eb):
    """E = Hc Ixc on N cells from its wall block (mirrored at the high wall)."""
    m, n = Eb.shape
    E = interior_E(N, order)
    E[:m, :] = 0
    E[:m, :n] = Eb
    E[N + 2 - m:, :] = 0
    E[N + 2 - m:, N + 1 - n:] = Eb[::-1, ::-1]
    return E


_INTERP_BLOCKS = {}


def interpolation_block(order, layout):
    """The wall block of E = Hc Ixc and its wall degree: (block, degree, rows and columns added to the SBP block).

    The wall rows of both interpolations reproduce polynomials of degree
    p - 1 (p = order / 2), so their error is of order p, as that of the wall
    rows of S and S~. Degree p has no solution with the norms of the SBP
    blocks: the two norms agree as quadratures only up to degree 2p - 1.

    Among the blocks that meet the conditions, the one with the smallest
    weighted norm sum_kj E_kj^2 / (Hc_k Hn_j) is taken (a linear least-norm
    problem, no search). The block is the SBP block, grown by one row and
    column at a time until the interpolation has norm 1 from the vertex
    norm to the point norm (interpolation_norm(); 1 is the smallest
    possible value, and the value of the interior stencil). With norm 1 the
    cross terms of the metric stencil are bounded next to the walls as they
    are in the interior, which is what keeps the `Averaged` stencil of the
    collocation star positive there."""
    key = (layout, order)
    if key in _INTERP_BLOCKS:
        return _INTERP_BLOCKS[key]
    blk = find_block(order, layout)
    m0, n0 = blk[0].shape
    p = order // 2
    N = 48
    _, Hc, Hn = operators(N, order, blk)
    for grow in range(0, 6):
        m, n = m0 + grow, n0 + grow
        A, b = interpolation_conditions(order, layout, blk, m, n, range(p), N)
        w = np.sqrt(np.outer(Hc[:m], Hn[:n])).ravel()  # z = w y, least |y|
        z = np.linalg.lstsq(A * w[None, :], b, rcond=1e-11)[0] * w
        if np.abs(A @ z - b).max() > 1e-11:
            continue
        Eb = z.reshape(m, n)
        if interpolation_norm(N, order, blk, Eb) < 1 + 1e-9:
            _INTERP_BLOCKS[key] = (Eb, p - 1, grow)
            return _INTERP_BLOCKS[key]
    raise RuntimeError(f"no interpolation block of norm 1 for {layout} order {order}")


def interpolations(N, order, layout):
    """Ixc (N + 2 x N + 1, vertex values to the points) and Icx (N + 1 x N + 2), with Hc Ixc = (Hn Icx)^T."""
    blk = find_block(order, layout)
    _, Hc, Hn = operators(N, order, blk)
    E = embed_E(N, order, interpolation_block(order, layout)[0])
    return E / Hc[:, None], E.T / Hn[:, None]


def wall_rows(M, shift, N):
    """Wall rows of a banded matrix whose interior row is M[j, j + shift + o]: (rows, interior row, radius).

    The rows from the wall up to the last one that differs from the
    interior stencil, cut after their last nonzero column."""
    mid = M.shape[0] // 2
    nz = np.nonzero(np.abs(M[mid]) > 1e-15)[0]
    R = max((mid + shift) - nz.min(), nz.max() - (mid + shift))
    interior = np.array([M[mid, mid + shift + o] for o in range(-R, R + 1)])
    rows = 0
    for j in range(M.shape[0] // 2 - R - 1):
        ref = np.zeros(M.shape[1])
        for o in range(-R, R + 1):
            if 0 <= j + shift + o < M.shape[1]:
                ref[j + shift + o] = interior[o + R]
        if np.abs(M[j] - ref).max() > 1e-14:
            rows = j + 1
    cols = max(int(np.nonzero(np.abs(M[j]) > 1e-15)[0].max()) + 1 for j in range(rows))
    return M[:rows, :cols].copy(), interior, R


def collocation_tables(order, layout):
    """Wall tables of the collocation star beyond those of tables(): S~ and the two interpolations.

    {dual: wall rows of S~ (row j, columns from the wall), dual_interior: S~[j, j + o], o = -R..R;
     to_points: wall rows of Ixc, to_points_interior: Ixc[k, k + o]; to_vertices: wall rows of Icx,
     to_vertices_interior: Icx[j, j + o] (both interior rows padded to o = -R..R);
     degree: wall degree of the interpolations; norm: interpolation_norm(); grow: rows and columns added
     to the SBP block; min_cells: smallest N on which the two wall blocks do not meet}."""
    blk = find_block(order, layout)
    N = 48
    St = dual_factor(N, order, blk)
    Ixc, Icx = interpolations(N, order, layout)
    Eb, degree, grow = interpolation_block(order, layout)
    out = {"degree": degree, "grow": grow, "norm": interpolation_norm(N, order, blk, Eb)}
    out["dual"], out["dual_interior"], out["dual_radius"] = wall_rows(St, 0, N)
    out["to_points"], out["to_points_interior"], out["to_points_radius"] = wall_rows(Ixc, 0, N)
    out["to_vertices"], out["to_vertices_interior"], out["to_vertices_radius"] = wall_rows(Icx, 0, N)
    # The wall rows of the two walls must not overlap: S~ and to_vertices have N + 1 rows,
    # to_points N + 2.
    fit = max(2 * out["dual"].shape[0] - 1, 2 * out["to_vertices"].shape[0] - 1, 2 * out["to_points"].shape[0] - 2)
    out["min_cells"] = max(collocation_min_cells(order, layout), fit)
    return out


def collocation_min_cells(order, layout):
    """Smallest N from which the collocation operators keep their accuracy (collocation_tables() also
    requires that the wall rows of the two walls do not overlap)."""
    blk = find_block(order, layout)
    p = order // 2
    start = tables(order, layout)["min_cells"]

    def good(N):
        Ixc, Icx = interpolations(N, order, layout)
        x, c = positions(N, layout)
        x, c = x / x[-1], c / x[-1]
        if any(np.abs(Ixc @ x ** d - c ** d).max() > 1e-11 or np.abs(Icx @ c ** d - x ** d).max() > 1e-11
               for d in range(p)):
            return False
        Q, Hc, Hn = operators(N, order, blk)
        Dn = (boundary_operator(N) - Q).T / Hn[:, None]
        dt = np.diff(np.eye(N + 2), axis=0)
        return np.abs(dual_factor(N, order, blk) @ dt - Dn).max() < 1e-12

    for N in range(start, 200):
        if all(good(M) for M in range(N, N + 4)):
            return N
    raise RuntimeError("no minimum axis length found")


def tables(order, layout):
    """Wall tables {edge: rows x (2R + 1), vertex: entries, interior: 2R + 1, min_cells, radius, block}."""
    blk = find_block(order, layout)
    exact = True
    N = 40
    Hn, A, S = factors(N, order, blk, exact)
    _, Hc, _ = operators(N, order, blk, exact)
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
    # The map S from edge integrals to point values (points: low wall, the N
    # cell centres, high wall): wall rows over the first edges, and the
    # interior row S[j, j - 1 + o], o = -Rs..Rs. The high wall mirrors it,
    # S[N + 1 - j, N - 1 - i] = S[j, i]. Hc: the point norm, wall entries.
    nzs = nonzero(S[mid])
    Rs = max((mid - 1) - nzs.min(), nzs.max() - (mid - 1))
    s_interior = np.array([S[mid, mid - 1 + o] for o in range(-Rs, Rs + 1)], dtype=S.dtype)
    s_rows = 0
    for j in range(N // 2):
        ref = np.zeros(N, dtype=S.dtype)
        if j >= 1:
            for o in range(-Rs, Rs + 1):
                if 0 <= j - 1 + o < N:
                    ref[j - 1 + o] = s_interior[o + Rs]
        if np.abs((S[j] - ref).astype(float)).max() > 1e-15 or (exact and any(v != 0 for v in S[j] - ref)):
            s_rows = j + 1
    s_cols = max(int(nonzero(S[j]).max()) + 1 for j in range(s_rows))
    s_edge = np.array([[S[j, i] for i in range(s_cols)] for j in range(s_rows)], dtype=S.dtype)
    hrows = int(np.nonzero(np.abs((Hc[:N // 2] - 1).astype(float)) > 1e-15)[0].max()) + 1
    out = {"edge": edge.astype(float), "vertex": Hn[:vrows].astype(float), "interior": interior.astype(float),
           "radius": R, "interior_radius": Ri, "block": blk, "exact": None,
           "smap": s_edge.astype(float), "smap_interior": s_interior.astype(float), "smap_radius": Rs,
           "hc": Hc[:hrows].astype(float)}
    if exact:
        out["exact"] = {"edge": edge, "vertex": Hn[:vrows].copy(), "interior": interior, "smap": s_edge,
                        "smap_interior": s_interior, "hc": Hc[:hrows].copy()}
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


def report():
    np.set_printoptions(precision=6, suppress=True, linewidth=150)
    for layout in LAYOUTS:
        for order in ORDERS:
            t = tables(order, layout)
            Qb, hc, hn, info = t["block"]
            print(f"{layout}, order {order}/{order // 2}: block {info['m']} points x {info['n']} vertices, "
                  f"{info['free']} free parameters")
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
            ct = collocation_tables(order, layout)
            St = dual_factor(48, order, t["block"])
            print(f"  collocation star: dual factor S~ {ct['dual'].shape[0]} wall rows x {ct['dual'].shape[1]} columns, "
                  f"condition number {np.linalg.cond(St):.2f}")
            print(f"    interpolations: wall degree {ct['degree']}, norm {ct['norm']:.6f}, block grown by {ct['grow']}; "
                  f"to points {ct['to_points'].shape[0]} x {ct['to_points'].shape[1]}, "
                  f"to vertices {ct['to_vertices'].shape[0]} x {ct['to_vertices'].shape[1]}; min_cells {ct['min_cells']}")
            lo, hi, m, imag = interior_chebyshev(order, layout)
            Si = factors(48, order, t["block"])[2][1:-1]
            print(f"  dual-side collocation star: interior rows S_int, condition number {np.linalg.cond(Si):.2f}; "
                  f"Chebyshev interval [{lo}, {hi}] (imaginary parts up to {imag:.3f}), {m} terms")
            print()


def cpp_number(v):
    if isinstance(v, Fraction) and v.denominator < 10 ** 9:
        return f"{v.numerator}.0 / {v.denominator}.0" if v.denominator > 1 else f"{v.numerator}.0"
    return f"{float(v):.17g}"


def cpp():
    """The C++ header with the tables (wall units)."""
    print("// Generated by tools/generate_sbp_star.py --cpp; do not edit by hand.")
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
    print("    // The map S from edge integrals to point values (points: low wall, cell")
    print("    // centres, high wall) and the point norm Hc, for the point reduction S^T Hc.")
    print("    const Scalar* smap = nullptr;          ///< smap_rows x smap_cols, row-major: S[j][i] for the wall points")
    print("    const Scalar* smap_interior = nullptr; ///< 2 smap_radius + 1: S[j][j - 1 + o]")
    print("    const Scalar* hc = nullptr;            ///< hc_rows wall entries of Hc (1 in the interior)")
    print("    int smap_rows = 0;")
    print("    int smap_cols = 0;")
    print("    int smap_radius = 0;")
    print("    int hc_rows = 0;")
    print("};")
    print()
    print("namespace sbp_tables {")
    meta = {}
    for layout in LAYOUTS:
        for order in ORDERS:
            t = tables(order, layout)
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
            Sm = src["smap"]
            print(f"inline constexpr Scalar {name}_smap[{Sm.shape[0]}][{Sm.shape[1]}] = {{")
            for row in Sm:
                print("    {" + ", ".join(cpp_number(v) for v in row) + "},")
            print("};")
            print(f"inline constexpr Scalar {name}_smap_interior[{len(src['smap_interior'])}] = {{"
                  + ", ".join(cpp_number(v) for v in src["smap_interior"]) + "};")
            print(f"inline constexpr Scalar {name}_hc[{len(src['hc'])}] = {{"
                  + ", ".join(cpp_number(v) for v in src["hc"]) + "};")
            meta[(layout, order)] = (name, E.shape[0], len(t["vertex"]), t["radius"], t["min_cells"], Sm.shape[0],
                                     Sm.shape[1], t["smap_radius"], len(t["hc"]))
    print("} // namespace sbp_tables")
    print()
    print("// The tables of a bounded UniformPrimal or UniformDual axis at order 4 or 6;")
    print("// empty for any other layout or order.")
    print("inline SbpTable sbp_table(stag::AxisLayout layout, int order)")
    print("{")
    print("    using namespace sbp_tables;")
    for layout in LAYOUTS:
        for order in ORDERS:
            name, er, vr, R, nmin, sr, sc, rs, hr = meta[(layout, order)]
            print(f"    if (layout == stag::AxisLayout::{ENUM[layout]} && order == {order})")
            print(f"        return {{&{name}_edge[0][0], {name}_interior, {name}_vertex, {er}, {vr}, {R}, {nmin},")
            print(f"                &{name}_smap[0][0], {name}_smap_interior, {name}_hc, {sr}, {sc}, {rs}, {hr}}};")
    print("    return {};")
    print("}")
    print()
    print("} // namespace declib::detail")


def deconvolution(order):
    """The interior row of S (edge integrals to point values, wall units): the deconvolution D."""
    return {4: np.array([-1, 26, -1]) / 24, 6: np.array([9, -116, 2134, -116, 9]) / 1920}[order]


def chebyshev(order, tol=1e-16):
    """Interval [lo, hi] of the symbol of the deconvolution D on a periodic axis and the number of
    terms of the Chebyshev iteration for D^-1 whose residual polynomial, 1 / T_m((hi + lo) / (hi - lo)),
    is below tol on that interval."""
    w = deconvolution(order)
    R = len(w) // 2
    th = np.linspace(0, np.pi, 2001)
    sym = sum(w[R + o] * np.cos(o * th) for o in range(-R, R + 1))
    lo, hi = float(sym.min()), float(sym.max())
    mu = (hi + lo) / (hi - lo)
    m = 1
    while 1 / np.cosh(m * np.arccosh(mu)) > tol:
        m += 1
    return lo, hi, m


def chebyshev_inverse(M, lo, hi, m):
    """The fixed Chebyshev iteration of m terms for M z = b on [lo, hi], from z = 0, as a matrix."""
    th, de = (hi + lo) / 2, (hi - lo) / 2
    n = M.shape[0]
    X, R = np.zeros((n, n)), np.eye(n)
    sig = th / de
    rho = 1 / sig
    D = R / th
    for i in range(m):
        X = X + D
        if i + 1 == m:
            break
        R = R - M @ D
        rn = 1 / (2 * sig - rho)
        D = rn * rho * D + 2 * rn / de * R
        rho = rn
    return X


_DUAL_CHEBYSHEV = {}


def dual_chebyshev(order, layout, tol=1e-14, widen=0.01, margin=2):
    """Interval and number of terms of the fixed Chebyshev iteration for S~ z = b on a bounded axis.

    The interval holds the real parts of the eigenvalues of S~ on every
    axis length from collocation_min_cells() to 30 cells more and on 64,
    100, 160 and 240 cells, widened by 1% on each side; the number of terms
    is the smallest for which |I - S~ q(S~)|_inf < tol on all of them, plus
    two. The eigenvalues are real or nearly so (largest imaginary part 0.13,
    `UniformDual` order 6), and the iteration converges independently of N."""
    key = (layout, order)
    if key in _DUAL_CHEBYSHEV:
        return _DUAL_CHEBYSHEV[key]
    blk = find_block(order, layout)
    mc = collocation_min_cells(order, layout)
    Ns = list(range(mc, mc + 30)) + [64, 100, 160, 240]
    mats = [dual_factor(N, order, blk) for N in Ns]
    lo = min(np.linalg.eigvals(M).real.min() for M in mats)
    hi = max(np.linalg.eigvals(M).real.max() for M in mats)
    lo, hi = lo - widen * (hi - lo), hi + widen * (hi - lo)
    lo, hi = (float(Fraction(v).limit_denominator(10 ** 4)) for v in (lo, hi))
    for m in range(4, 200):
        if all(np.abs(np.eye(M.shape[0]) - M @ chebyshev_inverse(M, lo, hi, m)).sum(1).max() < tol for M in mats):
            _DUAL_CHEBYSHEV[key] = (lo, hi, m + margin)
            return _DUAL_CHEBYSHEV[key]
    raise RuntimeError(f"no Chebyshev iteration for S~ on {layout} order {order}")


_INTERIOR_CHEBYSHEV = {}


def interior_chebyshev(order, layout, tol=1e-14, widen=0.01, margin=2):
    """Interval and number of terms of the fixed Chebyshev iteration for S_int z = b, with S_int the
    rows of S at the N interior points (square, banded): the pairing solve of the collocation star
    with the metric on the dual side (plans/TODO-dual-collocation-star.md), along the axes the primal
    cell spans. Built as dual_chebyshev() for S~; returns (lo, hi, terms, largest imaginary part)."""
    key = (layout, order)
    if key in _INTERIOR_CHEBYSHEV:
        return _INTERIOR_CHEBYSHEV[key]
    blk = find_block(order, layout)
    mc = collocation_min_cells(order, layout)
    Ns = list(range(mc, mc + 30)) + [64, 100, 160, 240]
    mats = [factors(N, order, blk)[2][1:-1] for N in Ns]
    eig = [np.linalg.eigvals(M) for M in mats]
    lo = min(e.real.min() for e in eig)
    hi = max(e.real.max() for e in eig)
    imag = max(np.abs(e.imag).max() for e in eig)
    lo, hi = lo - widen * (hi - lo), hi + widen * (hi - lo)
    lo, hi = (float(Fraction(v).limit_denominator(10 ** 4)) for v in (lo, hi))
    for m in range(4, 200):
        if all(np.abs(np.eye(M.shape[0]) - M @ chebyshev_inverse(M, lo, hi, m)).sum(1).max() < tol for M in mats):
            _INTERIOR_CHEBYSHEV[key] = (lo, hi, m + margin, imag)
            return _INTERIOR_CHEBYSHEV[key]
    raise RuntimeError(f"no Chebyshev iteration for S_int on {layout} order {order}")


def from_wall_rows(rows, interior, R, nr, nc, shift=0):
    """The nr x nc banded matrix from its low-wall rows (mirrored at the high wall) and interior row M[j, j + shift + o]."""
    M = np.zeros((nr, nc))
    for j in range(nr):
        for o in range(-R, R + 1):
            if 0 <= j + shift + o < nc:
                M[j, j + shift + o] = interior[o + R]
    m, w = rows.shape
    M[:m, :] = 0
    M[:m, :w] = rows
    M[nr - m:, :] = 0
    M[nr - m:, nc - w:] = rows[::-1, ::-1]
    return M


def check_collocation_walls(order, layout):
    """The wall tables rebuild S~, Ixc and Icx on every axis length from the minimum to 40 cells more."""
    t = collocation_tables(order, layout)
    blk = find_block(order, layout)
    for N in range(t["min_cells"], t["min_cells"] + 40):
        Ixc, Icx = interpolations(N, order, layout)
        for key, full in (("dual", dual_factor(N, order, blk)), ("to_points", Ixc), ("to_vertices", Icx)):
            M = from_wall_rows(t[key], t[key + "_interior"], t[key + "_radius"], *full.shape)
            err = np.abs(M - full).max()
            if err > 1e-13:
                raise RuntimeError(f"{layout} order {order}: the {key} tables miss the operator on {N} cells ({err:.1e})")


def cpp_collocation():
    """The C++ header `src/stag/collocation_tables.hpp`: the one-dimensional stencils of the
    cross-paired collocation star on a periodic axis and its wall tables on a bounded one."""
    P = print
    P("// Generated by tools/generate_sbp_star.py --collocation; do not edit by hand.")
    P("// Internal: the one-dimensional operators of the collocation Hodge star, in wall")
    P("// units (h = 1).")
    P("//")
    P("// Periodic axis: the deconvolution D (edge integrals to the value at the cell")
    P("// centre, times h; cell integrals of the dual grid to the value at the vertex),")
    P("// the midpoint interpolation between vertices and cell centres, and the")
    P("// Chebyshev iteration that applies D^-1 (the interval of the symbol of D and")
    P("// the number of terms that reach round-off).")
    P("//")
    P("// Bounded axis (UniformPrimal or UniformDual): the map S from edge integrals to")
    P("// point values and the norms Hc and Hn are those of the Sbp tables")
    P("// (hodge_sbp_tables.hpp); these tables add the dual factor S~ (dual edge")
    P("// integrals to vertex values, row = vertex), the interpolations between")
    P("// vertices and points (to_points: row = point, the low wall, the cell centres,")
    P("// the high wall; to_vertices: row = vertex), with Hc to_points = (Hn")
    P("// to_vertices)^T, and the Chebyshev iterations for S~ and for S_int (the rows of")
    P("// S at the cell centres, square; the star with the metric on the dual side). Wall rows hold the low")
    P("// wall (columns from the wall); the high wall mirrors them, M[R - 1 - j][C - 1 - i]")
    P("// = M[j][i] on an R x C matrix. Interior rows hold M[j][j + o] at o = -radius..radius.")
    P("#pragma once")
    P()
    P('#include "declib/core/types.hpp"')
    P('#include "declib/stag/axis_grid.hpp"')
    P()
    P("namespace declib::detail {")
    P()
    P("struct CollocationStencils {")
    P("    const Scalar* deconvolution = nullptr; ///< 2 radius + 1 weights at offsets -radius..radius")
    P("    int radius = 0;")
    P("    const Scalar* interpolation = nullptr; ///< 2 reach weights at half offsets -(reach - 1/2)..(reach - 1/2)")
    P("    int reach = 0;")
    P("    Real symbol_min = 1; ///< smallest value of the symbol of the deconvolution")
    P("    Real symbol_max = 1; ///< largest value")
    P("    int chebyshev_terms = 0; ///< terms of the Chebyshev iteration for the inverse")
    P("};")
    P()
    P("// One banded wall operator: its low-wall rows and its interior row.")
    P("struct CollocationBand {")
    P("    const Scalar* wall = nullptr; ///< rows x cols, row-major")
    P("    int rows = 0;")
    P("    int cols = 0;")
    P("    const Scalar* interior = nullptr; ///< 2 radius + 1")
    P("    int radius = 0;")
    P("};")
    P()
    P("struct CollocationWalls {")
    P("    CollocationBand dual;        ///< S~, (N + 1) x (N + 1)")
    P("    CollocationBand to_points;   ///< vertex values to the points, (N + 2) x (N + 1)")
    P("    CollocationBand to_vertices; ///< point values to the vertices, (N + 1) x (N + 2)")
    P("    Real dual_min = 1;           ///< interval of the Chebyshev iteration for S~")
    P("    Real dual_max = 1;")
    P("    int dual_terms = 0;          ///< its number of terms")
    P("    int min_cells = 0;           ///< smallest number of cells of a bounded axis")
    P("    Real interior_min = 1;       ///< interval of the Chebyshev iteration for S_int, the rows of S at")
    P("    Real interior_max = 1;       ///< the N cell centres (the dual-side star solves with it)")
    P("    int interior_terms = 0;      ///< its number of terms")
    P("};")
    P()
    P("namespace collocation_tables {")
    meta = {}
    for order in ORDERS:
        D = deconvolution(order)
        I = INTERP[order]
        lo, hi, m = chebyshev(order)
        P(f"inline constexpr Scalar deconvolution_{order}[{len(D)}] = {{"
          + ", ".join(cpp_number(to_fraction(v, 10 ** 5)) for v in D) + "};")
        P(f"inline constexpr Scalar interpolation_{order}[{len(I)}] = {{"
          + ", ".join(cpp_number(to_fraction(v, 10 ** 5)) for v in I) + "};")
        meta[order] = (len(D) // 2, len(I) // 2, lo, hi, m)
    walls = {}
    for layout in LAYOUTS:
        for order in ORDERS:
            check_collocation_walls(order, layout)
            t = collocation_tables(order, layout)
            name = f"{layout}_{order}"
            for key in ("dual", "to_points", "to_vertices"):
                M = t[key]
                P(f"inline constexpr Scalar {name}_{key}[{M.shape[0]}][{M.shape[1]}] = {{")
                for r in M:
                    P("    {" + ", ".join(f"{float(v):.17g}" for v in r) + "},")
                P("};")
                I = t[key + "_interior"]
                P(f"inline constexpr Scalar {name}_{key}_interior[{len(I)}] = {{"
                  + ", ".join(cpp_number(to_fraction(v, 10 ** 5)) for v in I) + "};")
            walls[(layout, order)] = (t, dual_chebyshev(order, layout), interior_chebyshev(order, layout)[:3])
    P("} // namespace collocation_tables")
    P()
    P("// The stencils of order 4 or 6 on a periodic axis; empty for any other order.")
    P("inline CollocationStencils collocation_stencils(int order)")
    P("{")
    P("    using namespace collocation_tables;")
    for order in ORDERS:
        R, r, lo, hi, m = meta[order]
        lo_s, hi_s = cpp_number(to_fraction(lo, 10 ** 5)), cpp_number(to_fraction(hi, 10 ** 5))
        P(f"    if (order == {order})")
        P(f"        return {{deconvolution_{order}, {R}, interpolation_{order}, {r}, {lo_s}, {hi_s}, {m}}};")
    P("    return {};")
    P("}")
    P()
    P("// The wall tables of a bounded UniformPrimal or UniformDual axis at order 4 or 6;")
    P("// empty for any other layout or order.")
    P("inline CollocationWalls collocation_walls(stag::AxisLayout layout, int order)")
    P("{")
    P("    using namespace collocation_tables;")
    for layout in LAYOUTS:
        for order in ORDERS:
            t, (lo, hi, m), (ilo, ihi, im) = walls[(layout, order)]
            name = f"{layout}_{order}"
            bands = []
            for key in ("dual", "to_points", "to_vertices"):
                M = t[key]
                bands.append(f"{{&{name}_{key}[0][0], {M.shape[0]}, {M.shape[1]}, {name}_{key}_interior, "
                             f"{t[key + '_radius']}}}")
            P(f"    if (layout == stag::AxisLayout::{ENUM[layout]} && order == {order})")
            P(f"        return {{{bands[0]},")
            P(f"                {bands[1]},")
            P(f"                {bands[2]},")
            P(f"                {cpp_number(Fraction(lo).limit_denominator(10 ** 4))}, {cpp_number(Fraction(hi).limit_denominator(10 ** 4))}, {m}, "
              f"{t['min_cells']}, {cpp_number(Fraction(ilo).limit_denominator(10 ** 4))}, "
              f"{cpp_number(Fraction(ihi).limit_denominator(10 ** 4))}, {im}}};")
    P("    return {};")
    P("}")
    P()
    P("} // namespace declib::detail")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpp", action="store_true", help="print the C++ tables")
    ap.add_argument("--search", action="store_true", help="smallest stiffness of each candidate block size")
    ap.add_argument("--collocation", action="store_true",
                    help="print src/stag/collocation_tables.hpp (the collocation star)")
    args = ap.parse_args()
    if args.cpp:
        cpp()
    elif args.collocation:
        cpp_collocation()
    elif args.search:
        for layout in LAYOUTS:
            for order in ORDERS:
                print(f"{layout}, order {order}/{order // 2} (interior stiffness {stiffness(None, order, None):.3f})")
                search(order, layout)
    else:
        report()
