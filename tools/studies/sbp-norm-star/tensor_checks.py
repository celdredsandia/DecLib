"""Tensor-product checks of the SBP star tables in 2D and 3D, and the choice of the order-6 margin.

Uses the factors of `tools/generate_sbp_star.py` on [0, 1]^n (NumPy only). Primal-hosted problems, so data
are de Rham maps and results are compared with de Rham maps (relative max error):

- 0-form Poisson -Lap u = f with Dirichlet, Neumann and mixed data (Dirichlet on the x walls, Neumann on
  the others), solved exactly by fast diagonalisation per axis. The Neumann data are the boundary star of
  the primal boundary reduction: the flux weighted by the vertex factors of the axes in the wall.
- Hodge Laplacian of 1-forms (d delta + delta d) u = f in the weak form
  star_1 d0 star_0^-1 d0^T star_1 u + d1^T star_2 d1 u = star_1 f, with natural data (u.n = 0 and the
  tangential trace of du zero, exact for the chosen fields) and with essential data (tangential u on the
  wall edges, delta u on the wall vertices). Conjugate gradients, matrix free.

    python3 tensor_checks.py             # the checks (both layouts, both orders)
    python3 tensor_checks.py --margins   # order-6 selection rule sweep (errors, weights, stiffness)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import generate_sbp_star as gen  # noqa: E402

PI = np.pi


class Axis:
    """One bounded axis on [0, 1]: vertex positions, Hn (N + 1), A (N x N), K = d^T A d."""

    def __init__(self, N, order, layout, blk):
        Hn, A, _ = gen.factors(N, order, blk)
        x = gen.positions(N, layout)[0]
        h = 1.0 / x[-1]
        self.N, self.x = N, x * h
        self.Hn, self.A = Hn * h, A / h
        self.d = np.zeros((N, N + 1))
        self.d[np.arange(N), np.arange(N)] = -1
        self.d[np.arange(N), np.arange(N) + 1] = 1
        self.K = self.d.T @ self.A @ self.d


def along(M, X, axis):
    return np.moveaxis(np.tensordot(M, X, axes=(1, axis)), 0, axis)


def scale(v, X, axis):
    shape = [1] * X.ndim
    shape[axis] = len(v)
    return X * v.reshape(shape)


# ---------------------------------------------------------------- 0-forms


def poisson0(axes, bcs, u, grad, f):
    """Relative max error of the 0-form Poisson problem; bcs[a] in {"dirichlet", "neumann"}."""
    dim = len(axes)
    X = np.meshgrid(*[ax.x for ax in axes], indexing="ij")
    U = u(*X)
    rhs = f(*X)
    for a, ax in enumerate(axes):
        rhs = scale(ax.Hn, rhs, a)
    # natural data on Neumann walls: outward flux times the tangential vertex factors
    for a, ax in enumerate(axes):
        if bcs[a] != "neumann":
            continue
        G = grad[a](*X)
        for side, sgn in ((0, -1.0), (ax.N, 1.0)):
            g = sgn * np.take(G, side, axis=a)
            g = np.expand_dims(g, a)
            for b, bx in enumerate(axes):
                if b != a:
                    g = scale(bx.Hn, g, b)
            idx = [slice(None)] * dim
            idx[a] = slice(side, side + 1)
            rhs[tuple(idx)] += g
    # Dirichlet lift: subtract the operator applied to the boundary values
    free = [np.arange(1, ax.N) if bc == "dirichlet" else np.arange(ax.N + 1) for ax, bc in zip(axes, bcs)]
    mask = np.zeros(U.shape, bool)
    mask[np.ix_(*free)] = True
    Ub = np.where(mask, 0.0, U)
    KU = np.zeros_like(U)
    for a, ax in enumerate(axes):
        T = along(ax.K, Ub, a)
        for b, bx in enumerate(axes):
            if b != a:
                T = scale(bx.Hn, T, b)
        KU += T
    R = (rhs - KU)[np.ix_(*free)]
    # fast diagonalisation: K_a V = Hn_a V Lam on the free vertices of each axis
    eig = []
    for ax, I in zip(axes, free):
        s = 1.0 / np.sqrt(ax.Hn[I])
        lam, V = np.linalg.eigh(s[:, None] * ax.K[np.ix_(I, I)] * s[None, :])
        eig.append((lam, s[:, None] * V))  # columns: Hn-orthonormal eigenvectors
    W = R
    for a, (_, P) in enumerate(eig):
        W = along(P.T, W, a)
    L = sum(np.expand_dims(lam, [b for b in range(dim) if b != a]) for a, (lam, _) in enumerate(eig))
    zero = np.abs(L) < 1e-9
    W = np.where(zero, 0.0, W / np.where(zero, 1.0, L))
    if zero.any():  # pure Neumann: fix the constant mode from the exact solution
        Wex = U[np.ix_(*free)]
        for a, ax in enumerate(axes):
            Wex = scale(ax.Hn[free[a]], Wex, a)
        for a, (_, P) in enumerate(eig):
            Wex = along(P.T, Wex, a)
        W = np.where(zero, Wex, W)
    sol = W
    for a, (_, P) in enumerate(eig):
        sol = along(P, sol, a)
    return np.abs(sol - U[np.ix_(*free)]).max() / np.abs(U).max()


def fields0(dim):
    ph = (0.5, 0.3, 0.7)[:dim]
    u = lambda *X: np.prod([np.sin(PI * x + p) for x, p in zip(X, ph)], axis=0)
    grad = [(lambda a: lambda *X: PI * np.prod([np.cos(PI * x + p) if b == a else np.sin(PI * x + p)
                                                for b, (x, p) in enumerate(zip(X, ph))], axis=0))(a)
            for a in range(dim)]
    f = lambda *X: dim * PI ** 2 * u(*X)
    return u, grad, f


# ---------------------------------------------------------------- 1-forms


class OneForms:
    """Primal 0-, 1- and 2-forms on a tensor grid; components keyed by the sorted tuple of spanned axes."""

    def __init__(self, axes):
        self.axes = axes
        self.dim = len(axes)

    def shape(self, T):
        return tuple(ax.N if a in T else ax.N + 1 for a, ax in enumerate(self.axes))

    def star(self, T, X, inverse=False):
        for a, ax in enumerate(self.axes):
            if a in T:
                X = along(np.linalg.inv(ax.A) if inverse else ax.A, X, a)
            else:
                X = scale(1.0 / ax.Hn if inverse else ax.Hn, X, a)
        return X

    def d(self, T, c, X, transpose=False):
        """d along axis c from component T into sorted(T + (c,)), sign (-1)^(axes of T before c)."""
        sgn = (-1) ** sum(1 for a in T if a < c)
        return sgn * along(self.axes[c].d.T if transpose else self.axes[c].d, X, c)

    def comps(self, k):
        from itertools import combinations
        return list(combinations(range(self.dim), k))

    def laplacian(self, U, sigma_bc=None):
        """star_1 d0 sigma + d1^T star_2 d1 u, sigma = star_0^-1 d0^T star_1 u (sigma_bc: wall vertex values)."""
        sig = sum(self.d((), T[0], self.star(T, U[T]), transpose=True) for T in self.comps(1))
        sig = self.star((), sig, inverse=True)
        if sigma_bc is not None:
            wall, val = sigma_bc
            sig = np.where(wall, val, sig)
        out = {T: self.star(T, self.d((), T[0], sig)) for T in self.comps(1)}
        for a, b in self.comps(2):
            w = self.star((a, b), self.d((a,), b, U[(a,)]) + self.d((b,), a, U[(b,)]))
            out[(a,)] = out[(a,)] + self.d((a,), b, w, transpose=True)
            out[(b,)] = out[(b,)] + self.d((b,), a, w, transpose=True)
        return out


def edge_integrals(ax_list, T, comp):
    """de Rham map of a 1-form component along the edges of axis T[0] (5-point Gauss)."""
    gx, gw = np.polynomial.legendre.leggauss(5)
    a = T[0]
    pts = []
    for b, ax in enumerate(ax_list):
        pts.append(ax.x if b != a else None)
    xa = ax_list[a].x
    lo, hi = xa[:-1], xa[1:]
    total = 0.0
    for t, w in zip(gx, gw):
        mid = (lo + hi) / 2 + (hi - lo) / 2 * t
        grids = [mid if b == a else pts[b] for b in range(len(ax_list))]
        X = np.meshgrid(*grids, indexing="ij")
        total = total + w * comp(*X)
    return scale((hi - lo) / 2, total, a)


def fields1(dim):
    """Natural-data fields: grad of prod cos plus a rotation field; -Lap u = dim pi^2 u."""
    if dim == 2:
        # u = grad cos(pi x) cos(pi y) + (psi_y, -psi_x), psi = sin(pi x) sin(pi y)
        ux = lambda x, y: -PI * np.sin(PI * x) * np.cos(PI * y) + PI * np.sin(PI * x) * np.cos(PI * y) * 0.5
        uy = lambda x, y: -PI * np.cos(PI * x) * np.sin(PI * y) - PI * np.cos(PI * x) * np.sin(PI * y) * 0.5
        div = lambda x, y: -2 * PI ** 2 * np.cos(PI * x) * np.cos(PI * y)
        return [ux, uy], div
    # u = grad cos cos cos + curl (0, 0, psi), psi = sin(pi x) sin(pi y) cos(pi z) / 2
    ux = lambda x, y, z: (-PI * np.sin(PI * x) * np.cos(PI * y) * np.cos(PI * z)
                          + 0.5 * PI * np.sin(PI * x) * np.cos(PI * y) * np.cos(PI * z))
    uy = lambda x, y, z: (-PI * np.cos(PI * x) * np.sin(PI * y) * np.cos(PI * z)
                          - 0.5 * PI * np.cos(PI * x) * np.sin(PI * y) * np.cos(PI * z))
    uz = lambda x, y, z: -PI * np.cos(PI * x) * np.cos(PI * y) * np.sin(PI * z)
    div = lambda x, y, z: -3 * PI ** 2 * np.cos(PI * x) * np.cos(PI * y) * np.cos(PI * z)
    return [ux, uy, uz], div


def cg(apply, b, tol=1e-12, maxit=20000):
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = r @ r
    nb = np.sqrt(b @ b)
    for _ in range(maxit):
        Ap = apply(p)
        al = rr / (p @ Ap)
        x += al * p
        r -= al * Ap
        rn = r @ r
        if np.sqrt(rn) < tol * nb:
            break
        p = r + rn / rr * p
        rr = rn
    return x


def hodge1(axes, data):
    """Relative max error (edge integrals divided by edge lengths) of the 1-form Hodge Laplacian."""
    F = OneForms(axes)
    dim = F.dim
    comps, div = fields1(dim)
    T1 = F.comps(1)
    Uex = {T: edge_integrals(axes, T, comps[T[0]]) for T in T1}
    lap = dim * PI ** 2
    rhs = {T: F.star(T, lap * Uex[T]) for T in T1}
    # unknowns: all edges (natural) or the edges not lying in a wall (essential)
    masks = {}
    for T in T1:
        m = np.ones(F.shape(T), bool)
        if data == "essential":
            for b, ax in enumerate(axes):
                if b not in T:
                    idx = [slice(None)] * dim
                    idx[b] = 0
                    m[tuple(idx)] = False
                    idx[b] = ax.N
                    m[tuple(idx)] = False
        masks[T] = m
    sigma_bc = None
    if data == "essential":
        wall = np.zeros(F.shape(()), bool)
        for b, ax in enumerate(axes):
            idx = [slice(None)] * dim
            idx[b] = 0
            wall[tuple(idx)] = True
            idx[b] = ax.N
            wall[tuple(idx)] = True
        X = np.meshgrid(*[ax.x for ax in axes], indexing="ij")
        sigma_bc = (wall, -div(*X))  # sigma = delta u = -div u
    sizes = [masks[T].sum() for T in T1]

    def unpack(v, base):
        U, o = {}, 0
        for T, s in zip(T1, sizes):
            W = base[T].copy()
            W[masks[T]] = v[o:o + s]
            U[T] = W
            o += s
        return U

    def pack(U):
        return np.concatenate([U[T][masks[T]] for T in T1])

    zero = {T: np.zeros(F.shape(T)) for T in T1}
    lift_base = {T: np.where(masks[T], 0.0, Uex[T]) for T in T1}
    b = pack(rhs) - pack(F.laplacian(lift_base, sigma_bc))
    zsig = None if sigma_bc is None else (sigma_bc[0], np.zeros(F.shape(())))
    apply = lambda v: pack(F.laplacian(unpack(v, zero), zsig))
    v = cg(apply, b)
    U = unpack(v, lift_base)
    err = 0.0
    nrm = 0.0
    for T in T1:
        a = T[0]
        hl = np.diff(axes[a].x)
        e = scale(1.0 / hl, U[T] - Uex[T], a)
        err = max(err, np.abs(e).max())
        nrm = max(nrm, np.abs(scale(1.0 / hl, Uex[T], a)).max())
    return err / nrm


# ---------------------------------------------------------------- drivers


def rates(E, Ns=None):
    E = np.array(E)
    Ns = np.array(Ns if Ns is not None else 2.0 ** np.arange(len(E)), float)
    return f"{E[-1]:.1e}, rates {np.round(np.log(E[:-1] / E[1:]) / np.log(Ns[1:] / Ns[:-1]), 2)}"


def checks():
    for layout in gen.LAYOUTS:
        for order in gen.ORDERS:
            blk = gen.find_block(order, layout)
            print(f"{layout}, order {order}/{order // 2}")
            for dim, Ns in ((2, (32, 64, 128)), (3, (16, 32, 64))):
                u, grad, f = fields0(dim)
                for name, bcs in (("dirichlet", ["dirichlet"] * dim), ("neumann", ["neumann"] * dim),
                                  ("mixed", ["dirichlet"] + ["neumann"] * (dim - 1))):
                    E = [poisson0([Axis(N, order, layout, blk) for _ in range(dim)], bcs, u, grad, f) for N in Ns]
                    print(f"  {dim}D 0-form Poisson {name:9s} N={Ns[-1]}: {rates(E, Ns)}")
            for dim, Ns in ((2, (16, 32, 64)), (3, (8, 16, 32))):
                for data in ("natural", "essential"):
                    E = [hodge1([Axis(N, order, layout, blk) for _ in range(dim)], data) for N in Ns]
                    print(f"  {dim}D 1-form Hodge Laplacian {data:9s} N={Ns[-1]}: {rates(E, Ns)}")


def margins():
    """Order-6 selection rule sweep: block-size weight alpha and weight floor (fraction of the optimum)."""
    for layout in gen.LAYOUTS:
        print(f"{layout}, order 6/3 (periodic interior stiffness {gen.stiffness(None, 6, None):.2f})")
        for alpha in (0.0, 1.0, 10.0, 30.0, 100.0, 1e4):
            for mg in ((0.25, 0.5, 1.0) if layout == "uniform_dual" else (0.5,)):
                blk = gen.find_block(6, layout, mg, alpha)
                _, A, _ = gen.factors(64, 6, blk)
                ev = np.linalg.eigvalsh(A)
                wmin = min(blk[1].min(), blk[2].min())
                u, grad, f = fields0(2)
                e = [rates([poisson0([Axis(N, 6, layout, blk) for _ in range(2)], bcs, u, grad, f)
                            for N in (32, 64, 128)]) for bcs in (["dirichlet"] * 2, ["neumann"] * 2)]
                e.append(rates([hodge1([Axis(N, 6, layout, blk) for _ in range(2)], "natural") for N in (16, 32, 64)]))
                print(f"  alpha {alpha:7g} margin {mg:4.2f}: smallest weight {wmin:.3f}, A in [{ev.min():.3f}, "
                      f"{ev.max():6.2f}], stiffness {gen.stiffness(64, 6, blk):6.2f}; 2D Dirichlet {e[0]}; "
                      f"2D Neumann {e[1]}; 2D 1-form natural {e[2]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--margins", action="store_true")
    args = ap.parse_args()
    margins() if args.margins else checks()
