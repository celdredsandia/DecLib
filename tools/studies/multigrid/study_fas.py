"""Nonlinear multigrid (FAS) against Newton-Krylov-multigrid on one implicit midpoint step of the
nonlinear shallow water equations (no rotation), periodic unit square. Offline study, see the plan."""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from dec2d import *

g = 1.0


class Level:
    def __init__(self, cx, dt):
        self.cx, self.dt = cx, dt
        self.lam = dt / cx.ax.h
        self.d1 = cx.d1.tocsr()
        self.He = (0.5 * abs(cx.d1).T).tocsr()     # cells -> edges
        self.Av = (0.25 * abs(cx.d1)).tocsr()      # edges -> cells
        self.n1, self.n2 = cx.n1, cx.n2

    def split(self, x):
        return x[:self.n1], x[self.n1:]

    def N(self, x, x0):
        """Residual of the midpoint step from x0 to x."""
        v, h = self.split(x); v0, h0 = self.split(x0)
        vm, hm = 0.5 * (v + v0), 0.5 * (h + h0)
        rv = v - v0 - self.lam * (self.d1.T @ (g * hm + self.Av @ (vm * vm)))
        rh = h - h0 + self.lam * (self.d1 @ ((self.He @ hm) * vm))
        return np.concatenate([rv, rh])

    def J(self, x, x0):
        v, h = self.split(x); v0, h0 = self.split(x0)
        vm, hm = 0.5 * (v + v0), 0.5 * (h + h0)
        lam = self.lam
        Jvv = sp.identity(self.n1) - lam * (self.d1.T @ self.Av @ sp.diags(vm))
        Jvh = -lam * 0.5 * g * self.d1.T
        Jhv = lam * 0.5 * (self.d1 @ sp.diags(self.He @ hm))
        Jhh = sp.identity(self.n2) + lam * 0.5 * (self.d1 @ sp.diags(vm) @ self.He)
        A = sp.bmat([[Jvv, Jvh], [Jhv, Jhh]]).tocsr()
        A.sort_indices()
        return A


class Patches:
    """Batched dense blocks of a sparse matrix on patches, by positions in its CSR data."""

    def __init__(self, A, patches, colours=2):
        n = A.shape[0]
        keys = np.repeat(np.arange(n), np.diff(A.indptr)) * n + A.indices
        self.pattern = (A.indptr.copy(), A.indices.copy())
        groups = {}
        for (i, j), idx in patches:
            groups.setdefault((i % colours, j % colours), []).append(idx)
        self.groups = []
        for key in sorted(groups):
            idx = np.array(groups[key])
            q = idx[:, :, None] * n + idx[:, None, :]
            pos = np.searchsorted(keys, q)
            pos = np.minimum(pos, len(keys) - 1)
            ok = keys[pos] == q
            self.groups.append((idx, pos, ok))

    def inverses(self, A):
        assert np.array_equal(A.indices, self.pattern[1])
        return [np.linalg.inv(np.where(ok, A.data[pos], 0.0)) for idx, pos, ok in self.groups]


def transfers(fine):
    P = sp.block_diag([2 * prolongation(fine, 1), 4 * prolongation(fine, 2)]).tocsr()   # intensive values
    Rs = sp.block_diag([0.5 * restriction(fine, 1), 0.25 * restriction(fine, 2)]).tocsr()  # state: averages
    Rr = (P.T / 4).tocsr()                                                                 # residuals
    return P, Rs, Rr


class Solver:
    def __init__(self, N, dt, patch="star"):
        self.cxs = hierarchy(Complex2D(Axis(N, True), Axis(N, True)))
        self.lv = [Level(cx, dt) for cx in self.cxs]
        self.T = [transfers(cx) for cx in self.cxs[:-1]]
        self.patch = patch
        self.pt = None
        self.work = 0.0
        self.linesearch = False

    def patches(self, l, A):
        if self.pt is None:
            self.pt = {}
        if l not in self.pt:
            cx = self.cxs[l]
            p = vertex_star_edges_faces(cx, cx.n1) if self.patch == "star" else cell_patches(cx, cx.n1)
            self.pt[l] = Patches(A, p)
        return self.pt[l]

    def set_old(self, x0):
        self.x0 = [x0]
        for l in range(len(self.lv) - 1):
            self.x0.append(self.T[l][1] @ self.x0[-1])

    # nonlinear patch smoother: one linearization per sweep, a nonlinear residual per colour
    def smooth(self, l, x, rhs, nu, reverse=False):
        L = self.lv[l]
        for _ in range(nu):
            A = L.J(x, self.x0[l])
            pt = self.patches(l, A)
            invs = pt.inverses(A)
            order = list(zip(pt.groups, invs))
            for (idx, pos, ok), inv in (order[::-1] if reverse else order):
                r = rhs - L.N(x, self.x0[l])
                self.work += 4.0 ** (-l)
                np.add.at(x, idx.ravel(), np.einsum("pij,pj->pi", inv, r[idx]).ravel())
        return x

    def fas(self, l, x, rhs, nu=(1, 1)):
        L = self.lv[l]
        if l == len(self.lv) - 1:
            for _ in range(20):
                r = rhs - L.N(x, self.x0[l])
                if np.linalg.norm(r) < 1e-13 * (1 + np.linalg.norm(rhs)):
                    break
                x = x + np.linalg.solve(L.J(x, self.x0[l]).toarray(), r)
            return x
        P, Rs, Rr = self.T[l]
        x = self.smooth(l, x, rhs, nu[0])
        r = rhs - L.N(x, self.x0[l])
        xc0 = Rs @ x
        rhs_c = self.lv[l + 1].N(xc0, self.x0[l + 1]) + Rr @ r
        xc = self.fas(l + 1, xc0.copy(), rhs_c, nu)
        dx = P @ (xc - xc0)
        if self.linesearch:   # halve the coarse correction until the residual does not grow
            rn, alpha = np.linalg.norm(r), 1.0
            while alpha > 1e-3 and not np.linalg.norm(rhs - L.N(x + alpha * dx, self.x0[l])) <= rn:
                alpha *= 0.5
            dx = alpha * dx
        x = x + dx
        return self.smooth(l, x, rhs, nu[1], reverse=True)

    # linear multigrid on the Jacobian at the iterate (coarse Jacobians at the restricted iterate)
    def linear_mg(self, x):
        xs = [x]
        for l in range(len(self.lv) - 1):
            xs.append(self.T[l][1] @ xs[-1])
        As = [self.lv[l].J(xs[l], self.x0[l]) for l in range(len(self.lv))]
        invs = [self.patches(l, As[l]).inverses(As[l]) for l in range(len(self.lv) - 1)]
        Ac = np.linalg.inv(As[-1].toarray())

        def sm(l, b, y, reverse=False):
            pt = self.pt[l]
            order = list(zip(pt.groups, invs[l]))
            for (idx, pos, ok), inv in (order[::-1] if reverse else order):
                r = b - As[l] @ y
                np.add.at(y, idx.ravel(), np.einsum("pij,pj->pi", inv, r[idx]).ravel())
            return y

        def cyc(l, b):
            if l == len(self.lv) - 1:
                return Ac @ b
            P, Rs, Rr = self.T[l]
            y = sm(l, b, np.zeros_like(b))
            y = y + P @ cyc(l + 1, Rr @ (b - As[l] @ y))
            return sm(l, b, y, True)
        return As[0], spla.LinearOperator(As[0].shape, matvec=lambda b: cyc(0, b))


def initial(cx, amp, froude):
    ax, ay = cx.ax, cx.ay
    xe = (np.arange(ax.ne) + 0.5) * ax.h; xv = np.arange(ax.nv) * ax.h
    ye = (np.arange(ay.ne) + 0.5) * ay.h; yv = np.arange(ay.nv) * ay.h
    X, Y = np.meshgrid(xe, ye, indexing="ij")
    h = 1 + amp * np.exp(-((X - 0.5) ** 2 + (Y - 0.4) ** 2) / (2 * 0.08 ** 2))
    # the 1-form's d1 plays the divergence: its x-edge dofs are the fluxes through x-edges (the y-velocity, up to sign)
    X, Y = np.meshgrid(xe, yv, indexing="ij"); a = froude * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    X, Y = np.meshgrid(xv, ye, indexing="ij"); b = froude * np.cos(2 * np.pi * X) * np.sin(4 * np.pi * Y)
    return np.concatenate([a.ravel(), b.ravel(), h.ravel()])


def run(N, c, amp=0.5, froude=0.3, patch="star", tol=1e-9, out=sys.stdout, linesearch=False):
    cx = Complex2D(Axis(N, True), Axis(N, True))
    dt = c * cx.ax.h / np.sqrt(g)
    x0 = initial(cx, amp, froude)
    # FAS
    s = Solver(N, dt, patch); s.set_old(x0); s.linesearch = linesearch
    x = x0.copy(); rhs = np.zeros_like(x)
    r0 = np.linalg.norm(s.lv[0].N(x, x0)); hist = [1.0]; mass = []
    for it in range(40):
        try:
            with np.errstate(all="ignore"):
                x = s.fas(0, x, rhs)
        except np.linalg.LinAlgError:
            hist.append(np.inf); mass.append(np.inf)
            break
        hist.append(np.linalg.norm(s.lv[0].N(x, x0)) / r0)
        mass.append(abs(x[cx.n1:].sum() - x0[cx.n1:].sum()) / x0[cx.n1:].sum())
        if hist[-1] < tol or not np.isfinite(hist[-1]) or hist[-1] > 1e6:
            break
    fas_its = len(hist) - 1 if hist[-1] < tol else None
    fas_rate = (hist[-1] / hist[max(len(hist) - 4, 0)]) ** (1 / min(3, len(hist) - 1))
    # Newton with GMRES, one linear V(1,1) per Krylov iteration
    s2 = Solver(N, dt, patch); s2.set_old(x0)
    y = x0.copy(); newton, linear = 0, 0; res = 1.0
    for it in range(30):
        r = -s2.lv[0].N(y, x0); res = np.linalg.norm(r) / r0
        if res < tol:
            break
        A, M = s2.linear_mg(y)
        cnt = [0]
        dy, info = spla.gmres(A, r, rtol=1e-4, M=M, restart=60, maxiter=60, callback=lambda _: cnt.__setitem__(0, cnt[0] + 1),
                              callback_type="pr_norm")
        alpha = 1.0   # backtracking on the residual norm
        while alpha > 1e-3 and not np.linalg.norm(s2.lv[0].N(y + alpha * dy, x0)) <= np.linalg.norm(r):
            alpha *= 0.5
        y = y + alpha * dy; newton += 1; linear += cnt[0]
        if not np.isfinite(np.linalg.norm(y)):
            break
    print(f"  N = {N:3d}; Courant {c:5.1f}; amplitude {amp}; Froude {froude}; {patch:4s}: FAS V(1,1) cycles "
          f"{fas_its if fas_its else 'no (' + format(hist[-1], '.1e') + ')'}"
          f"{' with line search' if linesearch else ''} (last factor {fas_rate:.2f}, mass error {max(mass):.1e} largest over the cycles, {mass[-1]:.1e} at the end); "
          f"Newton {newton} steps, {linear} linear V(1,1) cycles (residual {res:.1e}); |x_FAS - x_Newton| = {np.linalg.norm(x - y):.1e}",
          file=out, flush=True)


if __name__ == "__main__":
    print("FAS and Newton-Krylov-multigrid on one implicit midpoint step of the nonlinear shallow water equations")
    for N in (32, 64):
        for c in (1.0, 4.0, 8.0, 16.0):
            run(N, c)
    for c in (8.0, 16.0, 64.0):
        run(64, c, linesearch=True)
    for c in (1.0, 4.0):
        run(64, c, patch="cell")
    for c in (4.0, 16.0, 64.0):
        run(64, c, 0.1, 0.05, linesearch=True)
    for c in (4.0, 16.0):   # Courant 64 at this amplitude was stopped unfinished and is not in results/
        run(64, c, 0.9, 0.6, linesearch=True)
