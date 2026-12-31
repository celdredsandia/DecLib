"""Small 2D discrete-exterior-calculus multigrid laboratory (NumPy/SciPy).

Offline study code for the DecLib++ geometric multigrid plan; not library
code. A logically Cartesian complex on [0, Lx] x [0, Ly], periodic or
bounded per axis (uniform primal cells, half dual cells at walls), with

  d0 : 0-forms (vertices) -> 1-forms (x-edges, then y-edges)
  d1 : 1-forms -> 2-forms (faces)

diagonal Hodge stars, and tensor-product transfer operators built from
one-dimensional tables: a vertex prolongation P0 (interpolation) and the
cell prolongation P1 that commutes with the difference, D_f P0 = P1 D_c.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ----------------------------------------------------------------- 1D pieces
class Axis:
    def __init__(self, N, periodic, L=1.0):
        self.N, self.periodic, self.L = N, periodic, L
        self.h = L / N
        self.nv = N if periodic else N + 1
        self.ne = N

    def D(self):
        """Difference, cells x vertices: (D u)_i = u_{i+1} - u_i."""
        N = self.N
        rows = np.repeat(np.arange(N), 2)
        cols = np.stack([np.arange(N), (np.arange(N) + 1) % self.nv if self.periodic else np.arange(N) + 1], 1).ravel()
        vals = np.tile([-1.0, 1.0], N)
        return sp.csr_matrix((vals, (rows, cols)), shape=(N, self.nv))

    def Iv(self):
        return sp.identity(self.nv, format="csr")

    def Ie(self):
        return sp.identity(self.ne, format="csr")

    def dual_width(self):
        """Width of the dual cell at each vertex (half cells at walls)."""
        w = np.full(self.nv, self.h)
        if not self.periodic:
            w[0] = w[-1] = self.h / 2
        return w

    def coarse(self):
        assert self.N % 2 == 0
        return Axis(self.N // 2, self.periodic, self.L)


def P0_1d(f, order=2):
    """Vertex prolongation, fine nv x coarse nv (coarse vertex I = fine 2I)."""
    c = f.coarse()
    rows, cols, vals = [], [], []

    def add(r, cc, v):
        if f.periodic:
            cc %= c.nv
        rows.append(r), cols.append(cc), vals.append(v)

    for i in range(f.nv):
        I = i // 2
        if i % 2 == 0:
            add(i, I, 1.0)
        elif order == 2 or (not f.periodic and (I == 0 or I == c.N - 1)):
            if order == 2:
                add(i, I, 0.5), add(i, I + 1, 0.5)
            else:  # one-sided cubic next to a wall
                if I == 0:
                    for k, w in zip(range(4), [5 / 16, 15 / 16, -5 / 16, 1 / 16]):
                        add(i, k, w)
                else:
                    for k, w in zip(range(4), [5 / 16, 15 / 16, -5 / 16, 1 / 16]):
                        add(i, c.N - k, w)
        else:
            for k, w in zip([-1, 0, 1, 2], [-1 / 16, 9 / 16, 9 / 16, -1 / 16]):
                add(i, I + k, w)
    return sp.csr_matrix((vals, (rows, cols)), shape=(f.nv, c.nv))


def P1_1d(f, order=2):
    """Cell prolongation, the commuting partner of P0: D_f P0 = P1 D_c.

    Built column by column: coarse cell J is the difference of the coarse
    0-cochain that is 1 on the vertices beyond J (a step), so column J of
    P1 is D_f P0 step_J. On a periodic axis a step is not periodic; the
    wrap-around difference is removed by building on the unrolled axis,
    which the local stencils allow.
    """
    c = f.coarse()
    P0 = P0_1d(f, order)
    Df = f.D()
    if not f.periodic:
        cols = []
        for J in range(c.N):
            step = np.zeros(c.nv)
            step[J + 1:] = 1.0
            cols.append(Df @ (P0 @ step))
        return sp.csr_matrix(np.array(cols).T)
    # periodic: use the same stencil as a long bounded axis' interior
    fb = Axis(f.N if f.N >= 16 else 16, False, 1.0)
    Pb = P1_1d(fb, order).toarray()
    Jm = fb.N // 4  # an interior coarse cell
    col = Pb[:, Jm]
    nz = np.nonzero(np.abs(col) > 1e-14)[0]
    rows, cols, vals = [], [], []
    for J in range(c.N):
        for r in nz:
            rows.append((r - 2 * Jm + 2 * J) % f.N), cols.append(J), vals.append(col[r])
    return sp.csr_matrix((vals, (rows, cols)), shape=(f.N, c.N))


def R0_1d(f):
    """Canonical vertex restriction (injection)."""
    c = f.coarse()
    return sp.csr_matrix((np.ones(c.nv), (np.arange(c.nv), 2 * np.arange(c.nv))), shape=(c.nv, f.nv))


def R1_1d(f):
    """Canonical cell restriction (sum of the two fine cells)."""
    c = f.coarse()
    rows = np.repeat(np.arange(c.N), 2)
    cols = np.stack([2 * np.arange(c.N), 2 * np.arange(c.N) + 1], 1).ravel()
    return sp.csr_matrix((np.ones(2 * c.N), (rows, cols)), shape=(c.N, f.N))


def Q0_1d(f):
    """Dual-vertex (cell-centre) linear prolongation, fine cells x coarse cells.

    Fine centre 2I at 1/4, 3/4 between coarse centres I-1 and I. At a wall
    the dual complex has one more vertex, on the wall itself (the extended
    boundary cell, which holds natural data): the first fine centre lies
    midway between it and the first coarse centre. A correction has zero
    data there, so its row is the single weight 1/2.
    """
    c = f.coarse()
    rows, cols, vals = [], [], []
    for i in range(f.N):
        I = i // 2
        J = I - 1 if i % 2 == 0 else I + 1
        if f.periodic:
            J %= c.N
        if not f.periodic and (J < 0 or J >= c.N):
            rows.append(i), cols.append(I), vals.append(0.5)
            continue
        rows += [i, i]
        cols += [I, J]
        vals += [0.75, 0.25]
    return sp.csr_matrix((vals, (rows, cols)), shape=(f.N, c.N))


def Q1_1d(f):
    """Dual-cell prolongation, fine vertices x coarse vertices: overlap fractions.

    The dual cell at vertex i is [c_{i-1}, c_i] cut to the domain; a coarse
    cochain is spread with a constant density over each coarse dual cell.
    This is the partner of Q0_1d that commutes with the dual difference.
    """
    c = f.coarse()

    def cell(a, i):  # dual cell at vertex i of axis a, as an interval in units of the fine h
        s = a.h / f.h
        lo, hi = (i - 0.5) * s, (i + 0.5) * s
        if not a.periodic:
            lo, hi = max(lo, 0.0), min(hi, a.N * s)
        return lo, hi

    rows, cols, vals = [], [], []
    for i in range(f.nv):
        lo, hi = cell(f, i)
        for J in range(i // 2 - 1, i // 2 + 2):
            Jw = J % c.nv if f.periodic else J
            if not (0 <= Jw < c.nv):
                continue
            clo, chi = cell(c, J) if f.periodic else cell(c, Jw)
            ov = min(hi, chi) - max(lo, clo)
            if ov > 1e-14:
                rows.append(i), cols.append(Jw), vals.append(ov / (chi - clo))
    return sp.csr_matrix((vals, (rows, cols)), shape=(f.nv, c.nv))


# ------------------------------------------------------------------ 2D complex
class Complex2D:
    """Index order: vertices, x-edges, y-edges, faces, each (i, j) with i fastest last (kron(x, y))."""

    def __init__(self, ax, ay):
        self.ax, self.ay = ax, ay
        Dx, Dy = ax.D(), ay.D()
        self.n0 = ax.nv * ay.nv
        self.nx = ax.ne * ay.nv  # x-edges
        self.ny = ax.nv * ay.ne  # y-edges
        self.n1 = self.nx + self.ny
        self.n2 = ax.ne * ay.ne
        self.d0 = sp.vstack([sp.kron(Dx, ay.Iv()), sp.kron(ax.Iv(), Dy)]).tocsr()
        self.d1 = sp.hstack([-sp.kron(ax.Ie(), Dy), sp.kron(Dx, ay.Ie())]).tocsr()
        wx, wy = ax.dual_width(), ay.dual_width()
        hx, hy = ax.h, ay.h
        self.s0 = np.kron(wx, wy)                                    # dual 2-cell area
        self.s1 = np.concatenate([np.kron(np.full(ax.ne, 1 / hx), wy),  # dual length / primal length
                                  np.kron(wx, np.full(ay.ne, 1 / hy))])
        self.s2 = np.full(self.n2, 1 / (hx * hy))                    # 1 / primal area
        self.star0, self.star1, self.star2 = (sp.diags(s).tocsr() for s in (self.s0, self.s1, self.s2))

    def coarse(self, semi=None):
        ax = self.ax if semi == "y" else self.ax.coarse()
        ay = self.ay if semi == "x" else self.ay.coarse()
        return Complex2D(ax, ay)

    # index helpers --------------------------------------------------------
    def v(self, i, j):
        ax, ay = self.ax, self.ay
        if ax.periodic:
            i %= ax.nv
        if ay.periodic:
            j %= ay.nv
        if not (0 <= i < ax.nv and 0 <= j < ay.nv):
            return -1
        return i * ay.nv + j

    def ex(self, i, j):
        ax, ay = self.ax, self.ay
        if ax.periodic:
            i %= ax.ne
        if ay.periodic:
            j %= ay.nv
        if not (0 <= i < ax.ne and 0 <= j < ay.nv):
            return -1
        return i * ay.nv + j

    def ey(self, i, j):
        ax, ay = self.ax, self.ay
        if ax.periodic:
            i %= ax.nv
        if ay.periodic:
            j %= ay.ne
        if not (0 <= i < ax.nv and 0 <= j < ay.ne):
            return -1
        return self.nx + i * ay.ne + j

    def f(self, i, j):
        ax, ay = self.ax, self.ay
        if ax.periodic:
            i %= ax.ne
        if ay.periodic:
            j %= ay.ne
        if not (0 <= i < ax.ne and 0 <= j < ay.ne):
            return -1
        return i * ay.ne + j


def _pair(fine, semi, kind_x, kind_y, order, dual=False):
    """Tensor product of 1D tables; an axis that is not coarsened gets the identity."""
    def one(a, kind, coarsen):
        if not coarsen:
            return a.Iv() if kind == 0 else a.Ie()
        if dual:
            # dual complex: dual vertices sit on primal cells (kind 1), dual cells on primal vertices (kind 0)
            return Q0_1d(a) if kind == 1 else Q1_1d(a)
        return P0_1d(a, order) if kind == 0 else P1_1d(a, order)
    return sp.kron(one(fine.ax, kind_x, semi != "y"), one(fine.ay, kind_y, semi != "x")).tocsr()


def prolongation(fine, k, order=2, semi=None):
    """Primal k-forms, coarse -> fine; commutes with d."""
    if k == 0:
        return _pair(fine, semi, 0, 0, order)
    if k == 1:
        return sp.block_diag([_pair(fine, semi, 1, 0, order), _pair(fine, semi, 0, 1, order)]).tocsr()
    return _pair(fine, semi, 1, 1, order)


def dual_prolongation(fine, k, semi=None):
    """Dual k-forms (stored on primal (2-k)-cells), coarse -> fine; commutes with the dual d = +-d^T (periodic)."""
    if k == 0:   # on faces
        return _pair(fine, semi, 1, 1, 2, dual=True)
    if k == 1:   # dual edge crossing an x-edge runs along y: dual-cell kind in y (stored on y vertices), dual-vertex in x
        return sp.block_diag([_pair(fine, semi, 1, 0, 2, dual=True), _pair(fine, semi, 0, 1, 2, dual=True)]).tocsr()
    return _pair(fine, semi, 0, 0, 2, dual=True)


def restriction(fine, k):
    """Canonical (de Rham) restriction of primal k-forms; commutes with d, and R P = I."""
    def one(a, kind):
        return R0_1d(a) if kind == 0 else R1_1d(a)
    if k == 0:
        return sp.kron(one(fine.ax, 0), one(fine.ay, 0)).tocsr()
    if k == 1:
        return sp.block_diag([sp.kron(one(fine.ax, 1), one(fine.ay, 0)), sp.kron(one(fine.ax, 0), one(fine.ay, 1))]).tocsr()
    return sp.kron(one(fine.ax, 1), one(fine.ay, 1)).tocsr()


# -------------------------------------------------------------------- patches
def vertex_star_edges(cx):
    """Edges that touch each vertex (the 1-form dofs of the vertex star)."""
    out = []
    for i in range(cx.ax.nv):
        for j in range(cx.ay.nv):
            idx = [cx.ex(i, j), cx.ex(i - 1, j), cx.ey(i, j), cx.ey(i, j - 1)]
            out.append(((i, j), np.array([k for k in idx if k >= 0])))
    return out


def vertex_star_edges_faces(cx, off_faces):
    """Edges and faces that touch each vertex (mixed 1-form / 2-form systems)."""
    out = []
    for i in range(cx.ax.nv):
        for j in range(cx.ay.nv):
            e = [cx.ex(i, j), cx.ex(i - 1, j), cx.ey(i, j), cx.ey(i, j - 1)]
            f = [cx.f(i, j), cx.f(i - 1, j), cx.f(i, j - 1), cx.f(i - 1, j - 1)]
            idx = [k for k in e if k >= 0] + [off_faces + k for k in f if k >= 0]
            out.append(((i, j), np.array(idx)))
    return out


def cell_patches(cx, off_faces):
    """A face and its four edges (Vanka patch of a 1-form / 2-form system)."""
    out = []
    for i in range(cx.ax.ne):
        for j in range(cx.ay.ne):
            e = [cx.ex(i, j), cx.ex(i, j + 1), cx.ey(i, j), cx.ey(i + 1, j)]
            out.append(((i, j), np.array([k for k in e if k >= 0] + [off_faces + cx.f(i, j)])))
    return out


class PatchSmoother:
    """Overlapping Schwarz on small patches: additive (weighted) or coloured multiplicative.

    colours=None: additive with weights 1/multiplicity times omega.
    colours=c: patches are grouped by ((i mod c), (j mod c)); the groups are
    swept in sequence (reverse on the way back), additively inside a group.
    """

    def __init__(self, A, patches, omega=1.0, colours=None, keep=None):
        self.A = A.tocsr()
        n = A.shape[0]
        if keep is not None:  # drop dofs that are not unknowns (essential conditions)
            mask = np.zeros(n, bool)
            mask[keep] = True
            patches = [(p, idx[mask[idx]]) for p, idx in patches]
            patches = [(p, idx) for p, idx in patches if len(idx)]
        self.omega = omega
        groups = {}
        for (i, j), idx in patches:
            key = (0, 0) if colours is None else (i % colours, j % colours)
            groups.setdefault(key, {}).setdefault(len(idx), []).append(idx)
        mult = np.zeros(n)
        self.groups = []
        for key in sorted(groups):
            g = []
            for m, lst in groups[key].items():
                idx = np.array(lst)
                blocks = np.empty((len(lst), m, m))
                for p, ii in enumerate(lst):
                    blocks[p] = self.A[ii][:, ii].toarray()
                g.append((idx, np.linalg.inv(blocks)))
                np.add.at(mult, idx.ravel(), 1.0)
            self.groups.append(g)
        self.w = np.where(mult > 0, 1.0 / np.maximum(mult, 1), 0.0) if colours is None else None

    def _apply_group(self, g, r, x):
        dx = np.zeros_like(x)
        for idx, inv in g:
            loc = np.einsum("pij,pj->pi", inv, r[idx])
            np.add.at(dx, idx.ravel(), loc.ravel())
        return dx

    def additive(self, r):
        """The unweighted additive operator sum_p R_p^T A_p^-1 R_p r."""
        return sum(self._apply_group(g, r, r) for g in self.groups)

    def __call__(self, b, x, nu, reverse=False):
        order = self.groups[::-1] if reverse else self.groups
        for _ in range(nu):
            for g in order:
                r = b - self.A @ x
                dx = self._apply_group(g, r, x)
                if self.w is not None:
                    dx *= self.w
                x = x + self.omega * dx
        return x


def lambda_max(apply, n, its=40, seed=0):
    """Largest eigenvalue (in magnitude) of a linear map by the power iteration."""
    x = np.random.default_rng(seed).standard_normal(n)
    lam = 1.0
    for _ in range(its):
        y = apply(x)
        lam = np.linalg.norm(y) / np.linalg.norm(x)
        x = y / np.linalg.norm(y)
    return lam


class Jacobi:
    """Damped Jacobi, x += omega (2 / lmax) D^-1 r, with lmax the largest eigenvalue of D^-1 A.

    omega = 0.8 is the classical 4/5 on the 5-point Laplacian (lmax = 2)."""

    def __init__(self, A, omega=0.8):
        self.A, self.dinv = A.tocsr(), 1.0 / A.diagonal()
        self.omega = omega * 2.0 / lambda_max(lambda x: self.dinv * (self.A @ x), A.shape[0])

    def __call__(self, b, x, nu, reverse=False):
        for _ in range(nu):
            x = x + self.omega * self.dinv * (b - self.A @ x)
        return x


class Chebyshev:
    """Chebyshev polynomial of degree k in B A on [lmax/ratio, 1.1 lmax]; B is Jacobi unless given."""

    def __init__(self, A, degree=2, ratio=4.0, B=None):
        self.A, self.k = A.tocsr(), degree
        dinv = 1.0 / A.diagonal()
        self.B = (lambda r: dinv * r) if B is None else B
        lam = lambda_max(lambda x: self.B(self.A @ x), A.shape[0])
        self.lmax, self.lmin = 1.1 * lam, 1.1 * lam / ratio

    def __call__(self, b, x, nu, reverse=False):
        theta, delta = 0.5 * (self.lmax + self.lmin), 0.5 * (self.lmax - self.lmin)
        for _ in range(nu):
            sigma = theta / delta
            rho = 1.0 / sigma
            d = self.B(b - self.A @ x) / theta
            x = x + d
            for _ in range(self.k - 1):
                rho_new = 1.0 / (2 * sigma - rho)
                d = rho_new * rho * d + 2 * rho_new / delta * self.B(b - self.A @ x)
                x = x + d
                rho = rho_new
        return x


class Hiptmair:
    """Jacobi on A, then Jacobi on the potential problem (G^T A G) phi = G^T r, x += G phi."""

    def __init__(self, A, G, omega=0.8, keep_pot=None):
        self.A = A.tocsr()
        if keep_pot is not None:
            G = G[:, keep_pot]
        self.G = G.tocsr()
        self.S = (self.G.T @ self.A @ self.G).tocsr()
        self.dinv, self.sinv = 1.0 / self.A.diagonal(), 1.0 / self.S.diagonal()
        self.omega = omega * 2.0 / lambda_max(lambda x: self.dinv * (self.A @ x), A.shape[0])
        self.omega_pot = omega * 2.0 / lambda_max(lambda x: self.sinv * (self.S @ x), self.S.shape[0])

    def _a(self, b, x):
        return x + self.omega * self.dinv * (b - self.A @ x)

    def _p(self, b, x):
        return x + self.G @ (self.omega_pot * self.sinv * (self.G.T @ (b - self.A @ x)))

    def __call__(self, b, x, nu, reverse=False):
        for _ in range(nu):
            x = self._p(b, self._a(b, x)) if not reverse else self._a(b, self._p(b, x))
        return x


# ------------------------------------------------------------------ multigrid
class Multigrid:
    """V(nu1, nu2) cycle. levels[0] is the finest; each level: dict(A, P, R, smooth)."""

    def __init__(self, levels, nu=(1, 1), gamma=1):
        self.levels, self.nu, self.gamma = levels, nu, gamma
        Ac = levels[-1]["A"].toarray()
        self.coarse_inv = np.linalg.pinv(Ac, rcond=1e-12)

    def cycle(self, b, x=None, l=0):
        L = self.levels[l]
        if l == len(self.levels) - 1:
            return self.coarse_inv @ b
        x = np.zeros_like(b) if x is None else x
        x = L["smooth"](b, x, self.nu[0])
        r = L["R"] @ (b - L["A"] @ x)
        e = np.zeros_like(r)
        for _ in range(self.gamma):
            e = self.cycle(r, e if l + 1 < len(self.levels) - 1 else None, l + 1)
        x = x + L["P"] @ e
        return L["smooth"](b, x, self.nu[1], reverse=True)

    project = None

    def factor(self, n_it=30, seed=1, project=None):
        project = project or self.project
        """Asymptotic residual reduction per cycle for A x = 0 from a random start."""
        A = self.levels[0]["A"]
        x = np.random.default_rng(seed).standard_normal(A.shape[0])
        if project is not None:
            x = project(x)
        rates = []
        for _ in range(n_it):
            r_before = np.linalg.norm(A @ x)
            x = self.cycle(np.zeros_like(x), x)
            if project is not None:
                x = project(x)
            r_after = np.linalg.norm(A @ x)
            if r_before > 0:
                rates.append(r_after / r_before)
            if r_after < 1e-250 or np.linalg.norm(x) == 0:
                break
            x = x / np.linalg.norm(x)   # the iteration is linear: rescaling keeps the factor
        tail = rates[len(rates) // 2:]
        return float(np.exp(np.mean(np.log(np.maximum(tail, 1e-300)))))

    def krylov(self, b, rtol=1e-8, symmetric=False, maxiter=200):
        A = self.levels[0]["A"]
        M = spla.LinearOperator(A.shape, matvec=lambda r: self.cycle(r))
        count = [0]

        def cb(_):
            count[0] += 1

        if symmetric:
            x, info = spla.cg(A, b, rtol=rtol, M=M, maxiter=maxiter, callback=cb)
        else:
            x, info = spla.gmres(A, b, rtol=rtol, M=M, restart=maxiter, maxiter=maxiter, callback=cb,
                                 callback_type="pr_norm")
        return count[0], np.linalg.norm(b - A @ x) / np.linalg.norm(b)


def hierarchy(cx, n_min=4, semi=None):
    out = [cx]
    while min(out[-1].ax.N if semi != "y" else 10**9, out[-1].ay.N if semi != "x" else 10**9) > n_min:
        out.append(out[-1].coarse(semi))
    return out
