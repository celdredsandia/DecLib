"""The cross-paired collocation star in 1 to 3 dimensions, on periodic and bounded axes.

Reference coordinates xi are in wall units per axis (axis.py); the map takes the unit
coordinates s = xi / length. A k-form has one component per sorted tuple A of k axes; its
primal cochain lives on (edges along A) x (vertices along the other axes), its point values
on (points along A) x (vertices along the others), and the dual cochain of its Hodge dual on
(points along A) x (dual edges along the others). Orientation signs are left out: the dual
cochain of component A is the integral of (kappa alpha)_A over the dual cell.

    G_A   = prod_{a in A} S_a              cochain -> point values
    H_A   = prod_{a in A} Hc_a prod_{a not in A} Hn_a
    T                                      point values -> point values of kappa alpha
    mass  = G^T H T G                      (symmetric)
    star  = (prod_{a not in A} St_a^-1) T G
    pairT = G^T H prod_{a not in A} St_a   (P^T; mass = pairT star)

kappa_AB = det J det((J^-1 K J^-T)[A, B]) (K = material tensor, identity by default; for
K = 1 this is sqrt(g) times the compound matrix of the inverse metric).

Metric stencils T ('ma' = Averaged, 'col' = Collocated), with I_{A<-B} the interpolation
from the points of B to the points of A (Ixc along A \\ B, Icx along B \\ A):

    ma : (T a)_A = kappa_AA a_A + 1/2 sum_{B != A} [kappa_AB(p_A) I_{A<-B} a_B + I_{A<-B} (kappa_AB(p_B) a_B)]
    col: (T a)_A = 1/m sum_C I_{A<-C} sum_B kappa_AB(p_C) I_{C<-B} a_B
    split: kappa = diag(s) / m + kappa_r with s_A = 1 / (kappa^-1)_AA (so kappa_r is positive
           semidefinite and smooth in kappa); the first part at the component's own points,
           kappa_r collocated as in 'col'. Positive definite on every valid map, like 'col'.

Both are symmetric in the norms H because Hc Ixc = (Hn Icx)^T on every axis. NumPy only.
"""
import itertools

import numpy as np

GL = {q: np.polynomial.legendre.leggauss(q) for q in (6, 8, 10, 12)}


def along(M, X, a, n):
    """Apply the matrix M along grid axis a of X (the last n dimensions are the grid)."""
    ax = X.ndim - n + a
    return np.moveaxis(np.tensordot(M, X, axes=(1, ax)), 0, ax)


def solve_along(M, X, a, n):
    ax = X.ndim - n + a
    Y = np.moveaxis(X, ax, 0)
    sh = Y.shape
    return np.moveaxis(np.linalg.solve(M, Y.reshape(sh[0], -1)).reshape((M.shape[0],) + sh[1:]), 0, ax)


def scale(v, X, a, n):
    shape = [1] * n
    shape[a] = len(v)
    return X * v.reshape(shape)


# ---------------------------------------------------------------- maps
class Map:
    """x = A s + a p(s) on the unit cube, p_i = [g_i sin(w s_i) prod_{j != i} cos(w s_j) + 1/2 sum_{j != i} sin(w s_j)] / w.

    A = 1 + sigma U (U strictly upper triangular) is a global shear. w = 2 pi m makes the
    distortion periodic; any other w gives a smooth map of the box."""
    U = np.array([[0, 1.0, 0.5], [0, 0, -0.7], [0, 0, 0]])
    GAM = np.array([1.0, 0.8, 0.9])

    def __init__(self, n, sigma=0.0, a=0.0, w=2 * np.pi):
        self.n, self.sigma, self.a, self.w = n, sigma, a, w
        self.A = np.eye(n) + sigma * self.U[:n, :n]

    def p(self, s):
        n, w = self.n, self.w
        out = []
        for i in range(n):
            t = self.GAM[i] * np.sin(w * s[i])
            for j in range(n):
                if j != i:
                    t = t * np.cos(w * s[j])
            for j in range(n):
                if j != i:
                    t = t + 0.5 * np.sin(w * s[j])
            out.append(t / w)
        return out

    def dp(self, s):
        """dp[i][j] = d p_i / d s_j."""
        n, w = self.n, self.w
        out = [[None] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if j == i:
                    t = self.GAM[i] * np.cos(w * s[i])
                    for l in range(n):
                        if l != i:
                            t = t * np.cos(w * s[l])
                else:
                    t = -self.GAM[i] * np.sin(w * s[i]) * np.sin(w * s[j])
                    for l in range(n):
                        if l not in (i, j):
                            t = t * np.cos(w * s[l])
                    t = t + 0.5 * np.cos(w * s[j])
                out[i][j] = t
        return out

    def x(self, s):
        p = self.p(s)
        return [sum(self.A[i, j] * s[j] for j in range(self.n)) + self.a * p[i] for i in range(self.n)]

    def jac(self, s):
        """J[..., i, j] = d x_i / d s_j."""
        dp = self.dp(s)
        shape = np.broadcast(*s).shape
        J = np.empty(shape + (self.n, self.n))
        for i in range(self.n):
            for j in range(self.n):
                J[..., i, j] = self.A[i, j] + self.a * dp[i][j]
        return J


def minor(M, A, B):
    """det of M[..., A, B] for index tuples A, B (1 for the empty tuple)."""
    if len(A) == 0:
        return np.ones(M.shape[:-2])
    return np.linalg.det(M[..., np.array(A)[:, None], np.array(B)[None, :]])


# ---------------------------------------------------------------- the star
class Star:
    def __init__(self, axes, mp, version="ma", material=None, jacobian=None, dual_panels=1):
        """axes: list of axis.Axis; mp: Map; material(x list) -> scalar array or (..., n, n) tensor;
        jacobian(s list) -> J replaces mp.jac in the star (a discrete metric); the true cochains
        always use mp.jac. dual_panels: quadrature panels per dual edge (2 for a piecewise map,
        whose elements meet in the middle of the dual cells)."""
        self.axes, self.mp, self.version = axes, mp, version
        self.n = n = len(axes)
        self.material = material
        self.jacobian = jacobian or mp.jac
        self.dual_panels = dual_panels
        self.L = np.array([ax.length for ax in axes])
        self._kap = {}
        self.comps = {k: list(itertools.combinations(range(n), k)) for k in range(n + 1)}

    # ---- point sets
    def coords(self, A, kinds=None):
        """Unit coordinates of the point set of component A ('c' along A, 'x' elsewhere), broadcastable."""
        out = []
        for a, ax in enumerate(self.axes):
            v = (ax.c if a in A else ax.x) / ax.length
            shape = [1] * self.n
            shape[a] = len(v)
            out.append(v.reshape(shape))
        return out

    def Jwall(self, s, exact=False):
        return (self.mp.jac(s) if exact else self.jacobian(s)) / self.L[None, :]          # d x / d xi

    def kappa(self, k, C):
        """{(iA, iB): array} of kappa_AB at the points of component C (a tuple of axes)."""
        key = (k, C)
        if key not in self._kap:
            s = self.coords(C)
            J = self.Jwall(s)
            det = np.linalg.det(J)
            Ji = np.linalg.inv(J)
            if self.material is None:
                Gi = Ji @ np.swapaxes(Ji, -1, -2)
            else:
                K = self.material(self.mp.x(s))
                K = np.asarray(K)
                if K.ndim == J.ndim:
                    Gi = Ji @ K @ np.swapaxes(Ji, -1, -2)
                else:
                    Gi = (Ji @ np.swapaxes(Ji, -1, -2)) * K[..., None, None]
            out = {}
            for iA, A in enumerate(self.comps[k]):
                for iB, B in enumerate(self.comps[k]):
                    out[(iA, iB)] = det * minor(Gi, A, B)
            self._kap[key] = out
        return self._kap[key]

    # ---- 1D pieces along the grid
    def G(self, A, f):
        for a in A:
            f = along(self.axes[a].S, f, a, self.n)
        return f

    def GT(self, A, f):
        for a in A:
            f = along(self.axes[a].S.T, f, a, self.n)
        return f

    def H(self, A, f):
        for a, ax in enumerate(self.axes):
            f = scale(ax.Hc if a in A else ax.Hn, f, a, self.n)
        return f

    def interp(self, A, B, f):
        """I_{A<-B}: values at the points of B to the points of A."""
        for a in range(self.n):
            if a in A and a not in B:
                f = along(self.axes[a].Ixc, f, a, self.n)
            elif a in B and a not in A:
                f = along(self.axes[a].Icx, f, a, self.n)
        return f

    def T(self, k, al):
        comps = self.comps[k]
        m = len(comps)
        out = []
        if self.version == "ma":
            for iA, A in enumerate(comps):
                kA = self.kappa(k, A)
                t = kA[(iA, iA)] * al[iA]
                for iB, B in enumerate(comps):
                    if iB != iA:
                        kB = self.kappa(k, B)
                        t = t + 0.5 * (kA[(iA, iB)] * self.interp(A, B, al[iB])
                                       + self.interp(A, B, kB[(iA, iB)] * al[iB]))
                out.append(t)
            return out
        split = self.version == "split"
        vals = {}
        for iC, C in enumerate(comps):
            kC = self.kappa(k, C)
            e = [self.interp(C, B, al[iB]) for iB, B in enumerate(comps)]
            vals[iC] = [sum(kC[(iA, iB)] * e[iB] for iB in range(m)) for iA in range(m)]
            if split:   # collocate kappa - diag(s) / m only
                sC = self.schur(k, C)
                vals[iC] = [vals[iC][iA] - sC[iA] / m * e[iA] for iA in range(m)]
        for iA, A in enumerate(comps):
            t = sum(self.interp(A, C, vals[iC][iA]) for iC, C in enumerate(comps)) / m
            if split:
                t = t + self.schur(k, A)[iA] / m * al[iA]
            out.append(t)
        return out

    def schur(self, k, C):
        """s_A = 1 / (kappa^-1)_AA at the points of component C: kappa >= diag(s) / m pointwise."""
        key = ("schur", k, C)
        if key not in self._kap:
            kap = self.kappa(k, C)
            m = len(self.comps[k])
            shape = np.broadcast(*[kap[(i, j)] for i in range(m) for j in range(m)]).shape
            Kp = np.empty(shape + (m, m))
            for i in range(m):
                for j in range(m):
                    Kp[..., i, j] = kap[(i, j)]
            Ki = np.linalg.inv(Kp)
            self._kap[key] = [1.0 / Ki[..., i, i] for i in range(m)]
        return self._kap[key]

    def points(self, k, c):
        return [self.G(A, c[i]) for i, A in enumerate(self.comps[k])]

    def mass(self, k, c):
        t = self.T(k, self.points(k, c))
        return [self.GT(A, self.H(A, t[i])) for i, A in enumerate(self.comps[k])]

    def star(self, k, c):
        t = self.T(k, self.points(k, c))
        out = []
        for i, A in enumerate(self.comps[k]):
            f = t[i]
            for a in range(self.n):
                if a not in A:
                    f = solve_along(self.axes[a].St, f, a, self.n)
            out.append(f)
        return out

    def pairT(self, k, f):
        out = []
        for i, A in enumerate(self.comps[k]):
            g = f[i]
            for a in range(self.n):
                if a not in A:
                    g = along(self.axes[a].St, g, a, self.n)
            out.append(self.GT(A, self.H(A, g)))
        return out

    # ---- exterior derivative on primal cochains and its transpose
    def d(self, k, c):
        out = []
        for C in self.comps[k + 1]:
            t = 0
            for j, a in enumerate(C):
                A = tuple(b for b in C if b != a)
                t = t + (-1) ** j * along(self.axes[a].d, c[self.comps[k].index(A)], a, self.n)
            out.append(t)
        return out

    def dT(self, k, e):
        """Transpose of d on k-cochains: (k + 1)-cochain space -> k-cochain space."""
        out = [0] * len(self.comps[k])
        for iC, C in enumerate(self.comps[k + 1]):
            for j, a in enumerate(C):
                A = tuple(b for b in C if b != a)
                i = self.comps[k].index(A)
                out[i] = out[i] + (-1) ** j * along(self.axes[a].d.T, e[iC], a, self.n)
        return out

    # ---- true cochains by Gauss quadrature
    def _cells(self, A, dual):
        """Lower ends and lengths (wall units) of the integration cells along each axis, or the fixed points."""
        lo, ln = [], []
        for a, ax in enumerate(self.axes):
            if not dual:
                if a in A:      # primal edges
                    x = ax.x if not ax.periodic else np.append(ax.x, ax.length)
                    lo.append(x[:-1]); ln.append(np.diff(x))
                else:
                    lo.append(ax.x); ln.append(None)
            else:
                if a in A:      # dual vertices
                    lo.append(ax.c); ln.append(None)
                else:           # dual edges
                    c = ax.c if not ax.periodic else np.append(ax.c[-1] - ax.length, ax.c)
                    lo.append(c[:-1]); ln.append(np.diff(c))
        return lo, ln

    def integrate(self, A, fun, dual=False, q=8):
        """Integral of fun(s list) over the cells of component A (primal k-cells or the dual cells crossing them)."""
        n = self.n
        gx, gw = GL[q]
        lo, ln = self._cells(A, dual)
        nq = sum(l is not None for l in ln)
        sub = self.dual_panels if dual else 1
        total = 0
        for panel in itertools.product(range(sub), repeat=nq):
            s, w = [], 1.0
            iq = 0
            for a in range(n):
                shape = [1] * (n + nq)
                shape[a] = len(lo[a])
                v = lo[a].reshape(shape)
                if ln[a] is not None:
                    qs = [1] * (n + nq)
                    qs[n + iq] = q
                    step = ln[a].reshape(shape) / sub
                    v = v + step * (panel[iq] + ((gx + 1) / 2).reshape(qs))
                    w = w * step * (gw / 2).reshape(qs)
                    iq += 1
                s.append(v / self.axes[a].length)
            val = fun(s) * w
            total = total + (val.sum(axis=tuple(range(n, n + nq))) if nq
                             else np.broadcast_to(val, tuple(len(l) for l in lo)).copy())
        return total

    def cochains(self, k, alpha, q=8):
        """Primal cochains of the k-form with reference components alpha(s) -> list, and the dual cochains of its dual.

        The reference components are those in wall units (alpha_A d xi^A)."""
        comps = self.comps[k]

        def comp(i):
            return lambda s: alpha(s)[i]

        def dualcomp(i):
            def f(s):
                J = self.Jwall(s, exact=True)
                det = np.linalg.det(J)
                Ji = np.linalg.inv(J)
                if self.material is None:
                    Gi = Ji @ np.swapaxes(Ji, -1, -2)
                else:
                    K = np.asarray(self.material(self.mp.x(s)))
                    Gi = Ji @ K @ np.swapaxes(Ji, -1, -2) if K.ndim == J.ndim else (Ji @ np.swapaxes(Ji, -1, -2)) * K[..., None, None]
                al = alpha(s)
                return det * sum(minor(Gi, comps[i], B) * al[iB] for iB, B in enumerate(comps))
            return f

        prim = [self.integrate(A, comp(i), False, q) for i, A in enumerate(comps)]
        dual = [self.integrate(A, dualcomp(i), True, q) for i, A in enumerate(comps)]
        return prim, dual

    def primal(self, k, alpha, q=8):
        return [self.integrate(A, (lambda s, i=i: alpha(s)[i]), False, q) for i, A in enumerate(self.comps[k])]

    def pullback(self, k, phys):
        """Reference components (wall units) of the k-form with physical components phys(x list) -> list over comps."""
        comps = self.comps[k]

        def alpha(s):
            J = self.Jwall(s, exact=True)
            a = phys(self.mp.x(s))
            return [sum(a[iC] * minor(J, C, B) for iC, C in enumerate(comps)) for B in comps]
        return alpha


# ---------------------------------------------------------------- helpers
def dot(a, b):
    return sum(np.sum(x * y) for x, y in zip(a, b))


def lin(a, x, b, y):
    return [a * u + b * v for u, v in zip(x, y)]


def maxnorm(a):
    return max(np.max(np.abs(x)) for x in a)


def cg(apply, b, tol=1e-13, maxit=40000, precond=None):
    """Conjugate gradients on lists of arrays."""
    x = [np.zeros_like(v) for v in b]
    r = [v.copy() for v in b]
    z = precond(r) if precond else r
    p = [v.copy() for v in z]
    rz = dot(r, z)
    b2 = dot(b, b)
    for it in range(maxit):
        Ap = apply(p)
        al = rz / dot(p, Ap)
        x = lin(1, x, al, p)
        r = lin(1, r, -al, Ap)
        if dot(r, r) < tol ** 2 * b2:
            break
        z = precond(r) if precond else r
        rzn = dot(r, z)
        p = lin(1, z, rzn / rz, p)
        rz = rzn
    return x, it + 1


def dense(apply, shapes):
    """Matrix of a linear map on lists of arrays with the given shapes (the map must accept a leading batch axis)."""
    sizes = [int(np.prod(s)) for s in shapes]
    N = sum(sizes)
    eye = np.eye(N)
    off = np.cumsum([0] + sizes)
    inp = [eye[:, off[i]:off[i + 1]].reshape((N,) + tuple(s)) for i, s in enumerate(shapes)]
    out = apply(inp)
    return np.concatenate([o.reshape(N, -1) for o in out], axis=1).T


def rates(e, ns=None):
    e = np.asarray(e, dtype=float)
    if ns is None:
        return " ".join(f"{x:5.2f}" for x in np.log2(e[:-1] / e[1:]))
    ns = np.asarray(ns, dtype=float)
    return " ".join(f"{x:5.2f}" for x in np.log(e[:-1] / e[1:]) / np.log(ns[1:] / ns[:-1]))


def row(label, e, ns=None, width=44):
    print(f"  {label:{width}s}", " ".join(f"{x:9.2e}" for x in e), "  rates", rates(e, ns), flush=True)
