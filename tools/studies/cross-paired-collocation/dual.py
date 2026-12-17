"""The collocation star with the metric on the dual side (plans/TODO-dual-collocation-star.md, step 1).

For primal k-cells spanning the axes A, the dual-side star maps the dual cochain of
component A (points along A, dual edges along the others; on a bounded axis the points
include the two walls, whose values are natural data) to the primal cochain:

    G~      = prod_{b not in A} St_b                dual cell integrals -> point values
    T~                                              point stencil of kappa~ = kappa^-1 (pointwise)
    star~   = prod_{a in A} S_int,a^-1 E_a^T  T~ G~ (E^T keeps the interior points, S_int = E^T S)
    M~      = G~^T E^T (H T~) E G~ ,    P_int star~ = M~   (P^T = colloc.Star.pairT)

On a periodic axis S_int = S = D. The natural data (the wall points of the argument) enter
only through the cross terms of T~. Orientation signs are left out as in colloc.py.

Order 2 (the metric-averaged star, B.7 of the plan) is modelled by the same construction
with S = St = 1: a point stencil with two-point interpolations, Hn = 1/2 at wall vertices,
and two wall rules for the interpolation from points to a wall vertex: 'b' the norm-adjoint
rule (the nearest centre; the wall point has weight 0 in Hc, so the natural data are not
read) and 'a' the wall point itself (natural data read; not adjoint).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 dual.py            # all sections
    python3 dual.py --quick
    python3 dual.py A C                                                 # chosen sections
"""
import sys
import time

import numpy as np

from axis import Axis, gen
from colloc import Map, Star, along, cg, dense, dot, lin, maxnorm, row, scale, solve_along
from periodic import smooth_form, waves
from polynomial import PiecewiseMap
from walls import chebyshev_solve, split

W = 3.0
NAMES = {"uniform_primal": "UniformPrimal", "uniform_dual": "UniformDual", "periodic": "periodic"}
QUICK = "--quick" in sys.argv


# ---------------------------------------------------------------- order-2 bounded axis
class Axis2:
    """Order-2 bounded axis on the UniformPrimal layout (see the module docstring)."""

    def __init__(self, N, rule="b"):
        self.N, self.order, self.kind, self.periodic = N, 2, "uniform_primal", False
        self.x, self.c = gen.positions(N, "uniform_primal")
        self.length = self.x[-1]
        self.d = np.diff(np.eye(N + 1), axis=0)
        self.dt = np.diff(np.eye(N + 2), axis=0)
        self.Hc = np.ones(N + 2)
        self.Hc[[0, -1]] = 0.0
        self.Hn = np.ones(N + 1)
        self.Hn[[0, -1]] = 0.5
        self.S = np.zeros((N + 2, N))
        self.S[1:-1] = np.eye(N)
        self.S[0, 0] = self.S[-1, -1] = 1.0
        self.St = np.diag(1.0 / self.Hn)
        self.Ixc = np.zeros((N + 2, N + 1))
        self.Ixc[0, 0] = self.Ixc[-1, -1] = 1.0
        for k in range(1, N + 1):
            self.Ixc[k, k - 1] = self.Ixc[k, k] = 0.5
        self.Icx = (self.Ixc * self.Hc[:, None]).T / self.Hn[:, None]
        if rule == "a":
            self.Icx[0] = 0.0
            self.Icx[-1] = 0.0
            self.Icx[0, 0] = self.Icx[-1, -1] = 1.0
        self.B = gen.boundary_operator(N)

    @property
    def nx(self):
        return len(self.x)

    @property
    def nc(self):
        return len(self.c)


def make_axes(n, N, order, kind, rule="b"):
    if kind == "periodic":
        return [Axis(N, order) for _ in range(n)]
    if order == 2:
        return [Axis2(N, rule) for _ in range(n)]
    return [Axis(N, order, kind) for _ in range(n)]


# ---------------------------------------------------------------- the dual-side star
class DualStar(Star):
    """colloc.Star with the metric on the dual side: kappa is replaced by its pointwise inverse."""

    def kappa(self, k, C):
        key = ("inv", k, C)
        if key not in self._kap:
            kap = Star.kappa(self, k, C)
            m = len(self.comps[k])
            shape = np.broadcast(*kap.values()).shape
            Kp = np.empty(shape + (m, m))
            for (i, j), v in kap.items():
                Kp[..., i, j] = v
            Ki = np.linalg.inv(Kp)
            self._kap[key] = {(i, j): Ki[..., i, j] for i in range(m) for j in range(m)}
        return self._kap[key]

    def _take(self, f, a, idx):
        sl = [slice(None)] * f.ndim
        sl[f.ndim - self.n + a] = idx
        return f[tuple(sl)]

    def interior(self, f, a):
        return f if self.axes[a].periodic else self._take(f, a, slice(1, -1))

    def Sint(self, a):
        ax = self.axes[a]
        return ax.S if ax.periodic else ax.S[1:-1]

    def wall_count(self, A):
        """Number of wall coordinates of each entry of a dual cochain of component A (shape of the dual cochain)."""
        cnt = 0
        for a, ax in enumerate(self.axes):
            nd = ax.nc if a in A else ax.nc - (0 if ax.periodic else 1)
            v = np.zeros(nd, int)
            if a in A and not ax.periodic:
                v[[0, -1]] = 1
            shape = [1] * self.n
            shape[a] = nd
            cnt = cnt + v.reshape(shape)
        return cnt

    def natural(self, k, f, mode):
        if mode == "exact":
            return f
        out = []
        for i, A in enumerate(self.comps[k]):
            w = self.wall_count(A)
            keep = (w == 0) if mode == "zero" else (w <= 1)
            out.append(np.where(keep, f[i], 0.0))
        return out

    def dstar(self, k, f, natural="exact", sint=None):
        """Dual -> primal; sint(a, v) replaces the solve with S_int along axis a (Chebyshev)."""
        f = self.natural(k, f, natural)
        g = []
        for i, A in enumerate(self.comps[k]):
            v = f[i]
            for b in range(self.n):
                if b not in A:
                    v = along(self.axes[b].St, v, b, self.n)
            g.append(v)
        t = self.T(k, g)
        out = []
        for i, A in enumerate(self.comps[k]):
            v = t[i]
            for a in A:
                v = self.interior(v, a)
                v = sint(a, v) if sint else solve_along(self.Sint(a), v, a, self.n)
            out.append(v)
        return out

    def pair(self, k, x):
        """P applied to primal cochains: the dual-shaped vector with dot(x, pairT(f)) = dot(pair(x), f)."""
        out = []
        for i, A in enumerate(self.comps[k]):
            g = self.H(A, self.G(A, x[i]))
            for b in range(self.n):
                if b not in A:
                    g = along(self.axes[b].St.T, g, b, self.n)
            out.append(g)
        return out

    def dual_shapes(self, k):
        return [tuple(ax.nc if a in A else ax.nc - (0 if ax.periodic else 1) for a, ax in enumerate(self.axes))
                for A in self.comps[k]]

    def random_interior(self, k, seed):
        rng = np.random.default_rng(seed)
        return [np.where(self.wall_count(A) == 0, rng.normal(size=s), 0.0)
                for A, s in zip(self.comps[k], self.dual_shapes(k))]

    def asymmetry(self, k):
        y, z = self.random_interior(k, 5), self.random_interior(k, 6)
        a = dot(self.dstar(k, y), self.pairT(k, z))
        b = dot(self.dstar(k, z), self.pairT(k, y))
        return abs(a - b) / abs(a)


def form_for(st, k):
    n = st.n
    return st.pullback(k, lambda x: [np.cos(1.7 * x[0] + 0.4 * i + (0.9 * x[-1] if n > 1 else 0)) + 0.3 * i
                                     for i in range(len(st.comps[k]))])


def dual_rates(n, k, order, kind, version, ns, mp, natural="exact", rule="b", periodic_form=False):
    """Relative max errors of star~ (true dual cochains -> true primal cochains) near walls and in the
    middle half, the round trip star~ star - 1, and the asymmetry in the interior pairing."""
    wall, mid, trip, asym = [], [], [], 0.0
    for N in ns:
        axes = make_axes(n, N, order, kind, rule)
        st = DualStar(axes, mp, version)
        al = st.pullback(k, smooth_form(mp, k)) if periodic_form else form_for(st, k)
        c, f = st.cochains(k, al, q=8 if n < 3 else 6)
        s = st.dstar(k, f, natural)
        sc = maxnorm(c)
        w = m = 0.0
        for a, b in zip(s, c):
            if kind == "periodic":
                ew = em = np.abs(a - b).max()
            else:
                ew, em = split(a - b, None)
            w, m = max(w, ew / sc), max(m, em / sc)
        wall.append(w)
        mid.append(m)
        if order > 2:
            prim = Star(axes, mp, version)
            back = st.dstar(k, prim.star(k, c))
            trip.append(max(np.abs(a - b).max() for a, b in zip(back, c)) / sc)
        asym = max(asym, st.asymmetry(k))
    return wall, mid, trip, asym


# ---------------------------------------------------------------- A. tables
def section_A():
    print("A. the interior rows of S (wall units): conditioning and the Chebyshev iteration for S_int")
    for kind in gen.LAYOUTS:
        for order in (4, 6):
            N = 48
            ax = Axis(N, order, kind)
            Si = ax.S[1:-1]
            ev = np.linalg.eigvals(Si)
            lower = max(i - j for i in range(N) for j in range(N) if abs(Si[i, j]) > 1e-15)
            upper = max(j - i for i in range(N) for j in range(N) if abs(Si[i, j]) > 1e-15)
            b = np.random.default_rng(0).normal(size=N)
            _, its = chebyshev_solve(Si, b, ev.real.min(), ev.real.max())
            lo, hi, m, imag = gen.interior_chebyshev(order, kind)
            print(f"  {NAMES[kind]} order {order}: cond {np.linalg.cond(Si):.2f}, bands {lower} below / {upper} above, "
                  f"eigenvalues real part [{ev.real.min():.3f}, {ev.real.max():.3f}], imaginary up to {np.abs(ev.imag).max():.3f}")
            print(f"      Chebyshev iteration on that interval: {its} iterations to 1e-14 at N = 48; fixed polynomial for "
                  f"every N from {gen.collocation_min_cells(order, kind)}: interval [{lo:.4f}, {hi:.4f}], {m} terms "
                  f"(S~: {gen.dual_chebyshev(order, kind)[2]})")
    print()


# ---------------------------------------------------------------- B, C. rates
def section_B():
    mp2 = Map(2, 0.5, 0.25)
    mp3 = Map(3, 0.4, 0.2)
    ns2 = [16, 32, 64] if QUICK else [16, 32, 64, 128]
    ns3 = [8, 16] if QUICK else [8, 16, 32]
    print("B. periodic maps of periodic.py (2D sigma 0.5 a 0.25, 3D sigma 0.4 a 0.2): star~ of the true dual cochains")
    print("   against the true primal cochains, relative max error; round trip star~ star - 1; asymmetry in P")
    for n, mp, ns in [(2, mp2, ns2), (3, mp3, ns3)]:
        print(f"   {n}D (N = {ns})")
        for k in range(n + 1):
            for order, version in [(4, "ma"), (4, "col"), (4, "split"), (6, "ma"), (6, "col")]:
                if (k in (0, n) or n == 3 and k == 2) and version != "ma" or (n == 3 and version == "col" and order == 6):
                    continue
                w, m, tr, asym = dual_rates(n, k, order, "periodic", version, ns, mp, periodic_form=True)
                row(f"k = {k}, order {order} '{version}' (asym {asym:.0e})", w)
                row("   round trip star~ star - 1", tr)
    print()


def section_C():
    mp1 = Map(1, 0.0, 0.3, W)
    mp2 = Map(2, 0.3, 0.2, W)
    mp3 = Map(3, 0.3, 0.15, W)
    cases = [(kind, order) for kind in gen.LAYOUTS for order in (4, 6)]
    print("C. walls (maps of walls.py, w = 3): star~ of the true dual cochains with exact natural data, relative max")
    print("   error near walls (8 rows) and in the middle half; asymmetry in the interior pairing")
    for n, mp in [(1, mp1), (2, mp2), (3, mp3)]:
        for kind, order in cases:
            if n == 1:
                ns = [32, 64, 128, 256] if not QUICK else [32, 64, 128]
            elif n == 2:
                ns = ([16, 32, 64] if order == 4 else [24, 48, 96]) if not QUICK else ([16, 32] if order == 4 else [24, 48])
            else:
                ns = ([12, 16, 24] if order == 4 else [20, 28, 40]) if not QUICK else ([12, 16] if order == 4 else [20, 28])
            print(f"   {n}D {NAMES[kind]} order {order} (N = {ns})")
            for k in range(1, n + 1):
                for version in ("ma", "col", "split") if (n == 2 and k == 1) else ("ma",):
                    w, m, tr, asym = dual_rates(n, k, order, kind, version, ns, mp)
                    row(f"k = {k} '{version}' near walls (asym {asym:.0e})", w, ns)
                    row("   middle half", m, ns)
                    if n > 1 and k < n and version == "ma":
                        for mode in ("zero", "corners"):
                            if mode == "corners" and k < 2:
                                continue
                            w2 = dual_rates(n, k, order, kind, version, ns, mp, natural=mode)[0]
                            row(f"   natural data {'zero' if mode == 'zero' else 'zero on edges and corners'}", w2, ns)
    print()


# ---------------------------------------------------------------- D. positivity
def positivity(n, k, order, kind, version, N, mp, dual=True, rule="b"):
    """Smallest eigenvalue of H^1/2 T H^-1/2 on the points the star uses (interior along A on the dual side),
    against the smallest eigenvalue of kappa (or kappa~) there, and the asymmetry."""
    axes = make_axes(n, N, order, kind, rule)
    st = (DualStar if dual else Star)(axes, mp, version)
    shapes = [tuple(ax.nc if a in A else ax.nx for a, ax in enumerate(st.axes)) for A in st.comps[k]]
    Tm = dense(lambda al: st.T(k, al), shapes)
    h = np.concatenate([st.H(A, np.ones(s)).ravel() for A, s in zip(st.comps[k], shapes)])
    keep = []
    for A, s in zip(st.comps[k], shapes):
        m = np.ones(s, bool)
        if dual:
            for a in A:
                if not st.axes[a].periodic:
                    sl = [slice(None)] * n
                    sl[a] = [0, -1]
                    m[tuple(sl)] = False
        keep.append(m.ravel())
    keep = np.concatenate(keep) & (h > 0)
    Tm, h = Tm[np.ix_(keep, keep)], h[keep]
    Sm = np.sqrt(h)[:, None] * Tm / np.sqrt(h)[None, :]
    asym = np.abs(Sm - Sm.T).max() / np.abs(Sm).max()
    lam = np.linalg.eigvalsh((Sm + Sm.T) / 2).min()
    kmin = np.inf
    m = len(st.comps[k])
    for C, s in zip(st.comps[k], shapes):
        kap = st.kappa(k, C)
        Kp = np.empty(s + (m, m))
        for i in range(m):
            for j in range(m):
                Kp[..., i, j] = np.broadcast_to(kap[(i, j)], s)
        kmin = min(kmin, np.linalg.eigvalsh(Kp).min())
    J = st.Jwall(st.coords(()))
    g = np.swapaxes(J, -1, -2) @ J
    ang = min(np.degrees(np.arccos(np.abs(g[..., a, b]) / np.sqrt(g[..., a, a] * g[..., b, b]))).min()
              for a in range(n) for b in range(a + 1, n))
    return ang, kmin, lam, asym


def section_D():
    print("D. positivity: smallest eigenvalue of H^1/2 T H^-1/2 on the points used, divided by the smallest")
    print("   eigenvalue of kappa (primal side) or kappa~ (dual side) there; negative = indefinite")
    maps = [(0.0, 0.0), (0.3, 0.2), (1.0, 0.0), (1.0, 0.3), (2.0, 0.2), (3.0, 0.15)]
    for kind, order in [("uniform_primal", 4), ("uniform_primal", 6), ("uniform_dual", 4), ("periodic", 4)]:
        print(f"  2D 1-forms, N = 20, {NAMES[kind]} order {order}:  sigma    a  angle   primal 'ma'   dual 'ma'  dual 'col'  dual 'split'")
        for sg, a in maps:
            mp = Map(2, sg, a, W if kind != "periodic" else 2 * np.pi)
            p = positivity(2, 1, order, kind, "ma", 20, mp, dual=False)
            r = [positivity(2, 1, order, kind, v, 20, mp) for v in ("ma", "col", "split")]
            print(f"   {'':44s}{sg:5.2f} {a:5.2f} {p[0]:6.1f}   {p[2] / p[1]:9.4f}  " + "  ".join(f"{x[2] / x[1]:10.4f}" for x in r),
                  flush=True)
    print("  3D, N = 8, UniformPrimal order 4, 'ma' (primal / dual), k = 1 and k = 2:")
    maps3 = [(0.4, 0.2), (1.0, 0.2), (2.0, 0.1), (3.0, 0.1)] if not QUICK else [(0.4, 0.2), (2.0, 0.1)]
    for sg, a in maps3:
        mp = Map(3, sg, a, W)
        out = []
        for k in (1, 2):
            p = positivity(3, k, 4, "uniform_primal", "ma", 8, mp, dual=False)
            d = positivity(3, k, 4, "uniform_primal", "ma", 8, mp)
            out.append(f"k = {k}: {p[2] / p[1]:8.4f} / {d[2] / d[1]:8.4f}")
        print(f"   sigma {sg:4.2f} a {a:4.2f} (angle {p[0]:5.1f}): " + "   ".join(out), flush=True)
    print()


# ---------------------------------------------------------------- E. dual-hosted 0-form problem
def dt_dual0(st, u):
    """d~ of a dual 0-form (point values, walls included) as dual cochains of the primal (n-1)-form components,
    with the Hodge signs of the components: component all \\ {a} gets (-1)^a dt_a u."""
    n = st.n
    out = []
    for A in st.comps[n - 1]:
        a = [b for b in range(n) if b not in A][0]
        out.append((-1) ** a * along(st.axes[a].dt, u, a, n))
    return out


def dt_dual0_T(st, F):
    n = st.n
    out = 0
    for A, f in zip(st.comps[n - 1], F):
        a = [b for b in range(n) if b not in A][0]
        out = out + (-1) ** a * along(st.axes[a].dt.T, f, a, n)
    return out


def dual_scalar_problem(n, order, kind, version, N, mp, natural="exact", rule="b"):
    """(-Lap + 1) u = f for dual 0-forms (point values), Dirichlet data at the wall points:
    d~^T P star~ d~ u + P star~ u = P star~ f on the interior points (symmetric by construction)."""
    st = DualStar(make_axes(n, N, order, kind, rule), mp, version)
    s = st.coords(tuple(range(n)))
    x = mp.x(s)
    Kv = waves(mp) if kind == "periodic" else \
        [(np.array([2.1, -1.3, 1.7])[:n], 1.0, 0.3), (np.array([-1.1, 2.6, 0.9])[:n], 0.5, 1.2)]
    u = sum(amp * np.cos(sum(K[i] * x[i] for i in range(n)) + ph) for K, amp, ph in Kv)
    f = sum(amp * (K @ K + 1) * np.cos(sum(K[i] * x[i] for i in range(n)) + ph) for K, amp, ph in Kv)
    shape = tuple(ax.nc for ax in st.axes)
    u = np.broadcast_to(u, shape).copy()
    f = np.broadcast_to(f, shape).copy()
    bd = st.wall_count(tuple(range(n))) > 0

    def A(v, nat=natural):
        F = dt_dual0(st, v)
        return dt_dual0_T(st, st.pair(n - 1, st.dstar(n - 1, F, nat))) + st.pair(n, st.dstar(n, [v]))[0]

    rhs = st.pair(n, st.dstar(n, [f]))[0]
    lift = np.where(bd, u, 0.0)
    rhs = np.where(bd, 0.0, rhs - A(lift))
    op = lambda v: [np.where(bd, 0.0, A(np.where(bd, 0.0, v[0]), "exact"))]
    sol, it = cg(op, [rhs])
    sol = sol[0] + lift
    v1, v2 = [np.where(bd, 0.0, np.random.default_rng(s).normal(size=shape)) for s in (1, 2)]
    asym = abs(dot([op([v1])[0]], [v2]) - dot([op([v2])[0]], [v1])) / abs(dot([op([v1])[0]], [v2]))
    return np.abs(sol - u).max() / np.abs(u).max(), it, asym


def section_E():
    print("E. (-Lap + 1) u = f for dual-hosted 0-forms with the dual-side stars, Dirichlet data at the wall points,")
    print("   relative max error at the points (CG iterations at the finest grid; asymmetry of the operator)")
    cases = [("periodic", Map(2, 0.5, 0.25), 2)] + [(k, Map(2, 0.3, 0.2, W), 2) for k in gen.LAYOUTS] + \
            [(k, Map(3, 0.3, 0.15, W), 3) for k in gen.LAYOUTS]
    for kind, mp, n in cases:
        for order in (4, 6):
            if n == 2:
                ns = ([16, 32, 64] if order == 4 else [24, 48, 96]) if not QUICK else ([16, 32] if order == 4 else [24, 48])
            else:
                ns = ([12, 16, 24] if order == 4 else [20, 28]) if not QUICK else ([12, 16] if order == 4 else [20, 28])
            for version in ("ma", "split") if n == 2 else ("ma",):
                r = [dual_scalar_problem(n, order, kind, version, N, mp) for N in ns]
                row(f"{n}D {NAMES[kind]} order {order} '{version}' ({r[-1][1]} it, asym {max(v[2] for v in r):.0e})",
                    [v[0] for v in r], ns, width=52)
    print()


# ---------------------------------------------------------------- F. Maxwell
def dt_dual(st, k, F):
    """d~ from dual cochains of primal (k+1)-form components to those of k-form components, with the signs of d."""
    n = st.n
    out = []
    for A in st.comps[k]:
        t = 0
        for C, f in zip(st.comps[k + 1], F):
            if set(A) <= set(C):
                a = [b for b in C if b not in A][0]
                t = t + (-1) ** C.index(a) * along(st.axes[a].dt, f, a, n)
        out.append(t)
    return out


def pec_mask(st):
    """Primal 1-cochains: False on the edges that lie in a wall (tangential E)."""
    out = []
    for (a,) in st.comps[1]:
        m = True
        for b, ax in enumerate(st.axes):
            if b != a and not ax.periodic:
                v = np.ones(ax.nx, bool)
                v[[0, -1]] = False
                sh = [1] * st.n
                sh[b] = ax.nx
                m = m & v.reshape(sh)
        out.append(m)
    return out


def dual_pec_mask(q):
    """Dual cochains of the primal 1-form components: False on the dual cells of the wall edges (the
    half dual cells along the other bounded axes), whose values are not part of the state under PEC."""
    out = []
    for (a,) in q.comps[1]:
        m = True
        for b, ax in enumerate(q.axes):
            if b != a and not ax.periodic:
                v = np.ones(ax.nc - 1, bool)
                v[[0, -1]] = False
                sh = [1] * q.n
                sh[b] = ax.nc - 1
                m = m & v.reshape(sh)
        out.append(m)
    return out


class Maxwell:
    """dB/dt = -d E, dD/dt = -d~ H with H = star B (primal side), and E from D by
    'dual'     : the dual-side star, D's natural data evolved by d~ and read by the cross terms,
    'dual0'    : the dual-side star, D's natural data dropped (linear in the interior),
    'dual-kept': as 'dual', with the dual cells of the wall edges kept in D,
    'primal'   : today's inverse M1^-1 P^T (CG; reads D's natural data).
    E is set to zero on the wall edges (PEC); on the dual side the dual cells of the wall edges are
    removed from D as well (without that the restricted star is not symmetric even at order 2)."""

    def __init__(self, n, order, kind, N, mp, mode, version="ma"):
        axes = make_axes(n, N, order, kind)
        self.p = Star(axes, mp, version)
        self.q = DualStar(axes, mp, version)
        self.n, self.mode = n, mode
        self.mask = pec_mask(self.p)
        self.dmask = dual_pec_mask(self.q)

    def state(self, D):
        if self.mode == "primal":
            return D
        D = self.q.natural(1, D, "zero") if self.mode == "dual0" else D
        if self.mode == "dual-kept":
            return D
        return [np.where(m, v, 0.0) for m, v in zip(self.dmask, D)]

    def E(self, D):
        if self.mode == "primal":
            b = self.p.pairT(1, D)
            M = lambda e: [np.where(m, v, 0.0) for m, v in zip(self.mask, self.p.mass(1, [np.where(m, v, 0.0) for m, v in zip(self.mask, e)]))]
            e, self.it = cg(M, [np.where(m, v, 0.0) for m, v in zip(self.mask, b)], tol=1e-14)
            return e
        e = self.q.dstar(1, self.state(D))
        return [np.where(m, v, 0.0) for m, v in zip(self.mask, e)]

    def rhs(self, B, D):
        E = self.E(D)
        H = self.p.star(2, B)
        dB = [-v for v in self.p.d(1, E)]
        dD = self.state([-v for v in dt_dual(self.q, 1, H)])
        return dB, dD

    def energy(self, B, D):
        return 0.5 * dot(self.p.pairT(2, self.p.star(2, B)), B) + 0.5 * dot(self.E(D), self.p.pairT(1, D))


def energy_rate(n, order, kind, N, mp, mode):
    """Relative rate of change of the energy along the semi-discrete flow at a random state (exact for a
    quadratic energy: central difference)."""
    mx = Maxwell(n, order, kind, N, mp, mode)
    rng = np.random.default_rng(7)
    B = [rng.normal(size=tuple(ax.N if a in C else ax.nx for a, ax in enumerate(mx.p.axes))) for C in mx.p.comps[2]]
    D = mx.state([rng.normal(size=s) for s in mx.q.dual_shapes(1)])
    dB, dD = mx.rhs(B, D)
    tau = 1e-3
    Wp = mx.energy(lin(1, B, tau, dB), lin(1, D, tau, dD))
    Wm = mx.energy(lin(1, B, -tau, dB), lin(1, D, -tau, dD))
    W0 = mx.energy(B, D)
    scale_ = np.sqrt(dot(dB, dB) + dot(dD, dD)) * np.sqrt(dot(B, B) + dot(D, D))
    return abs(Wp - Wm) / (2 * tau) / scale_, W0


def te_eigenvalues(order, kind, N, mp, mode, count=8):
    """2D: the first `count` nonzero eigenvalues omega^2 of E -> -E(d~ star d E) on the free edges."""
    mx = Maxwell(2, order, kind, N, mp, mode)
    p = mx.p
    shapes = [tuple(ax.N if a in A else ax.nx for a, ax in enumerate(p.axes)) for A in p.comps[1]]

    def op(e):
        e = [np.where(m, v, 0.0) for m, v in zip(mx.mask, e)]
        H = p.star(2, p.d(1, e))
        D = mx.state([-v for v in dt_dual(mx.q, 1, H)])
        if mode == "primal":
            b = p.pairT(1, D)
            return b                          # generalized problem: K e = lambda M1 e
        return [-v for v in mx.E(D)]

    keep = np.concatenate([np.broadcast_to(m, s).ravel() for m, s in zip(mx.mask, shapes)])
    K = dense(op, shapes)[np.ix_(keep, keep)]
    if mode == "primal":
        M = dense(lambda e: p.mass(1, e), shapes)[np.ix_(keep, keep)]
        lam = np.linalg.eigvals(np.linalg.solve(M, -K))
    else:
        lam = np.linalg.eigvals(K)
    imag = np.abs(lam.imag).max() / np.abs(lam).max()
    lam = lam.real
    big = np.abs(lam) > 1e-6 * np.abs(lam).max()
    if np.sum(lam[big]) < 0:
        lam = -lam
    neg = int(np.sum(lam[big] < 0))
    lam = np.sort(lam[big & (lam > 0)])
    return lam[:count], max(imag, float(neg))


def section_F():
    print("F. Maxwell with PEC walls: H = star B (primal side, 2-cells), E from D (1-cells) by the dual-side star")
    print("   ('dual': D's natural data evolved and read, the dual cells of the wall edges removed from D; 'dual-kept':")
    print("   those kept; 'dual0': natural data dropped) or today's CG with M1 ('primal').")
    print("   Energy W = <B, H>_P / 2 + <E, D>_P / 2: relative rate dW/dt / (|z| |dz/dt|) at a random state")
    for n, mp in [(2, Map(2, 0.3, 0.2, W)), (3, Map(3, 0.3, 0.15, W))]:
        for kind in ("periodic",) + tuple(gen.LAYOUTS):
            mpk = Map(n, 0.4, 0.2) if kind == "periodic" else mp
            for order in (4, 6):
                N = (16 if order == 4 else 20) if n == 2 else (12 if order == 4 else 20)
                rates_ = {m: energy_rate(n, order, kind, N, mpk, m)[0] for m in ("dual", "dual-kept", "dual0", "primal")}
                print(f"   {n}D {NAMES[kind]:13s} order {order}, N = {N}: " +
                      "   ".join(f"{m} {v:.1e}" for m, v in rates_.items()), flush=True)
    mp = Map(2, 0.3, 0.2, W)
    ns = [12, 16, 24, 32] if not QUICK else [12, 16, 24]
    print(f"   2D TE cavity eigenvalues omega^2 (first 8 nonzero), map sigma 0.3 a 0.2 w 3; reference: 'primal' order 6, N = 48")
    ref, _ = te_eigenvalues(6, "uniform_primal", 48 if not QUICK else 32, mp, "primal")
    print("     reference:", " ".join(f"{v:.6f}" for v in ref))
    for kind in gen.LAYOUTS:
        for order in (4, 6):
            for mode in ("dual", "dual-kept", "dual0", "primal"):
                errs, im = [], 0.0
                for N in ns:
                    lam, imag = te_eigenvalues(order, kind, N, mp, mode)
                    errs.append(np.abs(lam - ref).max() / ref.max())
                    im = max(im, imag)
                row(f"{NAMES[kind]} order {order} '{mode}' (max imag {im:.0e})", errs, ns, width=50)
    print("   cost of E from D in 3D (N = 16, UniformPrimal order 4, 'ma'): CG iterations with M1 (no preconditioner) for",
          end=" ")
    mx = Maxwell(3, 4, "uniform_primal", 16, Map(3, 0.3, 0.15, W), "primal")
    rng = np.random.default_rng(3)
    mx.E([rng.normal(size=s) for s in mx.q.dual_shapes(1)])
    lo, hi, m, _ = gen.interior_chebyshev(4, "uniform_primal")
    print(f"a random D: {mx.it}; the dual side: one sparse product and {m} Chebyshev terms along one axis")
    print()


# ---------------------------------------------------------------- G. polynomial geometries
def section_G():
    mp = Map(2, 0.5, 0.25)
    ns = [16, 32, 64] if QUICK else [16, 32, 64, 128]
    print(f"G. polynomial geometries (polynomial.py, 2D periodic map sigma 0.5 a 0.25, 'ma'): star~ of 1-forms, N = {ns}")
    for order in (4, 6):
        for deg, metric, name in [(0, "grid", "analytic map"), (1, "grid", "degree 1, grid differences"),
                                  (3, "grid", "degree 3, grid differences"), (3, "element", "degree 3, element Jacobian")]:
            errs = []
            for N in ns:
                pm = PiecewiseMap(mp, N, deg, metric) if deg else mp
                st = DualStar([Axis(N, order) for _ in range(2)], pm, "ma", jacobian=pm.star_jac if deg else None,
                              dual_panels=2 if deg else 1)
                c, f = st.cochains(1, st.pullback(1, smooth_form(mp, 1)))
                s = st.dstar(1, f)
                errs.append(max(np.abs(a - b).max() for a, b in zip(s, c)) / maxnorm(c))
            row(f"order {order}, {name}", errs)
    print()


# ---------------------------------------------------------------- H. order 2
def section_H():
    print("H. order 2 (the metric-averaged dual side, modelled as a point stencil; UniformPrimal walls).")
    print("   Wall rules for the interpolation from points to a wall vertex: 'b' norm-adjoint (natural data not")
    print("   read), 'a' the wall point (natural data read)")
    mp2p, mp2 = Map(2, 0.5, 0.25), Map(2, 0.3, 0.2, W)
    ns = [16, 32, 64] if QUICK else [16, 32, 64, 128]
    for k in (1, 2):
        w, m, _, asym = dual_rates(2, k, 2, "periodic", "ma", ns, mp2p, periodic_form=True)
        row(f"periodic 2D, k = {k} (asym {asym:.0e})", w, width=50)
    for rule in ("b", "a"):
        for k in (1, 2):
            w, m, _, asym = dual_rates(2, k, 2, "uniform_primal", "ma", ns, mp2, rule=rule)
            row(f"walls 2D rule '{rule}', k = {k}, near walls (asym {asym:.0e})", w, width=50)
            row("   middle half", m, width=50)
        if rule == "b":   # rule 'a' is not symmetric: no CG
            r = [dual_scalar_problem(2, 2, "uniform_primal", "ma", N, mp2, rule=rule) for N in ns]
            row(f"walls 2D rule '{rule}', dual 0-form Dirichlet (asym {max(v[2] for v in r):.0e})", [v[0] for v in r], width=50)
    for sg, a in [(0.3, 0.2), (1.0, 0.3), (2.0, 0.2), (3.0, 0.15)]:
        mp = Map(2, sg, a, W)
        p = positivity(2, 1, 2, "uniform_primal", "ma", 20, mp, dual=False)
        d = positivity(2, 1, 2, "uniform_primal", "ma", 20, mp, rule="b")
        print(f"   positivity 2D 1-forms N = 20, sigma {sg:4.2f} a {a:4.2f} (angle {p[0]:5.1f}): primal {p[2] / p[1]:8.4f}, "
              f"dual {d[2] / d[1]:8.4f}", flush=True)
    for mode in ("dual", "dual-kept", "dual0"):
        print(f"   Maxwell energy rate, 2D walls, '{mode}': {energy_rate(2, 2, 'uniform_primal', 16, mp2, mode)[0]:.1e}")
    print()


def main():
    t0 = time.time()
    chosen = [a for a in sys.argv[1:] if not a.startswith("-")] or list("ABCDEFGH")
    for s in chosen:
        globals()["section_" + s]()
        print(f"   [{time.time() - t0:.0f} s]\n", flush=True)


if __name__ == "__main__":
    main()
