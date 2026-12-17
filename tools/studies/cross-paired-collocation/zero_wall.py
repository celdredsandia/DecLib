"""A wall closure for the dual-side collocation star: SBP pairs with zero weight at the wall points.

FINDINGS 7.4: with walls at orders 4 and 6 the mixed-side Maxwell scheme (H = star B on the
primal side, E = star~ D on the dual side) does not conserve energy, because the adjointness
P^T dt + d^T P^T = boundary needs the full pairing, whose wall points carry the weight
Hc_wall > 0, while star~ is symmetric only in the pairing without the wall points. At order 2
Hc_wall = 0 and the scheme is energy-exact.

This script looks for SBP pairs of orders 4 and 6 with Hc_wall = 0: the wall point keeps no
derivative (row 0 of Q is zero), so Dc = Hc^-1 Q is defined on the interior points only and
S_int (interior rows of S) is the only part of S that enters a pairing. The conditions are
those of generate_sbp_star.conditions() plus Hc_0 = 0 and Q[0, :] = 0 (mirrored at the high wall).
The interpolations follow the rule of generate_sbp_star.interpolation_block() with the wall point
left out (row 0 of E = Hc Ixc is zero: no vertex reads the wall point; Ixc[0] = e_0, the wall
vertex, which sits at the wall point on both layouts).

    python3 zero_wall.py search [4|6]    # blocks: feasibility, weights, stiffness
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 zero_wall.py A   # one section (A to E, 1 to 10 min each)

Sections: A tables, B star rates on both sides, C positivity, D scalar problems, E Maxwell with
PEC walls (energy, TE cavity eigenvalues), each against the generator's tables. Results in
results-zero-wall.txt, conclusions in FINDINGS.md section 7.6.

ZAxis has the attributes of axis.Axis, so colloc.Star and dual.DualStar run on it unchanged.
NumPy only.
"""
import hashlib
import inspect
import os
import pickle
import sys
import tempfile
import time

import numpy as np

from axis import gen

ORDERS = (4, 6)


def zw_conditions(order, m, n, layout, degrees, N=40):
    A, b = gen.conditions(order, m, n, layout, degrees, N)
    nq, nu = m * n, m * n + m + n
    extra = []
    for j in range(n):            # Q[0, j] = 0
        a = np.zeros(nu)
        a[j] = 1
        extra.append(a)
    a = np.zeros(nu)              # Hc_0 = 0
    a[nq] = 1
    extra.append(a)
    return np.vstack([A, extra]), np.concatenate([b, np.zeros(len(extra))])


def zw_operators(N, order, blk):
    """Q, Hc, Hn on N cells (wall units), mirrored at the high wall; Hc[0] = Hc[-1] = 0."""
    return gen.operators(N, order, blk)


def zw_factors(N, order, blk):
    """Hn, A = S_int^T Hc_int S_int, S (N + 2 x N; wall rows: one-sided reconstruction of the wall value)."""
    Q, Hc, Hn = zw_operators(N, order, blk)
    S = np.zeros((N + 2, N))
    Dc = Q[1:-1] / Hc[1:-1, None]
    tail = np.cumsum(Dc[:, ::-1], axis=1)[:, ::-1][:, 1:]
    head = -np.cumsum(Dc, axis=1)[:, :N]
    S[1:-1] = np.where((np.arange(1, N + 1) < (N + 2) / 2)[:, None], tail, head)
    # wall values: exact for polynomials of degree order - 1 from the first `order` edge integrals
    x, c = gen.positions(N, blk[3]["layout"])
    V = np.array([[(x[i + 1] ** (d + 1) - x[i] ** (d + 1)) / (d + 1) for i in range(order)] for d in range(order)])
    w = np.linalg.solve(V, np.array([c[0] ** d for d in range(order)]))
    S[0, :order] = w
    S[-1, N - order:] = w[::-1]
    Si = S[1:-1]
    A = Si.T @ (Hc[1:-1, None] * Si)
    return Hn, (A + A.T) / 2, S


def zw_dual_factor(N, order, blk):
    Q, Hc, Hn = zw_operators(N, order, blk)
    Dn = (gen.boundary_operator(N) - Q).T / Hn[:, None]
    tail = np.cumsum(Dn[:, ::-1], axis=1)[:, ::-1][:, 1:]
    head = -np.cumsum(Dn, axis=1)[:, :N + 1]
    return np.where((np.arange(N + 1) < (N + 1) / 2)[:, None], tail, head)


MIN_EIG_S = 0.25  # floor of the real parts of the eigenvalues of S_int and S~ (Chebyshev solves)


def zw_spectrum(z, m, n, order, layout):
    """(stiffness, min(smallest eigenvalue of A, smallest real part of the eigenvalues of S_int and S~
    scaled to the floor of A)) on RHO_N cells."""
    blk = (*gen._unpack(z, m, n)[:3], {"layout": layout})
    Hn, A, S = zw_factors(gen.RHO_N, order, blk)
    d = np.diff(np.eye(gen.RHO_N + 1), axis=0)
    s = 1 / np.sqrt(Hn)
    K = s[:, None] * (d.T @ A @ d) * s[None, :]
    ls = min(np.linalg.eigvals(S[1:-1]).real.min(), np.linalg.eigvals(zw_dual_factor(gen.RHO_N, order, blk)).real.min())
    return np.linalg.eigvalsh(K).max(), min(np.linalg.eigvalsh(A).min(), ls * gen.MIN_EIG_A / MIN_EIG_S)


def zw_select(order, m, n, layout, zp, Nb, seed=1, starts=6):
    """Stage 1 of the generator's rule (smallest stiffness under the weight and eigenvalue floors);
    the weight floor leaves out Hc_0."""
    nq = m * n
    k = Nb.shape[1]
    pos = np.r_[nq + 1:nq + m + n]

    def f(t):
        z = zp + Nb @ t
        w = z[pos].min()
        if w < gen.MIN_WEIGHT:
            return 1e12 * (1 + gen.MIN_WEIGHT - w)
        rho, lam = zw_spectrum(z, m, n, order, layout)
        if lam < gen.MIN_EIG_A:
            return 1e9 * (1 + gen.MIN_EIG_A - lam)
        return rho

    def feasible(t):
        """Stage 0: the largest smallest eigenvalue of A among blocks with positive weights."""
        z = zp + Nb @ t
        w = z[pos].min()
        if w < gen.MIN_WEIGHT:
            return 1e6 * (1 + gen.MIN_WEIGHT - w)
        return -zw_spectrum(z, m, n, order, layout)[1]

    rng = np.random.default_rng(seed)
    t0 = np.linalg.lstsq(Nb, -zp, rcond=None)[0]
    if f(t0) >= 1e9:
        best = None
        for s in range(max(starts, 12)):
            x, fx = gen.minimise(feasible, t0 + (rng.normal(size=k) * 0.5 if s else 0.0), 0.3)
            if best is None or fx < best[1]:
                best = (x, fx)
            if fx < -2 * gen.MIN_EIG_A:
                break
        t0 = best[0]
    best = None
    for s in range(starts):
        x, fx = gen.minimise(f, t0 + (rng.normal(size=k) * 0.05 if s else 0.0), 0.05)
        if best is None or fx < best[1]:
            best = (x, fx)
    return best


def zw_solve(order, m, n, layout, starts=6):
    p = order // 2
    A, b = zw_conditions(order, m, n, layout, range(p + 1))
    sol = gen.exact_affine(A, b)
    if sol is None:
        return None, "inconsistent"
    zp, Nb = sol
    zp, Nb = zp.astype(float), Nb.astype(float)
    if Nb.shape[1] == 0:
        z = zp
        rho = np.inf
        if z[m * n + 1:].min() > 0:
            rho, lam = zw_spectrum(z, m, n, order, layout)
            if lam < gen.MIN_EIG_A:
                rho = np.inf
    else:
        t, rho = zw_select(order, m, n, layout, zp, Nb, starts=starts)
        z = zp + Nb @ t
    if rho >= 1e9:
        return None, f"{Nb.shape[1]} free, floors not met ({rho:.3g})"
    Qb, hc, hn, _ = gen._unpack(z, m, n)
    return (Qb, hc, hn, {"m": m, "n": n, "layout": layout, "free": Nb.shape[1], "rho": rho}), \
        f"{Nb.shape[1]} free, stiffness {rho:.3f}"


# UniformDual order 6: blocks up to 9 x 12 tried; with the floors on S_int and S~ none was found, without
# them 8 x 10 meets the weight and A floors only with stiffness 484 (generator: 6.16). Left out.
ZW_BLOCKS = {("uniform_primal", 4): (4, 5), ("uniform_dual", 4): (5, 6),
             ("uniform_primal", 6): (6, 8)}
_ZW = {}


def zw_block(order, layout):
    """The zero-wall-weight block of ZW_BLOCKS (cached in the temp dir: the search takes minutes)."""
    key = (layout, order)
    if key in _ZW:
        return _ZW[key]
    tag = repr((ZW_BLOCKS, gen.MIN_WEIGHT, gen.MIN_EIG_A, gen.RHO_N, "".join(inspect.getsource(f) for f in (zw_conditions, zw_factors, zw_spectrum, zw_select, zw_solve))))
    path = os.path.join(tempfile.gettempdir(), "declib_zw_" + hashlib.sha1(tag.encode()).hexdigest()[:12] + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            _ZW.update(pickle.load(f))
    if key not in _ZW:
        blk, msg = zw_solve(order, *ZW_BLOCKS[key], layout)
        if blk is None:
            raise RuntimeError(f"no zero-wall-weight block for {layout} order {order}: {msg}")
        _ZW[key] = blk
        with open(path, "wb") as f:
            pickle.dump(_ZW, f)
    return _ZW[key]


_ZI = {}


def zw_interpolation(order, layout, N=48):
    """Wall block of E = Hc Ixc (row 0 zero), degree p - 1, least weighted norm, grown until the
    norm from the vertex norm to the interior point norm is 1 (found on 48 cells).
    Returns (E on N cells, grow, norm)."""
    key = (layout, order)
    if key not in _ZI:
        _ZI[key] = _zw_interpolation_block(order, layout)
    Eb, grow, nrm = _ZI[key]
    return gen.embed_E(N, order, Eb), grow, nrm


def _zw_interpolation_block(order, layout, N=48):
    blk = zw_block(order, layout)
    m0, n0 = blk[0].shape
    p = order // 2
    _, Hc, Hn = zw_operators(N, order, blk)
    for grow in range(0, 8):
        m, n = m0 + grow, n0 + grow
        A, b = gen.interpolation_conditions(order, layout, blk, m, n, range(p), N)
        w = np.sqrt(np.outer(Hc[:m], Hn[:n])).ravel()
        z = np.linalg.lstsq(A * w[None, :], b, rcond=1e-11)[0] * w
        if np.abs(A @ z - b).max() > 1e-11:
            continue
        E = gen.embed_E(N, order, z.reshape(m, n))
        nrm = float(np.linalg.norm(E[1:-1] / np.sqrt(Hc[1:-1])[:, None] / np.sqrt(Hn)[None, :], 2))
        if nrm < 1 + 1e-9:
            return z.reshape(m, n), grow, nrm
    raise RuntimeError(f"no interpolation block of norm 1 for {layout} order {order}")


class ZAxis:
    """A bounded axis with the zero-wall-weight tables (attributes of axis.Axis)."""

    def __init__(self, N, order, kind):
        self.N, self.order, self.kind, self.periodic = N, order, kind, False
        blk = zw_block(order, kind)
        self.blk = blk
        self.x, self.c = gen.positions(N, kind)
        self.length = self.x[-1]
        self.d = np.diff(np.eye(N + 1), axis=0)
        self.dt = np.diff(np.eye(N + 2), axis=0)
        _, self.Hc, self.Hn = zw_operators(N, order, blk)
        self.S = zw_factors(N, order, blk)[2]
        self.St = zw_dual_factor(N, order, blk)
        E = zw_interpolation(order, kind, N)[0]
        self.Ixc = np.zeros_like(E)
        self.Ixc[1:-1] = E[1:-1] / self.Hc[1:-1, None]
        self.Ixc[0, 0] = self.Ixc[-1, -1] = 1.0     # the wall point is the wall vertex
        self.Icx = E.T / self.Hn[:, None]
        self.B = gen.boundary_operator(N)

    @property
    def nx(self):
        return len(self.x)

    @property
    def nc(self):
        return len(self.c)


def search(orders=ORDERS):
    for order in orders:
        r = order // 2
        for layout in gen.LAYOUTS:
            print(f"{layout} order {order} (generator block {gen.BLOCKS[(layout, order)]})", flush=True)
            for m in range(r + 1, r + 5):
                for n in range(m, m + r + 2):
                    t0 = time.time()
                    blk, msg = zw_solve(order, m, n, layout, starts=2)
                    print(f"  {m}x{n}: {msg}  [{time.time() - t0:.0f} s]", flush=True)


# ---------------------------------------------------------------- the studies
import axis  # noqa: E402
import dual  # noqa: E402
import walls  # noqa: E402
from colloc import Map, row  # noqa: E402

W = dual.W
NAMES = dual.NAMES
_ORIG = {"make_axes": dual.make_axes, "Axis": walls.Axis}


def tables(zero):
    """Switch dual.py and walls.py between the generator's tables (zero=False) and these (zero=True)."""
    if not zero:
        dual.make_axes, walls.Axis = _ORIG["make_axes"], _ORIG["Axis"]
        return

    def make_axes(n, N, order, kind, rule="b"):
        if kind != "periodic" and order > 2:
            return [ZAxis(N, order, kind) for _ in range(n)]
        return _ORIG["make_axes"](n, N, order, kind, rule)

    def Axis(N, order=4, kind="periodic"):
        return ZAxis(N, order, kind) if kind != "periodic" and order > 2 else axis.Axis(N, order, kind)

    dual.make_axes, walls.Axis = make_axes, Axis


def degree(M, src, dst):
    d = 0
    while d < 12 and np.abs(M @ src ** d - dst ** d).max() < 1e-9 * max(1.0, np.abs(dst ** d).max()):
        d += 1
    return d - 1


def vertex_pec_mask(q):
    """Point values of the dual 1-cochains (points along the component's axis, vertices along the others):
    False at the wall vertices of the other bounded axes, where tangential E vanishes under PEC."""
    out = []
    for (a,) in q.comps[1]:
        m = np.ones(tuple(ax.nc if b == a else ax.nx for b, ax in enumerate(q.axes)), bool)
        for b, ax in enumerate(q.axes):
            if b != a and not ax.periodic:
                sl = [slice(None)] * q.n
                sl[b] = [0, -1]
                m[tuple(sl)] = False
        out.append(m)
    return out


_BaseMaxwell = dual.Maxwell


class Maxwell(_BaseMaxwell):
    """dual.Maxwell with two more modes. In both, D keeps all its dual cells and the point values g = G~ D
    at the PEC wall vertices (tangential components) are replaced before the point stencil T~:
    'dual-pec'  : by zero, E = mask S_int^-1 E^T T~ mask g; P mask star~ = G~^T mask (H T~) mask G~;
    'dual-schur': by the values that make the tangential E vanish there, (T~ g)_w = 0, so the stencil
                  is the Schur complement T~_ii - T~_iw T~_ww^-1 T~_wi (symmetric in H as H T~ is).
    Both are symmetric in P whatever S~ does at the wall."""

    def __init__(self, n, order, kind, N, mp, mode, version="ma"):
        new = mode in ("dual-pec", "dual-schur")
        _BaseMaxwell.__init__(self, n, order, kind, N, mp, "dual-kept" if new else mode, version)
        self.mode = mode
        self.vmask = vertex_pec_mask(self.q)
        if mode == "dual-schur":
            self._schur_setup()

    def _schur_setup(self):
        """T~_ww on the point values at the PEC wall vertices (dense, by probing)."""
        q = self.q
        shapes = [m.shape for m in self.vmask]
        self.widx = [np.flatnonzero(~m.ravel()) for m in self.vmask]
        offs = np.cumsum([0] + [len(w) for w in self.widx])
        nw = offs[-1]
        Tww = np.zeros((nw, nw))
        for c, w in enumerate(self.widx):
            for j, idx in enumerate(w):
                g = [np.zeros(s) for s in shapes]
                g[c].ravel()[idx] = 1.0
                t = q.T(1, g)
                Tww[:, offs[c] + j] = np.concatenate([t[i].ravel()[self.widx[i]] for i in range(len(shapes))])
        self.Tww, self.woffs = np.linalg.inv(Tww), offs

    def state(self, D):
        return D if self.mode in ("dual-pec", "dual-schur") else _BaseMaxwell.state(self, D)

    def E(self, D):
        if self.mode not in ("dual-pec", "dual-schur"):
            return _BaseMaxwell.E(self, D)
        q = self.q
        g = []
        for i, A in enumerate(q.comps[1]):
            v = D[i]
            for b in range(q.n):
                if b not in A:
                    v = dual.along(q.axes[b].St, v, b, q.n)
            g.append(np.where(self.vmask[i], v, 0.0))
        t = q.T(1, g)
        if self.mode == "dual-schur":
            # wall values that make tangential E vanish at the PEC wall vertices: E_w = 0
            rw = np.concatenate([t[i].ravel()[w] for i, w in enumerate(self.widx)])
            gw = -self.Tww @ rw
            for i, w in enumerate(self.widx):
                g[i].ravel()[w] = gw[self.woffs[i]:self.woffs[i + 1]]
            t = q.T(1, g)
        out = []
        for i, A in enumerate(q.comps[1]):
            v = t[i]
            for a in A:
                v = dual.solve_along(q.Sint(a), q.interior(v, a), a, q.n)
            out.append(np.where(self.mask[i], v, 0.0))
        return out


dual.Maxwell = Maxwell


def section_A():
    print("A. zero-wall-weight tables (wall units, N = 48): SBP identity, adjointness, degrees, conditioning")
    for (kind, order), (m, n) in ZW_BLOCKS.items():
        N = 48
        ax = ZAxis(N, order, kind)
        blk = ax.blk
        Dc, Dn = ax.S @ ax.d, ax.St @ ax.dt
        sbp = np.abs(ax.Hc[:, None] * Dc + (ax.Hn[:, None] * Dn).T - ax.B).max()
        adj = np.abs(ax.Hc[:, None] * ax.Ixc - (ax.Hn[:, None] * ax.Icx).T).max()
        x, c = ax.x, ax.c
        # S_int: edge integrals -> interior points; S~: dual edge integrals -> vertices
        ei = lambda pts, d: (pts[1:] ** (d + 1) - pts[:-1] ** (d + 1)) / (d + 1)
        dS = next((d for d in range(12) if np.abs(ax.S[1:-1] @ ei(x, d) - c[1:-1] ** d).max() > 1e-8 * N ** d), 12) - 1
        dSt = next((d for d in range(12) if np.abs(ax.St @ ei(c, d) - x ** d).max() > 1e-8 * N ** d), 12) - 1
        gb = gen.find_block(order, kind)
        _, A_, _ = zw_factors(N, order, blk)
        _, A0, _ = gen.factors(N, order, gb)
        dd = np.diff(np.eye(N + 1), axis=0)

        def stiff(Hn, A):
            s = 1 / np.sqrt(Hn)
            return np.linalg.eigvalsh(s[:, None] * (dd.T @ A @ dd) * s[None, :]).max()

        evi = np.linalg.eigvals(ax.S[1:-1])
        evt = np.linalg.eigvals(ax.St)
        E, grow, nrm = zw_interpolation(order, kind, N)
        print(f"  {NAMES[kind]} order {order}: block {m}x{n} ({blk[3]['free']} free), SBP identity {sbp:.0e}, "
              f"adjoint interpolations {adj:.0e}")
        print(f"      Hc wall block {np.array2string(blk[1], precision=3)}, Hn {np.array2string(blk[2], precision=3)}")
        print(f"      degrees: S_int {dS}, S~ {dSt}, Ixc {degree(ax.Ixc, x, c)}, "
              f"Icx {degree(ax.Icx, c, x)} (interpolation block grown by {grow}, norm {nrm:.6f})")
        print(f"      stiffness {stiff(ax.Hn, A_):.3f} (generator tables {stiff(gen.operators(N, order, gb)[2], A0):.3f}), "
              f"smallest eigenvalue of A {np.linalg.eigvalsh(A_).min():.3f}")
        print(f"      S_int cond {np.linalg.cond(ax.S[1:-1]):.2f}, eigenvalues real part [{evi.real.min():.3f}, "
              f"{evi.real.max():.3f}] imag {np.abs(evi.imag).max():.3f}; S~ cond {np.linalg.cond(ax.St):.2f}, "
              f"real part [{evt.real.min():.3f}, {evt.real.max():.3f}] imag {np.abs(evt.imag).max():.3f}", flush=True)
    print()


def section_B():
    mp1, mp2 = Map(1, 0.0, 0.3, W), Map(2, 0.3, 0.2, W)
    print("B. star rates near walls (8 rows) / middle half, generator tables ('gen') against zero wall weight ('zero');")
    print("   primal side: star of primal k-cochains (asym in P); dual side: star~ with exact natural data")
    print("   (asym in the pairing)")
    for n, mp in [(1, mp1), (2, mp2)]:
        for kind in gen.LAYOUTS:
            for order in ORDERS:
                if (kind, order) not in ZW_BLOCKS:
                    continue
                ns = [32, 64, 128, 256] if n == 1 else [16, 32, 64] if order == 4 else [24, 48, 96]
                print(f"   {n}D {NAMES[kind]} order {order} (N = {ns})", flush=True)
                for zero in (False, True):
                    tables(zero)
                    tag = "zero" if zero else "gen "
                    for k in range(n):
                        w, m, ps = walls.star_rates(n, k, order, kind, "ma", ns, mp)
                        row(f"{tag} primal k = {k} near walls (asym {ps:.0e})", w, ns)
                        row(f"{tag}    middle half", m, ns)
                    for k in range(1, n + 1):
                        w, m, _, asym = dual.dual_rates(n, k, order, kind, "ma", ns, mp)
                        row(f"{tag} dual   k = {k} near walls (asym {asym:.0e})", w, ns)
                        row(f"{tag}    middle half", m, ns)
                tables(False)
    print()


def section_C():
    print("C. positivity of the 'ma' point stencil (2D 1-forms, N = 20): smallest eigenvalue of the symmetrized")
    print("   H^1/2 T H^-1/2 over that of kappa, primal and dual side, generator tables against zero wall weight")
    for kind in gen.LAYOUTS:
        for order in ORDERS:
            if (kind, order) not in ZW_BLOCKS:
                continue
            for sg, a in [(0.3, 0.2), (1.0, 0.3), (3.0, 0.15)]:
                mp = Map(2, sg, a, W)
                out = []
                for zero in (False, True):
                    tables(zero)
                    p = dual.positivity(2, 1, order, kind, "ma", 20, mp, dual=False)
                    d = dual.positivity(2, 1, order, kind, "ma", 20, mp)
                    out.append((p[2] / p[1], d[2] / d[1], max(p[3], d[3])))
                tables(False)
                print(f"   {NAMES[kind]} order {order} sigma {sg} a {a}: gen primal {out[0][0]:.3f} dual {out[0][1]:.3f}; "
                      f"zero primal {out[1][0]:.3f} dual {out[1][1]:.3f} (asym {out[1][2]:.0e})", flush=True)
    print()


def section_D():
    print("D. (-Lap + 1) u = f, relative max error: primal 0-forms (Neumann, Dirichlet) and dual 0-forms (Dirichlet)")
    mp = Map(2, 0.3, 0.2, W)
    for kind in gen.LAYOUTS:
        for order in ORDERS:
            if (kind, order) not in ZW_BLOCKS:
                continue
            ns = [16, 32, 64] if order == 4 else [24, 48, 96]
            for zero in (False, True):
                tables(zero)
                tag = "zero" if zero else "gen "
                for bc in ("neumann", "dirichlet"):
                    e = [walls.scalar_problem(2, order, kind, "ma", N, mp, bc)[0] for N in ns]
                    row(f"{tag} {NAMES[kind]} {order} primal {bc}", e, ns, width=50)
                r = [dual.dual_scalar_problem(2, order, kind, "ma", N, mp) for N in ns]
                row(f"{tag} {NAMES[kind]} {order} dual dirichlet (asym {max(v[2] for v in r):.0e})", [v[0] for v in r], ns, width=50)
            tables(False)
    print()


def section_E():
    print("E. Maxwell with PEC walls, generator tables against zero wall weight. Modes: 'dual-kept' (dual.py F),")
    print("   'dual-pec' and 'dual-schur' (class Maxwell here), 'primal' (CG with M1)")
    print("   energy rate dW/dt / (|z| |dz/dt|) at a random state")
    for n, mp in [(2, Map(2, 0.3, 0.2, W)), (3, Map(3, 0.3, 0.15, W))]:
        for kind in gen.LAYOUTS:
            for order in ORDERS:
                if (kind, order) not in ZW_BLOCKS:
                    continue
                N = (16 if order == 4 else 20) if n == 2 else 12 if order == 4 else 20
                for zero in (False, True):
                    tables(zero)
                    r = {m: dual.energy_rate(n, order, kind, N, mp, m)[0] for m in ("dual-kept", "dual-pec", "dual-schur", "primal")}
                    print(f"   {n}D {NAMES[kind]:13s} order {order}, N = {N}, {'zero' if zero else 'gen '}: " +
                          "   ".join(f"{m} {v:.1e}" for m, v in r.items()), flush=True)
                tables(False)
    mp = Map(2, 0.3, 0.2, W)
    ns = [12, 16, 24, 32]
    print("   2D TE cavity eigenvalues (first 8), max relative error against dual.py's reference (primal order 6, N = 48)")
    ref = np.array([7.674592, 12.152053, 18.125842, 38.252715, 39.044805, 43.344775, 56.122420, 67.679953])
    for kind in gen.LAYOUTS:
        for order in ORDERS:
            if (kind, order) not in ZW_BLOCKS:
                continue
            for zero in (False, True):
                tables(zero)
                for mode in ("dual-kept", "dual-schur", "primal"):
                    errs, im = [], 0.0
                    for N in ns:
                        lam, imag = dual.te_eigenvalues(order, kind, N, mp, mode)
                        errs.append(np.abs(lam - ref).max() / ref.max())
                        im = max(im, imag)
                    row(f"{'zero' if zero else 'gen '} {NAMES[kind]} {order} '{mode}' (max imag {im:.0e})", errs, ns, width=50)
            tables(False)
    print()


def main():
    for s in [a for a in sys.argv[1:] if not a.startswith("-")] or list("ABCDE"):
        globals()["section_" + s]()


if __name__ == "__main__":
    if sys.argv[1:2] == ["search"]:
        search([int(a) for a in sys.argv[2:]] or ORDERS)
    else:
        main()
