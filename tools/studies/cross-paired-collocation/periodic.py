"""Periodic maps in 2D and 3D: every degree, orders 4 and 6, the metric stencils 'ma', 'col' and 'split'.

Maps: x = A s + a p(s) on the unit torus (colloc.Map), a global shear plus a smooth
distortion. Fields are periodic in the sheared coordinates A^-1 x.

    OMP_NUM_THREADS=1 python3 periodic.py            # all sections (about 25 minutes)
    python3 periodic.py --quick    # smaller grids
"""
import itertools
import sys
import time

import numpy as np

from axis import Axis, DECONV
from colloc import Map, Star, cg, dense, dot, lin, maxnorm, rates, row

TWO_PI = 2 * np.pi
WAVES = [((1, 0, 0), 1.0, 0.3), ((0, 1, 1), 0.6, 1.1), ((1, -1, 0), 0.5, 2.0), ((0, 0, 1), 0.7, 0.5)]
POL = [(1.0, 0.4, -0.3), (0.2, 1.0, 0.5), (-0.6, 0.3, 1.0), (0.5, -0.2, 0.8)]


def waves(mp):
    """Wave vectors K = 2 pi A^-T m of plane waves that are periodic on the mapped torus."""
    n = mp.n
    Ait = np.linalg.inv(mp.A).T
    out = []
    for m, amp, ph in WAVES:
        mm = np.array(m[:n], dtype=float)
        if not mm.any():
            continue
        out.append((TWO_PI * Ait @ mm, amp, ph))
    return out


def smooth_form(mp, k):
    """Physical components of a smooth periodic k-form (no particular meaning)."""
    n = mp.n
    Ai = np.linalg.inv(mp.A)
    ncomp = len(list(itertools.combinations(range(n), k)))

    def phys(x):
        th = [TWO_PI * sum(Ai[i, j] * x[j] for j in range(n)) for i in range(n)]
        out = []
        for i in range(ncomp):
            f = 0.3 + 0.1 * i
            for j in range(n):
                f = f + np.cos(th[j] + 0.7 * i + 0.4 * j) * (1.0 if j % 2 == 0 else 0.6)
            out.append(f + 0.5 * np.sin(th[0] + th[-1] * (i + 1)))
        return out
    return phys


def consistency(n, k, order, version, ns, mp, q=8):
    err, psym, csym = [], [], []
    for N in ns:
        st = Star([Axis(N, order) for _ in range(n)], mp, version)
        c, f = st.cochains(k, st.pullback(k, smooth_form(mp, k)), q)
        s = st.star(k, c)
        err.append(max(np.max(np.abs(a - b)) for a, b in zip(s, f)) / maxnorm(f))
        rng = np.random.default_rng(1)
        c2 = [rng.normal(size=v.shape) for v in c]
        s2 = st.star(k, c2)
        psym.append(abs(dot(st.pairT(k, s), c2) - dot(st.pairT(k, s2), c)) / abs(dot(st.pairT(k, s), c2)))
        csym.append(abs(dot(s, c2) - dot(s2, c)) / abs(dot(s, c2)))
    return err, psym, csym


def scalar_problem(n, order, version, N, mp, material=None, kind=None):
    """(-div K grad + 1) u = f for 0-forms: d^T M1 d u + M0 u = M0 f. Max error at the vertices."""
    st = Star([Axis(N, order) for _ in range(n)], mp, version, material)
    x = mp.x(st.coords(()))
    u = 0
    f = 0
    for K, amp, ph in waves(mp):
        phase = sum(K[i] * x[i] for i in range(n)) + ph
        u = u + amp * np.cos(phase)
        if kind is None:
            f = f + amp * (K @ K) * np.cos(phase)
        elif kind == "tensor":
            f = f + amp * (K @ TENSOR[:n, :n] @ K) * np.cos(phase)
        else:   # scalar w(x): -div(w grad u) = w |K|^2 u - grad w . grad u
            w, gw = weight(mp, x)
            f = f + amp * (w * (K @ K) * np.cos(phase) + sum(gw[i] * K[i] for i in range(n)) * np.sin(phase))
    f = f + u
    u = np.broadcast_to(u, tuple(ax.nx for ax in st.axes)).copy()
    f = np.broadcast_to(f, u.shape).copy()
    A = lambda v: lin(1, st.dT(0, st.mass(1, st.d(0, v))), 1, st.mass(0, v))
    sol, it = cg(A, st.mass(0, [f]))
    return np.max(np.abs(sol[0] - u)) / np.max(np.abs(u)), it


TENSOR = np.array([[1.5, 0.4, -0.2], [0.4, 0.8, 0.3], [-0.2, 0.3, 1.2]])


def weight(mp, x):
    """A smooth periodic scalar w(x) > 0 and its gradient."""
    n = mp.n
    Ai = np.linalg.inv(mp.A)
    th = [TWO_PI * sum(Ai[i, j] * x[j] for j in range(n)) for i in range(n)]
    w = 1 + 0.4 * np.cos(th[0]) * np.sin(th[-1] + 0.3)
    dth = [-0.4 * np.sin(th[0]) * np.sin(th[-1] + 0.3), 0.4 * np.cos(th[0]) * np.cos(th[-1] + 0.3)]
    idx = [0, n - 1]
    gw = [sum(dth[t] * TWO_PI * Ai[idx[t], i] for t in range(2)) for i in range(n)]
    return w, gw


def curlcurl(order, version, N, mp):
    """3D: curl curl E + E = F for 1-forms, (d^T M2 d + M1) c = M1 R(F). Max error of the edge integrals."""
    n = 3
    st = Star([Axis(N, order) for _ in range(n)], mp, version)
    ws = waves(mp)

    def E(x):
        out = [0, 0, 0]
        for (K, amp, ph), e in zip(ws, POL):
            c = amp * np.cos(sum(K[i] * x[i] for i in range(n)) + ph)
            for i in range(n):
                out[i] = out[i] + e[i] * c
        return out

    def F(x):
        out = [0, 0, 0]
        for (K, amp, ph), e in zip(ws, POL):
            e = np.array(e)
            v = (K @ K) * e - K * (K @ e) + e
            c = amp * np.cos(sum(K[i] * x[i] for i in range(n)) + ph)
            for i in range(n):
                out[i] = out[i] + v[i] * c
        return out

    cE = st.primal(1, st.pullback(1, E))
    cF = st.primal(1, st.pullback(1, F))
    A = lambda v: lin(1, st.dT(1, st.mass(2, st.d(1, v))), 1, st.mass(1, v))
    sol, it = cg(A, st.mass(1, cF))
    return maxnorm(lin(1, sol, -1, cE)) / maxnorm(cE), it


def positivity(n, k, order, version, N, mp):
    """Smallest eigenvalue of the point stencil T against the smallest eigenvalue of kappa at the points."""
    st = Star([Axis(N, order) for _ in range(n)], mp, version)
    shapes = [(N,) * n for _ in st.comps[k]]
    Tm = dense(lambda al: st.T(k, al), shapes)
    asym = np.abs(Tm - Tm.T).max()
    lam = np.linalg.eigvalsh((Tm + Tm.T) / 2).min()
    kmin = np.inf
    m = len(st.comps[k])
    for C in st.comps[k]:
        kap = st.kappa(k, C)
        Kp = np.empty((N,) * n + (m, m))
        for i in range(m):
            for j in range(m):
                Kp[..., i, j] = np.broadcast_to(kap[(i, j)], (N,) * n)
        kmin = min(kmin, np.linalg.eigvalsh(Kp).min())
    J = st.Jwall(st.coords(()))
    det = np.linalg.det(J) * N ** n
    g = np.swapaxes(J, -1, -2) @ J
    ang = 90.0
    for a in range(n):
        for b in range(a + 1, n):
            ang = min(ang, np.degrees(np.arccos(np.abs(g[..., a, b]) / np.sqrt(g[..., a, a] * g[..., b, b]))).min())
    return det.min(), ang, kmin, lam, asym


def stiffness(n, order, version, N, mp):
    """Spectral radii of M0^-1 d^T M1 d (0-form Laplacian) and M1^-1 d^T M2 d (curl curl) times h^2, and cond(M1)."""
    st = Star([Axis(N, order) for _ in range(n)], mp, version)
    sh = lambda k: [(N,) * n for _ in st.comps[k]]
    M0 = dense(lambda v: st.mass(0, v), sh(0))
    M1 = dense(lambda v: st.mass(1, v), sh(1))
    K0 = dense(lambda v: st.dT(0, st.mass(1, st.d(0, v))), sh(0))
    K1 = dense(lambda v: st.dT(1, st.mass(2, st.d(1, v))), sh(1))

    def radius(K, M):
        L = np.linalg.cholesky((M + M.T) / 2)
        Li = np.linalg.inv(L)
        return np.linalg.eigvalsh(Li @ ((K + K.T) / 2) @ Li.T).max()
    ev = np.linalg.eigvalsh((M1 + M1.T) / 2)
    return radius(K0, M0) / N ** 2, radius(K1, M1) / N ** 2, ev.max() / ev.min()


def chebyshev_inverse(order):
    """Degree of the Chebyshev polynomial q with |1 - x q(x)| at round-off on the symbol interval of D."""
    st = DECONV[order]
    th = np.linspace(0, np.pi, 2001)
    r = len(st) // 2
    sym = sum(w * np.cos((a - r) * th) for a, w in enumerate(st))
    lo, hi = sym.min(), sym.max()
    xs = np.linspace(lo, hi, 4001)
    out = []
    for m in range(4, 20):
        # Chebyshev interpolant of 1/x of degree m on [lo, hi]
        nodes = np.cos((2 * np.arange(m + 1) + 1) * np.pi / (2 * m + 2))
        xn = (lo + hi) / 2 + (hi - lo) / 2 * nodes
        co = np.polynomial.chebyshev.chebfit(nodes, 1 / xn, m)
        qx = np.polynomial.chebyshev.chebval((xs - (lo + hi) / 2) / ((hi - lo) / 2), co)
        out.append((m, np.abs(1 - xs * qx).max()))
    return lo, hi, out


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    mp2 = Map(2, 0.5, 0.25)
    mp3 = Map(3, 0.4, 0.2)
    st = Star([Axis(16) for _ in range(3)], mp3)
    d, ang, kmin, _, _ = positivity(3, 1, 4, "ma", 8, mp3)
    print(f"3D map: sigma = {mp3.sigma}, a = {mp3.a}; det J down to {d:.2f}, angle between grid lines down to {ang:.0f} deg")
    d, ang, kmin, _, _ = positivity(2, 1, 4, "ma", 16, mp2)
    print(f"2D map: sigma = {mp2.sigma}, a = {mp2.a}; det J down to {d:.2f}, angle between grid lines down to {ang:.0f} deg\n")

    ns2 = [16, 32, 64] if quick else [16, 32, 64, 128]
    ns3 = [8, 16] if quick else [8, 16, 32]
    print(f"1. star of true primal cochains against true dual cochains, relative max error")
    print(f"   2D (N = {ns2}), 1-forms and 2-forms")
    for k in (1, 2):
        for order, version in [(4, "ma"), (4, "col"), (4, "split"), (6, "ma"), (6, "col"), (6, "split")]:
            if k == 2 and version != "ma":
                continue    # one component: the stencils coincide
            e, ps, cs = consistency(2, k, order, version, ns2, mp2)
            row(f"k = {k}, order {order} '{version}'", e)
            if order == 4 or k == 1:
                print(f"      asymmetry in P {max(ps):.0e}, in the cell pairing", " ".join(f"{v:.1e}" for v in cs))
    print(f"   3D (N = {ns3})")
    for k in (0, 1, 2, 3):
        for order, version in [(2, "ma"), (4, "ma"), (4, "col"), (4, "split"), (6, "ma"), (6, "col")]:
            if k in (0, 3) and version != "ma":
                continue
            fine = not quick and version == "ma" and order > 2 and k in (1, 2)
            ns = ns3 + [48] if fine else ns3
            e, ps, cs = consistency(3, k, order, version, ns, mp3, q=6)
            row(f"k = {k}, order {order} '{version}'" + (" (to N = 48)" if fine else ""), e, ns)
            print(f"      asymmetry in P {max(ps):.0e}, in the cell pairing", " ".join(f"{v:.1e}" for v in cs))
    print(f"   [{time.time() - t0:.0f} s]\n", flush=True)

    print("2. (-Lap + 1) u = f for 0-forms, d^T M1 d u + M0 u = M0 f, relative max error (CG iterations at the finest grid)")
    for n, mp, ns in [(2, mp2, ns2), (3, mp3, ns3)]:
        print(f"   {n}D (N = {ns})")
        for order, version in [(2, "ma"), (4, "ma"), (4, "col"), (4, "split"), (6, "ma"), (6, "col"), (6, "split")]:
            r = [scalar_problem(n, order, version, N, mp) for N in ns]
            row(f"order {order} '{version}' ({r[-1][1]} it)", [v[0] for v in r])
    print(f"   [{time.time() - t0:.0f} s]\n", flush=True)

    print("3. materials, 0-forms, (-div K grad + 1) u = f, relative max error")
    for n, mp, ns in [(2, mp2, ns2), (3, mp3, ns3)]:
        print(f"   {n}D (N = {ns})")
        for name, kind, mat in [("smooth scalar w(x)", "scalar", lambda x, mp=mp: weight(mp, x)[0]),
                                ("constant full tensor", "tensor", lambda x, n=n: np.broadcast_to(TENSOR[:n, :n], np.broadcast(*x).shape + (n, n)))]:
            for order, version in [(4, "ma"), (6, "ma"), (4, "col")]:
                r = [scalar_problem(n, order, version, N, mp, mat, kind) for N in ns]
                row(f"{name}, order {order} '{version}'", [v[0] for v in r])
    print(f"   [{time.time() - t0:.0f} s]\n", flush=True)

    print(f"4. 3D curl curl E + E = F for 1-forms, (d^T M2 d + M1) c = M1 R(F), relative max error of the edge integrals (N = {ns3})")
    for order, version in [(2, "ma"), (4, "ma"), (4, "col"), (4, "split"), (6, "ma"), (6, "col")]:
        r = [curlcurl(order, version, N, mp3) for N in ns3]
        row(f"order {order} '{version}' ({r[-1][1]} it)", [v[0] for v in r])
    print(f"   [{time.time() - t0:.0f} s]\n", flush=True)

    print("5. positivity of the point stencil T in 3D (N = 8; m = wavenumber of the distortion: m = 2 is 4 cells per wavelength, m = 4 is 2)")
    print("   smallest eigenvalue of T, against the smallest eigenvalue of kappa at the points (both times N for 1-forms, 1/N for 2-forms)")
    cases = [(0.0, 0.0, 1), (0.4, 0.2, 1), (1.0, 0.0, 1), (4.0, 0.0, 1), (1.0, 0.3, 1), (2.0, 0.15, 1), (4.0, 0.05, 1),
             (0.0, 0.45, 1), (1.0, 0.3, 2), (2.0, 0.15, 2), (4.0, 0.05, 2), (2.0, 0.15, 4), (4.0, 0.05, 4)]
    print("    sigma     a  m  min detJ  min angle | k = 1: kappa   'ma' 4   'ma' 6  'col' 4  'split' 4 | k = 2: kappa   'ma' 4   'ma' 6  'col' 4  'split' 4")
    N = 8
    for sg, a, m in cases:
        mp = Map(3, sg, a, TWO_PI * m)
        line = ""
        for k in (1, 2):
            sc = N if k == 1 else 1.0 / N
            vals = [positivity(3, k, o, v, N, mp) for o, v in [(4, "ma"), (6, "ma"), (4, "col"), (4, "split")]]
            det, ang, kmin = vals[0][:3]
            line += f" |       {kmin * sc:7.4f}  " + "  ".join(f"{v[3] * sc:7.4f}" for v in vals) + "   "
        print(f"    {sg:5.2f} {a:5.2f} {m:2d}  {det:7.3f}   {ang:6.1f}  " + line, flush=True)
    print(f"   [{time.time() - t0:.0f} s]\n", flush=True)

    print("6. stiffness: spectral radius times h^2 of the 0-form Laplacian M0^-1 d^T M1 d and of curl curl M1^-1 d^T M2 d; cond(M1)")
    for n, N, mp, name in [(2, 16, Map(2), "2D Cartesian"), (2, 16, mp2, "2D map"), (3, 8, Map(3), "3D Cartesian"), (3, 8, mp3, "3D map")]:
        for order, version in [(2, "ma"), (4, "ma"), (4, "col"), (4, "split"), (6, "ma"), (6, "col"), (6, "split")]:
            a, b, c = stiffness(n, order, version, N, mp)
            print(f"   {name:13s} order {order} '{version}':  Laplacian {a:7.2f}   curl curl {b:7.2f}   cond(M1) {c:7.2f}", flush=True)
    print(f"   [{time.time() - t0:.0f} s]\n", flush=True)

    print("7. pairing solve on periodic axes: Chebyshev polynomial q of degree m with max |1 - x q(x)| on the symbol interval of D")
    for order in (4, 6):
        lo, hi, out = chebyshev_inverse(order)
        print(f"   order {order}: symbol of D in [{lo:.4f}, {hi:.4f}]; " + ", ".join(f"m={m}: {e:.0e}" for m, e in out if m in (4, 6, 8, 10, 12, 14, 16)))


if __name__ == "__main__":
    main()
