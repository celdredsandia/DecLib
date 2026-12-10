"""Bounded axes: wall tables, the star next to walls with cross terms, boundary data.

Uses the wall blocks of `tools/generate_sbp_star.py` on the `UniformPrimal` and
`UniformDual` layouts, orders 4/2 and 6/3, with the two tables this study adds to the
generator: the dual factor S~ and the norm-adjoint interpolation pair (axis.py).

Maps: x = A s + a p(s) on the unit box with w = 3 (colloc.Map): sheared, distorted, walls
curved. Problems are posed with (-Lap + 1), which has no null space.

    OMP_NUM_THREADS=1 python3 walls.py            # all sections (about 30 minutes)
    python3 walls.py --quick
"""
import sys
import time

import numpy as np

from axis import Axis, gen
from colloc import Map, Star, along, cg, dense, dot, lin, maxnorm, rates, row, scale, solve_along

W = 3.0
KS = [(np.array([2.1, -1.3, 1.7]), 1.0, 0.3), (np.array([-1.1, 2.6, 0.9]), 0.5, 1.2)]
POL = [np.array([1.0, 0.4, -0.3]), np.array([0.2, 1.0, 0.5])]
NAMES = {"uniform_primal": "UniformPrimal", "uniform_dual": "UniformDual"}


# ---------------------------------------------------------------- A. tables
def chebyshev_solve(M, b, lo, hi, tol=1e-14, maxit=400):
    """Chebyshev iteration for M x = b with the spectrum of M in [lo, hi]; returns (x, iterations)."""
    th, de = (hi + lo) / 2, (hi - lo) / 2
    x = np.zeros_like(b)
    r = b.copy()
    sig = th / de
    rho = 1 / sig
    dv = r / th
    b2 = np.linalg.norm(b)
    for it in range(1, maxit + 1):
        x = x + dv
        r = b - M @ x
        if np.linalg.norm(r) < tol * b2:
            return x, it
        rn = 1 / (2 * sig - rho)
        dv = rn * rho * dv + 2 * rn / de * r
        rho = rn
    return x, maxit


def tables_report():
    print("A. wall tables (wall units)")
    for kind in gen.LAYOUTS:
        for order in (4, 6):
            N = 48
            ax = Axis(N, order, kind)
            p = order // 2
            Dc, Dn = ax.S @ ax.d, ax.St @ ax.dt
            sbp = np.abs(ax.Hc[:, None] * Dc + (ax.Hn[:, None] * Dn).T - ax.B).max()
            adj = np.abs(ax.Hc[:, None] * ax.Ixc - (ax.Hn[:, None] * ax.Icx).T).max()
            x, c = ax.x / ax.length, ax.c / ax.length
            deg = {}
            for name, M, src, dst in [("Ixc", ax.Ixc, x, c), ("Icx", ax.Icx, c, x)]:
                d = 0
                while np.abs(M @ src ** d - dst ** d).max() < 1e-11:
                    d += 1
                deg[name] = d - 1
            t = gen.collocation_tables(order, kind)
            ev = np.linalg.eigvals(ax.St)
            rng = np.random.default_rng(0)
            b = rng.normal(size=N + 1)
            xs, its = chebyshev_solve(ax.St, b, ev.real.min(), ev.real.max())
            lower = max(i - j for i in range(N + 1) for j in range(N + 1) if abs(ax.St[i, j]) > 1e-15)
            upper = max(j - i for i in range(N + 1) for j in range(N + 1) if abs(ax.St[i, j]) > 1e-15)
            print(f"  {NAMES[kind]}, order {order}/{p}: SBP identity {sbp:.0e}; Hc Ixc - (Hn Icx)^T {adj:.0e}; "
                  f"wall degree of the interpolations {deg['Ixc']}, {deg['Icx']} (interior {order - 1}), norm {gen.interpolation_norm(N, order, ax.blk, gen.interpolation_block(order, kind)[0]):.6f}")
            print(f"      S~: wall rows {t['dual'].shape[0]} x {t['dual'].shape[1]}, bands {lower} below / {upper} above; "
                  f"cond {np.linalg.cond(ax.St):.2f}; eigenvalues: real part in [{ev.real.min():.3f}, {ev.real.max():.3f}], "
                  f"largest imaginary part {np.abs(ev.imag).max():.3f}")
            print(f"      S~ solve by Chebyshev iteration on that interval: {its} iterations to 1e-14 "
                  f"(error {np.abs(xs - np.linalg.solve(ax.St, b)).max():.0e})")
            print(f"      interior rows of S: cond {np.linalg.cond(ax.S[1:-1]):.2f}; "
                  f"interpolation wall rows: Ixc {t['to_points'].shape[0]} x {t['to_points'].shape[1]} "
                  f"(largest row sum of |entries| {np.abs(ax.Ixc).sum(1).max():.2f}), "
                  f"Icx {t['to_vertices'].shape[0]} x {t['to_vertices'].shape[1]} ({np.abs(ax.Icx).sum(1).max():.2f})")
    print()


# ---------------------------------------------------------------- fields
def scalar_u(n):
    def u(x):
        return sum(amp * np.cos(sum(K[i] * x[i] for i in range(n)) + ph) for K, amp, ph in KS)

    def grad(x):
        return [sum(-amp * K[i] * np.sin(sum(K[j] * x[j] for j in range(n)) + ph) for K, amp, ph in KS) for i in range(n)]

    def f(x):   # (-Lap + 1) u
        return sum(amp * (K[:n] @ K[:n] + 1) * np.cos(sum(K[i] * x[i] for i in range(n)) + ph) for K, amp, ph in KS)
    return u, grad, f


def split(err, axes_kinds, margin=8):
    """(largest entry within `margin` of a wall, largest entry in the middle half) of |err|."""
    e = np.abs(err)
    n = e.ndim
    idx = [np.arange(s) for s in e.shape]
    near = np.zeros(e.shape, bool)
    mid = np.ones(e.shape, bool)
    for a in range(n):
        s = e.shape[a]
        sh = [1] * n
        sh[a] = s
        near |= ((idx[a] < margin) | (idx[a] >= s - margin)).reshape(sh)
        mid &= ((idx[a] >= s // 4) & (idx[a] < s - s // 4)).reshape(sh)
    return e[near].max(), e[mid].max()


def star_rates(n, k, order, kind, version, ns, mp):
    wall, mid, psym = [], [], []
    for N in ns:
        st = Star([Axis(N, order, kind) for _ in range(n)], mp, version)
        al = st.pullback(k, lambda x: [np.cos(1.7 * x[0] + 0.4 * i + (0.9 * x[-1] if n > 1 else 0)) + 0.3 * i for i in range(len(st.comps[k]))])
        c, f = st.cochains(k, al, q=8 if n < 3 else 6)
        s = st.star(k, c)
        sc = maxnorm(f)
        w = m = 0.0
        for a, b in zip(s, f):
            ew, em = split(a - b, None)
            w, m = max(w, ew / sc), max(m, em / sc)
        wall.append(w)
        mid.append(m)
        rng = np.random.default_rng(1)
        c2 = [rng.normal(size=v.shape) for v in c]
        s2 = st.star(k, c2)
        psym.append(abs(dot(st.pairT(k, s), c2) - dot(st.pairT(k, s2), c)) / abs(dot(st.pairT(k, s), c2)))
    return wall, mid, max(psym)


# ---------------------------------------------------------------- 0-form problems
def boundary_mask(st):
    m = np.zeros(tuple(ax.nx for ax in st.axes), bool)
    for a in range(st.n):
        sl = [slice(None)] * st.n
        sl[a] = [0, -1]
        m[tuple(sl)] = True
    return m


def natural_term(st, flux):
    """sum_a (B_a^T x prod_{b != a} Hn_b St_b) flux_a: the boundary term of d^T M1 d for dual (n-1)-cochains.

    Only the rows of flux_a at the wall points along a enter: its natural data, integrals over the
    boundary dual cells."""
    out = 0
    for a in range(st.n):
        g = along(st.axes[a].B.T, flux[a], a, st.n)
        for b in range(st.n):
            if b != a:
                g = scale(st.axes[b].Hn, along(st.axes[b].St, g, b, st.n), b, st.n)
        out = out + g
    return out


def scalar_problem(n, order, kind, version, N, mp, bc, material=None):
    """(-Lap + 1) u = f for primal 0-forms in the weak form d^T M1 d u + M0 u = M0 f + boundary term."""
    st = Star([Axis(N, order, kind) for _ in range(n)], mp, version)
    u, grad, f = scalar_u(n)
    x = mp.x(st.coords(()))
    shape = tuple(ax.nx for ax in st.axes)
    ue = np.broadcast_to(u(x), shape).copy()
    fe = np.broadcast_to(f(x), shape).copy()
    A = lambda v: lin(1, st.dT(0, st.mass(1, st.d(0, v))), 1, st.mass(0, v))
    rhs = st.mass(0, [fe])[0]
    if bc == "dirichlet":
        bd = boundary_mask(st)
        lift = np.where(bd, ue, 0.0)
        rhs = np.where(bd, 0.0, rhs - A([lift])[0])
        op = lambda v: [np.where(bd, 0.0, A([np.where(bd, 0.0, v[0])])[0])]
        sol, it = cg(op, [rhs])
        sol = sol[0] + lift
    else:
        _, flux = st.cochains(1, st.pullback(1, grad), q=8 if n < 3 else 6)   # true dual cochains of star du
        rhs = rhs + natural_term(st, flux)
        sol, it = cg(A, [rhs])
        sol = sol[0]
    return np.max(np.abs(sol - ue)) / np.max(np.abs(ue)), it


def curlcurl2d(order, kind, version, N, mp):
    """2D curl curl E + E = F for primal 1-forms with the tangential trace given on the wall edges."""
    n = 2
    st = Star([Axis(N, order, kind) for _ in range(n)], mp, version)

    def E(x):
        return [sum(e[i] * amp * np.cos(K[0] * x[0] + K[1] * x[1] + ph) for (K, amp, ph), e in zip(KS, POL)) for i in range(n)]

    def F(x):
        out = [0, 0]
        for (K, amp, ph), e in zip(KS, POL):
            K2, e2 = K[:2], e[:2]
            v = (K2 @ K2) * e2 - K2 * (K2 @ e2) + e2
            c = amp * np.cos(K2[0] * x[0] + K2[1] * x[1] + ph)
            out = [out[i] + v[i] * c for i in range(n)]
        return out

    cE = st.primal(1, st.pullback(1, E))
    cF = st.primal(1, st.pullback(1, F))
    bd = []
    for i, A in enumerate(st.comps[1]):
        m = np.zeros(cE[i].shape, bool)
        b = 1 - A[0]
        sl = [slice(None)] * n
        sl[b] = [0, -1]
        m[tuple(sl)] = True
        bd.append(m)
    op0 = lambda v: lin(1, st.dT(1, st.mass(2, st.d(1, v))), 1, st.mass(1, v))
    lift = [np.where(m, c, 0.0) for m, c in zip(bd, cE)]
    rhs = [np.where(m, 0.0, r - l) for m, r, l in zip(bd, st.mass(1, cF), op0(lift))]
    op = lambda v: [np.where(m, 0.0, w) for m, w in zip(bd, op0([np.where(m, 0.0, t) for m, t in zip(bd, v)]))]
    sol, it = cg(op, rhs)
    err = lin(1, lin(1, sol, 1, lift), -1, cE)
    rms = np.sqrt(sum(np.sum(e ** 2) for e in err) / sum(np.sum(c ** 2) for c in cE))
    return maxnorm(err) / maxnorm(cE), it, rms


# ---------------------------------------------------------------- nested forms
def dtilde(st, F):
    """d~ on dual (n-1)-cochains (no signs): sum of the differences along each component's own axis."""
    return sum(along(st.axes[a].dt, F[a], a, st.n) for a in range(st.n))


def nested_checks(order, kind, version, N, mp):
    """2D: P_0^T d~ F + d^T P_1^T F = boundary term; the nested codifferential against M0^-1 d^T M1."""
    n = 2
    st = Star([Axis(N, order, kind) for _ in range(n)], mp, version)
    rng = np.random.default_rng(3)
    c = [rng.normal(size=tuple(ax.N if a in A else ax.nx for a, ax in enumerate(st.axes))) for A in st.comps[1]]
    F = st.star(1, c)
    lhs = st.pairT(0, [dtilde(st, F)])[0] + st.dT(0, st.pairT(1, F))[0]
    commute = np.abs(lhs - natural_term(st, F)).max() / np.abs(lhs).max()
    weak = st.dT(0, st.mass(1, c))[0]
    nested = -st.pairT(0, [dtilde(st, F)])[0]
    bd = boundary_mask(st)
    return commute, np.abs((weak - nested)[~bd]).max() / np.abs(weak).max(), np.abs((weak - nested)[bd]).max() / np.abs(weak).max()


def nested_neumann(n, order, kind, version, N, mp):
    """(-Lap + 1) u = f with Neumann data, nested: the wall rows of star d u are replaced by the given
    natural data before d~. Dense solve (the operator is not symmetric when the map has cross terms)."""
    st = Star([Axis(N, order, kind) for _ in range(n)], mp, version)
    u, grad, f = scalar_u(n)
    x = mp.x(st.coords(()))
    shape = tuple(ax.nx for ax in st.axes)
    ue = np.broadcast_to(u(x), shape).copy()
    fe = np.broadcast_to(f(x), shape).copy()
    _, flux = st.cochains(1, st.pullback(1, grad))

    def override(F, data):
        out = []
        for a in range(n):
            G = F[a].copy()
            for side in (0, -1):
                sl = [Ellipsis] + [slice(None)] * n
                sl[1 + a] = side
                G[tuple(sl)] = data[a][tuple(sl[1:])] if data is not None else 0.0
            out.append(G)
        return out

    def op(v):
        F = override(st.star(1, st.d(0, v)), None)
        return [-st.pairT(0, [dtilde(st, F)])[0] + st.mass(0, v)[0]]

    Am = dense(op, [shape])
    zero = [np.zeros_like(fl) for fl in flux]
    G = override(zero, flux)
    rhs = st.mass(0, [fe])[0] + st.pairT(0, [dtilde(st, G)])[0]
    sol = np.linalg.solve(Am, rhs.ravel()).reshape(shape)
    return np.max(np.abs(sol - ue)) / np.max(np.abs(ue)), np.abs(Am - Am.T).max() / np.abs(Am).max()


def dual_hosted_1d(order, kind, N, mp, bc):
    """1D: -u'' + u = f with u a dual 0-form (values at the points, the wall values natural data).

    Dirichlet: the wall values are given; d K0^-1 S~ d~ u - R1(u) = -R1(f) on the primal edges, with the
    edge integrals of u from the star of the dual 0-form (M1^-1 P1^T u). Neumann: u' at the wall vertices
    (essential for the primal 0-form q = star d~ u) is given and the wall values are unknowns."""
    st = Star([Axis(N, order, kind)], mp)
    ax = st.axes[0]
    u, grad, f = scalar_u(1)
    xc = mp.x(st.coords((0,)))
    uc = u(xc)
    K0 = st.kappa(0, ())[(0, 0)]                       # det J at the vertices
    M1 = dense(lambda v: st.mass(1, v), [(N,)])
    P1T = ax.S.T * ax.Hc[None, :]                      # dual 0-cochain (N + 2) -> primal 1 space
    star_inv1 = np.linalg.solve(M1, P1T)               # dual 0 -> primal 1 (edge integrals of u)
    Lq = (ax.St @ ax.dt) / K0[:, None]                 # dual 0 -> primal 0: u' at the vertices
    Aop = -ax.d @ Lq + star_inv1                       # N x (N + 2)
    rhs = st.primal(1, st.pullback(1, lambda x: [f(x)]))[0]
    if bc == "dirichlet":
        sol = uc.copy()
        sol[1:-1] = np.linalg.solve(Aop[:, 1:-1], rhs - Aop[:, [0, -1]] @ uc[[0, -1]])
    else:
        xv = mp.x(st.coords(()))
        g = grad(xv)[0]
        rows = np.vstack([Aop, Lq[[0, -1]]])
        sol = np.linalg.solve(rows, np.concatenate([rhs, g[[0, -1]]]))
    return np.max(np.abs(sol - uc)) / np.max(np.abs(uc))


def positivity(n, k, order, kind, version, N, mp):
    """Smallest eigenvalue of the stencil T in the norm H (H^1/2 T H^-1/2), against that of kappa at the points."""
    st = Star([Axis(N, order, kind) for _ in range(n)], mp, version)
    shapes = [tuple(ax.nc if a in A else ax.nx for a, ax in enumerate(st.axes)) for A in st.comps[k]]
    Tm = dense(lambda al: st.T(k, al), shapes)
    h = np.concatenate([st.H(A, np.ones(s)).ravel() for A, s in zip(st.comps[k], shapes)])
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


# ---------------------------------------------------------------- main
def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    tables_report()
    cases = [(kind, order) for kind in gen.LAYOUTS for order in (4, 6)]

    mp1 = Map(1, 0.0, 0.3, W)
    ns1 = [32, 64, 128] if quick else [32, 64, 128, 256]
    print(f"B. 1D, x = s + 0.3 sin(3 s)/3 (N = {ns1}); relative max errors")
    for kind, order in cases:
        print(f"  {NAMES[kind]}, order {order}/{order // 2}")
        for k, name in [(1, "star of 1-forms (to dual 0-forms)"), (0, "star of 0-forms (to dual 1-forms)")]:
            w, m, ps = star_rates(1, k, order, kind, "ma", ns1, mp1)
            row(f"  {name}: near walls", w)
            row("     middle half", m)
        for bc in ("dirichlet", "neumann"):
            row(f"  (-Lap + 1) u = f, primal 0-form, {bc}", [scalar_problem(1, order, kind, "ma", N, mp1, bc)[0] for N in ns1])
        row("     Neumann, nested (wall rows replaced)", [nested_neumann(1, order, kind, "ma", N, mp1)[0] for N in ns1])
        for bc in ("dirichlet", "neumann"):
            row(f"  dual 0-form, {bc}", [dual_hosted_1d(order, kind, N, mp1, bc) for N in ns1])
    print(f"   [{time.time() - t0:.0f} s]\n", flush=True)

    mp2 = Map(2, 0.3, 0.2, W)
    ang = positivity(2, 1, 4, "uniform_primal", "ma", 16, mp2)[0]
    ns2 = [16, 32, 64] if quick else [16, 32, 64, 128]
    ns26 = [24, 48] if quick else [24, 48, 96]
    print(f"C. 2D, sigma = 0.3, a = 0.2, w = 3 (grid lines down to {ang:.0f} deg); relative max errors")
    for kind, order in cases:
        ns = ns2 if order == 4 else ns26
        print(f"  {NAMES[kind]}, order {order}/{order // 2} (N = {ns})")
        for version in ("ma", "col"):
            for k in (1,) if version == "col" else (0, 1, 2):
                w, m, ps = star_rates(2, k, order, kind, version, ns, mp2)
                row(f"  star of {k}-forms '{version}': near walls", w)
                row(f"     middle half (asymmetry in P {ps:.0e})", m)
            for bc in ("dirichlet", "neumann"):
                r = [scalar_problem(2, order, kind, version, N, mp2, bc) for N in ns]
                row(f"  (-Lap + 1) u = f '{version}', {bc} ({r[-1][1]} it)", [v[0] for v in r])
            nc = ns if order == 4 else ([24, 36, 48] if quick else [24, 36, 48, 72])
            r = [curlcurl2d(order, kind, version, N, mp2) for N in nc]
            row(f"  curl curl E + E = F '{version}', N = {nc} ({r[-1][1]} it)", [v[0] for v in r], nc)
            row("     root mean square error", [v[2] for v in r], nc)
        nn = [16, 32, 48] if order == 4 else [24, 36, 48]
        r = [nested_neumann(2, order, kind, "ma", N, mp2) for N in nn]
        row(f"  Neumann, nested, N = {nn} (asymmetry {r[-1][1]:.0e})", [v[0] for v in r], nn)
        cm = nested_checks(order, kind, "ma", 24, mp2)
        print(f"    P_0^T d~ + d^T P_1^T - boundary term: {cm[0]:.0e}; nested codifferential - M0^-1 d^T M1: "
              f"{cm[1]:.0e} at interior vertices, {cm[2]:.0e} at wall vertices")
        print(f"   [{time.time() - t0:.0f} s]", flush=True)
    print()

    print("D. positivity of the point stencil in the norm H, 2D 1-forms, N = 20: smallest eigenvalue of H^1/2 T H^-1/2")
    print("   against the smallest eigenvalue of kappa at the points")
    maps = [(0.0, 0.0), (0.3, 0.2), (1.0, 0.0), (1.0, 0.3), (2.0, 0.2), (3.0, 0.15)]
    for kind, order in cases:
        print(f"  {NAMES[kind]}, order {order}/{order // 2}:   sigma     a  min angle   kappa     'ma'    'col'")
        for sg, a in maps:
            mp = Map(2, sg, a, W)
            r = [positivity(2, 1, order, kind, v, 20, mp) for v in ("ma", "col")]
            print(f"                                {sg:5.2f} {a:5.2f}   {r[0][0]:6.1f}   {r[0][1]:7.4f}  {r[0][2]:7.4f}  {r[1][2]:7.4f}", flush=True)
    print(f"   [{time.time() - t0:.0f} s]\n", flush=True)

    mp3 = Map(3, 0.3, 0.15, W)
    print("E. 3D, sigma = 0.3, a = 0.15, w = 3: (-Lap + 1) u = f for 0-forms, relative max error")
    for kind, order in cases:
        ns = ([12, 16, 24] if quick else [12, 16, 24, 32]) if order == 4 else ([20, 28] if quick else [20, 28, 40])
        print(f"  {NAMES[kind]}, order {order}/{order // 2} (N = {ns})")
        for version in ("ma",) if quick else ("ma", "col"):
            for bc in ("dirichlet", "neumann"):
                r = [scalar_problem(3, order, kind, version, N, mp3, bc) for N in ns]
                row(f"  '{version}', {bc} ({r[-1][1]} it)", [v[0] for v in r], ns)
        print(f"   [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
