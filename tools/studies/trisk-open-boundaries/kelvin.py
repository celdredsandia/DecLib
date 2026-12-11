"""Radiation (Flather-type) open boundaries for TRiSK shallow water, both mappings.

Usage: python open2d.py kelvin   (or python kelvin.py)

Boundary data from a radiation condition with an external rest state
(Bernoulli value B_ext = g H, lam = L c / g with L the length of the open
boundary piece and c = sqrt(g H)):

    mapping II   F_b = lam (B*_b - B_ext)        (outward flux of each slot)
    mapping I    B_w = B_ext + F_out,w / lam     (Bernoulli at open midpoints)

Both make the available energy E_a = E - B_ext M (+ const) non-increasing:
dE_a/dt = -sum lam (B* - B_ext)^2 (II) or -sum F_out^2 / lam (I), from the
exact energy budget dE/dt = -sum B* F_out of open2d.py.

Tests:
  1. a Kelvin wave leaving a channel (walls at y = 0 and y = Ly, open at x = 0
     and x = Lx; normal incidence) against the closed channel;
  2. a Gaussian hump in a box open on all sides (oblique incidence and
     corners), f = 0, against a reference run on a twice larger closed box,
     compared in the inner window before reflections from its walls return.
Also checked at every step: dE_a/dt from the tendencies equals the
radiation term (exact energy budget) and is <= 0.
"""
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from complex2d import Grid2D  # noqa: E402
from open2d import SIDES, OpenTrisk, tendencies_I, tendencies_II  # noqa: E402

GAUSS = (np.array([-1.0, 1.0]) / np.sqrt(3.0) + 1.0) / 2.0  # 2-point Gauss on [0, 1]


def line(p0, p1, vel):
    """Line integral of the velocity along the segment p0 -> p1 (3-point Gauss)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.array([0.5 - np.sqrt(0.15), 0.5, 0.5 + np.sqrt(0.15)])
    w = np.array([5.0, 8.0, 5.0]) / 18.0
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    ux, uy = vel(pts[:, 0], pts[:, 1])
    return float(w @ (ux * (p1[0] - p0[0]) + uy * (p1[1] - p0[1])))


def rect(x0, x1, y0, y1, fn):
    X, Y = np.meshgrid(x0 + GAUSS * (x1 - x0), y0 + GAUSS * (y1 - y0))
    return fn(X, Y).mean() * (x1 - x0) * (y1 - y0)


def quadrant_integrals(g, depth):
    """D[v, c]: integral of the depth over the part of cell c in the dual cell of v."""
    D = np.zeros((g.nV, g.nC))
    for (i, j), c in g.C.items():
        xa, xm, xb = g.xs[i], g.xc[i], g.xs[i + 1]
        ya, ym, yb = g.ys[j], g.yc[j], g.ys[j + 1]
        D[g.V[(i, j)], c] = rect(xa, xm, ya, ym, depth)
        D[g.V[(i + 1, j)], c] = rect(xm, xb, ya, ym, depth)
        D[g.V[(i, j + 1)], c] = rect(xa, xm, ym, yb, depth)
        D[g.V[(i + 1, j + 1)], c] = rect(xm, xb, ym, yb, depth)
    return D


def dual_points(g):
    pts = np.zeros((g.nQV, 2))
    for k, v in g.QV.items():
        if k[0] == "c":
            pts[v] = (g.xc[k[1]], g.yc[k[2]])
        else:
            d, i, j = {e: kk for kk, e in g.E.items()}[k[1]]
            pts[v] = (g.xc[i], g.ys[j]) if d == "x" else (g.xs[i], g.yc[j])
    return pts


def initial_state(tr, depth, vel):
    """Integrated depth and circulations of a continuous state, both mappings."""
    g = tr.g
    D = quadrant_integrals(g, depth)
    vxy = {v: (g.xs[i], g.ys[j]) for (i, j), v in g.V.items()}
    if tr.mapping == "II":
        h = D.sum(1)
        u = np.zeros(g.nE)
        for e in range(g.nE):
            lo, hi = np.nonzero(g.P1[e] < 0)[0][0], np.nonzero(g.P1[e] > 0)[0][0]
            u[e] = line(vxy[lo], vxy[hi], vel)
        return h, u, None
    h = D.sum(0)
    q = dual_points(g)
    u = np.zeros(g.nE)
    for e in range(g.nE):
        lo, hi = np.nonzero(g.Q1[e] < 0)[0][0], np.nonzero(g.Q1[e] > 0)[0][0]
        u[e] = line(q[lo], q[hi], vel)
    u[tr.closed_edges] = 0.0
    ub = np.zeros(len(g.bdry_qe))
    for v, be in g.QE_b.items():
        lo, hi = np.nonzero(g.Q1[be] < 0)[0][0], np.nonzero(g.Q1[be] > 0)[0][0]
        ub[be - g.nE] = line(q[lo], vxy[v], vel) + line(vxy[v], q[hi], vel)
    return h, u, ub


def slot_lengths(tr):
    """Length of the open boundary piece of each boundary datum."""
    g = tr.g
    Lp = g.primal_length()
    if tr.mapping == "II":  # half of each boundary edge of the slot's side at the vertex
        return np.array([0.5 * Lp[edges].sum() for (_, _, edges) in tr.slots])
    return Lp[tr.open_edges]


class Run:
    def __init__(self, xs, ys, mapping, open_sides, gconst, H, f):
        g = Grid2D(xs, ys)
        t0 = time.time()
        self.tr = OpenTrisk(g, mapping, open_sides, "metric", solver="sparse")
        self.setup_time = time.time() - t0
        self.g, self.mapping, self.gc, self.H, self.f = g, mapping, gconst, H, f
        c = np.sqrt(gconst * H)
        nB = len(self.tr.OB) if mapping == "II" else len(self.tr.open_edges)
        self.lam = slot_lengths(self.tr) * c / gconst
        self.Bext = gconst * H
        self.q_in = np.full(nB, f / H)
        self.rad = (self.lam, self.Bext)

    def tend(self, s):
        tr = self.tr
        if self.mapping == "II":
            h, u = s
            T = tendencies_II(tr, h, u, None, self.q_in, self.gc, self.f, radiation=self.rad)
            return T, (T["h_t"], T["u_t"])
        h, u, ub = s
        T = tendencies_I(tr, h, u, ub, None, self.q_in, self.gc, self.f, radiation=self.rad)
        return T, (T["h_t"], T["u_t"], T["ub_t"])

    def avail(self, s, T, mask=None):
        """Available energy sum K h / A + g (h - H A)^2 / (2 A), per T cell."""
        A = self.tr.T_area
        h = s[0]
        e = T["K"] * h / A + self.gc * (h - self.H * A) ** 2 / (2 * A)
        return e.sum() if mask is None else e[mask].sum()

    def run(self, s, dt, nsteps, every=None, mask=None):
        hist = []
        worst_budget, worst_sign = 0.0, -np.inf
        for n in range(nsteps):
            T, k1 = self.tend(s)
            # exact energy budget and its sign, from the tendencies at this state
            dE = T["F"] @ T["u_t"] + T["B"] @ T["h_t"]
            rhs = -(T["Bstar"] - self.Bext) @ T["Fout"]  # d/dt (E - B_ext M)
            dEa = dE - self.Bext * T["h_t"].sum()
            scale = np.abs(T["F"] * T["u_t"]).sum() + np.abs(T["B"] * T["h_t"]).sum() + 1e-300
            worst_budget = max(worst_budget, abs(dEa - rhs) / scale)
            worst_sign = max(worst_sign, dEa / scale)
            if every and n % every == 0:
                hist.append((n * dt, self.avail(s, T, mask)))
            s1 = tuple(a + 0.5 * dt * b for a, b in zip(s, k1))
            k2 = self.tend(s1)[1]
            s2 = tuple(a + 0.5 * dt * b for a, b in zip(s, k2))
            k3 = self.tend(s2)[1]
            s3 = tuple(a + dt * b for a, b in zip(s, k3))
            k4 = self.tend(s3)[1]
            s = tuple(a + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(s, k1, k2, k3, k4))
        T = self.tend(s)[0]
        hist.append((nsteps * dt, self.avail(s, T, mask)))
        return s, hist, worst_budget, worst_sign

    def eta_max(self, s, mask=None):
        A = self.tr.T_area
        eta = s[0] / A - self.H
        return np.abs(eta if mask is None else eta[mask]).max()


def kelvin(mapping, n=32, a=0.01):
    """Kelvin wave along the wall y = 0, leaving through x = 2."""
    gc, H, f = 1.0, 1.0, 4.0
    c = np.sqrt(gc * H)
    Lx, Ly, x0, w = 2.0, 1.0, 0.6, 0.15

    def depth(x, y):
        return H + a * np.exp(-f * y / c) * np.exp(-(((x - x0) / w) ** 2))

    def vel(x, y):
        return (gc / c) * (depth(x, y) - H), 0.0 * x

    xs, ys = np.linspace(0, Lx, 2 * n + 1), np.linspace(0, Ly, n + 1)
    out = {}
    for name, sides in (("closed", ()), ("radiation", ("left", "right"))):
        r = Run(xs, ys, mapping, sides, gc, H, f)
        s0 = initial_state(r.tr, depth, vel)
        s0 = s0 if mapping == "I" else s0[:2]
        dt = 0.4 * (Lx / (2 * n)) / c
        nsteps = int(round(3.0 / dt))
        s, hist, wb, ws = r.run(s0, dt, nsteps, every=max(1, nsteps // 12))
        E0 = hist[0][1]
        out[name] = dict(E=[(t, e / E0) for t, e in hist], eta=r.eta_max(s) / a, budget=wb, sign=ws,
                         setup=r.setup_time)
    return out


def hump(mapping, n=20, a=0.01, t_end=1.2):
    """Gaussian hump in the unit box open on all sides (f = 0) against a closed box twice
    as large (reference), compared on the unit box before reflections return."""
    gc, H, f = 1.0, 1.0, 0.0
    c = np.sqrt(gc * H)

    def depth(x, y):
        return H + a * np.exp(-(((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.1**2))

    def vel(x, y):
        return 0.0 * x, 0.0 * x

    dt = 0.4 / n / c
    nsteps = int(round(t_end / dt))
    res = {}
    xs = np.linspace(0, 1, n + 1)
    xb = np.linspace(-0.5, 1.5, 2 * n + 1)

    def window(g, inside):
        # mapping II: dual cells of the vertices strictly inside the unit box
        # (the same region in both runs); mapping I: the primal cells inside it
        if mapping == "II":
            pts = np.array([(g.xs[i], g.ys[j]) for (i, j) in g.V])
            tol = -1e-12
        else:
            pts = np.array([(g.xc[i], g.yc[j]) for (i, j) in g.C])
            tol = 1e-12
        lo, hi = (0.0, 1.0) if inside else (-np.inf, np.inf)
        return ((pts[:, 0] > lo - tol) & (pts[:, 0] < hi + tol) & (pts[:, 1] > lo - tol)
                & (pts[:, 1] < hi + tol))

    every = max(1, nsteps // 6)
    r = Run(xs, xs, mapping, SIDES, gc, H, f)
    s0 = initial_state(r.tr, depth, vel)
    s0 = s0 if mapping == "I" else s0[:2]
    m = window(r.g, True)
    s, hist, wb, ws = r.run(s0, dt, nsteps, every=every, mask=m)
    res["radiation"] = dict(E=hist, budget=wb, sign=ws, eta=r.eta_max(s) / a)
    s, hist, wb, ws = Run(xs, xs, mapping, (), gc, H, f).run(s0, dt, nsteps, every=every, mask=m)
    res["closed"] = dict(E=hist, budget=wb, sign=ws, eta=None)
    rb = Run(xb, xb, mapping, (), gc, H, f)
    mask = window(rb.g, True)
    sb = initial_state(rb.tr, depth, vel)
    sb = sb if mapping == "I" else sb[:2]
    s, hist, wb, ws = rb.run(sb, dt, nsteps, every=every, mask=mask)
    res["reference"] = dict(E=hist, budget=wb, sign=ws, eta=rb.eta_max(s, mask) / a)
    return res


def main():
    print("Kelvin wave (a = 0.01 H, Rossby radius Ly/4) leaving a 2 x 1 channel, t = 3:")
    print("available energy E_a(t)/E_a(0); max|eta|/a at t = 3; worst relative energy-budget")
    print("residual and worst dE_a/dt (relative, must be <= 0) over all steps")
    for n in (16, 32):
        print(f"cells per unit length {n}")
        for mapping in ("II", "I"):
            out = kelvin(mapping, n=n)
            for name, o in out.items():
                Es = " ".join(f"{e:.3f}" for _, e in o["E"])
                print(f"  mapping {mapping:2s} {name:9s} E_a: {Es}")
                print(f"  {'':12s}{'':9s} final {o['E'][-1][1]:.2e}  max|eta|/a {o['eta']:.2e}  "
                      f"budget {o['budget']:.1e}  max dE_a/dt {o['sign']:+.1e}  (W setup {o['setup']:.1f} s)")
    print("\nGaussian hump (f = 0) in the open unit box against a closed 2 x 2 box, t = 1.2:")
    print("available energy in the unit box (mapping II: dual cells of its interior vertices) / E_a(0)")
    for n in (10, 20):
        print(f"cells per unit length {n}")
        for mapping in ("II", "I"):
            res = hump(mapping, n=n)
            E0 = res["reference"]["E"][0][1]
            for name, o in res.items():
                Es = " ".join(f"{e / E0:.4f}" for _, e in o["E"])
                extra = f"  max|eta|/a {o['eta']:.2e}" if o["eta"] is not None else ""
                print(f"  mapping {mapping:2s} {name:9s} {Es}  budget {o['budget']:.1e}  "
                      f"max dE_a/dt {o['sign']:+.1e}{extra}")
            excess = (res["radiation"]["E"][-1][1] - res["reference"]["E"][-1][1]) / E0
            print(f"  mapping {mapping:2s} reflected energy (open minus reference, fraction of E_a(0)): "
                  f"{excess:+.2e}")


if __name__ == "__main__":
    main()
