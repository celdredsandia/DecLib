"""Consistency of the open-boundary weights: a steady geostrophic channel flow.

Usage: python consistency.py

A uniform zonal flow u = U with the geostrophic depth h = H - (f U / g)(y - 1/2)
is a steady solution of the nonlinear shallow water equations in a channel
with walls at y = 0 and y = 1. The channel is open at x = 0 (inflow: exact
boundary flux and PV as data) and at x = 2 (outflow: exact boundary flux,
interior PV; mapping I: exact Bernoulli value). The script reports the
largest momentum tendency |u_t| per unit length:

- away from the walls (the open boundaries and the interior);
- on the edges next to the walls, for the open channel and for a periodic
  channel with the same walls, which shows the wall behaviour that the open
  boundaries do not change.

Mapping II compares the unique local slot weights (shift t = 0) with the
other members of the family W + t d(delta_v) (t = +-1/2, the size of the
Thuburn-rule entries), which are exact in the budgets as well.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from complex2d import Grid2D  # noqa: E402
from kelvin import initial_state, quadrant_integrals  # noqa: E402
from open2d import OpenTrisk, tendencies_I, tendencies_II  # noqa: E402

GC, H, F0, U = 1.0, 1.0, 4.0, 0.05


def depth(x, y):
    return H - F0 * U / GC * (y - 0.5)


def vel(x, y):
    return U + 0.0 * x, 0.0 * x


def near_wall_masks(g, n):
    key_of = {e: k for k, e in g.E.items()}
    near = np.array([(k[0] == "y" and k[2] in (0, n - 1)) or (k[0] == "x" and k[2] in (0, 1, n - 1, n))
                     for k in (key_of[e] for e in range(g.nE))])
    return near, key_of


def shift_slots(tr, t):
    """W + t d(delta_v) on every slot column (still exact, see FINDINGS.md)."""
    g = tr.g
    fe, fc, fv = [], [], []
    for k, v in enumerate(tr.OB):
        col = tr.W[:, g.nE + k] + t * g.P1[:, v]
        for e in np.nonzero(np.abs(col) > 1e-15)[0]:
            fe.append(e)
            fc.append(g.nE + k)
            fv.append(col[e])
    tr.fe, tr.fc, tr.fval = np.array(fe), np.array(fc), np.array(fv)


def open_channel(mapping, n, t=0.0):
    xs, ys = np.linspace(0, 2, 2 * n + 1), np.linspace(0, 1, n + 1)
    g = Grid2D(xs, ys)
    tr = OpenTrisk(g, mapping, ("left", "right"), "metric", solver="sparse")
    near, key_of = near_wall_masks(g, n)
    vkey = {v: k for k, v in g.V.items()}
    if mapping == "II":
        if t:
            shift_slots(tr, t)
        h, u, _ = initial_state(tr, depth, vel)
        Fb = np.zeros(len(tr.OB))
        q_in = np.zeros(len(tr.OB))
        for k, (v, side, edges) in enumerate(tr.slots):
            y = g.ys[vkey[v][1]]
            q_in[k] = F0 / depth(0.0, y)
            for e in edges:  # exact flux through the half edge at v (depth linear in y)
                _, _, jj = key_of[e]
                ym = 0.5 * (g.ys[jj] + g.ys[jj + 1])
                Fb[k] += (U if side == "right" else -U) * depth(0.0, 0.5 * (y + ym)) * abs(ym - y)
        T = tendencies_II(tr, h, u, Fb, q_in, GC, F0)
        r = np.abs(T["u_t"]) / g.primal_length()
    else:
        h, u, ub = initial_state(tr, depth, vel)
        ycs = np.array([g.yc[key_of[w][2]] for w in tr.open_edges])
        Bw = 0.5 * U**2 + GC * depth(0.0, ycs)
        T = tendencies_I(tr, h, u, ub, Bw, F0 / depth(0.0, ycs), GC, F0)
        r = np.abs(T["u_t"]) / g.dual_length()
    return r[~near].max(), r[near].max(), np.abs(T["h_t"]).max()


def periodic_channel(mapping, n):
    xs, ys = np.linspace(0, 2, 2 * n + 1), np.linspace(0, 1, n + 1)
    g = Grid2D(xs, ys, periodic=(True, False))
    tr = OpenTrisk(g, mapping, (), "metric", solver="sparse")
    near, key_of = near_wall_masks(g, n)
    D = quadrant_integrals(g, depth)
    isx = np.array([key_of[e][0] == "x" for e in range(g.nE)])
    if mapping == "II":
        Lp = g.primal_length()
        T = tendencies_II(tr, D.sum(1), np.where(isx, U * Lp, 0.0), np.zeros(0), np.zeros(0), GC, F0)
        r = np.abs(T["u_t"]) / Lp
    else:
        Ld = g.dual_length()
        vkey = {v: k for k, v in g.V.items()}
        ub = np.zeros(len(g.bdry_qe))
        for v, be in g.QE_b.items():
            ub[be - g.nE] = U * (xs[1] - xs[0]) * (1 if vkey[v][1] == 0 else -1)
        T = tendencies_I(tr, D.sum(0), np.where(~isx, U * Ld, 0.0), ub, np.zeros(0), np.zeros(0), GC, F0)
        r = np.abs(T["u_t"]) / Ld
    return r[~near].max(), r[near].max()


def main():
    print(f"steady geostrophic channel flow, f U = {F0 * U}: max |u_t| per unit length")
    print("open channel (inflow x = 0, outflow x = 2)       | periodic walled channel")
    for n in (8, 16, 32):
        for mapping, shifts in (("II", (0.0, 0.5, -0.5)), ("I", (0.0,))):
            pa, pw = periodic_channel(mapping, n)
            for t in shifts:
                a, w, ht = open_channel(mapping, n, t)
                label = f"slot shift t = {t:+.1f}" if mapping == "II" else "                  "
                print(f"n {n:2d} mapping {mapping:2s} {label}  away from walls {a:.2e}  next to walls {w:.2e}"
                      f"  | away {pa:.2e}  next to walls {pw:.2e}   (max |h_t| {ht:.1e})")


if __name__ == "__main__":
    main()
