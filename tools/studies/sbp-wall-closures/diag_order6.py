"""Order 6 with wall rows exact to degree 2: smallest residual reached.

Usage: python3 diag_order6.py NDUAL NPRIMAL BLOCK [SEED [couple]]. Prints the
five smallest left-wall residuals (wall units, h = 1) over 30 random starts and
the best offsets; "couple" lets the wall vertex cell join the block.
"""
import sys

import numpy as np
from scipy.optimize import least_squares

import geom1d as G

G.COUPLE_WALL = len(sys.argv) > 5
nd, npr, b = map(int, sys.argv[1:4])
N = 48
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 0)


def F(g):
    x, y, h = G.grid(N, g[:nd], g[nd:])
    pen = max(0, 0.05 * h - G.ordered(x, y)) / h
    r = G.wall_residual(6, 3, b, g[:nd], g[nd:], "primal", N)
    return np.concatenate([r, [100 * pen]])


res = []
for _ in range(30):
    sol = least_squares(F, rng.uniform(-0.45, 0.45, nd + npr), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=3000)
    res.append((np.abs(sol.fun).max(), np.round(sol.x, 4)))
res.sort(key=lambda t: t[0])
print(nd, npr, b, [f"{r:.1e}" for r, _ in res[:5]], res[0][1], flush=True)
