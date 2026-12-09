"""Dual-hosted Poisson in DEC form with the SBP stars: unknown dual 0-cochain y (N dofs), wall values as data.
   -A d Hn^{-1} dtilde(y) = y_f,  A = S^T Hc S,  dtilde(y) = -d^T y + B^T w_wall.
Two readings of dual 0-cochains: (i) point values at the centres (de Rham); (ii) S^T Hc (point values, walls included)."""
import numpy as np
from stag_sbp import wall_block, operators
u = lambda t: np.sin(np.pi * t + 0.5)
for order, (m, n) in ((4, (3, 4)), (6, (5, 7))):
    blk = wall_block(order, m, n)
    out = {}
    for N in (32, 64, 128, 256):
        Q, Hc, Hn = operators(N, order, blk)
        c = np.concatenate([[0.0], (np.arange(N) + 0.5) / N, [1.0]])
        Dc = Q / Hc[:, None]; S = -np.cumsum(Dc, axis=1)[:, :N]; A = S.T @ (Hc[:, None] * S)
        d = np.zeros((N, N + 1)); d[np.arange(N), np.arange(N)] = -1; d[np.arange(N), np.arange(N) + 1] = 1
        B = np.zeros((N + 2, N + 1)); B[0, 0] = -1; B[N + 1, N] = 1
        wb = np.zeros(N + 2); wb[[0, N + 1]] = u(c[[0, N + 1]])
        M = A @ d @ (d.T / Hn[:, None]); bterm = A @ d @ ((B.T @ wb) / Hn)
        R = S.T * Hc                              # norm-weighted reduction of point values
        for name, yf, yex in (("de Rham data", np.pi**2 * u(c[1:-1]), u(c[1:-1])), ("norm-weighted data", R @ (np.pi**2 * u(c)), R @ u(c))):
            y = np.linalg.solve(M, yf + bterm)
            out.setdefault(name + ", vs same reading", []).append(np.abs(y - yex).max())
            if name.startswith("norm"): out.setdefault("norm-weighted data, vs point values", []).append(np.abs(y - u(c[1:-1])).max())
        out.setdefault("const preserved by S^T Hc", []).append(np.abs(R @ np.ones(N + 2) - 1).max())
    for k, E in out.items():
        E = np.array(E); print(f"order {order}: {k:38s} N=256 {E[-1]:.1e} rates {np.round(np.log2(E[:-1] / np.maximum(E[1:], 1e-300)), 2) if E[-1] > 1e-13 else ''}")
