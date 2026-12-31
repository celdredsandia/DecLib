"""Identities of the transfer operators (periodic and bounded, orders 2 and 4)."""
import numpy as np, scipy.sparse as sp
from dec2d import *

def nrm(M):
    M = sp.csr_matrix(M)
    return 0.0 if M.nnz == 0 else float(abs(M).max())

for per in (True, False):
    for order in (2, 4):
        f = Complex2D(Axis(16, per), Axis(16, per)); c = f.coarse()
        P = [prolongation(f, k, order) for k in range(3)]
        R = [restriction(f, k) for k in range(3)]
        Pd = [dual_prolongation(f, k) for k in range(3)]
        print(f"periodic={per} order={order}")
        print("  d P = P d     :", nrm(f.d0 @ P[0] - P[1] @ c.d0), nrm(f.d1 @ P[1] - P[2] @ c.d1))
        print("  d R = R d     :", nrm(c.d0 @ R[0] - R[1] @ f.d0), nrm(c.d1 @ R[1] - R[2] @ f.d1))
        print("  R P = I       :", [nrm(R[k] @ P[k] - sp.identity(P[k].shape[1])) for k in range(3)])
        # dual complex: dual d on dual k-forms is +-d_{1-k}^T (interior / periodic)
        # dual 0-forms on faces -> dual 1-forms on edges: d1^T ; dual 1 -> dual 2 (vertices): d0^T
        print("  d~ P~ = P~ d~ :", nrm(f.d1.T @ Pd[0] - Pd[1] @ c.d1.T), nrm(f.d0.T @ Pd[1] - Pd[2] @ c.d0.T))
        # pairing adjoints: restriction of dual forms = P^T commutes with the dual d
        print("  d~ P^T = P^T d~:", nrm(c.d1.T @ P[2].T - P[1].T @ f.d1.T), nrm(c.d0.T @ P[1].T - P[0].T @ f.d0.T))
        # constants and total integrals
        one0 = np.ones(c.n0)
        print("  P0 keeps 1    :", abs(P[0] @ one0 - 1).max(), " P2 keeps the total:", abs((P[2].T @ np.ones(f.n2)) - 1).max(),
              " P~0 keeps 1:", abs(Pd[0] @ np.ones(c.n2) - 1).max(), " P~2 keeps the total:", abs(Pd[2].T @ np.ones(f.n0) - 1).max())
        # Galerkin coarse operator of d^T * d keeps the DEC form with the star P^T * P
        A = f.d0.T @ f.star1 @ f.d0
        print("  P^T d^T*d P = d^T (P^T * P) d:", nrm(P[0].T @ A @ P[0] - c.d0.T @ (P[1].T @ f.star1 @ P[1]) @ c.d0))
        # accuracy of prolongation on smooth data (1D, vertex): order
        if per:
            errs = []
            for N in (16, 32, 64):
                a = Axis(N, True); x = np.arange(N) / N; xc = np.arange(N // 2) / (N // 2)
                errs.append(abs(P0_1d(a, order) @ np.sin(2 * np.pi * xc) - np.sin(2 * np.pi * x)).max())
            print("  P0 order      :", np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2]))
