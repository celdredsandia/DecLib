"""2D tensor-product check of the SBP stars: primal-hosted 0-form Poisson on [0,1]^2.
   star_0 = Hn x Hn, star_1 = (A x Hn, Hn x A), K = Kx x Hn + Hn x Ky, with K = d^T A d = Q^T Hc^{-1} Q per axis."""
import numpy as np
from stag_sbp import wall_block, operators
u = lambda x, y: np.sin(np.pi * x + 0.5) * np.sin(np.pi * y + 0.3)
ux = lambda x, y: np.pi * np.cos(np.pi * x + 0.5) * np.sin(np.pi * y + 0.3)
uy = lambda x, y: np.pi * np.sin(np.pi * x + 0.5) * np.cos(np.pi * y + 0.3)
for order, (m, n) in ((4, (3, 4)), (6, (5, 7))):
    blk = wall_block(order, m, n)
    for bc in ("dirichlet", "neumann"):
        E = []
        for N in (16, 32, 64):
            Q, Hc, Hn = operators(N, order, blk); K1 = Q.T @ (Q / Hc[:, None]); H = np.diag(Hn)
            x = np.linspace(0, 1, N + 1); X, Y = np.meshgrid(x, x, indexing="ij")
            K = np.kron(K1, H) + np.kron(H, K1); W = np.kron(H, H)
            U = u(X, Y).ravel(); rhs = W @ (2 * np.pi ** 2 * U)
            if bc == "dirichlet":
                inner = np.zeros((N + 1, N + 1), bool); inner[1:-1, 1:-1] = True; I = inner.ravel()
                sol = np.linalg.solve(K[np.ix_(I, I)], rhs[I] - K[np.ix_(I, ~I)] @ U[~I])
                E.append(np.abs(sol - U[I]).max())
            else:   # natural data: boundary flux weighted by the tangential norm
                g = np.zeros((N + 1, N + 1))
                g[0, :] -= Hn * ux(0.0, x); g[N, :] += Hn * ux(1.0, x); g[:, 0] -= Hn * uy(x, 0.0); g[:, N] += Hn * uy(x, 1.0)
                A = np.block([[K, np.ones(((N + 1) ** 2, 1))], [np.ones((1, (N + 1) ** 2)), np.zeros((1, 1))]])
                sol = np.linalg.solve(A, np.concatenate([rhs + g.ravel(), [U.sum()]]))[:-1]
                E.append(np.abs(sol - U).max())
        E = np.array(E); print(f"order {order}/{order // 2} 2D {bc:9s}: N=64 {E[-1]:.1e}, rates {np.round(np.log2(E[:-1] / E[1:]), 2)}")
