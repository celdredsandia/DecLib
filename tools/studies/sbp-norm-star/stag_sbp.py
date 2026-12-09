"""Staggered SBP operators (interior order 2p, wall order p) written as DEC stars, 1D.

Grids in wall units (h = 1), N cells, N+1 nodes x_j and N+2 points c_k (the two wall points included):
- uniform primal layout: x_j = j; c_0 = 0, c_k = k - 1/2, c_{N+1} = N;
- uniform dual layout: x_0 = 0, x_j = j + 1/2, x_N = N + 1; c_k = k (wall cells 3/2 wide, length N + 1).
Dc: nodes -> points, Dn: points -> nodes, diagonal norms Hc (points), Hn (nodes), with
    Hc Dc + (Hn Dn)^T = B,   B = exact boundary operator.
Unknown wall block: Q = Hc Dc in rows < m, columns < n, and the norm weights there. The accuracy conditions
of Dc and Dn (degree <= p) are linear in (Q, Hc, Hn). Among the solutions, take the one with the smallest
degree-(p+1) residual. If that one has a negative norm weight, blend it with the block of largest smallest
weight (a linear program, needs SciPy) so that the weights stay positive.

DEC form: Dc = S d (d = exact differences on primal edges), star_1 = S^T Hc S, star_0 = Hn, and
    -u'' ~ Hn^{-1} K u,  K = d^T star_1 d = Dc^T Hc Dc.
"""
import sys
import numpy as np

STENCIL = {4: np.array([1, -27, 27, -1]) / 24, 6: np.array([-9, 125, -2250, 2250, -125, 9]) / 1920}

def interior_Q(N, order):
    st = STENCIL[order]; r = len(st) // 2
    Q = np.zeros((N + 2, N + 1))
    for k in range(1, N + 1):            # point c_k = k - 1/2 between nodes k-1 and k
        for a, w in enumerate(st):
            j = k - r + a
            if 0 <= j <= N: Q[k, j] = w
    return Q, r

LAYOUTS = ("uniform_primal", "uniform_dual")

def positions(N, layout):
    """Nodes x (N+1) and points c (N+2) in wall units; the domain is [0, x[-1]]."""
    if layout == "uniform_primal":
        return np.arange(N + 1.0), np.concatenate([[0.0], np.arange(N) + 0.5, [N]])
    x = np.arange(N + 1.0) + 0.5; x[0] = 0.0; x[N] = N + 1.0
    return x, np.arange(N + 2.0)

def wall_block(order, m, n, N=40, layout="uniform_primal"):
    p = order // 2
    Q0, r = interior_Q(N, order)
    x, c = positions(N, layout)
    nq = m * n; nu = nq + m + n          # unknowns: Q block, Hc[:m], Hn[:n]
    iq = lambda k, j: k * n + j
    def rows(deg):
        A = []; b = []
        for d in deg:
            for k in range(m):           # Dc row k: sum_j Q[k,j] x_j^d = d Hc[k] c_k^(d-1)
                a = np.zeros(nu)
                for j in range(n): a[iq(k, j)] = x[j] ** d
                if d > 0: a[nq + k] = -d * c[k] ** (d - 1)
                A.append(a); b.append(0.0)
            for j in range(n):           # Dn row j: sum_k (B - Q)[k,j] c_k^d = d Hn[j] x_j^(d-1)
                a = np.zeros(nu); rhs = 0.0
                for k in range(m): a[iq(k, j)] = -(c[k] ** d)
                rhs += sum(Q0[k, j] * c[k] ** d for k in range(m, N + 2))
                if j == 0: rhs += 1.0 if d == 0 else 0.0     # B[0,0] = -1, c_0^d
                if d > 0: a[nq + m + j] = -d * x[j] ** (d - 1)
                A.append(a); b.append(rhs)
        return np.array(A), np.array(b)
    A, b = rows(range(p + 1))
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = np.abs(A @ sol - b).max()
    if res > 1e-10: return None
    _, sv, Vt = np.linalg.svd(A); rank = (sv > 1e-11).sum(); Z = Vt[rank:].T      # null space
    if Z.shape[1]:
        A2, b2 = rows([p + 1])
        t, *_ = np.linalg.lstsq(np.vstack([A2 @ Z, 1e-3 * np.eye(Z.shape[1])]),
                                np.concatenate([b2 - A2 @ sol, np.zeros(Z.shape[1])]), rcond=None)
        ls = sol + Z @ t
        if ls[nq:].min() > 1e-8:
            sol = ls
        else:
            # The smallest-residual block has a negative norm weight. Find the block with the largest smallest
            # weight (a linear program), then move from it towards the smallest-residual block for as long as
            # every weight stays above a quarter of that optimum.
            from scipy.optimize import linprog
            cobj = np.zeros(nu + 1); cobj[-1] = -1
            Aub = np.zeros((m + n, nu + 1)); Aub[np.arange(m + n), nq + np.arange(m + n)] = -1; Aub[:, -1] = 1
            lp = linprog(cobj, A_ub=Aub, b_ub=np.zeros(m + n), A_eq=np.hstack([A, np.zeros((len(b), 1))]), b_eq=b,
                         bounds=[(None, None)] * nu + [(None, 2.0)], method="highs")
            if lp.status != 0 or lp.x[-1] <= 1e-8: return sol[:nq].reshape(m, n), sol[nq:nq + m], sol[nq + m:], Z.shape[1]
            zl = lp.x[:nu]; floor = 0.25 * lp.x[-1]
            th = max(t for t in np.linspace(0, 1, 201) if (t * ls + (1 - t) * zl)[nq:].min() >= floor)
            sol = th * ls + (1 - th) * zl
    return sol[:nq].reshape(m, n), sol[nq:nq + m], sol[nq + m:], Z.shape[1]

def operators(N, order, blk, layout="uniform_primal"):
    Qb, hc, hn, _ = blk; m, n = Qb.shape
    Q, r = interior_Q(N, order)
    Q[:m, :] = 0; Q[:m, :n] = Qb
    Q[N + 2 - m:, :] = 0; Q[N + 2 - m:, N + 1 - n:] = -Qb[::-1, ::-1]
    Hc = np.ones(N + 2); Hc[:m] = hc; Hc[N + 2 - m:] = hc[::-1]
    Hn = np.ones(N + 1); Hn[:n] = hn; Hn[N + 1 - n:] = hn[::-1]
    h = 1.0 / positions(N, layout)[0][-1]
    return Q, Hc * h, Hn * h          # Dc = Hc^{-1} Q

def poisson(N, order, blk, bc, layout="uniform_primal"):
    Q, Hc, Hn = operators(N, order, blk, layout)
    x = positions(N, layout)[0]; x = x / x[-1]
    u = lambda t: np.sin(np.pi * t + 0.5); up = lambda t: np.pi * np.cos(np.pi * t + 0.5)
    K = Q.T @ (Q / Hc[:, None]); f = np.pi ** 2 * u(x)
    if bc == "dirichlet":
        I = np.arange(1, N)
        sol = np.linalg.solve(K[np.ix_(I, I)], Hn[I] * f[I] - K[np.ix_(I, [0, N])] @ u(x[[0, N]]))
        return np.abs(sol - u(x[I])).max() / np.abs(u(x)).max()
    g = np.zeros(N + 1); g[0], g[N] = -up(0.0), up(1.0)
    A = np.block([[K, np.ones((N + 1, 1))], [np.ones((1, N + 1)), np.zeros((1, 1))]])
    sol = np.linalg.solve(A, np.concatenate([Hn * f + g, [u(x).sum()]]))[:-1]
    return np.abs(sol - u(x)).max() / np.abs(u(x)).max()

def star_row_order(order, blk):
    """star_1 = S^T Hc S applied to exact edge integrals vs exact values at the dual vertices."""
    f = lambda t: np.sin(3 * t + 0.4); F = lambda t: -np.cos(3 * t + 0.4) / 3
    e = []
    for N in (64, 128):
        Q, Hc, Hn = operators(N, order, blk)
        x = np.linspace(0, 1, N + 1)
        S = -np.cumsum(Q / Hc[:, None], axis=1)[:, :N]          # Dc = S d
        y = S.T @ (Hc * (S @ (F(x[1:]) - F(x[:-1])))); c = (x[1:] + x[:-1]) / 2
        e.append(np.abs(y - f(c))[N // 4: 3 * N // 4].max())
    return np.log2(e[0] / e[1])

if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=160)
    for layout in LAYOUTS:
        for order in (4, 6):
            p = order // 2; r = order // 2
            found = None
            for m in range(r, r + 6):
                for n in range(m, m + r + 4):
                    blk = wall_block(order, m, n, layout=layout)
                    if blk is None: continue
                    if blk[1].min() > 1e-8 and blk[2].min() > 1e-8: found = (m, n, blk); break
                    print(f"{layout} {order}/{p}: block {m}x{n} solvable ({blk[3]} free) but weights not positive: Hc min {blk[1].min():.3f}, Hn min {blk[2].min():.3f}")
                if found: break
            if not found: print(f"{layout} {order}/{p}: no block found"); continue
            m, n, blk = found
            print(f"\n{layout}, order {order}/{p}: block {m} points x {n} nodes, {blk[3]} free parameters")
            print("  Hc (points; wall point first):", blk[1]); print("  Hn (nodes; wall node first):  ", blk[2])
            for bc in ("dirichlet", "neumann"):
                E = [poisson(N, order, blk, bc, layout) for N in (32, 64, 128, 256)]
                print(f"  Poisson {bc:9s}: N=256 error {E[-1]:.1e}, rates {np.round(np.log2(np.array(E[:-1]) / np.array(E[1:])), 2)}")
            Q, Hc, Hn = operators(64, order, blk, layout); K = Q.T @ (Q / Hc[:, None])
            ev = np.linalg.eigvalsh((K + K.T) / 2)
            print(f"  K symmetric: {np.abs(K - K.T).max():.0e}, smallest eigenvalue {ev[0]:.1e} (constants)" + (f"; star_1 interior rows vs true dual 0-cochain: order {star_row_order(order, blk):.2f}" if layout == "uniform_primal" else ""))
