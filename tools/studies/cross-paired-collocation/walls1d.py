"""1D bounded smooth map: the cross-paired reading of the staggered SBP star at walls.

Reference grid on [0,1], N cells; nodes s_j = j h; points c_0 = 0, c_k = (k - 1/2) h, c_{N+1} = 1
(the two wall points are the dual vertices of the extended dual boundary). x = Phi(s).
Staggered SBP operators of interior order 4 and wall order 2 (the 3 x 4 block of
../sbp-norm-star/stag_sbp.py; functions wall_block/operators copied from there):
    Dc = S d   (nodes -> points),  Dn = St dt  (points -> nodes),  Hc Dc + (Hn Dn)^T = B.
S  : primal edge integrals (in s) -> point values at the points
St : dual edge integrals (in s)   -> point values at the nodes
Cross-paired stars (true cochains on both grids):
    S1 = K1 S            primal 1 -> dual 0     K1 = 1/Phi'(c)
    S0 = St^{-1} K0      primal 0 -> dual 1     K0 = Phi'(s_j)
Masses M1 = S^T Hc K1 S (pairing P1^T = S^T Hc), M0 = Hn K0 (pairing P0 = Hn St).
NumPy only.
"""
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

def wall_block(order, m, n, N=40):
    p = order // 2
    Q0, r = interior_Q(N, order)
    x = np.arange(N + 1.0); c = np.concatenate([[0.0], np.arange(N) + 0.5, [N]])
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
        sol = sol + Z @ t
    return sol[:nq].reshape(m, n), sol[nq:nq + m], sol[nq + m:], Z.shape[1]

def operators(N, order, blk):
    Qb, hc, hn, _ = blk; m, n = Qb.shape
    Q, r = interior_Q(N, order)
    Q[:m, :] = 0; Q[:m, :n] = Qb
    Q[N + 2 - m:, :] = 0; Q[N + 2 - m:, N + 1 - n:] = -Qb[::-1, ::-1]
    Hc = np.ones(N + 2); Hc[:m] = hc; Hc[N + 2 - m:] = hc[::-1]
    Hn = np.ones(N + 1); Hn[:n] = hn; Hn[N + 1 - n:] = hn[::-1]
    h = 1.0 / N
    return Q, Hc * h, Hn * h          # Dc = Hc^{-1} Q



def phi(s, b=1.2):
    return np.expm1(b * s) / np.expm1(b)


def dphi(s, b=1.2):
    return b * np.exp(b * s) / np.expm1(b)


u = lambda x: np.sin(np.pi * x + 0.5)
U = lambda x: -np.cos(np.pi * x + 0.5) / np.pi
up = lambda x: np.pi * np.cos(np.pi * x + 0.5)


def build(N, blk):
    Q, Hc, Hn = operators(N, 4, blk)
    s = np.linspace(0, 1, N + 1)
    c = np.concatenate([[0.0], (np.arange(N) + 0.5) / N, [1.0]])
    B = np.zeros((N + 2, N + 1)); B[0, 0] = -1; B[N + 1, N] = 1
    Dc = Q / Hc[:, None]
    Dn = (B - Q).T / Hn[:, None]
    S = -np.cumsum(Dc, axis=1)[:, :N]            # (N+2) x N
    St = -np.cumsum(Dn, axis=1)[:, :N + 1]       # (N+1) x (N+1)
    return Q, Hc, Hn, s, c, S, St, Dc, Dn


def run():
    blk = wall_block(4, 3, 4)
    print("4/2 block: Hc =", np.round(blk[1], 6), " Hn =", np.round(blk[2], 6))
    ns = [32, 64, 128, 256, 512]
    e1w, e1i, e0w, e0i, ed, en, cond, sym = [], [], [], [], [], [], [], []
    for N in ns:
        Q, Hc, Hn, s, c, S, St, Dc, Dn = build(N, blk)
        x, xc = phi(s), phi(c)
        # k = 1: primal edge integrals of u dx -> u at the dual vertices (walls included)
        p1 = U(x[1:]) - U(x[:-1])
        r1 = np.abs((S @ p1) / dphi(c) - u(xc))
        e1w.append(max(r1[:6].max(), r1[-6:].max())); e1i.append(r1[N // 4: 3 * N // 4].max())
        # k = 0: node values -> integrals over the dual cells [c_j, c_{j+1}] (half cells at the walls)
        d1 = U(xc[1:]) - U(xc[:-1])
        r0 = np.abs(np.linalg.solve(St, dphi(s) * u(x)) - d1) / (1.0 / N)
        e0w.append(max(r0[:6].max(), r0[-6:].max())); e0i.append(r0[N // 4: 3 * N // 4].max())
        cond.append(np.linalg.cond(St * (1.0 / N)))
        # Poisson -u'' = f on the mapped grid, d^T M1 d u = M0 f
        K = Q.T @ (Q / (Hc * dphi(c))[:, None])
        sym.append(np.abs(K - K.T).max() / np.abs(K).max())
        f = np.pi**2 * u(x)
        I = np.arange(1, N)
        sol = np.linalg.solve(K[np.ix_(I, I)], (Hn * dphi(s) * f)[I] - K[np.ix_(I, [0, N])] @ u(x[[0, N]]))
        ed.append(np.abs(sol - u(x[I])).max())
        g = np.zeros(N + 1); g[0], g[N] = -up(0.0), up(1.0)
        A = np.block([[K, np.ones((N + 1, 1))], [np.ones((1, N + 1)), np.zeros((1, 1))]])
        sol = np.linalg.solve(A, np.concatenate([Hn * dphi(s) * f + g, [u(x).sum()]]))[:-1]
        en.append(np.abs(sol - u(x)).max())
    rate = lambda e: " ".join(f"{v:5.2f}" for v in np.log2(np.array(e[:-1]) / np.array(e[1:])))
    row = lambda name, e: print(f"  {name:46s}", " ".join(f"{v:9.2e}" for v in e), "  rates", rate(e))
    print(f"x = (exp(b s) - 1)/(exp(b) - 1), b = 1.2, N = {ns}")
    row("S1 = K1 S vs true dual 0-cochain, near walls", e1w)
    row("S1 = K1 S vs true dual 0-cochain, interior", e1i)
    row("S0 = St^-1 K0 vs true dual 1-cochain, near walls", e0w)
    row("S0 = St^-1 K0 vs true dual 1-cochain, interior", e0i)
    print("  cond(St):", " ".join(f"{v:.2f}" for v in cond), "  |K - K^T|:", " ".join(f"{v:.0e}" for v in sym))
    row("Poisson, Dirichlet", ed)
    row("Poisson, Neumann", en)


if __name__ == "__main__":
    run()
