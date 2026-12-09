"""1D periodic smooth map: what a 4th-order star can and cannot keep.

Grid: s in [0,1) uniform with N cells, x = Phi(s) = s + a sin(2 pi s)/(2 pi).
Primal vertices Phi(s_i), dual vertices Phi(s_{i+1/2}).

Cochains (true integrals):
  primal 0: u(x_i)                    dual 1: int_{dual cell i} u dx
  primal 1: int_{edge i} u dx         dual 0: u(x_{i+1/2})

Stars compared (k = 1: primal 1 -> dual 0, k = 0: primal 0 -> dual 1):
  diag    : the diagonal star (dual measure / primal measure)
  red     : sparse reduction star in reference space, S1 = K1 D, S0 = C K0
            (D = [-1,26,-1]/24 deconvolution, C = [1,22,1]/24 averaging)
  sym     : (red + red^T)/2, the symmetric part in the cell pairing
  cross   : S1 = K1 D, S0 = Dv^{-1} K0 (exact inverse of the deconvolution);
            M_k = P_k^T S_k with the metric-free pairings P1 = D, P0 = Dv
            is symmetric positive definite: M1 = D^T K1 D, M0 = K0.
NumPy only.
"""
import numpy as np

TWO_PI = 2 * np.pi


def circ(n, stencil):
    """Circulant matrix with a centred stencil."""
    r = len(stencil) // 2
    m = np.zeros((n, n))
    for k, w in enumerate(stencil):
        m += w * np.roll(np.eye(n), k - r, axis=1)
    return m


def setup(n, a):
    h = 1.0 / n
    sv = np.arange(n) * h            # vertices
    sc = sv + h / 2                  # centres
    phi = lambda s: s + a * np.sin(TWO_PI * s) / TWO_PI
    dphi = lambda s: 1 + a * np.cos(TWO_PI * s)
    return h, sv, sc, phi, dphi


# test field u(x) with antiderivative U(x)
def u_fun(x):
    return np.cos(TWO_PI * x) + 0.5 * np.sin(2 * TWO_PI * x) + 0.3


def U_fun(x):
    return np.sin(TWO_PI * x) / TWO_PI - 0.5 * np.cos(2 * TWO_PI * x) / (2 * TWO_PI) + 0.3 * x


def v_fun(x):
    return np.sin(TWO_PI * x) + 0.7 * np.cos(3 * TWO_PI * x) + 1.1


def V_fun(x):
    return -np.cos(TWO_PI * x) / TWO_PI + 0.7 * np.sin(3 * TWO_PI * x) / (3 * TWO_PI) + 1.1 * x


def cochains(n, a, f, F):
    h, sv, sc, phi, dphi = setup(n, a)
    p0 = f(phi(sv))
    p1 = F(phi(sv + h)) - F(phi(sv))
    d0 = f(phi(sc))
    d1 = F(phi(sv + h / 2)) - F(phi(sv - h / 2))
    return p0, p1, d0, d1


def stars(n, a):
    h, sv, sc, phi, dphi = setup(n, a)
    D = circ(n, [-1 / 24, 26 / 24, -1 / 24])
    C = circ(n, [1 / 24, 22 / 24, 1 / 24])
    K1 = np.diag(1.0 / (h * dphi(sc)))       # edge integral in s -> point value of u
    K0 = np.diag(h * dphi(sv))               # point value -> reference-cell integral
    xv = phi(sv)
    hp = phi(sv + h) - xv                    # primal edge lengths
    hd = phi(sv + h / 2) - phi(sv - h / 2)   # dual edge lengths
    out = {}
    out["diag"] = (np.diag(1 / hp), np.diag(hd))
    S1 = K1 @ D
    S0 = C @ K0
    out["red"] = (S1, S0)
    out["sym"] = ((S1 + S1.T) / 2, (S0 + S0.T) / 2)
    out["cross"] = (S1, np.linalg.solve(D, K0))
    pair = {"P1": D, "P0": D}                # same circulant on edges / vertices
    return out, pair


def rate(e):
    e = np.array(e)
    return np.log2(e[:-1] / e[1:])


def fmt(e):
    r = rate(e)
    return "  ".join(f"{x:9.2e}" for x in e) + "   rates " + " ".join(f"{x:5.2f}" for x in r)


def poisson(n, a, S1, S0):
    """-u'' = f with the DEC Laplacian S0^{-1} d^T S1 d on primal 0-cochains."""
    h, sv, sc, phi, dphi = setup(n, a)
    x = phi(sv)
    d = np.roll(np.eye(n), 1, axis=1) - np.eye(n)
    uex = np.sin(TWO_PI * x) + 0.3 * np.cos(2 * TWO_PI * x)
    f = TWO_PI**2 * np.sin(TWO_PI * x) + 0.3 * (2 * TWO_PI) ** 2 * np.cos(2 * TWO_PI * x)
    A = d.T @ S1 @ d
    b = S0 @ f
    # remove the constant: least squares with a zero-mean row
    A2 = np.vstack([A, np.ones((1, n))])
    b2 = np.concatenate([b, [0.0]])
    u = np.linalg.lstsq(A2, b2, rcond=None)[0]
    e = u - uex
    e -= e.mean() - 0.0
    uex0 = uex - uex.mean()
    return np.max(np.abs((u - u.mean()) - uex0)), A


def main():
    a = 0.5
    ns = [16, 32, 64, 128, 256]
    print(f"1D periodic map x = s + a sin(2 pi s)/(2 pi), a = {a}\n")
    res = {k: {"c1": [], "c0": [], "asym1": [], "asym0": [], "bil1": [], "bil0": [], "pois": [],
               "psym1": [], "psym0": [], "imag": []} for k in ["diag", "red", "sym", "cross"]}
    for n in ns:
        st, pair = stars(n, a)
        p0, p1, d0, d1 = cochains(n, a, u_fun, U_fun)
        q0, q1, e0, e1 = cochains(n, a, v_fun, V_fun)
        for k, (S1, S0) in st.items():
            r = res[k]
            r["c1"].append(np.max(np.abs(S1 @ p1 - d0)) / np.max(np.abs(d0)))
            r["c0"].append(np.max(np.abs(S0 @ p0 - d1)) / np.max(np.abs(d1)))
            r["asym1"].append(np.linalg.norm(S1 - S1.T, 2) / np.linalg.norm(S1, 2))
            r["asym0"].append(np.linalg.norm(S0 - S0.T, 2) / np.linalg.norm(S0, 2))
            # asymmetry of the bilinear form on smooth cochains, relative to its size
            r["bil1"].append(abs(q1 @ S1 @ p1 - p1 @ S1 @ q1) / abs(q1 @ S1 @ p1))
            r["bil0"].append(abs(q0 @ S0 @ p0 - p0 @ S0 @ q0) / abs(q0 @ S0 @ p0))
            M1 = pair["P1"].T @ S1
            M0 = pair["P0"].T @ S0
            r["psym1"].append(np.linalg.norm(M1 - M1.T, 2) / np.linalg.norm(M1, 2))
            r["psym0"].append(np.linalg.norm(M0 - M0.T, 2) / np.linalg.norm(M0, 2))
            err, A = poisson(n, a, S1, S0)
            r["pois"].append(err)
            lam = np.linalg.eigvals(np.linalg.solve(S0, A))
            r["imag"].append(np.max(np.abs(lam.imag)) / np.max(np.abs(lam.real)))
    names = {"diag": "diagonal (order 2)", "red": "sparse reduction star",
             "sym": "its symmetric part", "cross": "cross-paired collocation star"}
    for k in res:
        r = res[k]
        print(f"== {names[k]}   (N = {ns})")
        print("  k=1 star vs true dual cochain :", fmt(r["c1"]))
        print("  k=0 star vs true dual cochain :", fmt(r["c0"]))
        print("  |S1-S1^T|/|S1| (matrix)       :", "  ".join(f"{x:9.2e}" for x in r["asym1"]))
        print("  |S0-S0^T|/|S0| (matrix)       :", "  ".join(f"{x:9.2e}" for x in r["asym0"]))
        print("  cell-pairing asymmetry k=1    :", fmt(np.maximum(r["bil1"], 1e-17)))
        print("  cell-pairing asymmetry k=0    :", fmt(np.maximum(r["bil0"], 1e-17)))
        print("  |P^T S - (P^T S)^T| k=1, k=0  :", "  ".join(f"{x:9.2e}" for x in r["psym1"]), "|",
              "  ".join(f"{x:9.2e}" for x in r["psym0"]))
        print("  Poisson max error             :", fmt(r["pois"]))
        print("  max |Im lambda|/|lambda|_max  :", "  ".join(f"{x:9.2e}" for x in r["imag"]))
        print()

    # the cross-paired Laplacian is the symmetric one d^T M1 d = M0 f
    n = 64
    st, pair = stars(n, a)
    S1, S0 = st["cross"]
    d = np.roll(np.eye(n), 1, axis=1) - np.eye(n)
    lhs = pair["P0"].T @ np.eye(n)  # P0^T d^T S1 == d^T P1^T S1 (pairing commutes with d)
    print("pairing commutes with d: |P0 d^T - d^T P1| =",
          f"{np.linalg.norm(pair['P0'] @ d.T - d.T @ pair['P1']):.1e}")
    M1 = pair["P1"].T @ S1
    M0 = pair["P0"].T @ S0
    print("M1 = D^T K1 D: min eig * N^-1 =", f"{np.linalg.eigvalsh((M1 + M1.T) / 2).min() / n:.3f}",
          " M0 diagonal:", np.allclose(M0, np.diag(np.diag(M0))))
    # Neumann series for D^{-1}: D = (13/12)(I - E), |E| <= 1/13
    D = pair["P0"]
    E = np.eye(n) - D * 12 / 13
    X = np.eye(n)
    acc = np.eye(n)
    errs = []
    for m in range(1, 15):
        X = X @ E
        acc = acc + X
        errs.append(np.linalg.norm(acc * 12 / 13 @ D - np.eye(n), 2))
    print("Neumann series for D^{-1}, error after m terms:",
          " ".join(f"{e:.0e}" for e in errs))


if __name__ == "__main__":
    main()
