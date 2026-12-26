"""Mapped blocks with Whitney mass stars (one-sided) on the rectangle
[0, 2] x [0, 1]: two blocks whose coordinate lines either continue smoothly
across the interface or kink there (as on the cubed sphere).  Compares the
star-orthogonal projection (= gluing; needs a solve with the assembled star)
with the local projection (weights: the diagonal of the block stars) and
block-local inverse stars, by eigenvalues and by the consistency defect
|(I - P^T) star_b E x| / |star_b E x| on the interface edges for the de Rham
map x of a smooth 1-form (zero for the star-orthogonal projection): the
local projection splits a dual cell's value between the blocks in a fixed
ratio, which a star with cross-metric terms does not do where the
coordinate lines kink."""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from run_conforming import glue
from run_cubed_sphere import block_stars, PANELS

def maps(kind):
    # not symmetric about y = 1/2, so that no mode hides from the kink
    C = 0.5 if kind == "kinked" else 0.3
    bend = lambda e: 2.7 * C * e * (1 - e) ** 2
    a = lambda x, e: np.stack([x, e + x * bend(e)], axis=1)
    if kind == "kinked":
        b = lambda x, e: np.stack([1 + x, e + (1 - x) * bend(e)], axis=1)
    else:
        b = lambda x, e: np.stack([1 + x, e + (1 + x) * bend(e)], axis=1)
    return [a, b]


EXACT0 = np.pi ** 2 * np.array([0.25, 1.0, 1.0]); EXACT2 = np.pi ** 2 * np.array([1.25, 2.0, 3.25])


def run(kind, N, projection):
    ms = maps(kind)
    blk, (E0, E1), _, _, _ = glue(ms, N)
    stars = [block_stars(f, N) for f in ms]
    S = [sp.block_diag([s[k] for s in stars]).toarray() for k in range(3)]
    db = [sp.block_diag([blk.d(k)] * 2).toarray() for k in range(2)]
    P = []
    for k, E in enumerate((E0.toarray(), E1.toarray())):
        if projection == "orthogonal":
            Q = np.linalg.solve(E.T @ S[k] @ E, E.T @ S[k])
        else:
            lam = np.diag(np.diag(S[k]))
            Q = np.linalg.solve(E.T @ lam @ E, E.T @ lam)
        P.append(E @ Q)
    D0 = db[0] @ P[0]; D1 = db[1] @ P[1]
    w0 = la.eigh(D0.T @ S[1] @ D0, S[0], eigvals_only=True); w0 = w0[w0 > 1e-6][:3]
    B = S[2] @ D1
    w2 = la.eigh(B @ np.linalg.solve(S[1], B.T), S[2], eigvals_only=True); w2 = w2[w2 > 1e-6][:3]
    return np.max(np.abs(w0 - EXACT0) / EXACT0), np.max(np.abs(w2 - EXACT2) / EXACT2)




def derham1(f, N, alpha):
    """Integrals of the 1-form alpha (a covector field in ambient coordinates) over a block's edges."""
    gp, gw = np.polynomial.legendre.leggauss(4); gp = 0.5 * (gp + 1); gw = 0.5 * gw
    h = 1.0 / N; out = []; eps = 1e-30
    for i in range(N):
        for j in range(N + 1):
            x = (i + gp) * h; e = np.full(4, j * h)
            t = np.imag(f(x + 1j * eps, e + 0j)) / eps
            out.append(np.sum(gw * np.sum(alpha(f(x, e)) * t, axis=1)) * h)
    for i in range(N + 1):
        for j in range(N):
            x = np.full(4, i * h); e = (j + gp) * h
            t = np.imag(f(x + 0j, e + 1j * eps)) / eps
            out.append(np.sum(gw * np.sum(alpha(f(x, e)) * t, axis=1)) * h)
    return np.array(out)


def defect(ms, N, alpha):
    blk, (E0, E1), _, _, _ = glue(ms, N)
    S1 = sp.block_diag([block_stars(f, N)[1] for f in ms]).tocsr()
    xb = np.concatenate([derham1(f, N, alpha) for f in ms])
    E = E1.tocsc(); n1 = np.asarray(abs(E).sum(axis=0)).ravel()
    assert abs(E @ ((E.T @ xb) / n1) - xb).max() < 1e-12      # the de Rham map is conforming
    y = S1 @ xb
    lam = S1.diagonal()
    Pt = sp.diags(lam) @ E @ sp.diags(1.0 / (E.T @ sp.diags(lam) @ E).diagonal()) @ E.T
    shared = np.asarray(abs(E) @ (n1 > 1)).ravel() > 0
    return np.abs((y - Pt @ y)[shared]).max() / np.abs(y[shared]).max()


if __name__ == "__main__":
    rate = lambda e: "  ".join(f"{x:.2e}" + ("        " if i == 0 else f" ({np.log2(e[i - 1] / x):5.2f})") for i, x in enumerate(e))
    Ns = (4, 8, 16, 32)
    print(f"Largest relative error of the first three eigenvalues, N = {Ns} cells per block edge (rate)")
    for kind in ("smooth", "kinked"):
        print(f"\ncoordinate lines {kind} across the interface")
        for projection, label in (("orthogonal", "star-orthogonal projection (= gluing)"), ("local", "local projection, block-local inverse stars")):
            r = np.array([run(kind, N, projection) for N in Ns])
            print(f"  {label}")
            print("    0-forms: " + rate(r[:, 0]))
            print("    2-forms: " + rate(r[:, 1]))

    flat = lambda p: np.tile([1.0, 0.3], (len(p), 1))
    rot = lambda p: np.stack([-p[:, 1] , p[:, 0] - p[:, 2], p[:, 1]], axis=1)
    print("\nConsistency defect of the local projection on the interface edges, N = 8, 16, 32")
    for label, ms, al in (("flat, smooth interface", maps("smooth"), flat), ("flat, kinked interface", maps("kinked"), flat), ("cubed sphere", PANELS, rot)):
        print(f"  {label:24s}" + "  ".join(f"{defect(ms, N, al):.2e}" for N in (8, 16, 32)))
