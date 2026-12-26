"""The cubed sphere as six conforming blocks: a 2D complex in R^3.

Each block is the unit square mapped to the sphere by the equiangular
gnomonic map (a 3 x 2 Jacobian J; the metric is g = J^T J).  Block stars are
the Whitney mass matrices with that metric, one block at a time (one-sided:
the coordinate lines kink across the block edges, so no stencil crosses
them).  Coupling: gluing (E^T star_b E), and the projection approach with a
local projection weighted by the diagonal of the block stars.

Checks: Betti numbers (1, 0, 1); the eigenvalues l(l + 1) of the
Laplace-Beltrami operator on 0-, 1- and 2-forms (l = 1: 3 of them, l = 2: 5)."""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
from complexes import Block, betti
from run_conforming import glue


def panel(a, s):
    """Equiangular gnomonic map of the unit square to the face a = s of the cube, on the unit sphere."""
    o = [b for b in range(3) if b != a]

    def f(x, e):
        X = np.tan((2 * x - 1) * np.pi / 4); Y = np.tan((2 * e - 1) * np.pi / 4)
        r = np.sqrt(1 + X * X + Y * Y)
        p = np.zeros((np.size(x), 3), dtype=np.result_type(x, e, float))
        p[:, a] = (2 * s - 1) / r; p[:, o[0]] = X / r; p[:, o[1]] = Y / r
        return p
    return f


PANELS = [panel(a, s) for a in range(3) for s in (0.0, 1.0)]
GP, GW = np.polynomial.legendre.leggauss(4)
GP = 0.5 * (GP + 1); GW = 0.5 * GW


def block_stars(f, N):
    """Whitney mass matrices of degrees 0, 1, 2 on one mapped block (dof order of complexes.Block)."""
    h = 1.0 / N
    nv, nxe = (N + 1) ** 2, N * (N + 1)
    V = lambda i, j: i * (N + 1) + j
    EX = lambda i, j: i * (N + 1) + j           # x edge from vertex (i, j)
    EY = lambda i, j: nxe + i * N + j           # y edge from vertex (i, j)
    M0 = np.zeros((nv, nv)); M1 = np.zeros((2 * nxe, 2 * nxe)); M2 = np.zeros(N * N)
    S, T = np.meshgrid(GP, GP, indexing="ij"); W = np.outer(GW, GW).ravel(); S = S.ravel(); T = T.ravel()
    eps = 1e-30
    for i in range(N):
        for j in range(N):
            x = (i + S) * h; e = (j + T) * h
            Jx = np.imag(f(x + 1j * eps, e + 0j)) / eps; Je = np.imag(f(x + 0j, e + 1j * eps)) / eps
            g11 = np.sum(Jx * Jx, axis=1); g12 = np.sum(Jx * Je, axis=1); g22 = np.sum(Je * Je, axis=1)
            det = g11 * g22 - g12 * g12; sq = np.sqrt(det)
            i11, i12, i22 = g22 / det, -g12 / det, g11 / det
            w = W * h * h
            phi = np.stack([(1 - S) * (1 - T), S * (1 - T), (1 - S) * T, S * T]); vi = [V(i, j), V(i + 1, j), V(i, j + 1), V(i + 1, j + 1)]
            M0[np.ix_(vi, vi)] += (phi * (w * sq)) @ phi.T
            # edge functions: components (xi, eta); unit integral over their own edge
            z = np.zeros_like(S)
            wx = np.stack([(1 - T) / h, T / h, z, z]); wy = np.stack([z, z, (1 - S) / h, S / h]); ei = [EX(i, j), EX(i, j + 1), EY(i, j), EY(i + 1, j)]
            A = (wx * (w * sq * i11)) @ wx.T + (wx * (w * sq * i12)) @ wy.T + (wy * (w * sq * i12)) @ wx.T + (wy * (w * sq * i22)) @ wy.T
            M1[np.ix_(ei, ei)] += A
            M2[i * N + j] = np.sum(w / sq) / h ** 4
    return sp.csr_matrix(M0), sp.csr_matrix(M1), sp.diags(M2).tocsr()


def cluster_error(w):
    w = np.sort(w)
    return max(np.max(np.abs(w[:3] - 2)) / 2, np.max(np.abs(w[3:8] - 6)) / 6)


def glued(N):
    blk, (E0, E1), _, _, _ = glue(PANELS, N)
    nb = len(PANELS)
    stars = [block_stars(f, N) for f in PANELS]
    Sb = [sp.block_diag([s[k] for s in stars], format="csr") for k in range(3)]
    db = [sp.block_diag([blk.d(k)] * nb, format="csr") for k in range(2)]
    E2 = sp.identity(nb * blk.size[2], format="csr")
    E = [E0, E1, E2]
    Sg = [(E[k].T @ Sb[k] @ E[k]).tocsc() for k in range(3)]
    # the glued d: d_b E_k = E_{k+1} d_k
    n1 = (abs(E1).T @ abs(E1)).diagonal()
    d0 = (sp.diags(1.0 / n1) @ E1.T @ db[0] @ E0).tocsr(); d1 = (db[1] @ E1).tocsr()
    return blk, E, Sb, db, Sg, d0, d1


def run_glued(N):
    blk, E, Sb, db, Sg, d0, d1 = glued(N)
    assert abs(d1 @ d0).max() < 1e-12 and abs(db[0] @ E[0] - E[1] @ d0).max() < 1e-12
    out = {}
    if N <= 6:
        out["betti"] = betti([d0, d1], [Sg[0].shape[0], Sg[1].shape[0], Sg[2].shape[0]])
    w0 = spla.eigsh((d0.T @ Sg[1] @ d0).tocsc(), k=8, M=Sg[0], sigma=4.0, which="LM", return_eigenvectors=False)
    w2 = spla.eigsh((d1.T @ Sg[2] @ d1).tocsc(), k=8, M=Sg[1], sigma=4.0, which="LM", return_eigenvectors=False)
    out["k0"] = cluster_error(w0); out["k2"] = cluster_error(w2)
    out["sizes"] = [s.shape[0] for s in Sg]
    return out


def run_projection(N):
    """The projection approach on the broken space with a local projection:
    weights = the diagonal of the block stars (each copy's share)."""
    blk, E, Sb, db, Sg, d0, d1 = glued(N)
    P = []
    for k in range(2):
        lam = sp.diags(Sb[k].diagonal())
        Q = sp.diags(1.0 / (E[k].T @ lam @ E[k]).diagonal()) @ E[k].T @ lam
        P.append((E[k] @ Q).toarray())
        assert abs(P[k] @ P[k] - P[k]).max() < 1e-12
    S = [s.toarray() for s in Sb]
    D0 = db[0].toarray() @ P[0]; D1 = db[1].toarray() @ P[1]
    w0 = la.eigh(D0.T @ S[1] @ D0, S[0], eigvals_only=True); w0 = w0[w0 > 1e-6][:8]
    B = S[2] @ D1
    w2 = la.eigh(B @ np.linalg.solve(S[1], B.T), S[2], eigvals_only=True); w2 = w2[w2 > 1e-6][:8]
    return cluster_error(w0), cluster_error(w2)


if __name__ == "__main__":
    rate = lambda e: "  ".join(f"{x:.2e}" + ("        " if i == 0 else f" ({np.log2(e[i - 1] / x):5.2f})") for i, x in enumerate(e))
    o = run_glued(4)
    print("glued cubed sphere, N = 4 cells per block edge: cells", o["sizes"], "Betti numbers", o["betti"])
    Ns = (4, 8, 16, 32)
    res = [run_glued(N) for N in Ns]
    print(f"\nLargest relative error of the eigenvalues 2 (x3) and 6 (x5), N = {Ns} (rate)")
    print("  glued, one-sided Whitney stars, 0-forms          " + rate([r["k0"] for r in res]))
    print("  glued, one-sided Whitney stars, 1- and 2-forms   " + rate([r["k2"] for r in res]))
    Np = (4, 8, 16)
    pr = [run_projection(N) for N in Np]
    print(f"\nProjection approach with the local projection (weights: diagonal of the block stars), N = {Np}")
    print("  0-forms (d P_0)                                  " + rate([p[0] for p in pr]))
    print("  2-forms (codifferential through P_1^T)           " + rate([p[1] for p in pr]))
